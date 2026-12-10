//! Additive-FFT parity evaluation for binary-field GRS codes on the bit-basis
//! support `from_index(0..n)` with unit multipliers and information set `0..k`.
//!
//! With `m` a power of two dividing `k`, the information points are the `k / m`
//! cosets `t_h + V_m` of the bit-basis subspace `V_m`, and the parity points
//! `k..n` lie in cosets `s_g + V_m`. In the novel polynomial basis the message
//! polynomial is `f(x) = Σ_{r<m} X_r(x)·q_r(W_m(x))`, where `W_m` is the
//! GF(2)-linear vanishing polynomial of `V_m`, constant on every coset. The
//! inverse transform of information coset `h` therefore yields `q_r(y_h)`, and
//! parity coset `g` needs `q_r(y_g)`. Every `q_r` has degree below `k / m`, so
//! `q_r(y_g) = Σ_h w_{g,h}·q_r(y_h)` with Lagrange weights in `y` that are the
//! same for every `r`: one scaled block accumulation per `(g, h)` pair, then
//! one forward transform per parity coset.
use crate::{
    batch::with_stack_tile,
    code::{GrsCode, ProjectivePoint},
};
use alloc::{vec, vec::Vec};
use butterfly_fft::transform::TransformPlan;
use fgf::{Elem, FieldBuffer, FieldElem, binary::BinaryField, ops};

/// Type-erased additive parity schedule, so `batch::ShardEncoder` stays
/// generic over every `FieldBuffer` while only binary fields construct one.
pub(crate) trait AdditiveParity<F: FieldBuffer>: Send + Sync + core::fmt::Debug {
    /// Evaluate every parity row of the column block and hand each finished
    /// row chunk to `emit(parity_index, byte_offset, bytes)`.
    fn encode(&self, sources: &[&[u8]], bytes: usize, emit: &mut dyn FnMut(usize, usize, &[u8]));
}

#[derive(Debug)]
pub(crate) struct AdditiveEncoder<F: BinaryField + FieldBuffer> {
    k: usize,
    parity: usize,
    m: usize,
    /// Inverse transforms over the information cosets `t_h + V_m`.
    data_plans: Vec<TransformPlan<F>>,
    /// Forward transforms over the parity cosets `s_g + V_m`.
    parity_plans: Vec<TransformPlan<F>>,
    /// `weights[g * data_plans.len() + h]`; empty with one information coset.
    weights: Vec<ops::Coeff<F>>,
}

/// Whether the support is exactly `from_index(0..n)` with unit multipliers.
pub(crate) fn is_bit_prefix<F: FieldBuffer>(code: &GrsCode<F>) -> bool {
    code.scales.iter().all(|scale| scale.is_one())
        && code.points.iter().enumerate().all(|(index, point)| {
            matches!(point, ProjectivePoint::Finite(x)
                if Elem::<F>::from_index(index as u128).is_ok_and(|expected| expected == *x))
        })
}

/// `W_m(x) = Π_{v ∈ V_m} (x + v)`; constant on each coset of `V_m`.
fn subspace_vanishing<F: FieldBuffer>(m: usize, x: Elem<F>) -> Elem<F> {
    (0..m)
        .map(|i| x + Elem::<F>::from_index(i as u128).expect("subspace point"))
        .product()
}

/// Cost of one butterfly over a pair of rows, in units of one prepared
/// multiply-accumulate row operation of the dense matrix kernels (scaled by
/// four). Byte-row butterflies make a full read/write pass per layer, while the
/// register-blocked matrix kernels read each source once per output block, and
/// the one-byte matrix kernels are the cheaper of the two widths, so a
/// butterfly weighs more against them.
fn butterfly_weight<F: FieldBuffer>() -> usize {
    if F::BYTES == 1 { 48 } else { 16 }
}

/// Estimated cost (in quarter matrix row operations) of the additive schedule
/// with coset size `m`: inverse transforms over the information cosets,
/// block combinations, forward transforms over the parity cosets, and row
/// copies in and out. A combination is a single-source scaled accumulation
/// that rereads its destination block, so it weighs more than one
/// register-blocked matrix row operation.
fn additive_cost<F: FieldBuffer>(k: usize, parity: usize, m: usize) -> usize {
    let log_m = m.trailing_zeros() as usize;
    let data_cosets = k / m;
    let parity_cosets = parity.div_ceil(m);
    let butterflies = butterfly_weight::<F>() * (data_cosets + parity_cosets) * (m / 2) * log_m;
    let combine = if data_cosets > 1 {
        12 * parity_cosets * k
    } else {
        parity_cosets.saturating_sub(1) * m
    };
    butterflies + combine + k + parity
}

impl<F: BinaryField + FieldBuffer> AdditiveEncoder<F> {
    /// Prepare the schedule when the code and message map admit it and its
    /// estimated cost beats the dense prepared matrix by a clear margin.
    pub(crate) fn plan(code: &GrsCode<F>, identity_rows: &[(usize, usize)]) -> Option<Self> {
        let n = code.points.len();
        let k = code.k;
        let parity = n - k;
        let systematic_prefix = identity_rows.len() == k
            && identity_rows
                .iter()
                .enumerate()
                .all(|(index, &(row, source))| row == index && source == index);
        if parity == 0 || !systematic_prefix || !is_bit_prefix(code) {
            return None;
        }
        let max_log = TransformPlan::<F>::MAX_LOG_SIZE.min(k.trailing_zeros() as usize);
        let (m, cost) = (1..=max_log)
            .map(|log_m| {
                let m = 1usize << log_m;
                (m, additive_cost::<F>(k, parity, m))
            })
            .min_by_key(|&(_, cost)| cost)?;
        // Dense cost: one multiply-accumulate row operation per (parity,
        // source). Require a clear margin: near the crossover the dense
        // kernels' better locality wins.
        if 20 * cost >= 17 * 4 * parity * k {
            return None;
        }
        let point = |index: usize| Elem::<F>::from_index(index as u128).expect("support point");
        let data_cosets = k / m;
        let parity_cosets = parity.div_ceil(m);
        let data_plans = (0..data_cosets)
            .map(|h| TransformPlan::new_shifted(m, point(h * m)))
            .collect();
        let parity_plans = (0..parity_cosets)
            .map(|g| TransformPlan::new_shifted(m, point(k + g * m)))
            .collect();
        let mut weights = Vec::new();
        if data_cosets > 1 {
            let nodes: Vec<Elem<F>> = (0..data_cosets)
                .map(|h| subspace_vanishing(m, point(h * m)))
                .collect();
            weights.reserve_exact(parity_cosets * data_cosets);
            for g in 0..parity_cosets {
                let target = subspace_vanishing(m, point(k + g * m));
                for (h, &node) in nodes.iter().enumerate() {
                    let mut weight = Elem::<F>::ONE;
                    for (other, &other_node) in nodes.iter().enumerate() {
                        if other != h {
                            weight *= (target + other_node) / (node + other_node);
                        }
                    }
                    weights.push(ops::Coeff::new(weight));
                }
            }
        }
        Some(Self {
            k,
            parity,
            m,
            data_plans,
            parity_plans,
            weights,
        })
    }
}

impl<F: BinaryField + FieldBuffer> AdditiveParity<F> for AdditiveEncoder<F> {
    fn encode(&self, sources: &[&[u8]], bytes: usize, emit: &mut dyn FnMut(usize, usize, &[u8])) {
        let m = self.m;
        let data_cosets = self.data_plans.len();
        let in_place = data_cosets == 1 && self.parity_plans.len() == 1;
        let rows = self.k
            + if in_place {
                0
            } else {
                self.parity_plans.len() * m
            };
        with_row_scratch::<F>(rows, bytes, |scratch, chunk| {
            let mut offset = 0;
            while offset < bytes {
                let len = chunk.min(bytes - offset);
                let (info, combined) = scratch[..rows * len].split_at_mut(self.k * len);
                for (row, source) in info.chunks_exact_mut(len).zip(sources) {
                    row.copy_from_slice(&source[offset..offset + len]);
                }
                for (block, plan) in info.chunks_exact_mut(m * len).zip(&self.data_plans) {
                    plan.inverse_bytes(block, len);
                }
                for (g, plan) in self.parity_plans.iter().enumerate() {
                    let count = (self.parity - g * m).min(m);
                    let block: &mut [u8] = if in_place {
                        &mut *info
                    } else {
                        let block = &mut combined[g * m * len..(g + 1) * m * len];
                        if data_cosets == 1 {
                            block.copy_from_slice(info);
                        } else {
                            let weights = &self.weights[g * data_cosets..(g + 1) * data_cosets];
                            for (h, (source, weight)) in
                                info.chunks_exact(m * len).zip(weights).enumerate()
                            {
                                if h == 0 {
                                    ops::mul_into_with::<F>(block, weight, source);
                                } else {
                                    ops::mul_add_with::<F>(block, weight, source);
                                }
                            }
                        }
                        block
                    };
                    plan.forward_bytes_range(block, len, 0..count);
                    for (i, row) in block.chunks_exact(len).take(count).enumerate() {
                        emit(g * m + i, offset, row);
                    }
                }
                offset += len;
            }
        });
    }
}

/// Type-erased additive erasure recovery bound to one erasure pattern.
pub(crate) trait AdditiveRecovery<F: FieldBuffer>: Send + Sync + core::fmt::Debug {
    /// Reconstruct every erased row of the column block, in ascending
    /// coordinate order, from all surviving rows, and hand each finished row
    /// chunk to `emit(erased_index, byte_offset, bytes, mask)`. With
    /// `col_ok`, columns whose survivors do not lie on one codeword are set to
    /// `false`, and `mask` carries the chunk's column flags whenever any of
    /// them is `false`.
    fn recover(
        &self,
        received: &[&[u8]],
        bytes: usize,
        col_ok: Option<&mut [bool]>,
        emit: &mut RecoveredRow<'_>,
    );
}

/// Sink for one recovered row chunk: `(erased_index, byte_offset, bytes,
/// column_mask)`.
pub(crate) type RecoveredRow<'a> = dyn FnMut(usize, usize, &[u8], Option<&[bool]>) + 'a;

/// Builds an additive recovery schedule for one erasure mask, or `None`.
pub(crate) type RecoveryFactory<F> =
    fn(&GrsCode<F>, &[bool]) -> Option<alloc::boxed::Box<dyn AdditiveRecovery<F>>>;

/// Largest transform domain whose locator values are prepared by direct
/// products at bind time.
const MAX_RECOVERY_DOMAIN: usize = 4096;

/// Erasure recovery over the power-of-two domain `D = from_index(0..N)`,
/// `N >= n`. With `E` the erased coordinates plus the unused points `n..N`
/// and `ℓ(x) = Π_{e∈E}(x − α_e)`, the polynomial `g = f·ℓ` has degree below
/// `k + |E| <= N` and the known values `g(α_i) = r_i·ℓ(α_i)` on survivors and
/// zero on `E`. One inverse transform gives `g`; at every erased point
/// `g(α_e) = 0`, so `(g + g')(α_e) = f(α_e)·ℓ'(α_e)`. The augmented
/// derivative, a forward transform at the erased rows, and one scaling by
/// `1/ℓ'(α_e)` finish the recovery. Survivors that lie on one codeword leave
/// the novel-basis coefficients of degree `k + |E|` and above at zero, which is
/// the surplus-consistency test.
#[derive(Debug)]
pub(crate) struct AdditiveRecoverer<F: BinaryField + FieldBuffer> {
    plan: TransformPlan<F>,
    /// `(coordinate, ℓ(α_coordinate))` for every survivor.
    survivors: Vec<(usize, ops::Coeff<F>)>,
    /// Domain rows whose values are zero: erased and unused points.
    vanished: Vec<usize>,
    /// Erased coordinates, ascending.
    erased: Vec<usize>,
    /// `1/ℓ'(α_e)` per erased coordinate.
    inverse_derivatives: Vec<ops::Coeff<F>>,
    /// First coefficient row that vanishes for consistent survivors.
    degree_bound: usize,
}

/// Prepare additive recovery for `erased` when the support is the bit prefix
/// and the estimated cost clearly beats the dense recovery matrix.
pub(crate) fn plan_recovery<F: BinaryField + FieldBuffer>(
    code: &GrsCode<F>,
    erased: &[bool],
) -> Option<alloc::boxed::Box<dyn AdditiveRecovery<F>>> {
    let n = code.points.len();
    let filled = erased.iter().filter(|&&missing| missing).count();
    if filled == 0 || !is_bit_prefix(code) {
        return None;
    }
    let size = n.next_power_of_two();
    if size > TransformPlan::<F>::MAX_SIZE || size > MAX_RECOVERY_DOMAIN {
        return None;
    }
    // Quarter matrix row operations: the inverse transform and the selected
    // forward transform (together about one and a half full transforms of
    // butterflies), plus the derivative sweep and the survivor/erased
    // scalings, against one multiply-accumulate per (erased, information)
    // pair of the dense recovery matrix.
    let log_size = size.trailing_zeros() as usize;
    let butterflies = butterfly_weight::<F>() * (size / 2) * log_size * 3 / 2;
    let additive = butterflies + 4 * (size + n);
    if 10 * additive >= 9 * 4 * filled * code.k {
        return None;
    }
    let point = |index: usize| Elem::<F>::from_index(index as u128).expect("domain point");
    let vanished: Vec<usize> = (0..size)
        .filter(|&index| index >= n || erased[index])
        .collect();
    let survivors = (0..n)
        .filter(|&index| !erased[index])
        .map(|index| {
            let x = point(index);
            let value: Elem<F> = vanished.iter().map(|&j| x + point(j)).product();
            (index, ops::Coeff::new(value))
        })
        .collect();
    let erased_rows: Vec<usize> = (0..n).filter(|&index| erased[index]).collect();
    let inverse_derivatives = erased_rows
        .iter()
        .map(|&e| {
            let x = point(e);
            let derivative: Elem<F> = vanished
                .iter()
                .filter(|&&j| j != e)
                .map(|&j| x + point(j))
                .product();
            ops::Coeff::new(derivative.inv())
        })
        .collect();
    let degree_bound = code.k + vanished.len();
    Some(alloc::boxed::Box::new(AdditiveRecoverer {
        plan: TransformPlan::new(size),
        survivors,
        vanished,
        erased: erased_rows,
        inverse_derivatives,
        degree_bound,
    }))
}

impl<F: BinaryField + FieldBuffer> AdditiveRecovery<F> for AdditiveRecoverer<F> {
    fn recover(
        &self,
        received: &[&[u8]],
        bytes: usize,
        mut col_ok: Option<&mut [bool]>,
        emit: &mut RecoveredRow<'_>,
    ) {
        let size = self.plan.size();
        with_row_scratch::<F>(size, bytes, |scratch, chunk| {
            let mut offset = 0;
            while offset < bytes {
                let len = chunk.min(bytes - offset);
                let rows = &mut scratch[..size * len];
                for (index, scale) in &self.survivors {
                    ops::mul_into_with::<F>(
                        &mut rows[index * len..(index + 1) * len],
                        scale,
                        &received[*index][offset..offset + len],
                    );
                }
                for &index in &self.vanished {
                    rows[index * len..(index + 1) * len].fill(0);
                }
                self.plan.inverse_bytes(rows, len);
                let mask = match col_ok.as_deref_mut() {
                    Some(flags) => {
                        let columns = &mut flags[offset / F::BYTES..(offset + len) / F::BYTES];
                        let mut consistent = true;
                        for row in rows[self.degree_bound * len..].chunks_exact(len) {
                            if ops::is_zero::<F>(row) {
                                continue;
                            }
                            consistent = false;
                            for (ok, lane) in columns.iter_mut().zip(row.chunks_exact(F::BYTES)) {
                                if !F::decode(lane).is_zero() {
                                    *ok = false;
                                }
                            }
                        }
                        (!consistent).then_some(&*columns)
                    }
                    None => None,
                };
                self.plan.derivative_plus_identity_bytes(rows, len);
                self.plan.forward_bytes_selected(rows, len, &self.erased);
                for (ordinal, (&index, scale)) in self
                    .erased
                    .iter()
                    .zip(&self.inverse_derivatives)
                    .enumerate()
                {
                    let row = &mut rows[index * len..(index + 1) * len];
                    ops::mul_assign_with::<F>(row, scale);
                    emit(ordinal, offset, row, mask);
                }
                offset += len;
            }
        });
    }
}

/// Run `f` on `rows` scratch rows of `chunk` bytes each, tiling the column
/// range. Moderate schedules keep the scratch on the stack; when that would
/// cut rows below a few kilobytes, per-call transform overhead dominates, so
/// the scratch moves to one heap block per call that holds wide row chunks.
fn with_row_scratch<F: FieldBuffer>(rows: usize, bytes: usize, f: impl FnOnce(&mut [u8], usize)) {
    const STACK_BYTES: usize = 32 * 1024;
    const MIN_STACK_CHUNK: usize = 2 * 1024;
    const HEAP_BYTES: usize = 1024 * 1024;
    let align = 64 * F::BYTES;
    let whole = rows.saturating_mul(bytes);
    if whole <= STACK_BYTES {
        return with_stack_tile(whole, |tile| f(tile, bytes));
    }
    let chunk = STACK_BYTES / rows / align * align;
    if chunk >= align && chunk >= bytes.min(MIN_STACK_CHUNK) {
        return with_stack_tile(rows * chunk, |tile| f(tile, chunk));
    }
    let chunk = bytes.min((HEAP_BYTES / rows / align * align).max(align));
    let mut heap = vec![0u8; rows * chunk];
    f(&mut heap, chunk);
}
