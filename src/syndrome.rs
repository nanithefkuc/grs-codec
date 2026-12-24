//! Syndrome-domain bounded-distance error decoding for affine-support GRS
//! codes with no erasures.
//!
//! The parity checks of `GRS_k(x, v)` are `Σ_i c_i·u_i·z_i^j = 0` for
//! `j < n - k`, with dual multipliers `u_i = 1 / (v_i·Π_{j≠i}(x_i − x_j))`
//! and `z_i = x_i − c` for a shift `c` outside the support: the substitution
//! preserves polynomial degree, so the code is unchanged, while every `z_i`
//! is nonzero and the locator `Λ(Z) = Π_e(1 − z_e·Z)` sees every position.
//! All `n - k` syndromes are computed against the row-major parity-check table
//! with `fgf::ops::dot_product`, which uses SIMD inner products on wide fields.
//! `key-equation-engine` solves the key equation; roots are scanned with one
//! fused lane-parallel Horner pass, and each error value follows from Forney's
//! formal-derivative form `y_i = −z_i·Ω(z_i^{-1}) / Λ'(z_i^{-1})`, where
//! `y_i = e_i·u_i`. When `Λ(0) = 1`, `Λ·S ≡ Ω (mod Z^{n-k})`,
//! `deg(Ω) < deg(Λ) <= (n-k)/2`, and `Λ` splits into `deg(Λ)` distinct roots
//! in the support with nonzero derivative values, Lagrange interpolation forces
//! `Λ(Z)·Σ_m y_m/(1 − z_{p_m}·Z) = Ω(Z)`, so every syndrome equation holds
//! identically without a separate scalar re-verification pass.
use crate::{
    algebra,
    code::{GrsCode, ProjectivePoint},
    error::Error,
};
use alloc::vec::Vec;
use fgf::{Elem, FieldBuffer, FieldElem, ops};
use key_equation_engine::{
    error::{ConfigError, DecodeError},
    keyeq::{BerlekampMassey, KeyEqScratch, KeyEquation, KeyEquationSolver},
};

/// Largest support whose dual multipliers are prepared by direct products.
const MAX_LENGTH: usize = 4096;
/// Largest prepared parity-check table, in field elements.
const MAX_CHECK_ELEMENTS: usize = 1 << 22;
/// Minimum located error count before Forney evaluation switches from scalar
/// Horner to lane-parallel `horner_lanes_into`.
const FORNEY_LANE_CROSSOVER: usize = 16;

/// Pad `elements * F::BYTES` up to a 64-byte multiple when `F::BYTES` divides
/// 64, eliminating SIMD tail handling across syndrome dot products and Chien
/// / Forney Horner scans.
fn padded_row_bytes<F: FieldBuffer>(elements: usize) -> usize {
    let logical = elements * F::BYTES;
    if F::BYTES <= 64 && 64usize.is_multiple_of(F::BYTES) {
        logical.next_multiple_of(64)
    } else {
        logical
    }
}

fn fill_zero_lanes<F: FieldBuffer>(buf: &mut [u8]) {
    for lane in buf.chunks_exact_mut(F::BYTES) {
        F::encode(lane, Elem::<F>::ZERO);
    }
}

#[derive(Debug)]
pub(crate) struct SyndromeDecoder<F: FieldBuffer> {
    /// Logical (unpadded) row length in bytes: `n * F::BYTES`.
    logical_row: usize,
    /// Padded row length in bytes (64-byte multiple when `F::BYTES | 64`).
    padded_row: usize,
    /// Row `j` holds the packed lanes `u_i·z_i^j` (zero-padded to `padded_row`).
    checks: Vec<u8>,
    /// Packed received symbols reused across syndrome dot products.
    packed: Vec<u8>,
    /// Packed lanes `z_i^{-1}`, the locator roots of each position.
    inverse_points: Vec<u8>,
    /// Cached `z_i^{-1}` elements reused during Forney evaluation.
    inverses: Vec<Elem<F>>,
    /// Cached `z_i * u_i^{-1}` so Forney correction adds `Ω * Λ'^{-1} * scale`.
    forney_scales: Vec<Elem<F>>,
    is_char_two: bool,
    syndromes: Vec<Elem<F>>,
    scan: Vec<u8>,
    positions: Vec<usize>,
    deriv_coeffs: Vec<Elem<F>>,
    denominators: Vec<Elem<F>>,
    batch: Vec<Elem<F>>,
    forney_elems: Vec<Elem<F>>,
    forney_sq_elems: Vec<Elem<F>>,
    forney_points: Vec<u8>,
    forney_sq_points: Vec<u8>,
    forney_deriv_packed: Vec<u8>,
    forney_num: Vec<u8>,
    forney_den: Vec<u8>,
    key: KeyEquation<F>,
    scratch: KeyEqScratch<F>,
}

fn config_error(error: ConfigError) -> Error {
    match error {
        ConfigError::AllocationFailed { context, .. } => Error::Allocation { context },
        _ => Error::Allocation {
            context: "GRS key-equation scratch",
        },
    }
}

impl<F: FieldBuffer> SyndromeDecoder<F> {
    /// Prepare the parity-check table, or `None` when the code has a point at
    /// infinity, no redundancy, no field element outside its support, or a
    /// size beyond the prepared-table bounds.
    pub(crate) fn new(code: &GrsCode<F>) -> Result<Option<Self>, Error> {
        let n = code.points.len();
        let redundancy = n - code.k;
        if redundancy == 0
            || n > MAX_LENGTH
            || redundancy.saturating_mul(n) > MAX_CHECK_ELEMENTS
            || (n as u128) >= F::ORDER
        {
            return Ok(None);
        }
        let mut support = algebra::reserved(n, "GRS syndrome support")?;
        for point in &code.points {
            match point {
                ProjectivePoint::Finite(x) => support.push(*x),
                ProjectivePoint::Infinity => return Ok(None),
            }
        }
        let mut sorted = support.clone();
        sorted.sort_unstable();
        let shift = (0..=n as u128)
            .filter_map(|index| Elem::<F>::from_index(index).ok())
            .find(|candidate| sorted.binary_search(candidate).is_err())
            .expect("a support smaller than the field leaves a free element");
        let mut inverse_duals = algebra::reserved(n, "GRS syndrome inverse dual multipliers")?;
        let mut duals = algebra::reserved(n, "GRS syndrome dual multipliers")?;
        for (i, &x) in support.iter().enumerate() {
            let derivative: Elem<F> = support
                .iter()
                .enumerate()
                .filter_map(|(j, &y)| (j != i).then_some(x - y))
                .product();
            let inv_dual = code.scales[i] * derivative;
            inverse_duals.push(inv_dual);
            duals.push(inv_dual.inv());
        }
        let mut points = algebra::reserved(n, "GRS syndrome points")?;
        points.extend(support.iter().map(|&x| x - shift));
        let logical_row = n * F::BYTES;
        let row = padded_row_bytes::<F>(n);
        let mut checks = algebra::reserved(redundancy * row, "GRS syndrome checks")?;
        checks.resize(redundancy * row, 0);
        let mut lanes = duals;
        for check in checks.chunks_exact_mut(row) {
            ops::pack::<F>(&mut check[..logical_row], &lanes);
            fill_zero_lanes::<F>(&mut check[logical_row..]);
            for (lane, &z) in lanes.iter_mut().zip(&points) {
                *lane *= z;
            }
        }
        let mut packed = algebra::reserved(row, "GRS syndrome received lanes")?;
        packed.resize(row, 0);
        fill_zero_lanes::<F>(&mut packed[logical_row..]);
        let mut inverses = algebra::reserved(n, "GRS syndrome inverse points")?;
        inverses.extend(points.iter().map(|z| z.inv()));
        let mut inverse_points = algebra::reserved(row, "GRS syndrome root lanes")?;
        inverse_points.resize(row, 0);
        ops::pack::<F>(&mut inverse_points[..logical_row], &inverses);
        fill_zero_lanes::<F>(&mut inverse_points[logical_row..]);
        let mut scan = algebra::reserved(row, "GRS syndrome root scan")?;
        scan.resize(row, 0);
        let mut forney_scales = algebra::reserved(n, "GRS syndrome Forney scales")?;
        forney_scales.extend(
            points
                .iter()
                .zip(&inverse_duals)
                .map(|(&z, &inv_dual)| z * inv_dual),
        );
        let radius = redundancy / 2;
        let forney_row = padded_row_bytes::<F>(radius);
        Ok(Some(Self {
            logical_row,
            padded_row: row,
            checks,
            packed,
            inverse_points,
            inverses,
            forney_scales,
            is_char_two: (Elem::<F>::ONE + Elem::<F>::ONE).is_zero(),
            syndromes: algebra::reserved(redundancy, "GRS syndromes")?,
            scan,
            positions: algebra::reserved(radius, "GRS error positions")?,
            deriv_coeffs: algebra::reserved(radius, "GRS locator derivative")?,
            denominators: algebra::reserved(radius, "GRS Forney denominators")?,
            batch: algebra::reserved(radius, "GRS Forney batch invert")?,
            forney_elems: algebra::reserved(radius, "GRS Forney points")?,
            forney_sq_elems: algebra::reserved(radius, "GRS Forney squared points")?,
            forney_points: algebra::reserved(forney_row, "GRS Forney point lanes")?,
            forney_sq_points: algebra::reserved(forney_row, "GRS Forney squared point lanes")?,
            forney_deriv_packed: algebra::reserved(
                radius * F::BYTES,
                "GRS Forney derivative lanes",
            )?,
            forney_num: algebra::reserved(forney_row, "GRS Forney numerators")?,
            forney_den: algebra::reserved(forney_row, "GRS Forney denominators")?,
            key: KeyEquation::with_capacity(redundancy + 1).map_err(config_error)?,
            scratch: KeyEqScratch::with_capacity(redundancy).map_err(config_error)?,
        }))
    }

    /// Correct up to `(n − k) / 2` errors. Returns the corrected error count,
    /// or `None` when no codeword lies within the radius; `out` is written only
    /// on success.
    pub(crate) fn decode(
        &mut self,
        received: &[Elem<F>],
        out: &mut [Elem<F>],
    ) -> Result<Option<usize>, Error> {
        let row = self.padded_row;
        ops::pack::<F>(&mut self.packed[..self.logical_row], received);
        self.syndromes.clear();
        let mut any_nonzero = false;
        for check in self.checks.chunks_exact(row) {
            let syndrome = ops::dot_product::<F>(check, &self.packed);
            any_nonzero |= !syndrome.is_zero();
            self.syndromes.push(syndrome);
        }
        if !any_nonzero {
            out.copy_from_slice(received);
            return Ok(Some(0));
        }
        match BerlekampMassey.solve(&[&self.syndromes], &mut self.key, &mut self.scratch) {
            Ok(()) => {}
            Err(DecodeError::AllocationFailed { context }) => {
                return Err(Error::Allocation { context });
            }
            Err(_) => return Ok(None),
        }
        let errors = self.key.locator_degree();
        if errors == 0 || 2 * errors > self.syndromes.len() {
            return Ok(None);
        }
        let locator = self.key.locator();
        let evaluator = self.key.evaluator();
        // Combined with Λ(0) = 1, Λ·S ≡ Ω (mod Z^{n-k}), and `errors` distinct
        // support roots with nonzero Λ'(z_i^{-1}), deg(Ω) < deg(Λ) guarantees
        // the located pattern matches every syndrome identically.
        if evaluator.degree().is_some_and(|degree| degree >= errors) {
            return Ok(None);
        }
        ops::horner_lanes_into::<F>(&mut self.scan, &self.inverse_points, locator.as_packed());
        self.positions.clear();
        for (position, lane) in self.scan[..self.logical_row]
            .chunks_exact(F::BYTES)
            .enumerate()
        {
            if F::decode(lane).is_zero() {
                if self.positions.len() == errors {
                    return Ok(None);
                }
                self.positions.push(position);
            }
        }
        if self.positions.len() != errors {
            return Ok(None);
        }
        // Build Λ'(Z): in characteristic 2 only odd-degree terms survive, so
        // Λ'(y) = Σ λ_{2j+1}·(y²)^j; in odd characteristic compute the full
        // formal derivative with exact field multiples.
        let coeff_count = locator.coefficient_count();
        self.deriv_coeffs.clear();
        if self.is_char_two {
            let mut deg = 1;
            while deg < coeff_count {
                self.deriv_coeffs.push(locator.coefficient(deg));
                deg += 2;
            }
        } else {
            let mut mult = Elem::<F>::ZERO;
            for deg in 1..coeff_count {
                mult += Elem::<F>::ONE;
                self.deriv_coeffs.push(locator.coefficient(deg) * mult);
            }
        }
        if self.deriv_coeffs.is_empty() {
            return Ok(None);
        }
        if errors >= FORNEY_LANE_CROSSOVER {
            let f_logical = errors * F::BYTES;
            let f_row = padded_row_bytes::<F>(errors);
            self.forney_elems.clear();
            self.forney_points.resize(f_row, 0);
            for &i in &self.positions {
                self.forney_elems.push(self.inverses[i]);
            }
            ops::pack::<F>(&mut self.forney_points[..f_logical], &self.forney_elems);
            fill_zero_lanes::<F>(&mut self.forney_points[f_logical..f_row]);
            self.forney_deriv_packed
                .resize(self.deriv_coeffs.len() * F::BYTES, 0);
            ops::pack::<F>(&mut self.forney_deriv_packed, &self.deriv_coeffs);
            self.forney_den.resize(f_row, 0);
            if self.is_char_two {
                self.forney_sq_elems.clear();
                for &inv in &self.forney_elems {
                    self.forney_sq_elems.push(inv * inv);
                }
                self.forney_sq_points.resize(f_row, 0);
                ops::pack::<F>(
                    &mut self.forney_sq_points[..f_logical],
                    &self.forney_sq_elems,
                );
                fill_zero_lanes::<F>(&mut self.forney_sq_points[f_logical..f_row]);
                ops::horner_lanes_into::<F>(
                    &mut self.forney_den[..f_row],
                    &self.forney_sq_points[..f_row],
                    &self.forney_deriv_packed,
                );
            } else {
                ops::horner_lanes_into::<F>(
                    &mut self.forney_den[..f_row],
                    &self.forney_points[..f_row],
                    &self.forney_deriv_packed,
                );
            }
            self.denominators.clear();
            for lane in self.forney_den[..f_logical].chunks_exact(F::BYTES) {
                let denom = F::decode(lane);
                if denom.is_zero() {
                    return Ok(None);
                }
                self.denominators.push(denom);
            }
            self.batch.resize(errors, Elem::<F>::ZERO);
            ops::batch_invert_assign_scratch(&mut self.denominators, &mut self.batch);
            self.forney_num.resize(f_row, 0);
            ops::horner_lanes_into::<F>(
                &mut self.forney_num[..f_row],
                &self.forney_points[..f_row],
                evaluator.as_packed(),
            );
            out.copy_from_slice(received);
            for ((&i, &inv_denom), num_lane) in self
                .positions
                .iter()
                .zip(&self.denominators)
                .zip(self.forney_num[..f_logical].chunks_exact(F::BYTES))
            {
                let omega = F::decode(num_lane);
                out[i] += omega * inv_denom * self.forney_scales[i];
            }
            return Ok(Some(errors));
        }
        self.denominators.clear();
        for &i in &self.positions {
            let inverse = self.inverses[i];
            let step = if self.is_char_two {
                inverse * inverse
            } else {
                inverse
            };
            let mut denom = Elem::<F>::ZERO;
            for &coeff in self.deriv_coeffs.iter().rev() {
                denom = denom * step + coeff;
            }
            if denom.is_zero() {
                return Ok(None);
            }
            self.denominators.push(denom);
        }
        self.batch.resize(errors, Elem::<F>::ZERO);
        ops::batch_invert_assign_scratch(&mut self.denominators, &mut self.batch);
        out.copy_from_slice(received);
        for (&i, &inv_denom) in self.positions.iter().zip(&self.denominators) {
            let inverse = self.inverses[i];
            // Forney: Ω(z_i^{-1}) = y_i·Π_{e≠i}(1 − z_e·z_i^{-1}) = −y_i·z_i^{-1}·Λ'(z_i^{-1}),
            // so y_i = −z_i·Ω(z_i^{-1}) / Λ'(z_i^{-1}) and e_i = y_i / u_i.
            out[i] += evaluator.evaluate(inverse) * inv_denom * self.forney_scales[i];
        }
        Ok(Some(errors))
    }
}
