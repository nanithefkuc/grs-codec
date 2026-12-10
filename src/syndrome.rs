//! Syndrome-domain bounded-distance error decoding for affine-support GRS
//! codes with no erasures.
//!
//! The parity checks of `GRS_k(x, v)` are `Σ_i c_i·u_i·z_i^j = 0` for
//! `j < n - k`, with dual multipliers `u_i = 1 / (v_i·Π_{j≠i}(x_i − x_j))`
//! and `z_i = x_i − c` for a shift `c` outside the support: the substitution
//! preserves polynomial degree, so the code is unchanged, while every `z_i`
//! is nonzero and the locator `Λ(Z) = Π_e(1 − z_e·Z)` sees every position.
//! `key-equation-engine` solves the key equation; roots are scanned with one
//! fused lane-parallel Horner pass, and each error value follows from Forney's
//! identity `Ω(z_i^{-1}) = y_i·Π_{e≠i}(1 − z_e/z_i)`. A correction is
//! committed only when the located pattern reproduces every syndrome.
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

#[derive(Debug)]
pub(crate) struct SyndromeDecoder<F: FieldBuffer> {
    /// Row `j` holds the packed lanes `u_i·z_i^j`.
    checks: Vec<u8>,
    /// Packed lanes `z_i^{-1}`, the locator roots of each position.
    inverse_points: Vec<u8>,
    points: Vec<Elem<F>>,
    duals: Vec<Elem<F>>,
    syndromes: Vec<Elem<F>>,
    packed: Vec<u8>,
    scan: Vec<u8>,
    positions: Vec<usize>,
    values: Vec<Elem<F>>,
    powers: Vec<Elem<F>>,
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
        let mut duals = algebra::reserved(n, "GRS syndrome dual multipliers")?;
        for (i, &x) in support.iter().enumerate() {
            let derivative: Elem<F> = support
                .iter()
                .enumerate()
                .filter_map(|(j, &y)| (j != i).then_some(x - y))
                .product();
            duals.push((code.scales[i] * derivative).inv());
        }
        let mut points = algebra::reserved(n, "GRS syndrome points")?;
        points.extend(support.iter().map(|&x| x - shift));
        let row = n * F::BYTES;
        let mut checks = algebra::reserved(redundancy * row, "GRS syndrome checks")?;
        checks.resize(redundancy * row, 0);
        let mut lanes = duals.clone();
        for check in checks.chunks_exact_mut(row) {
            ops::pack::<F>(check, &lanes);
            for (lane, &z) in lanes.iter_mut().zip(&points) {
                *lane *= z;
            }
        }
        let inverses: Vec<Elem<F>> = points.iter().map(|z| z.inv()).collect();
        let mut inverse_points = algebra::reserved(row, "GRS syndrome root lanes")?;
        inverse_points.resize(row, 0);
        ops::pack::<F>(&mut inverse_points, &inverses);
        let mut packed = algebra::reserved(row, "GRS syndrome received lanes")?;
        packed.resize(row, 0);
        let mut scan = algebra::reserved(row, "GRS syndrome root scan")?;
        scan.resize(row, 0);
        let radius = redundancy / 2;
        Ok(Some(Self {
            checks,
            inverse_points,
            points,
            duals,
            syndromes: algebra::reserved(redundancy, "GRS syndromes")?,
            packed,
            scan,
            positions: algebra::reserved(radius, "GRS error positions")?,
            values: algebra::reserved(radius, "GRS error values")?,
            powers: algebra::reserved(radius, "GRS error syndrome powers")?,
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
        let row = self.packed.len();
        ops::pack::<F>(&mut self.packed, received);
        self.syndromes.clear();
        for check in self.checks.chunks_exact(row) {
            self.syndromes
                .push(ops::dot_product::<F>(check, &self.packed));
        }
        if self.syndromes.iter().all(|s| s.is_zero()) {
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
        ops::horner_lanes_into::<F>(
            &mut self.scan,
            &self.inverse_points,
            self.key.locator().as_packed(),
        );
        self.positions.clear();
        for (position, lane) in self.scan.chunks_exact(F::BYTES).enumerate() {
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
        // Forney: Ω(z_i^{-1}) = y_i·Π_{e≠i}(1 − z_e·z_i^{-1}), y_i = e_i·u_i.
        self.values.clear();
        for &i in &self.positions {
            let inverse = self.points[i].inv();
            let denominator: Elem<F> = self
                .positions
                .iter()
                .filter(|&&e| e != i)
                .map(|&e| Elem::<F>::ONE - self.points[e] * inverse)
                .product();
            self.values
                .push(self.key.evaluator().evaluate(inverse) / denominator);
        }
        // Commit only when the located pattern reproduces every syndrome.
        self.powers.clear();
        self.powers.extend_from_slice(&self.values);
        for &syndrome in &self.syndromes {
            let mut sum = Elem::<F>::ZERO;
            for (power, &i) in self.powers.iter_mut().zip(&self.positions) {
                sum += *power;
                *power *= self.points[i];
            }
            if sum != syndrome {
                return Ok(None);
            }
        }
        out.copy_from_slice(received);
        for (&i, &value) in self.positions.iter().zip(&self.values) {
            out[i] -= value / self.duals[i];
        }
        Ok(Some(errors))
    }
}
