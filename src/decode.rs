//! Verified bounded-distance errors-and-erasures decoding.
use crate::{
    algebra,
    code::{GrsCode, ProjectivePoint},
    encode::Workspace,
    error::Error,
};
use fgf::{Elem, FieldBuffer, FieldElem};
use linear_code::{code::Code, decode::UniqueDecoder};
use poly_ring::{
    DivisionError,
    eval::{evaluate_multipoint_into, interpolate_lagrange},
    poly::Polynomial,
};

/// Actual disagreements on non-erased symbols and filled erasures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeReport {
    /// Corrected observed symbols, excluding erased coordinates.
    pub errors: usize,
    /// Filled erased coordinates.
    pub erasures: usize,
}

impl<F: FieldBuffer> GrsCode<F> {
    #[allow(clippy::type_complexity)]
    fn affine_candidate(
        &self,
        received: &[Elem<F>],
        dimension: usize,
        top: Option<Elem<F>>,
        no_erasures: bool,
        workspace: &mut Workspace<F>,
    ) -> Result<Option<(Polynomial<F>, Option<Polynomial<F>>)>, Error> {
        workspace.points.clear();
        workspace.values.clear();
        for (i, point) in self.points.iter().enumerate() {
            if workspace.erased[i] {
                continue;
            }
            if let ProjectivePoint::Finite(x) = point {
                let mut value = received[i] / self.scales[i];
                if let Some(a) = top {
                    value -= a * x.pow((self.k - 1) as u128);
                }
                workspace.points.push(*x);
                workspace.values.push(value);
            }
        }
        if dimension == 0 {
            return Ok(Some((Polynomial::zero(), None)));
        }
        let m = workspace.points.len();
        if m < dimension {
            return Ok(None);
        }
        let reconstruction = if no_erasures {
            workspace.ensure_full_affine(self)?;
            let interpolant = {
                let (domain, _) = workspace
                    .bound
                    .as_ref()
                    .expect("bound code")
                    .full_affine
                    .as_ref()
                    .expect("full affine");
                domain.interpolate(&workspace.values, &mut workspace.domain)?
            };
            let (_, modulus) = workspace
                .bound
                .as_ref()
                .expect("bound code")
                .full_affine
                .as_ref()
                .expect("full affine");
            key_equation_engine::reconstruct::reconstruct(
                modulus,
                &interpolant,
                dimension,
                (m - dimension) / 2,
            )
        } else {
            let modulus = algebra::vanishing(&workspace.points)?;
            let interpolant = interpolate_lagrange(&workspace.points, &workspace.values)?;
            key_equation_engine::reconstruct::reconstruct(
                &modulus,
                &interpolant,
                dimension,
                (m - dimension) / 2,
            )
        };
        let reconstruction = match reconstruction {
            Ok(pair) => pair,
            Err(key_equation_engine::error::ReconstructionError::Undecodable) => return Ok(None),
            Err(key_equation_engine::error::ReconstructionError::AllocationFailed { context }) => {
                return Err(Error::Allocation { context });
            }
            Err(_) => return Ok(None),
        };
        let polynomial = match reconstruction
            .numerator
            .divide_exact(&reconstruction.denominator)
        {
            Ok(polynomial) => polynomial,
            Err(DivisionError::Allocation(error)) => return Err(error.into()),
            Err(DivisionError::NonExactDivision(_)) => return Ok(None),
            Err(DivisionError::DivisionByZero(_)) => {
                unreachable!("reconstruction returns a nonzero denominator")
            }
            Err(error) => unreachable!(
                "unhandled exact-division error from the pinned polynomial API: {error}"
            ),
        };
        if polynomial
            .degree()
            .is_some_and(|degree| degree >= dimension)
        {
            return Ok(None);
        }
        Ok(Some((polynomial, Some(reconstruction.denominator))))
    }
    fn candidate_distance(
        &self,
        polynomial: &Polynomial<F>,
        received: &[Elem<F>],
        workspace: &mut Workspace<F>,
    ) -> Result<usize, Error> {
        algebra::evaluate(self, polynomial, workspace)?;
        Ok(workspace
            .candidate
            .iter()
            .zip(received)
            .zip(&workspace.erased)
            .filter(|((a, b), missing)| !**missing && a != b)
            .count())
    }
    /// Qualified Gao shortcut: since `N = E * f` and `N ≡ E * R (mod M)` over
    /// all observed finite points, every non-erased finite point with `E(x_i) ≠ 0`
    /// already satisfies `u_i * P(x_i) == received[i]`. Only roots of `E`,
    /// erased coordinates, and (when not fixed by branch 1) the infinity
    /// coordinate require evaluating `P`.
    fn candidate_distance_with_locator(
        &self,
        polynomial: &Polynomial<F>,
        locator: Option<&Polynomial<F>>,
        received: &[Elem<F>],
        infinity_fixed: bool,
        workspace: &mut Workspace<F>,
    ) -> Result<usize, Error> {
        let Some(locator) = locator else {
            return self.candidate_distance(polynomial, received, workspace);
        };
        // Start with the received symbols; every non-erased finite coordinate
        // where E(x_i) != 0 already matches the candidate codeword exactly.
        workspace.candidate.copy_from_slice(received);
        // `workspace.points` still holds the exact observed finite points built
        // by `affine_candidate`, in coordinate order.
        evaluate_multipoint_into(
            &mut workspace.eval_values,
            locator,
            &workspace.points,
            &mut workspace.multipoint,
        )?;
        let mut errors = 0usize;
        let mut obs_idx = 0usize;
        for (i, point) in self.points.iter().enumerate() {
            match point {
                ProjectivePoint::Finite(x) => {
                    if workspace.erased[i] {
                        workspace.candidate[i] = self.scales[i] * polynomial.evaluate(*x);
                    } else {
                        let e_val = workspace.eval_values[obs_idx];
                        obs_idx += 1;
                        if e_val.is_zero() {
                            let val = self.scales[i] * polynomial.evaluate(*x);
                            workspace.candidate[i] = val;
                            if val != received[i] {
                                errors += 1;
                            }
                        }
                    }
                }
                ProjectivePoint::Infinity => {
                    if workspace.erased[i] {
                        workspace.candidate[i] =
                            self.scales[i] * polynomial.coefficient(self.k - 1);
                    } else if !infinity_fixed {
                        let val = self.scales[i] * polynomial.coefficient(self.k - 1);
                        workspace.candidate[i] = val;
                        if val != received[i] {
                            errors += 1;
                        }
                    }
                }
            }
        }
        Ok(errors)
    }
}
impl<F: FieldBuffer> UniqueDecoder for GrsCode<F> {
    type Code = Self;
    type Workspace = Workspace<F>;
    type Error = Error;
    type Report = DecodeReport;
    fn code(&self) -> &Self {
        self
    }
    fn decode_workspace(&self) -> Result<Workspace<F>, Error> {
        Workspace::new(self)
    }
    /// Correct the transmitted codeword whenever 2e+s<=n-k. Outside this bound
    /// failure or miscorrection is possible, but every success is a codeword
    /// within floor((n-k-s)/2) of the observed non-erased symbols.
    fn decode_into(
        &self,
        received: &[Elem<F>],
        erased: &[usize],
        out: &mut [Elem<F>],
        workspace: &mut Workspace<F>,
    ) -> Result<DecodeReport, Error> {
        assert_eq!(received.len(), self.length(), "GRS decode: input length");
        assert_eq!(out.len(), self.length(), "GRS decode: output length");
        workspace.check(self);
        algebra::mark_erasures(erased, &mut workspace.erased);
        let redundancy = self.length() - self.k;
        if erased.len() > redundancy {
            return Err(Error::InsufficientObservations {
                available: self.length() - erased.len(),
                required: self.k,
            });
        }
        if redundancy == 0 {
            out.copy_from_slice(received);
            return Ok(DecodeReport {
                errors: 0,
                erasures: 0,
            });
        }
        let radius = (redundancy - erased.len()) / 2;
        let no_erasures = erased.is_empty();
        if no_erasures && let Some(decoder) = workspace.syndrome_decoder(self)? {
            return match decoder.decode(received, out)? {
                Some(errors) => Ok(DecodeReport {
                    errors,
                    erasures: 0,
                }),
                None => Err(Error::Undecodable),
            };
        }
        if let Some(infinity) = self.infinity().filter(|&i| !workspace.erased[i]) {
            let top = received[infinity] / self.scales[infinity];
            if let Some((mut polynomial, locator)) =
                self.affine_candidate(received, self.k - 1, Some(top), no_erasures, workspace)?
            {
                polynomial.set_coefficient(self.k - 1, top)?;
                let errors = self.candidate_distance_with_locator(
                    &polynomial,
                    locator.as_ref(),
                    received,
                    true,
                    workspace,
                )?;
                if errors <= radius {
                    out.copy_from_slice(&workspace.candidate);
                    return Ok(DecodeReport {
                        errors,
                        erasures: erased.len(),
                    });
                }
            }
        }
        // Removing infinity reduces length by one, not by two: the mask still
        // counts only original finite erasures in this affine problem.
        if let Some((polynomial, locator)) =
            self.affine_candidate(received, self.k, None, no_erasures, workspace)?
        {
            let errors = self.candidate_distance_with_locator(
                &polynomial,
                locator.as_ref(),
                received,
                false,
                workspace,
            )?;
            if errors <= radius {
                out.copy_from_slice(&workspace.candidate);
                return Ok(DecodeReport {
                    errors,
                    erasures: erased.len(),
                });
            }
        }
        Err(Error::Undecodable)
    }
}
