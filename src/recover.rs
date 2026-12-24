//! Erasure recovery from a deterministic information subset.
use crate::{
    algebra,
    code::GrsCode,
    encode::{SystematicEncoder, Workspace},
    error::Error,
};
use alloc::vec::Vec;
use fgf::{Elem, FieldBuffer};
use linear_code::{code::Code, decode::ErasureDecoder};

/// Summary of a completed recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Number of explicitly missing coordinates reconstructed.
    pub filled: usize,
}

/// Prepared support and information subset bound to one immutable code.
#[derive(Debug)]
pub struct RecoveryPlan<'a, F: FieldBuffer> {
    pub(crate) encoder: SystematicEncoder<'a, F>,
    pub(crate) erased: Vec<bool>,
    pub(crate) filled: usize,
    pub(crate) check_surplus: bool,
}
impl<F: FieldBuffer> GrsCode<F> {
    /// Prepare the first k surviving coordinates in code-coordinate order.
    /// Erasure order is immaterial; duplicates and out-of-range indices panic.
    pub fn recovery_plan(
        &self,
        erased: &[usize],
        check_surplus: bool,
    ) -> Result<RecoveryPlan<'_, F>, Error> {
        let mut mask = alloc::vec![false; self.length()];
        algebra::mark_erasures(erased, &mut mask);
        let available = self.length() - erased.len();
        if available < self.k {
            return Err(Error::InsufficientObservations {
                available,
                required: self.k,
            });
        }
        let information: Vec<_> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &missing)| (!missing).then_some(i))
            .take(self.k)
            .collect();
        Ok(RecoveryPlan {
            encoder: self.systematic(&information)?,
            erased: mask,
            filled: erased.len(),
            check_surplus,
        })
    }
}
impl<F: FieldBuffer> RecoveryPlan<'_, F> {
    /// The code whose parameters this plan borrows.
    pub fn code(&self) -> &GrsCode<F> {
        self.encoder.code
    }
    /// The deterministic information coordinates used by this plan.
    pub fn information_set(&self) -> &[usize] {
        self.encoder.information_set()
    }
    /// Allocate geometry-compatible transient workspace.
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        Workspace::new(self.code())
    }
    /// Recover assuming survivors are correct. With surplus checking enabled,
    /// all surviving observations must agree before output is committed.
    pub fn recover_into(
        &self,
        received: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Workspace<F>,
    ) -> Result<RecoveryReport, Error> {
        let code = self.code();
        assert_eq!(received.len(), code.length(), "GRS recovery: input length");
        assert_eq!(out.len(), code.length(), "GRS recovery: output length");
        workspace.check(code);
        if let Some(map) = &self.encoder.parity_map {
            let info = self.encoder.information_set();
            workspace.values.clear();
            for &coord in info {
                let sym = received[coord];
                workspace.values.push(sym);
                workspace.candidate[coord] = sym;
            }
            map.eval_into(
                &workspace.values,
                &mut workspace.candidate,
                &mut workspace.sys_msg_buf,
            );
            if self.check_surplus
                && received
                    .iter()
                    .zip(&workspace.candidate)
                    .zip(&self.erased)
                    .any(|((&a, &b), &missing)| !missing && a != b)
            {
                return Err(Error::NotCodeword);
            }
            out.copy_from_slice(&workspace.candidate);
            return Ok(RecoveryReport {
                filled: self.filled,
            });
        }
        let polynomial = self.encoder.polynomial(received, true, workspace)?;
        algebra::evaluate(code, &polynomial, workspace)?;
        if self.check_surplus
            && received
                .iter()
                .zip(&workspace.candidate)
                .zip(&self.erased)
                .any(|((&a, &b), &missing)| !missing && a != b)
        {
            return Err(Error::NotCodeword);
        }
        out.copy_from_slice(&workspace.candidate);
        Ok(RecoveryReport {
            filled: self.filled,
        })
    }
}
impl<F: FieldBuffer> ErasureDecoder for GrsCode<F> {
    type Code = Self;
    type Workspace = Workspace<F>;
    type Error = Error;
    type Report = RecoveryReport;
    fn code(&self) -> &Self {
        self
    }
    fn erasure_workspace(&self) -> Result<Workspace<F>, Error> {
        Workspace::new(self)
    }
    fn recover_into(
        &self,
        received: &[Elem<F>],
        erased: &[usize],
        out: &mut [Elem<F>],
        workspace: &mut Workspace<F>,
    ) -> Result<RecoveryReport, Error> {
        workspace.check(self);
        assert_eq!(received.len(), self.length(), "GRS recovery: input length");
        assert_eq!(out.len(), self.length(), "GRS recovery: output length");
        self.recovery_plan(erased, true)?
            .recover_into(received, out, workspace)
    }
}
