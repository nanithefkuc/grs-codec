//! Family orchestration of public polynomial primitives.
use crate::{code::GrsCode, encode::Workspace, error::Error};
use alloc::vec::Vec;
use fgf::{Elem, Field, FieldBuffer, FieldElem, ops};
use poly_ring::{eval::evaluate_multipoint_into, poly::Polynomial};

pub(crate) fn reserved<T>(count: usize, context: &'static str) -> Result<Vec<T>, Error> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| Error::Allocation { context })?;
    Ok(result)
}

/// Invert `values` in place, using Montgomery batch inversion on fields larger
/// than `GF(2^8)` to avoid scratch overhead on small fields.
///
/// For `F::ORDER > 256 && values.len() > 1`, zero entries remain zero (matching
/// `batch_invert_assign_scratch`); callers reject zero denominators at their
/// own validation boundary.
pub(crate) fn invert_in_place<F: Field>(
    values: &mut [Elem<F>],
    context: &'static str,
) -> Result<(), Error> {
    if F::ORDER > 256 && values.len() > 1 {
        let mut scratch = reserved(values.len(), context)?;
        scratch.resize(values.len(), Elem::<F>::ZERO);
        ops::batch_invert_assign_scratch(values, &mut scratch);
    } else {
        for value in values.iter_mut() {
            *value = value.inv();
        }
    }
    Ok(())
}

pub(crate) fn vanishing<F: FieldBuffer>(points: &[Elem<F>]) -> Result<Polynomial<F>, Error> {
    let mut result = Polynomial::one()?;
    for &point in points {
        result = result.multiply_x_plus(-point)?;
    }
    Ok(result)
}

pub(crate) fn evaluate<F: FieldBuffer>(
    code: &GrsCode<F>,
    polynomial: &Polynomial<F>,
    workspace: &mut Workspace<F>,
) -> Result<(), Error> {
    workspace.bind(code)?;
    let bound = workspace.bound.as_ref().expect("bound code");
    evaluate_multipoint_into(
        &mut workspace.eval_values,
        polynomial,
        &bound.finite_points,
        &mut workspace.multipoint,
    )?;
    for (&coord, &val) in bound.finite_indices.iter().zip(&workspace.eval_values) {
        workspace.candidate[coord] = code.scales[coord] * val;
    }
    if let Some(inf) = bound.infinity {
        workspace.candidate[inf] = code.scales[inf] * polynomial.coefficient(code.k - 1);
    }
    Ok(())
}

pub(crate) fn mark_erasures(erased: &[usize], mask: &mut [bool]) {
    mask.fill(false);
    for &index in erased {
        assert!(
            index < mask.len(),
            "GRS erasures: coordinate {index} outside length {}",
            mask.len()
        );
        assert!(!mask[index], "GRS erasures: repeated coordinate {index}");
        mask[index] = true;
    }
}
