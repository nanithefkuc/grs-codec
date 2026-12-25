//! Ordered projective GRS parameters and family-preserving constructions.
use crate::error::Error;
use alloc::{sync::Arc, vec::Vec};
use core::cmp::Ordering;
use fgf::{Elem, Field, FieldElem};
use linear_code::code::{Code, Dimension};

/// A point of the projective line in the fixed affine chart.
#[derive(Debug)]
pub enum ProjectivePoint<F: Field> {
    /// An affine evaluation point.
    Finite(Elem<F>),
    /// The weighted coefficient at the fixed degree k-1.
    Infinity,
}
impl<F: Field> Copy for ProjectivePoint<F> {}
impl<F: Field> Clone for ProjectivePoint<F> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<F: Field> PartialEq for ProjectivePoint<F> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<F: Field> Eq for ProjectivePoint<F> {}
impl<F: Field> PartialOrd for ProjectivePoint<F> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<F: Field> Ord for ProjectivePoint<F> {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Finite(a), Self::Finite(b)) => a.cmp(b),
            (Self::Finite(_), Self::Infinity) => Ordering::Less,
            (Self::Infinity, Self::Finite(_)) => Ordering::Greater,
            (Self::Infinity, Self::Infinity) => Ordering::Equal,
        }
    }
}

/// An ordered GRS code; parameter identity is not subspace equivalence.
#[derive(Clone, Debug)]
pub struct GrsCode<F: Field> {
    pub(crate) points: Vec<ProjectivePoint<F>>,
    pub(crate) scales: Vec<Elem<F>>,
    pub(crate) k: usize,
    pub(crate) identity: Arc<()>,
}
impl<F: Field> Code for GrsCode<F> {
    type Field = F;
    fn length(&self) -> usize {
        self.points.len()
    }
}
impl<F: Field> Dimension for GrsCode<F> {
    fn dimension(&self) -> usize {
        self.k
    }
}
impl<F: Field> GrsCode<F> {
    /// Validate owned parameters. Shape/length geometry panics; collisions and
    /// zero scales return a mathematical-data error.
    pub fn new(
        points: Vec<ProjectivePoint<F>>,
        scales: Vec<Elem<F>>,
        dimension: usize,
    ) -> Result<Self, Error> {
        let n = points.len();
        assert!(
            dimension > 0 && dimension <= n,
            "GrsCode::new: dimension {dimension} outside 1..={n}"
        );
        assert_eq!(scales.len(), n, "GrsCode::new: multiplier count");
        let has_infinity = points.contains(&ProjectivePoint::Infinity);
        let finite_bound = n - usize::from(has_infinity);
        assert!(
            finite_bound as u128 <= F::ORDER,
            "GrsCode::new: length exceeds projective field capacity"
        );
        let mut sorted: Vec<_> = points
            .iter()
            .copied()
            .enumerate()
            .map(|(i, p)| (p, i))
            .collect();
        sorted.sort_unstable();
        for pair in sorted.windows(2) {
            if pair[0].0 == pair[1].0 {
                let a = pair[0].1.min(pair[1].1);
                let b = pair[0].1.max(pair[1].1);
                return Err(Error::DuplicatePoint {
                    first: a,
                    second: b,
                });
            }
        }
        if let Some(index) = scales.iter().position(|v| v.is_zero()) {
            return Err(Error::ZeroMultiplier { index });
        }
        Ok(Self {
            points,
            scales,
            k: dimension,
            identity: Arc::new(()),
        })
    }
    /// Ordinary RS at the supplied ordered projective points.
    pub fn ordinary(points: Vec<ProjectivePoint<F>>, dimension: usize) -> Result<Self, Error> {
        let scales = alloc::vec![Elem::<F>::ONE; points.len()];
        Self::new(points, scales, dimension)
    }
    /// Prefix of field presentation indices, optionally ending in infinity.
    /// `extended=true` means the final coordinate is infinity, even at length one.
    #[must_use]
    pub fn indexed(length: usize, dimension: usize, extended: bool) -> Self {
        assert!(
            dimension > 0 && dimension <= length,
            "GrsCode::indexed: invalid dimension {dimension} for length {length}"
        );
        assert!(length > 0, "GrsCode::indexed: zero length");
        let finite = length - usize::from(extended);
        assert!(
            finite as u128 <= F::ORDER,
            "GrsCode::indexed: too many finite points"
        );
        let mut points = Vec::with_capacity(length);
        for i in 0..finite {
            points.push(ProjectivePoint::Finite(
                Elem::<F>::from_index(i as u128).expect("validated index"),
            ));
        }
        if extended {
            points.push(ProjectivePoint::Infinity);
        }
        Self::ordinary(points, dimension).expect("distinct indexed points and unit multipliers")
    }
    /// Full cyclic RS in ascending polynomial-coordinate order, with roots
    /// root^(first_root+j). `root` must have exact order `length`.
    pub fn cyclic(
        length: usize,
        dimension: usize,
        root: Elem<F>,
        first_root: u128,
    ) -> Result<Self, Error> {
        assert!(
            dimension > 0 && dimension <= length,
            "GrsCode::cyclic: invalid dimension {dimension} for length {length}"
        );
        assert!(
            length > 0 && (length as u128) < F::ORDER,
            "GrsCode::cyclic: invalid length"
        );
        if root.is_zero() {
            return Err(Error::RootOrder);
        }
        let mut points = Vec::with_capacity(length);
        let mut power = Elem::<F>::ONE;
        for i in 0..length {
            if i > 0 && power.is_one() {
                return Err(Error::RootOrder);
            }
            points.push(ProjectivePoint::Finite(power));
            power *= root;
        }
        if !power.is_one() {
            return Err(Error::RootOrder);
        }
        let step = root * root.pow(first_root % length as u128).inv();
        let mut scale = Elem::<F>::ONE;
        let scales = (0..length)
            .map(|_| {
                let result = scale;
                scale *= step;
                result
            })
            .collect();
        Self::new(points, scales, dimension)
    }
    /// Prefix of a root orbit specified by consecutive check weights
    /// u_i=root^(i*first_root). Unlike `cyclic`, no full-orbit support is assumed.
    pub fn consecutive_checks(
        length: usize,
        dimension: usize,
        root: Elem<F>,
        first_root: u128,
    ) -> Result<Self, Error> {
        assert!(
            dimension > 0 && dimension <= length,
            "GrsCode::consecutive_checks: invalid dimension {dimension} for length {length}"
        );
        assert!(
            length > 0 && (length as u128) < F::ORDER,
            "GrsCode::consecutive_checks: invalid length"
        );
        if root.is_zero() {
            return Err(Error::RootOrder);
        }
        let mut points = Vec::with_capacity(length);
        let mut power = Elem::<F>::ONE;
        for i in 0..length {
            if i > 0 && power.is_one() {
                return Err(Error::RootOrder);
            }
            points.push(ProjectivePoint::Finite(power));
            power *= root;
        }
        let step = root.pow(first_root);
        let mut weight = Elem::<F>::ONE;
        let mut scales = Vec::with_capacity(length);
        for i in 0..length {
            let ProjectivePoint::Finite(x) = points[i] else {
                unreachable!()
            };
            let derivative: Elem<F> = points
                .iter()
                .enumerate()
                .filter_map(|(j, p)| match p {
                    ProjectivePoint::Finite(y) if i != j => Some(x - *y),
                    _ => None,
                })
                .product();
            scales.push((weight * derivative).inv());
            weight *= step;
        }
        Self::new(points, scales, dimension)
    }
    /// GRS realization of an output-by-input finite scaled-Cauchy parity map.
    /// Information coordinates precede parity coordinates. Fixes the scalar
    /// representative v_i=1/(b_i*w'(y_i)), v_j=a_j/w(x_j).
    pub fn from_cauchy(parity: &structmat::Cauchy<F>) -> Result<Self, Error> {
        let k = parity.cols();
        assert!(k > 0, "GrsCode::from_cauchy: empty information set");
        let total = k + parity.rows();
        let mut points = crate::algebra::reserved(total, "GrsCode::from_cauchy points")?;
        let mut scales = crate::algebra::reserved(total, "GrsCode::from_cauchy scales")?;
        for (i, &y) in parity.col_points().iter().enumerate() {
            let derivative: Elem<F> = parity
                .col_points()
                .iter()
                .enumerate()
                .filter_map(|(j, &z)| (i != j).then_some(y - z))
                .product();
            points.push(ProjectivePoint::Finite(y));
            scales.push(parity.col_scales()[i] * derivative);
        }
        for &x in parity.row_points() {
            let value: Elem<F> = parity.col_points().iter().map(|&y| x - y).product();
            points.push(ProjectivePoint::Finite(x));
            scales.push(value);
        }
        crate::algebra::invert_in_place(&mut scales, "GrsCode::from_cauchy invert")?;
        for (scale, &row_scale) in scales[k..].iter_mut().zip(parity.row_scales()) {
            *scale *= row_scale;
        }
        Self::new(points, scales, k)
    }
    /// Ordered support.
    pub fn points(&self) -> &[ProjectivePoint<F>] {
        &self.points
    }
    /// Nonzero column multipliers in code-coordinate order.
    pub fn multipliers(&self) -> &[Elem<F>] {
        &self.scales
    }
    /// Position of infinity, if present.
    pub fn infinity(&self) -> Option<usize> {
        self.points
            .iter()
            .position(|p| matches!(p, ProjectivePoint::Infinity))
    }
}

mod operations;
