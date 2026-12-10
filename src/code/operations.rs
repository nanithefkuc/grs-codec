use super::{GrsCode, ProjectivePoint};
#[cfg(feature = "matrix")]
use crate::error::Error;
use alloc::{sync::Arc, vec::Vec};
use fgf::{Elem, Field, FieldElem};
use linear_code::{
    code::{Closure, Code, FullCode, ZeroCode},
    operations::CoordinateMap,
};

fn selection(length: usize, indices: &[usize]) -> Vec<bool> {
    let mut selected = alloc::vec![false;length];
    for &index in indices {
        assert!(
            index < length,
            "GRS coordinate map: index {index} outside length {length}"
        );
        assert!(
            !selected[index],
            "GRS coordinate map: repeated coordinate {index}"
        );
        selected[index] = true;
    }
    selected
}
impl<F: Field> GrsCode<F> {
    /// Dual code with residue-normalized multipliers. At infinity the dual
    /// multiplier is -1/v, including the sign in odd characteristic.
    #[must_use]
    pub fn dual(&self) -> Closure<Self> {
        if self.k == self.length() {
            return Closure::Zero(ZeroCode::new(self.length()));
        }
        let mut scales = Vec::with_capacity(self.length());
        for (i, point) in self.points.iter().enumerate() {
            let denominator = match point {
                ProjectivePoint::Infinity => -self.scales[i],
                ProjectivePoint::Finite(x) => {
                    self.scales[i]
                        * self
                            .points
                            .iter()
                            .enumerate()
                            .filter_map(|(j, p)| match p {
                                ProjectivePoint::Finite(y) if i != j => Some(*x - *y),
                                _ => None,
                            })
                            .product::<Elem<F>>()
                }
            };
            scales.push(denominator.inv());
        }
        Closure::Family(Self {
            points: self.points.clone(),
            scales,
            k: self.length() - self.k,
            identity: Arc::new(()),
        })
    }
    /// Retain coordinates in exactly the supplied order. Dimension drops to
    /// full space if fewer than k coordinates are retained.
    #[must_use]
    pub fn puncture(&self, keep: &[usize]) -> (Closure<Self>, CoordinateMap) {
        selection(self.length(), keep);
        let map = CoordinateMap::new(self.length(), keep.to_vec());
        let code = if keep.is_empty() {
            Closure::Zero(ZeroCode::new(0))
        } else if keep.len() < self.k {
            Closure::Full(FullCode::new(keep.len()))
        } else {
            Closure::Family(Self {
                points: keep.iter().map(|&i| self.points[i]).collect(),
                scales: keep.iter().map(|&i| self.scales[i]).collect(),
                k: self.k,
                identity: Arc::new(()),
            })
        };
        (code, map)
    }
    /// Impose zero at removed coordinates, then delete them. Retained
    /// coordinates remain in their original order; the message basis changes.
    #[must_use]
    pub fn shorten(&self, remove: &[usize]) -> (Closure<Self>, CoordinateMap) {
        let mask = selection(self.length(), remove);
        let keep: Vec<_> = (0..self.length()).filter(|&i| !mask[i]).collect();
        let map = CoordinateMap::new(self.length(), keep.clone());
        if remove.len() >= self.k {
            return (Closure::Zero(ZeroCode::new(keep.len())), map);
        }
        let mut points = Vec::with_capacity(keep.len());
        let mut scales = Vec::with_capacity(keep.len());
        for i in keep {
            points.push(self.points[i]);
            let factor = match self.points[i] {
                ProjectivePoint::Infinity => Elem::<F>::ONE,
                ProjectivePoint::Finite(x) => remove
                    .iter()
                    .filter_map(|&j| match self.points[j] {
                        ProjectivePoint::Finite(y) => Some(x - y),
                        ProjectivePoint::Infinity => None,
                    })
                    .product(),
            };
            scales.push(self.scales[i] * factor);
        }
        (
            Closure::Family(Self {
                points,
                scales,
                k: self.k - remove.len(),
                identity: Arc::new(()),
            }),
            map,
        )
    }
    /// Permute coordinates using a new-to-old bijection.
    #[must_use]
    pub fn permute(&self, new_to_old: &[usize]) -> (Self, CoordinateMap) {
        assert_eq!(new_to_old.len(), self.length(), "GRS permutation: length");
        selection(self.length(), new_to_old);
        (
            Self {
                points: new_to_old.iter().map(|&i| self.points[i]).collect(),
                scales: new_to_old.iter().map(|&i| self.scales[i]).collect(),
                k: self.k,
                identity: Arc::new(()),
            },
            CoordinateMap::new(self.length(), new_to_old.to_vec()),
        )
    }
}

#[cfg(feature = "matrix")]
impl<F: fgf::FieldBuffer> GrsCode<F> {
    /// Explicitly materialize a row-generator representation. This opt-in
    /// operation requires k*n matrix storage; scalar codec operations do not.
    pub fn to_dense(&self) -> Result<linear_code::matrix::DenseCode<F>, Error> {
        let mut matrix =
            gfm::dense::Matrix::zeros(self.k, self.length()).map_err(|_| Error::MatrixCapacity)?;
        for (column, point) in self.points.iter().enumerate() {
            match point {
                ProjectivePoint::Finite(x) => {
                    let mut power = Elem::<F>::ONE;
                    for row in 0..self.k {
                        matrix.set(row, column, self.scales[column] * power);
                        power *= *x;
                    }
                }
                ProjectivePoint::Infinity => matrix.set(self.k - 1, column, self.scales[column]),
            }
        }
        linear_code::matrix::DenseCode::from_generator(matrix).map_err(|_| Error::MatrixCapacity)
    }
}
