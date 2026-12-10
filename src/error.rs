//! Recoverable mathematical and resource outcomes.
use core::fmt;
use poly_ring::{AllocationError, ArbitraryDomainError};

/// A construction, codeword or decoding operation could not complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Two projective evaluation points coincide.
    DuplicatePoint {
        /// Earlier coordinate.
        first: usize,
        /// Later coordinate.
        second: usize,
    },
    /// A column multiplier is zero.
    ZeroMultiplier {
        /// Coordinate of the zero scale.
        index: usize,
    },
    /// The supplied element does not have the requested multiplicative order.
    RootOrder,
    /// Too few observations remain to determine a message.
    InsufficientObservations {
        /// Available observations.
        available: usize,
        /// Required observations.
        required: usize,
    },
    /// The supplied symbols are not a codeword, or surviving observations disagree.
    NotCodeword,
    /// No codeword was found in the declared decoding ball.
    Undecodable,
    /// A fallible allocation was refused.
    Allocation {
        /// Buffer or operation name.
        context: &'static str,
    },
    /// A requested matrix exceeds its owner's addressable capacity.
    MatrixCapacity,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicatePoint { first, second } => {
                write!(f, "evaluation points {first} and {second} coincide")
            }
            Self::ZeroMultiplier { index } => write!(f, "column multiplier {index} is zero"),
            Self::RootOrder => f.write_str("evaluation root has the wrong multiplicative order"),
            Self::InsufficientObservations {
                available,
                required,
            } => write!(
                f,
                "{available} observations are insufficient for dimension {required}"
            ),
            Self::NotCodeword => f.write_str("observations do not describe this codeword"),
            Self::Undecodable => f.write_str("no codeword found in the decoding ball"),
            Self::Allocation { context } => {
                write!(f, "could not reserve a buffer for {context}")
            }
            Self::MatrixCapacity => f.write_str("matrix exceeds addressable capacity"),
        }
    }
}
impl core::error::Error for Error {}
impl From<AllocationError> for Error {
    fn from(error: AllocationError) -> Self {
        Self::Allocation {
            context: error.context,
        }
    }
}
impl From<ArbitraryDomainError> for Error {
    fn from(error: ArbitraryDomainError) -> Self {
        match error {
            ArbitraryDomainError::Allocation(error) => Self::Allocation {
                context: error.context,
            },
            ArbitraryDomainError::DuplicatePoint(error) => Self::DuplicatePoint {
                first: error.first,
                second: error.second,
            },
            error => unreachable!("unhandled domain error from the pinned polynomial API: {error}"),
        }
    }
}
