//! Generalized Reed–Solomon codes on the projective line.
//!
//! This crate is both a standalone RS/GRS codec and the genus-0 foundation
//! adapted by `ag-codes` for genus-0 algebraic geometry codes, without pulling
//! function-field or positive-genus curve dependencies into the codec.
//!
//! Code parameters, message bases, and decoder plans are distinct objects.
//! All finite-field and polynomial algebra is composed from the lower crates.
#![cfg_attr(doctest, doc = include_str!("../README.md"))]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]

extern crate alloc;

mod additive;
mod algebra;
pub mod batch;
pub mod code;
pub mod decode;
pub mod encode;
pub mod error;
pub mod recover;
mod syndrome;
