//! Utilities
//!
//! Shared numerical helpers, including inverse complex FFT routines built on
//! Burn's signal ops and maps along one tensor axis, facts about the build (the
//! backends compiled in, the git commit), and a little-endian reader for the
//! crate's binary formats; and [`complex::ComplexTensor`].

pub(crate) mod axis;
pub mod backend;
pub(crate) mod bytes;
pub mod complex;
pub mod fft;
