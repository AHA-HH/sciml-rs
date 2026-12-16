//! Data transforms
//!
//! Array-level preprocessing (strided subsampling),
//! normalizers that fit statistics on the training set and encode/decode
//! model inputs and predictions, and multigrid patching of tensor batches (library CM1.7d).

pub mod normalizers;
pub mod patching;
pub mod strided;
