//! Library CM2.1b: 2.0.0's `TFNO` (its `FNO` with Tucker spectral weights of rank 0.1)
//! against the crate's `FNO` of `FNOConfig::with_tfno_defaults`, output and the gradient
//! of every parameter, in f32 within D3 (`tools/parity/generate_factorized.py`, `tfno2d`).
//! The f64 fixture is `tests/parity_tfno_f64.rs`.

#[path = "parity_common/fno.rs"]
pub mod fno;
#[path = "parity_common/fno_map.rs"]
pub mod fno_map;
pub mod parity_common;

use burn::prelude::*;
use fno::{TFNO2D, check_with_gradients};
use parity_common::Precision::F32;

#[test]
fn tfno2d_f32_matches_2_0_0() {
    check_with_gradients::<4>(&TFNO2D, F32, &Device::default());
}
