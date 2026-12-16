//! Library CM2.1b: 2.0.0's `TFNO` (its `FNO` with Tucker spectral weights of rank 0.1)
//! against the crate's `FNO` of `FNOConfig::with_tfno_defaults`, output and the gradient
//! of every parameter, in f32 within D3 (`tools/parity/generate_factorized.py`, `tfno2d`; since CM1.9b3 `tfno2d_max_modes`,
//! counts under `max_n_modes`, and `tfno2d_odd`, the odd centred count the crate cannot
//! load).
//! The f64 fixture is `tests/parity_tfno_f64.rs`.

#[path = "parity_common/fno.rs"]
pub mod fno;
#[path = "parity_common/fno_map.rs"]
pub mod fno_map;
pub mod parity_common;

use burn::prelude::*;
use fno::{TFNO2D, TFNO2D_MAX_MODES, TFNO2D_ODD, check_with_gradients, load};
use parity_common::Precision::F32;
use parity_common::{D3_F32, rel_max_error};

#[test]
fn tfno2d_f32_matches_2_0_0() {
    check_with_gradients::<4>(&TFNO2D, F32, &Device::default());
}

#[test]
fn tfno2d_max_modes_f32_matches_2_0_0() {
    check_with_gradients::<4>(&TFNO2D_MAX_MODES, F32, &Device::default());
}

/// The limit of [`TFNO2D_ODD`]: an odd centred count under a larger `max_n_modes` breaks
/// the f32 bound (8.5e-4 on the M2 Pro). If this starts passing, the corners have learnt
/// 2.0.0's asymmetric odd count: move the case to `check_with_gradients`.
#[test]
fn tfno2d_odd_under_max_modes_is_not_representable() {
    let (y, mut fixture) = load::<4>(&TFNO2D_ODD, F32, &Device::default()).run();
    let err = rel_max_error(y, &fixture.output());
    assert!(err > D3_F32, "tfno2d_odd within D3: {err:.3e}");
}
