//! Library CM2.3b2: `neuraloperator` main's `LocalNO` (`a6648ee`) against the crate's, in 1D, 2D
//! and 3D, in f32 within D3.

#[path = "parity_common/fno.rs"]
pub mod fno;
#[path = "parity_common/fno_blocks.rs"]
pub mod fno_blocks;
#[path = "parity_common/fno_map.rs"]
pub mod fno_map;
#[path = "parity_common/local_no.rs"]
pub mod local_no;
pub mod parity_common;

use burn::prelude::*;
use local_no::{
    LOCALNO1D, LOCALNO2D, LOCALNO2D_MIXED, LOCALNO2D_SCALED, LOCALNO2D_TUCKER, LOCALNO3D, check,
    check_with_gradients,
};

/// Main's defaults, small: DISCO and differential layers in every block, periodic padding.
#[test]
fn localno2d_matches_main() {
    check::<4>(&LOCALNO2D, &Device::default());
}

/// A block of each without DISCO and without a differential layer, unmixed derivatives, zero
/// padding, group norm, a channel MLP, domain padding, an input off `default_in_shape`.
#[test]
fn localno2d_mixed_matches_main() {
    check::<4>(&LOCALNO2D_MIXED, &Device::default());
}

/// A block that halves the grid and one that doubles it: the local terms resampled.
#[test]
fn localno2d_scaled_matches_main() {
    check::<4>(&LOCALNO2D_SCALED, &Device::default());
}

/// Differential layers only, replicate padding.
#[test]
fn localno1d_matches_main() {
    check::<3>(&LOCALNO1D, &Device::default());
}

/// Differential layers only, a five-point kernel, group norm, no grid.
#[test]
fn localno3d_matches_main() {
    check::<5>(&LOCALNO3D, &Device::default());
}

/// Tucker weights, pre-activation with DISCO layers only, instance norm, the tanh stabiliser:
/// the output and every parameter's gradient.
#[test]
fn localno2d_tucker_and_its_gradients_match_main() {
    check_with_gradients::<4>(&LOCALNO2D_TUCKER, &Device::default());
}
