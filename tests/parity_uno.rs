//! Library CM2.2c: `neuraloperator` main's `UNO` (`a6648ee`) against the crate's, in 1D, 2D and
//! 3D, in f32 within D3.

#[path = "parity_common/fno.rs"]
pub mod fno;
#[path = "parity_common/fno_blocks.rs"]
pub mod fno_blocks;
#[path = "parity_common/fno_map.rs"]
pub mod fno_map;
pub mod parity_common;
#[path = "parity_common/uno.rs"]
pub mod uno;

use burn::prelude::*;
use uno::{UNO1D, UNO2D_PRE, UNO2D_SKIPS, UNO2D_TUCKER, UNO3D, check, check_with_gradients};

/// Main's defaults but the MLP skip: the default horizontal skips, hidden widths 256.
#[test]
fn uno1d_matches_main() {
    check::<3>(&UNO1D, &Device::default());
}

/// A custom skip map with one source used twice, group norm, domain padding, factors that
/// differ by axis, odd extents.
#[test]
fn uno2d_skips_matches_main() {
    check::<4>(&UNO2D_SKIPS, &Device::default());
}

/// Pre-activation, instance norm, soft-gating horizontal skips, tanh.
#[test]
fn uno2d_pre_matches_main() {
    check::<4>(&UNO2D_PRE, &Device::default());
}

/// Group norm, domain padding on two axes, no grid, a skip resized by Fourier.
#[test]
fn uno3d_matches_main() {
    check::<5>(&UNO3D, &Device::default());
}

/// Tucker weights: the output and every parameter's gradient. Flex only: Burn's GPU backends
/// have no backward for 2D (bicubic) interpolation, through which the horizontal skips pass.
#[test]
#[cfg_attr(
    any(feature = "metal", feature = "cuda", feature = "wgpu"),
    ignore = "no bicubic interpolation backward on Burn's GPU backends (CM2.2c)"
)]
fn uno2d_tucker_and_its_gradients_match_main() {
    check_with_gradients::<4>(&UNO2D_TUCKER, &Device::default());
}
