//! Library CM1.7g: 2.0.0's `fno_block_precision` (`"half"`, `"mixed"`) against the crate's
//! `BlockPrecision`, on 2.0.0's cuda outputs (`tools/parity/generate_precision.py`): the
//! centred `SpectralConv` in 1D and the `FNO` in 2D, within D3's metric in f16: ≤ 2e-3 for the
//! layer (signed off 2026-12-07; `spikes/half/REPORT.md`, "Tolerance"), ≤ 2e-4 for the whole
//! FNO (tightened 2026-12-08 on these fixtures, worst measured 5.7e-5).

#[path = "parity_common/biased_conv.rs"]
mod biased_conv;
#[allow(dead_code, reason = "shared harness; this binary uses part of it")]
#[path = "parity_common/centred_conv.rs"]
mod centred_conv;
#[allow(dead_code, reason = "shared harness; this binary uses part of it")]
#[path = "parity_common/fno.rs"]
mod fno;
#[path = "parity_common/fno_map.rs"]
mod fno_map;
mod parity_common;

use burn::prelude::*;
use parity_common::{Fixture, Precision::F32, assert_parity, centred_to_corners, rel_max_error};
use sciml_rs::neural_operators::layers::spectral_convolution::{
    BlockPrecision, SpectralConv, SpectralInit,
};

/// D3's bound in f16 against 2.0.0 for the layer alone.
const D3_F16_LAYER: f64 = 2e-3;
/// D3's bound in f16 against 2.0.0 for the whole FNO, where only the spectral path is half.
const D3_F16_FNO: f64 = 2e-4;

/// `generate_precision.py`'s `spectral_conv1d`: `SpectralConv(4, 4, n_modes=(16,))`, bias on;
/// 2.0.0 keeps `16 // 2 + 1` modes on the real FFT's axis.
const CONV1D: centred_conv::Case = centred_conv::Case {
    stem: "spectral_conv1d",
    in_channels: 4,
    out_channels: 4,
    separable: false,
    stored: &[9],
    active: &[9],
};

/// `generate_precision.py`'s `fno2d` (`generate.py`'s, 2.0.0's defaults) in each mode.
const FNO2D_HALF: fno::Case = fno::Case {
    stem: "fno2d_half",
    options: |c| c.with_fno_block_precision(Some(BlockPrecision::Half)),
    ..fno::FNO2D
};
const FNO2D_MIXED: fno::Case = fno::Case {
    stem: "fno2d_mixed",
    options: |c| c.with_fno_block_precision(Some(BlockPrecision::Mixed)),
    ..fno::FNO2D
};

/// Asserts `y` within `tol` of the fixture's output and prints the error beside
/// 2.0.0's own (its half against its f32, both on cuda); returns it.
fn check<const R: usize>(y: Tensor<R>, mut fixture: Fixture, name: &str, tol: f64) -> f64 {
    let full = fixture.array("output_full");
    let own = rel_max_error(fixture.tensor::<R>("output", &y.device()), &full);
    let err = assert_parity(y, &fixture.output(), tol, name);
    println!("{name}: relative max error {err:.3e} (2.0.0's own from its f32: {own:.3e})");
    err
}

/// [`CONV1D`]'s fixture `<stem>_<mode>` through the crate's layer in `precision`.
fn conv1d(mode: &str, precision: BlockPrecision) {
    let device = Device::default();
    let name = format!("{}_{mode}", CONV1D.stem);
    let mut fixture = Fixture::open_as(&name, F32);
    let converted = centred_conv::convert(&mut fixture, &CONV1D, |a| centred_to_corners(a, 1));
    let conv = SpectralConv::<3>::new_with_init(
        &device,
        CONV1D.in_channels,
        CONV1D.out_channels,
        CONV1D.stored,
        SpectralInit::Normal,
    )
    .with_precision(Some(precision));
    let layer = biased_conv::BiasedConv::new(conv, CONV1D.out_channels, &device);
    let (y, fixture) = biased_conv::run(fixture, layer, &centred_conv::map(1), &converted, &device);
    check(y, fixture, &name, D3_F16_LAYER);
}

fn fno2d(case: &fno::Case) {
    let (y, fixture) = fno::load::<4>(case, F32, &Device::default()).run();
    check(y, fixture, case.stem, D3_F16_FNO);
}

#[test]
fn spectral_conv1d_half_matches_2_0_0() {
    conv1d("half", BlockPrecision::Half);
}

#[test]
fn spectral_conv1d_mixed_matches_2_0_0() {
    conv1d("mixed", BlockPrecision::Mixed);
}

#[test]
fn fno2d_half_matches_2_0_0() {
    fno2d(&FNO2D_HALF);
}

#[test]
fn fno2d_mixed_matches_2_0_0() {
    fno2d(&FNO2D_MIXED);
}
