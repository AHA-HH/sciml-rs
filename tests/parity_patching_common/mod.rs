//! The multigrid patching parity checks (library CM1.7d), shared by the f32 and f64
//! binaries: each case of `tools/parity/generate_patching.py` through
//! [`MGPatchingDataProcessor`], 2.0.0's channels-first arrays permuted to and from the
//! crate's channels-last. Patching only selects, so every array must match bit for bit
//! (tolerance 0, inside D3).

use burn::prelude::*;
use sciml_rs::neural_operators::data::transforms::patching::{
    MGPatchingDataProcessor, make_patches,
};

use crate::parity_common::{Fixture, Precision, assert_parity};

/// `generate_patching.py`'s `CASES`: name, levels, padding fraction, stitching.
const CASES: [(&str, u32, f64, bool); 3] = [
    ("l1_pad", 1, 0.1, true),
    ("l2", 2, 0.0, false),
    ("l2_wrap", 2, 0.2, true),
];

/// Asserts `actual` (channels-last) equals the fixture's channels-first `key` bit for bit.
fn check(fx: &mut Fixture, actual: Tensor<4>, key: &str) {
    let what = format!("patching {key}");
    assert_parity(actual.permute([0, 3, 1, 2]), &fx.array(key), 0.0, &what);
}

/// Runs every case of `patching_<precision>` on `device`.
///
/// # Panics
/// If an array differs from 2.0.0's.
pub fn run(precision: Precision, device: &Device) {
    let mut fx = Fixture::open_as("patching", precision);
    let x = fx.tensor::<4>("x", device).permute([0, 2, 3, 1]);
    let y = fx.tensor::<4>("y", device).permute([0, 2, 3, 1]);
    check(
        &mut fx,
        make_patches(x.clone(), [2, 4], [1, 3]),
        "make_patches.out",
    );
    for (name, levels, fraction, stitching) in CASES {
        let mut processor = MGPatchingDataProcessor::new(levels, [fraction; 2], stitching);
        let (px, py) = processor.preprocess(x.clone(), y.clone());
        check(&mut fx, px.clone(), &format!("{name}.x"));
        if !stitching {
            check(&mut fx, py.clone(), &format!("{name}.y"));
        }
        for (mode, evaluation) in [("eval", true), ("train", false)] {
            let (out, yy) = processor.postprocess(px.clone(), py.clone(), evaluation);
            if stitching {
                // the generator asserted training equals evaluation, and y is untouched
                check(&mut fx, out, &format!("{name}.eval.out"));
                check(&mut fx, yy, "y");
            } else {
                check(&mut fx, out, &format!("{name}.{mode}.out"));
                check(&mut fx, yy, &format!("{name}.{mode}.y"));
            }
        }
    }
}
