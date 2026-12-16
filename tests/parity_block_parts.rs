//! Library CM1.3a: the block parts of 2.0.0's `FNOBlocks` against their fixtures, in f32
//! (D3: relative max error ≤ 1e-5). The f64 fixtures are `tests/parity_block_parts_f64.rs`.

#[path = "parity_common/block_parts.rs"]
pub mod block_parts;
pub mod parity_common;

use block_parts::*;
use burn::prelude::*;
use parity_common::{D3_F32, Fixture, MapEntry, Precision::F32, Take, load_into};
use sciml_rs::neural_operators::layers::channel_mlp::{ChannelMlp, ChannelMlpConfig};

#[test]
fn channel_mlp1d_f32_matches_2_0_0() {
    channel_mlp1d(F32, &Device::default());
}

#[test]
fn channel_mlp3d_f32_matches_2_0_0() {
    channel_mlp3d(F32, &Device::default());
}

#[test]
fn linear_skip3d_f32_matches_2_0_0() {
    linear_skip3d(F32, &Device::default());
}

#[test]
fn soft_gating2d_f32_matches_2_0_0() {
    soft_gating2d(F32, &Device::default());
}

#[test]
fn instance_norm1d_f32_matches_2_0_0() {
    instance_norm1d(F32, &Device::default());
}

#[test]
fn group_norm3d_f32_matches_2_0_0() {
    group_norm3d(F32, &Device::default());
}

#[test]
fn ada_in2d_f32_matches_2_0_0() {
    ada_in2d(F32, &Device::default());
}

/// Library CM1.9b3: one training step of 2.0.0's `ChannelMLP(4, hidden=4, n_layers=1,
/// dropout=0.5)` (`channel_mlp_dropout1d`, a seeded draw of its mask) against the crate's
/// `ChannelMlp` of dropout 0.5. The masks are random on both sides, so their statistics are
/// compared: every kept entry is the evaluation output × 1 / (1 − p) within D3, in 2.0.0's
/// step and the crate's (autodiff device); the crate's dropped fraction is within 5σ of
/// 2.0.0's; and on the plain device (evaluation) the crate's output is the one without
/// dropout, bit for bit.
#[test]
fn channel_mlp_dropout1d_mask_statistics_match_2_0_0() {
    const P: f64 = 0.5;
    const MAP: &[MapEntry] = &[
        ("fcs.0.weight", "fcs.0.weight", Take::Whole),
        ("fcs.0.bias", "fcs.0.bias", Take::Whole),
    ];
    let config = |p: f64| {
        ChannelMlpConfig::new(4, 4, 4)
            .with_n_layers(1)
            .with_dropout(p)
    };
    let loaded = |p: f64, device: &Device| -> (ChannelMlp, Tensor<3>, Fixture) {
        let mut mlp = config(p).init(device);
        let mut fixture = Fixture::open_as("channel_mlp_dropout1d", F32);
        load_into(&mut mlp, &mut fixture, MAP, &[]);
        let x = fixture.input::<3>(device);
        (mlp, x, fixture)
    };
    let host = |y: Tensor<3>| y.into_data().convert::<f64>().try_to_vec::<f64>().unwrap();

    let device = Device::default();
    let (plain, x, mut fixture) = loaded(0.0, &device);
    let eval = host(plain.forward(x.clone()));
    let (with_dropout, _, _) = loaded(P, &device);
    assert_eq!(host(with_dropout.forward(x)), eval, "dropout in evaluation");

    let reference: Vec<f64> = fixture.output().iter().copied().collect();
    let (train, x, _) = loaded(P, &device.clone().autodiff());
    let crate_step = host(train.forward(x));

    let peak = eval.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // The dropped fraction of a step, each kept entry checked against the scaled evaluation.
    let dropped = |step: &[f64], who: &str| -> f64 {
        let mut zeros = 0;
        for (z, y) in step.iter().zip(&eval) {
            if *z == 0.0 {
                zeros += 1;
            } else {
                let err = (z - y / (1.0 - P)).abs() / peak;
                assert!(
                    err <= D3_F32,
                    "{who}: kept entry {z} against {y}: {err:.3e}"
                );
            }
        }
        zeros as f64 / step.len() as f64
    };
    let (theirs, ours) = (dropped(&reference, "2.0.0"), dropped(&crate_step, "crate"));
    let n = reference.len() as f64;
    let sigma = (2.0 * P * (1.0 - P) / n).sqrt();
    println!("dropped: 2.0.0 {theirs:.4}, crate {ours:.4}, σ {sigma:.4} (N = {n})");
    assert!(
        (theirs - ours).abs() <= 5.0 * sigma,
        "dropped fractions differ: 2.0.0 {theirs}, crate {ours}"
    );
}
