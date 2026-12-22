//! The LocalNO's own rules; its outputs against main's are in `tests/parity_local_no.rs`.

use burn::prelude::*;

use super::*;
use crate::neural_operators::{layers::norm::NormKind, models::fno::BlockMlpConfig};

fn config_2d() -> LocalNOConfig {
    LocalNOConfig::new(1, 1, 4, vec![3, 3], vec![12, 12]).with_n_layers(2)
}

#[test]
fn one_norm_per_block_without_a_channel_mlp_two_with() {
    let device = Device::default();
    let norm = Some(NormKind::Instance);
    let one: LocalNO<4> = config_2d().with_norm(norm.clone()).init(&device);
    assert!(one.blocks.iter().all(|b| b.norms.len() == 1));
    let two: LocalNO<4> = config_2d()
        .with_norm(norm)
        .with_channel_mlp(Some(BlockMlpConfig::new()))
        .init(&device);
    assert!(two.blocks.iter().all(|b| b.norms.len() == 2));
}

#[test]
fn the_layer_flags_pick_the_local_terms() {
    let model: LocalNO<4> = config_2d()
        .with_disco_layers(Some(vec![true, false]))
        .with_diff_layers(Some(vec![false, true]))
        .init(&Device::default());
    let has = |b: &LocalNOBlock<4>| (b.disco.is_some(), b.differential.is_some());
    assert_eq!(has(&model.blocks[0]), (true, false));
    assert_eq!(has(&model.blocks[1]), (false, true));
}

/// Domain padding with a scaled layer, which main's `LocalNO` cannot run: cropped as the UNO's.
#[test]
fn domain_padding_under_scaling_keeps_the_scaled_extents() {
    let device = Device::default();
    let model: LocalNO<4> = config_2d()
        .with_domain_padding(Some(vec![0.25, 0.0]))
        .with_resolution_scaling_factor(Some(vec![vec![0.5, 0.5], vec![4.0, 2.0]]))
        .init(&device);
    let y = model.forward(Tensor::zeros([2, 12, 12, 1], &device));
    assert_eq!(y.dims(), [2, 24, 12, 1]);
}

#[test]
#[should_panic(expected = "DISCO layers are 2D only")]
fn disco_outside_2d_panics() {
    LocalNOConfig::new(1, 1, 4, vec![5], vec![16]).init::<3>(&Device::default());
}

#[test]
#[should_panic(expected = "pre-activation with a differential layer")]
fn preactivation_with_a_differential_layer_panics() {
    config_2d()
        .with_preactivation(true)
        .init::<4>(&Device::default());
}

#[test]
#[should_panic(expected = "diff_layers needs 2 flags")]
fn a_short_layer_list_panics() {
    config_2d()
        .with_diff_layers(Some(vec![true]))
        .init::<4>(&Device::default());
}

#[test]
#[should_panic(expected = "a LocalNO takes no AdaIN embedding")]
fn adain_panics() {
    config_2d()
        .with_norm(Some(NormKind::AdaIn { embed_dim: 2 }))
        .init::<4>(&Device::default());
}

/// Main's `LocalNOBlocks`: post-activation activates every block but a last one without a
/// channel MLP, and after the MLP every block but the last; pre-activation activates before
/// the MLP's norm only with an MLP, never in the last block.
#[test]
fn the_activations_follow_main() {
    for (preactivation, mlp, last, expected) in [
        (false, false, false, (true, false)),
        (false, false, true, (false, false)),
        (false, true, false, (true, true)),
        (false, true, true, (true, false)),
        (true, false, false, (false, false)),
        (true, false, true, (false, false)),
        (true, true, false, (true, false)),
        (true, true, true, (false, false)),
    ] {
        assert_eq!(
            activations(preactivation, mlp, last),
            expected,
            "preactivation {preactivation}, mlp {mlp}, last {last}"
        );
    }
}
