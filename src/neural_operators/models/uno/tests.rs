//! The UNO's own behaviour (library CM2.2c); against main's `UNO`, `tests/parity_uno.rs`.

use burn::{
    config::Config,
    prelude::*,
    tensor::{Distribution, TensorData, Tolerance},
};

use super::*;
use crate::neural_operators::layers::{norm::NormKind, skip::SkipKind};

/// Four 1D layers, down by 2 and up again.
fn config() -> UNOConfig {
    UNOConfig::new(
        1,
        1,
        4,
        vec![4, 6, 6, 4],
        vec![vec![3]; 4],
        vec![vec![1.0], vec![0.5], vec![1.0], vec![2.0]],
    )
    .with_lifting_channels(8)
    .with_projection_channels(8)
}

fn input(s: usize) -> Tensor<3> {
    Tensor::random([2, s, 1], Distribution::Default, &Device::default())
}

/// Main's default map: `{n - 1 - i: i}` for `i < n / 2`, the middle layer of an odd count out.
#[test]
fn default_skips_join_the_two_halves() {
    let layers = |n: usize| {
        UNOConfig::new(1, 1, 4, vec![4; n], vec![vec![3]; n], vec![vec![1.0]; n])
            .init::<3>(&Device::default())
            .sources
    };
    assert_eq!(layers(1), [None]);
    assert_eq!(layers(4), [None, None, Some(1), Some(0)]);
    assert_eq!(layers(5), [None, None, None, Some(1), Some(0)]);
}

/// One model at two resolutions, an odd one included: 17 → 17 → 8 → 8 → 17 by the end-to-end
/// factor, not 16 by the last layer's own.
#[test]
fn the_output_has_the_end_to_end_extent() {
    let uno: UNO<3> = config().init(&Device::default());
    assert_eq!(uno.forward(input(16)).dims(), [2, 16, 1]);
    assert_eq!(uno.forward(input(17)).dims(), [2, 17, 1]);
}

/// By default the model appends CONVENTIONS §2's grid, `j / (s - 1)`: the same weights without
/// an embedding, given that grid as data, return the same values.
#[test]
fn the_default_grid_is_conventions_2() {
    let device = Device::default();
    let uno: UNO<3> = config().init(&device);
    let mut bare = uno.clone();
    bare.positional_embedding = Some(PositionalEmbedding::Disabled);
    bare.data_channels = 2;
    let x = Tensor::<3>::random([1, 9, 1], Distribution::Default, &device);
    let grid: Vec<f32> = (0..9).map(|j| j as f32 / 8.0).collect();
    let grid = Tensor::<3>::from_data(TensorData::new(grid, [1, 9, 1]), &device);
    // Equal bits on Flex; Metal fuses the two paths' kernels differently.
    let given = bare
        .forward(Tensor::cat(vec![x.clone(), grid], 2))
        .into_data();
    let own = uno.forward(x).into_data();
    own.assert_approx_eq::<f32>(&given, Tolerance::rel_abs(1e-5, 1e-6));
}

/// A saved config loads as itself.
#[test]
fn a_config_survives_json() {
    let config = config()
        .with_horizontal_skips(Some(vec![None, None, Some(0), Some(0)]))
        .with_norm(Some(NormKind::Group))
        .with_domain_padding(Some(vec![0.25]));
    let path = std::env::temp_dir().join(format!("sciml_rs_uno_{}.json", std::process::id()));
    config.save(&path).unwrap();
    let loaded = UNOConfig::load(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(loaded.to_string(), config.to_string());
}

#[test]
#[should_panic(expected = "layer 1 takes a horizontal skip from Some(1), not an earlier layer")]
fn a_skip_from_a_later_layer_panics() {
    let _: UNO<3> = config()
        .with_horizontal_skips(Some(vec![None, Some(1), None, None]))
        .init(&Device::default());
}

#[test]
#[should_panic(expected = "a Disabled horizontal_skip takes no source")]
fn a_disabled_horizontal_skip_with_a_source_panics() {
    let _: UNO<3> = config()
        .with_horizontal_skip(SkipKind::Disabled)
        .init(&Device::default());
}

#[test]
#[should_panic(expected = "modes needs 4 layers of 2 counts")]
fn another_rank_panics() {
    let _: UNO<4> = config().init(&Device::default());
}

#[test]
#[should_panic(expected = "resolution_scaling_factor needs 3 layers of 1 positive factors")]
fn lists_of_different_lengths_panic() {
    let mut config = config();
    config.layer_channels.pop();
    config.modes.pop();
    let _: UNO<3> = config.init(&Device::default());
}

#[test]
#[should_panic(expected = "UNO<3> expects data_channels = 1 input channels, got 2")]
fn an_input_with_coordinates_panics() {
    let uno: UNO<3> = config().init(&Device::default());
    uno.forward(Tensor::zeros([2, 16, 2], &Device::default()));
}

/// Each layer's horizontal skip sits at its own index, a source that is not the first layer
/// included.
#[test]
fn horizontal_skips_sit_at_their_source() {
    let uno: UNO<3> = config()
        .with_horizontal_skips(Some(vec![None, None, Some(1), Some(1)]))
        .init(&Device::default());
    let present: Vec<bool> = uno.horizontal_skips.iter().map(Option::is_some).collect();
    assert_eq!(present, [false, true, false, false]);
    assert_eq!(uno.forward(input(16)).dims(), [2, 16, 1]);
}

/// Without sources a disabled horizontal skip is no skip, as main's empty map.
#[test]
fn a_disabled_horizontal_skip_without_sources_builds() {
    let uno: UNO<3> = config()
        .with_horizontal_skip(SkipKind::Disabled)
        .with_horizontal_skips(Some(vec![None; 4]))
        .init(&Device::default());
    assert!(uno.horizontal_skips.iter().all(Option::is_none));
    assert_eq!(uno.forward(input(16)).dims(), [2, 16, 1]);
}
