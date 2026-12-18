//! The spectral-convolution options (library CM1.5a): what they build. Parity with 2.0.0's
//! `FNO` is `tests/parity_fno.rs`.

use super::*;
use crate::neural_operators::{
    layers::spectral_convolution::tucker_ranks,
    models::registry::{ModelConfig, Tagged},
};

/// 2 layers, width 4, 2D modes (3, 2).
fn config() -> FNOConfig {
    test_config(vec![3, 2], 1, 4)
}

/// Each parameter's name and number of values.
fn sizes(fno: &FNO<4>) -> Vec<(String, usize)> {
    params(fno).into_iter().map(|(n, v)| (n, v.len())).collect()
}

/// Every option given its "off" value (`max_modes` equal to `modes`) builds the parameters of
/// every option absent.
#[test]
fn options_off_build_today_s_parameters() {
    let device = Device::default();
    let off = config()
        .with_conv_bias(Some(false))
        .with_separable(Some(false))
        .with_max_modes(Some(vec![3, 2]))
        .with_tanh_stabilizer(Some(false))
        .init::<4>(&device);
    assert_eq!(sizes(&off), sizes(&config().init::<4>(&device)));
    assert!(off.conv_biases.is_empty() && !off.tanh_stabilizer);
}

#[test]
fn conv_bias_adds_one_width_vector_per_layer() {
    let fno: FNO<4> = config().with_conv_bias(Some(true)).init(&Device::default());
    let biases: Vec<_> = sizes(&fno)
        .into_iter()
        .filter(|(n, _)| n.starts_with("conv_biases."))
        .collect();
    assert_eq!(
        biases,
        vec![("conv_biases.0".into(), 4), ("conv_biases.1".into(), 4)]
    );
}

/// Separable: `W` weights per mode and corner, not `W · W`.
#[test]
fn separable_stores_one_weight_per_channel() {
    let device = Device::default();
    let weights = |fno: &FNO<4>| -> usize {
        sizes(fno)
            .into_iter()
            .filter(|(n, _)| n.starts_with("conv.0.weights_re."))
            .map(|(_, len)| len)
            .sum()
    };
    let dense = weights(&config().init(&device));
    let separable = weights(&config().with_separable(Some(true)).init(&device));
    assert_eq!((dense, separable), (2 * 4 * 4 * 3 * 2, 2 * 4 * 3 * 2));
}

/// `max_modes` sets the stored weights; the forward uses `modes` of them.
#[test]
fn max_modes_stores_more_than_it_uses() {
    let device = Device::default();
    let fno: FNO<4> = config().with_max_modes(Some(vec![5, 4])).init(&device);
    let corner = sizes(&fno)
        .into_iter()
        .find(|(n, _)| n == "conv.0.weights_re.0")
        .unwrap();
    assert_eq!(corner.1, 4 * 4 * 5 * 4);
    let x = Tensor::<4>::random([2, 12, 10, 1], Distribution::Default, &device);
    assert_eq!(fno.forward(x).dims(), [2, 12, 10, 1]);
}

#[test]
#[should_panic(expected = "exceeds")]
fn max_modes_below_modes_panics() {
    config()
        .with_max_modes(Some(vec![2, 2]))
        .init::<4>(&Device::default());
}

#[test]
#[should_panic(expected = "one entry per spatial axis")]
fn max_modes_of_the_wrong_rank_panics() {
    config()
        .with_max_modes(Some(vec![5, 4, 4]))
        .init::<4>(&Device::default());
}

/// `fno_block_precision` (library CM1.7g) reaches the layers: on the same weights the output
/// moves from `None`'s, within the 2e-3 signed off for 2.0.0's half blocks.
#[test]
fn block_precision_reaches_the_layers() {
    let device = Device::default();
    let full = config().init::<4>(&device);
    for precision in [BlockPrecision::Half, BlockPrecision::Mixed] {
        let low = config()
            .with_fno_block_precision(Some(precision.clone()))
            .init::<4>(&device);
        let low = copy_weights(&full, low);
        let x = random_input::<4>(&[12, 10], 1, &device);
        let (a, e) = (flat(low.forward(x.clone())), flat(full.forward(x)));
        let err = rel_err(a, e);
        assert!(
            err > 0.0 && err <= 2e-3,
            "{precision:?}: {err:.2e} from None"
        );
    }
}

// --- factorised weights, 2.0.0's `factorization` and `TFNO` (library CM2.1b) ---

/// 2.0.0's `TFNO` sets `factorization="Tucker"` and `rank=0.1` over its `FNO`'s defaults,
/// nothing else.
#[test]
fn tfno_defaults_are_the_neuralop_preset_with_tucker_at_0_1() {
    let tfno = config().with_tfno_defaults();
    let preset = config()
        .with_neuralop_defaults()
        .with_factorization(Some(Factorization::Tucker))
        .with_rank(Some(0.1));
    assert_eq!(tfno.to_string(), preset.to_string());
}

/// Each layer holds a Tucker core of tensorly's ranks for the stored weight's shape
/// (`[W, W, 2m_0, m_1]`) and one factor per axis, and no dense corners.
#[test]
fn a_factorised_fno_stores_tucker_weights_of_tensorlys_ranks() {
    let device = Device::default();
    let fno: FNO<4> = config()
        .with_factorization(Some(Factorization::Tucker))
        .with_rank(Some(0.5))
        .init(&device);
    let shape = [4, 4, 6, 2];
    let ranks = tucker_ranks(&shape, 0.5);
    let mut want = vec![(
        "conv.0.factorized.Tucker.core.re".to_owned(),
        ranks.iter().product::<usize>(),
    )];
    want.extend((0..4).map(|k| {
        (
            format!("conv.0.factorized.Tucker.factors.{k}.re"),
            shape[k] * ranks[k],
        )
    }));
    let layer0: Vec<_> = sizes(&fno)
        .into_iter()
        .filter(|(n, _)| n.starts_with("conv.0.") && n.ends_with(".re"))
        .collect();
    assert_eq!(layer0, want);
    let x = Tensor::<4>::random([2, 12, 10, 1], Distribution::Default, &device);
    assert_eq!(fno.forward(x).dims(), [2, 12, 10, 1]);
}

/// `rank` unset is 2.0.0's `FNO` default, 1.0.
#[test]
fn an_unset_rank_is_one() {
    let device = Device::default();
    let tucker = config().with_factorization(Some(Factorization::Tucker));
    let (unset, one) = (
        sizes(&tucker.clone().init::<4>(&device)),
        sizes(&tucker.with_rank(Some(1.0)).init::<4>(&device)),
    );
    assert_eq!(unset, one);
}

/// A TFNO config is saved as kind `"fno"` (as `RunDir::save_configs` writes it) and loads back
/// factorised through the registry.
#[test]
fn a_tfno_config_round_trips_as_an_fno() {
    let saved = burn::config::config_to_json(&Tagged::new(&config().with_tfno_defaults()));
    assert!(saved.starts_with("{\n  \"kind\": \"fno\",\n"), "{saved}");
    let loaded = ModelConfig::from_json(&saved).expect("loads");
    assert_eq!(loaded.kind(), "fno");
    let ModelConfig::Fno(loaded) = loaded else {
        panic!("not the FNO")
    };
    assert_eq!(
        (loaded.factorization, loaded.rank),
        (Some(Factorization::Tucker), Some(0.1))
    );
}

#[test]
#[should_panic(expected = "factorised separable")]
fn a_factorised_separable_fno_panics() {
    let _: FNO<4> = config()
        .with_factorization(Some(Factorization::Cp))
        .with_separable(Some(true))
        .init(&Device::default());
}

/// A rank without a factorisation would be silently unused: rejected.
#[test]
#[should_panic(expected = "rank is set without a factorization")]
fn a_rank_without_a_factorisation_panics() {
    let _: FNO<4> = config().with_rank(Some(0.5)).init(&Device::default());
}
