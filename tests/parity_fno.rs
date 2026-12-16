//! Library CM1.5a: 2.0.0's `FNO`, end to end, against the crate's `FNO`, in f32 (D3 as
//! amended 2026-11-25): 2.0.0's defaults on a Burgers- and a Darcy-shaped input, and a sweep
//! of its options (`tools/parity/generate.py`, CM1.5a's `SWEEPS`, f32 only), and since CM1.5c
//! batch norm and no FNO skip, and since CM2.0d main's `conv_bias_kernel` and `norm_groups`
//! (the tests named `_matches_main`). The f64
//! fixtures of the defaults are `tests/parity_fno_f64.rs`. Since CM1.5f also the parity
//! harness's own checks (CM0.5's, on the library `FNO`).

#[path = "parity_common/fno.rs"]
pub mod fno;
#[path = "parity_common/fno_map.rs"]
pub mod fno_map;
pub mod parity_common;

use burn::prelude::*;
use fno::*;
use fno_map::{block_defaults, leak, lift_defaults, to_channels_first, to_channels_last};
use ndarray::{ArrayD, IxDyn};
use parity_common::{
    D3_F32, Fixture, MapEntry, Precision::F32, Take, check_d3, load_into, rel_max_error, take,
};
use sciml_rs::neural_operators::{
    layers::{norm::NormKind, skip::SkipKind, spectral_convolution::SpectralInit},
    models::fno::{Activation, BlockMlpConfig, FNOConfig, PositionalEmbedding},
};

/// `FNO(n_modes=(4, 4, 4), 2 → 1, hidden 4, n_layers=2)` on (2, 2, 8, 6, 5).
const FNO3D: Case = Case {
    stem: "fno3d",
    data: 2,
    out: 1,
    hidden: 4,
    n_layers: 2,
    n_modes: &[4, 4, 4],
    max_n_modes: None,
    options: |c| c,
    output_shape: OutputShape::Own,
};
/// Instance norm, pre-activation, tanh; `n_modes=(6, 4)`, hidden 6, on (2, 1, 16, 12).
const FNO2D_INSTANCE_PRE: Case = Case {
    stem: "fno2d_instance_pre",
    hidden: 6,
    n_modes: &[6, 4],
    options: |c| {
        c.with_norm(Some(NormKind::Instance))
            .with_preactivation(Some(true))
            .with_activation(Some(Activation::Tanh))
    },
    ..FNO1D
};
/// Group norm, soft-gating FNO skip, linear channel-MLP skip of expansion 1, a one-layer
/// lifting, projection ratio 1.5, no grid, SiLU; `n_modes=(10,)`, 2 → 1, on (2, 2, 40).
const FNO1D_GROUP_SKIPS: Case = Case {
    stem: "fno1d_group_skips",
    data: 2,
    hidden: 6,
    n_modes: &[10],
    options: |c| {
        c.with_norm(Some(NormKind::Group))
            .with_fno_skip(Some(SkipKind::SoftGating))
            .with_channel_mlp(Some(
                BlockMlpConfig::new()
                    .with_expansion(1.0)
                    .with_skip(Some(SkipKind::Linear)),
            ))
            .with_lifting_channel_ratio(Some(0.0))
            .with_projection_channel_ratio(Some(1.5))
            .with_positional_embedding(Some(PositionalEmbedding::Disabled))
            .with_activation(Some(Activation::Silu))
    },
    ..FNO1D
};
/// Separable weights, `n_modes=(6, 6)` of `max_n_modes=(8, 8)`, hidden 6, on (2, 1, 16, 16).
const FNO2D_SEPARABLE: Case = Case {
    stem: "fno2d_separable",
    hidden: 6,
    n_modes: &[6, 6],
    max_n_modes: Some(&[8, 8]),
    options: |c| c.with_separable(Some(true)),
    ..FNO1D
};
/// An odd centred count, `n_modes=(7, 6)` (the corners' zero row), identity FNO skip, no
/// channel-MLP skip, the tanh stabiliser; hidden 6, on (2, 1, 16, 14).
const FNO2D_ODD_STABILIZER: Case = Case {
    stem: "fno2d_odd_stabilizer",
    hidden: 6,
    n_modes: &[7, 6],
    options: |c| {
        c.with_fno_skip(Some(SkipKind::Identity))
            .with_channel_mlp(Some(BlockMlpConfig::new().with_skip(None)))
            .with_tanh_stabilizer(Some(true))
    },
    ..FNO1D
};
/// No channel MLP, pre-activation, the tanh stabiliser, ReLU; `n_modes=(8,)`, hidden 6, on
/// (2, 1, 32).
const FNO1D_PRE_NO_MLP: Case = Case {
    stem: "fno1d_pre_no_mlp",
    hidden: 6,
    options: |c| {
        c.with_channel_mlp(None)
            .with_preactivation(Some(true))
            .with_tanh_stabilizer(Some(true))
            .with_activation(Some(Activation::Relu))
    },
    ..FNO1D
};

/// 2.0.0's defaults with `norm="batch_norm"` (eval: the running statistics, redrawn);
/// `n_modes=(6, 4)`, hidden 6, on (2, 1, 16, 12). Library CM1.5c.
const FNO2D_BATCH_NORM: Case = Case {
    stem: "fno2d_batch_norm",
    hidden: 6,
    n_modes: &[6, 4],
    options: |c| c.with_norm(Some(NormKind::Batch)),
    ..FNO1D
};
/// No FNO skip at all (2.0.0's `fno_skip=None`), batch norm, pre-activation; `n_modes=(8,)`,
/// hidden 6, on (2, 1, 32). Library CM1.5c.
const FNO1D_PRE_NO_SKIP: Case = Case {
    stem: "fno1d_pre_no_skip",
    hidden: 6,
    options: |c| {
        c.with_fno_skip(Some(SkipKind::Disabled))
            .with_norm(Some(NormKind::Batch))
            .with_preactivation(Some(true))
    },
    ..FNO1D
};

// Library CM1.5b: domain padding and resolution scaling (`generate.py`'s `SWEEPS`, f32).

/// Per layer, every axis scaled by `r`: 2.0.0's `resolution_scaling_factor` as a list of
/// scalars.
fn per_layer(factors: &[f64], d: usize) -> Vec<Vec<f64>> {
    factors.iter().map(|&r| vec![r; d]).collect()
}

/// `domain_padding=0.25`; `n_modes=(8,)`, hidden 6, on (2, 1, 40): 10 cells each side.
const FNO1D_PADDING: Case = Case {
    stem: "fno1d_padding",
    hidden: 6,
    options: |c| c.with_domain_padding(Some(vec![0.25])),
    ..FNO1D
};
/// `domain_padding=[0.2, 0.1]`; `n_modes=(6, 4)`, hidden 6, on (2, 1, 20, 18): 4 and 2.
const FNO2D_PADDING: Case = Case {
    stem: "fno2d_padding",
    hidden: 6,
    n_modes: &[6, 4],
    options: |c| c.with_domain_padding(Some(vec![0.2, 0.1])),
    ..FNO1D
};
/// `domain_padding=0.25` on FNO3D's shape (2, 2, 8, 6, 5): 2, 2 (1.5 rounded to even), 1.
const FNO3D_PADDING: Case = Case {
    stem: "fno3d_padding",
    options: |c| c.with_domain_padding(Some(vec![0.25; 3])),
    ..FNO3D
};
/// `resolution_scaling_factor=[1.5, 1, 0.5, 1]`; `n_modes=(8,)`, hidden 6, on (2, 1, 32):
/// 32 → 48 → 48 → 24 → 24, the skips resampled linearly.
const FNO1D_SCALING: Case = Case {
    stem: "fno1d_scaling",
    hidden: 6,
    options: |c| c.with_resolution_scaling_factor(Some(per_layer(&[1.5, 1.0, 0.5, 1.0], 1))),
    ..FNO1D
};
/// `resolution_scaling_factor=[[2, 1.5], [0.5, 1]]`, two layers; `n_modes=(6, 4)`, hidden 6,
/// on (2, 1, 12, 10): 24 × 15, then 12 × 15, the skips resampled bicubically.
const FNO2D_SCALING: Case = Case {
    stem: "fno2d_scaling",
    hidden: 6,
    n_layers: 2,
    n_modes: &[6, 4],
    options: |c| c.with_resolution_scaling_factor(Some(vec![vec![2.0, 1.5], vec![0.5, 1.0]])),
    ..FNO1D
};
/// `resolution_scaling_factor=[[2, 1, 1.5], [1, 0.5, 1]]` on FNO3D: 16 × 6 × 8 (7.5 rounded
/// to even), then 16 × 3 × 8, the skips resampled in Fourier space. Written by main with
/// `enforce_hermitian_symmetry=False`, 2.0.0's inverse and the crate's (library CM2.0c).
const FNO3D_SCALING: Case = Case {
    stem: "fno3d_scaling",
    options: |c| {
        c.with_resolution_scaling_factor(Some(vec![vec![2.0, 1.0, 1.5], vec![1.0, 0.5, 1.0]]))
    },
    ..FNO3D
};
/// [`FNO3D_SCALING`] at main's default, `enforce_hermitian_symmetry=True` (#702): the imaginary
/// part of the last stored bin is zeroed when the output's last extent is even. Resized 5 → 8
/// with the kept modes filling the axis, that bin is an ordinary one (library CM2.0c).
const FNO3D_SCALING_HERMITIAN: Case = Case {
    stem: "fno3d_scaling_hermitian",
    ..FNO3D_SCALING
};
/// `domain_padding=0.25`, `resolution_scaling_factor=2`, one layer (the only combination
/// 2.0.0 runs); hidden 6, `n_modes=(6, 4)`, on (2, 1, 12, 10): padded 18 × 14, scaled
/// 36 × 28, cropped by 6 and 4 per side to 24 × 20.
const FNO2D_PADDING_SCALING: Case = Case {
    stem: "fno2d_padding_scaling",
    hidden: 6,
    n_layers: 1,
    n_modes: &[6, 4],
    options: |c| {
        c.with_domain_padding(Some(vec![0.25; 2]))
            .with_resolution_scaling_factor(Some(per_layer(&[2.0], 2)))
    },
    ..FNO1D
};
/// `forward(x, output_shape=(20, 15))`, two layers; hidden 6, `n_modes=(6, 4)`, on
/// (2, 1, 12, 10).
const FNO2D_OUTPUT_SHAPE: Case = Case {
    stem: "fno2d_output_shape",
    hidden: 6,
    n_layers: 2,
    n_modes: &[6, 4],
    output_shape: OutputShape::Last(&[20, 15]),
    ..FNO1D
};

/// `forward(x, output_shape=[(16, 13), None, (20, 15)])`, three layers; hidden 6,
/// `n_modes=(6, 4)`, on (2, 1, 12, 10) (library CM1.9b3).
const FNO2D_LAYER_SHAPES: Case = Case {
    stem: "fno2d_layer_shapes",
    hidden: 6,
    n_layers: 3,
    n_modes: &[6, 4],
    output_shape: OutputShape::PerLayer(&[Some(&[16, 13]), None, Some(&[20, 15])]),
    ..FNO1D
};
/// `channel_mlp_dropout=0.5`, two layers; hidden 6, `n_modes=(6, 4)`, on (2, 1, 12, 10),
/// in evaluation (library CM1.9b3).
const FNO2D_DROPOUT: Case = Case {
    stem: "fno2d_dropout",
    hidden: 6,
    n_layers: 2,
    n_modes: &[6, 4],
    options: |c| with_dropout(c, 0.5),
    ..FNO1D
};

/// `c`'s channel MLPs with dropout `p`.
fn with_dropout(c: FNOConfig, p: f64) -> FNOConfig {
    let mlp = c.channel_mlp.clone().map(|m| m.with_dropout(Some(p)));
    c.with_channel_mlp(mlp)
}

// Library CM2.0d: main's (`a6648ee`) block options, which 2.0.0 lacks; two layers, f32.

/// `conv_bias_kernel=3`; `n_modes=(8,)`, hidden 6, on (2, 1, 32).
const FNO1D_CONV_BIAS_K3: Case = Case {
    stem: "fno1d_conv_bias_k3",
    hidden: 6,
    n_layers: 2,
    options: |c| c.with_conv_bias_kernel(Some(3)),
    ..FNO1D
};
/// `conv_bias_kernel=4` (even: one zero before each axis, two after), as
/// [`FNO1D_CONV_BIAS_K3`].
const FNO1D_CONV_BIAS_K4: Case = Case {
    stem: "fno1d_conv_bias_k4",
    options: |c| c.with_conv_bias_kernel(Some(4)),
    ..FNO1D_CONV_BIAS_K3
};
/// `conv_bias_kernel=4`; `n_modes=(6, 4)`, hidden 6, on (2, 1, 16, 12).
const FNO2D_CONV_BIAS_K4: Case = Case {
    stem: "fno2d_conv_bias_k4",
    n_modes: &[6, 4],
    ..FNO1D_CONV_BIAS_K4
};
/// `conv_bias_kernel=2` on FNO3D's shape.
const FNO3D_CONV_BIAS_K2: Case = Case {
    stem: "fno3d_conv_bias_k2",
    options: |c| c.with_conv_bias_kernel(Some(2)),
    ..FNO3D
};
/// `conv_bias_kernel=3` on FNO3D's shape.
const FNO3D_CONV_BIAS_K3: Case = Case {
    stem: "fno3d_conv_bias_k3",
    options: |c| c.with_conv_bias_kernel(Some(3)),
    ..FNO3D
};
/// `norm="group_norm"`, `norm_groups=3` (two channels each); `n_modes=(6, 4)`, hidden 6, on
/// (2, 1, 16, 12).
const FNO2D_NORM_GROUPS: Case = Case {
    stem: "fno2d_norm_groups",
    hidden: 6,
    n_layers: 2,
    n_modes: &[6, 4],
    options: |c| c.with_norm(Some(NormKind::Group)).with_norm_groups(Some(3)),
    ..FNO1D
};

#[test]
fn fno1d_conv_bias_k3_matches_main() {
    check::<3>(&FNO1D_CONV_BIAS_K3, F32, &Device::default());
}

#[test]
fn fno1d_conv_bias_k4_matches_main() {
    check::<3>(&FNO1D_CONV_BIAS_K4, F32, &Device::default());
}

#[test]
fn fno2d_conv_bias_k4_matches_main() {
    check::<4>(&FNO2D_CONV_BIAS_K4, F32, &Device::default());
}

#[test]
fn fno3d_conv_bias_k2_matches_main() {
    check::<5>(&FNO3D_CONV_BIAS_K2, F32, &Device::default());
}

#[test]
fn fno3d_conv_bias_k3_matches_main() {
    check::<5>(&FNO3D_CONV_BIAS_K3, F32, &Device::default());
}

#[test]
fn fno2d_norm_groups_matches_main() {
    check::<4>(&FNO2D_NORM_GROUPS, F32, &Device::default());
}

/// The groups are not passing vacuously: the fixture with one group breaks the f32 bound.
#[test]
fn norm_groups_left_off_fail_parity() {
    let case = Case {
        options: |c| c.with_norm(Some(NormKind::Group)),
        ..FNO2D_NORM_GROUPS
    };
    let (y, mut fixture) = load::<4>(&case, F32, &Device::default()).run();
    let err = rel_max_error(y, &fixture.output());
    assert!(err > D3_F32, "the groups went unnoticed: {err:.3e}");
}

#[test]
fn fno1d_padding_matches_2_0_0() {
    check::<3>(&FNO1D_PADDING, F32, &Device::default());
}

#[test]
fn fno2d_padding_matches_2_0_0() {
    check::<4>(&FNO2D_PADDING, F32, &Device::default());
}

#[test]
fn fno3d_padding_matches_2_0_0() {
    check::<5>(&FNO3D_PADDING, F32, &Device::default());
}

#[test]
fn fno1d_scaling_matches_2_0_0() {
    check::<3>(&FNO1D_SCALING, F32, &Device::default());
}

#[test]
fn fno2d_scaling_matches_2_0_0() {
    check::<4>(&FNO2D_SCALING, F32, &Device::default());
}

#[test]
fn fno3d_scaling_matches_2_0_0() {
    check::<5>(&FNO3D_SCALING, F32, &Device::default());
}

/// The crate keeps 2.0.0's inverse (CM2.0a question 6 (b)), so on a resized output whose kept
/// modes fill the last axis it differs from main's default: the size of that difference, the
/// feature matrix's, between D3 and 1e-2.
#[test]
fn fno3d_scaling_at_mains_default_is_a_known_difference() {
    let (y, mut fixture) = load::<5>(&FNO3D_SCALING_HERMITIAN, F32, &Device::default()).run();
    let err = rel_max_error(y, &fixture.output());
    println!("fno3d_scaling_hermitian_f32: relative max error {err:.3e}");
    assert!(
        err > D3_F32 && err < 1e-2,
        "not the recorded 5.6e-3: {err:.3e}"
    );
}

#[test]
fn fno2d_padding_scaling_matches_2_0_0() {
    check::<4>(&FNO2D_PADDING_SCALING, F32, &Device::default());
}

#[test]
fn fno2d_output_shape_matches_2_0_0() {
    check::<4>(&FNO2D_OUTPUT_SHAPE, F32, &Device::default());
}

#[test]
fn fno2d_layer_shapes_matches_2_0_0() {
    check::<4>(&FNO2D_LAYER_SHAPES, F32, &Device::default());
}

/// The per-layer list's edge cases on the `fno2d_layer_shapes` model: all `None` is
/// `forward`, and `[None, None, Some(s)]` is `forward_with_output_shape(s)`, bit for bit.
#[test]
fn layer_shapes_reduce_to_the_other_forwards() {
    let device = Device::default();
    let (_, mut fixture, fno) = load::<4>(&FNO2D_LAYER_SHAPES, F32, &device).run_with_model();
    let x = to_channels_last(fixture.input::<4>(&device));
    assert_eq!(
        bits(fno.forward_with_layer_output_shapes(x.clone(), &[None; 3])),
        bits(fno.forward(x.clone()))
    );
    assert_eq!(
        bits(fno.forward_with_layer_output_shapes(x.clone(), &[None, None, Some(&[20, 15])])),
        bits(fno.forward_with_output_shape(x, &[20, 15]))
    );
}

#[test]
#[should_panic(expected = "one output shape per layer")]
fn layer_shapes_of_the_wrong_length_panic() {
    let device = Device::default();
    let (_, mut fixture, fno) = load::<4>(&FNO2D_LAYER_SHAPES, F32, &device).run_with_model();
    let x = to_channels_last(fixture.input::<4>(&device));
    fno.forward_with_layer_output_shapes(x, &[None, Some(&[20, 15])]);
}

/// Dropout is off in evaluation: 2.0.0's eval output, on the plain device.
#[test]
fn fno2d_dropout_matches_2_0_0() {
    check::<4>(&FNO2D_DROPOUT, F32, &Device::default());
}

/// The dropout fixture is not passing vacuously: on the autodiff device (training) the
/// masks break the f32 bound.
#[test]
fn dropout_is_on_in_training() {
    let (y, mut fixture) = load::<4>(&FNO2D_DROPOUT, F32, &Device::default().autodiff()).run();
    let err = rel_max_error(y, &fixture.output());
    assert!(err > D3_F32, "training forward within D3: {err:.3e}");
}

/// `Some(0.0)` is `None` (no dropout), bit for bit, in training: `fno2d` with and without
/// it on the autodiff device. That the default path itself is unchanged is
/// `fno_bit_identity`'s (its `neuralop_epoch` trains the block MLPs on autodiff).
#[test]
fn dropout_zero_is_bit_identical_in_training() {
    let device = Device::default().autodiff();
    let zero = Case {
        options: |c| with_dropout(c, 0.0),
        ..FNO2D
    };
    let bytes = |case: &Case| bits(load::<4>(case, F32, &device).run().0);
    assert_eq!(bytes(&zero), bytes(&FNO2D));
}

/// `y`'s f32 values as bits, for bit-for-bit comparisons.
fn bits(y: Tensor<4>) -> Vec<u32> {
    let v = y.into_data().try_to_vec::<f32>().unwrap();
    v.iter().map(|x| x.to_bits()).collect()
}

/// The padding is not passing vacuously: the padded fixture without its padding breaks the
/// f32 bound.
#[test]
fn padding_left_off_fails_parity() {
    let case = Case {
        options: |c| c,
        ..FNO2D_PADDING
    };
    let (y, mut fixture) = load::<4>(&case, F32, &Device::default()).run();
    let err = rel_max_error(y, &fixture.output());
    assert!(err > D3_F32, "the padding went unnoticed: {err:.3e}");
}

#[test]
fn fno1d_matches_2_0_0() {
    check::<3>(&FNO1D, F32, &Device::default());
}

#[test]
fn fno2d_matches_2_0_0() {
    check::<4>(&FNO2D, F32, &Device::default());
}

/// Main's default `FNO`, the `with_neuralop_defaults` preset, on odd extents (2, 1, 23, 21):
/// the preset already gives main's output where main dropped 2.0.0's shift (#688; library
/// CM2.0c).
#[test]
fn fno2d_odd_extent_matches_main() {
    let case = Case {
        stem: "fno2d_odd_extent",
        ..FNO2D
    };
    check::<4>(&case, F32, &Device::default());
}

#[test]
fn fno3d_matches_2_0_0() {
    check::<5>(&FNO3D, F32, &Device::default());
}

#[test]
fn fno2d_instance_pre_matches_2_0_0() {
    check::<4>(&FNO2D_INSTANCE_PRE, F32, &Device::default());
}

#[test]
fn fno1d_group_skips_matches_2_0_0() {
    check::<3>(&FNO1D_GROUP_SKIPS, F32, &Device::default());
}

#[test]
fn fno2d_separable_matches_2_0_0() {
    check::<4>(&FNO2D_SEPARABLE, F32, &Device::default());
}

#[test]
fn fno2d_odd_stabilizer_matches_2_0_0() {
    check::<4>(&FNO2D_ODD_STABILIZER, F32, &Device::default());
}

#[test]
fn fno1d_pre_no_mlp_matches_2_0_0() {
    check::<3>(&FNO1D_PRE_NO_MLP, F32, &Device::default());
}

#[test]
fn fno2d_batch_norm_matches_2_0_0() {
    check::<4>(&FNO2D_BATCH_NORM, F32, &Device::default());
}

#[test]
fn fno1d_pre_no_skip_matches_2_0_0() {
    check::<3>(&FNO1D_PRE_NO_SKIP, F32, &Device::default());
}

/// The batch norm's running statistics are loaded and used: the first two norms' running
/// variances loaded into each other's places break the f32 bound.
#[test]
fn swapped_batch_statistics_fail_parity() {
    let mut loading = load::<4>(&FNO2D_BATCH_NORM, F32, &Device::default());
    swap_targets(
        &mut loading.map,
        "norms.0.Batch.running_var",
        "norms.1.Batch.running_var",
    );
    let (y, mut fixture) = loading.run();
    let err = rel_max_error(y, &fixture.output());
    assert!(err > D3_F32, "swapped statistics went unnoticed: {err:.3e}");
}

/// The map is not passing vacuously: layer 0's two corners loaded into each other's places
/// (the same shape) break the f32 bound.
#[test]
fn swapped_corners_fail_parity() {
    let mut loading = load::<4>(&FNO2D, F32, &Device::default());
    swap_targets(
        &mut loading.map,
        "conv.0.weights_re.0",
        "conv.0.weights_re.1",
    );
    swap_targets(
        &mut loading.map,
        "conv.0.weights_im.0",
        "conv.0.weights_im.1",
    );
    let (y, mut fixture) = loading.run();
    let err = rel_max_error(y, &fixture.output());
    assert!(err > D3_F32, "swapped corners went unnoticed: {err:.3e}");
}

/// The preset `FNOConfig::with_neuralop_defaults` is the test helpers' defaults (the block's,
/// the lifting's, the bias), which `parity_fno_blocks` and `parity_embeddings` still use, and
/// 2.0.0's spectral initialisation (library CM1.8c).
#[test]
fn neuralop_preset_is_the_helpers_defaults() {
    let c = FNOConfig::new(vec![4, 4], 1, 1);
    let helpers = lift_defaults(block_defaults(c.clone()))
        .with_conv_bias(Some(true))
        .with_spectral_init(Some(SpectralInit::NeuralopAuto));
    assert_eq!(c.with_neuralop_defaults().to_string(), helpers.to_string());
}

// Library CM1.8a: arm A's 2.0.0 side (`generate.py`'s `CrateFNO`) is the crate's default FNO.

/// `generate.py`'s `CrateFNO` names to the crate's default `FNO<4>` paths, `n_layers` layers:
/// the legacy layer's corners in the crate's order (2D), the 1×1 skips `ws` as `w`.
fn crate_fno_map(n_layers: usize) -> Vec<MapEntry> {
    let mut m = Vec::new();
    for fc in ["fc0", "fc1", "fc2"] {
        m.push((
            leak(format!("{fc}.weight")),
            leak(format!("{fc}.weight")),
            Take::Transposed,
        ));
        m.push((
            leak(format!("{fc}.bias")),
            leak(format!("{fc}.bias")),
            Take::Whole,
        ));
    }
    for l in 0..n_layers {
        for c in 0..2 {
            let from = leak(format!("convs.{l}.weight.{c}.tensor"));
            m.push((from, leak(format!("conv.{l}.weights_re.{c}")), Take::Re));
            m.push((from, leak(format!("conv.{l}.weights_im.{c}")), Take::Im));
        }
        for p in ["weight", "bias"] {
            m.push((
                leak(format!("ws.{l}.{p}")),
                leak(format!("w.{l}.{p}")),
                Take::Whole,
            ));
        }
    }
    m
}

/// `fno2d_crate_f32` loaded through `map` into the crate's default FNO of its configuration
/// (modes [4, 4], 1 → 1, hidden 8, 2 layers): its output, channels first, and the fixture.
fn crate_fno_output(map: &[MapEntry]) -> (Tensor<4>, Fixture) {
    let device = Device::default();
    let mut fixture = Fixture::open_as("fno2d_crate", F32);
    let mut model = FNOConfig::new(vec![4, 4], 1, 1)
        .with_hidden_channels(8)
        .with_n_layers(2)
        .init::<4>(&device);
    load_into(&mut model, &mut fixture, map, &[]);
    let x = to_channels_last(fixture.input::<4>(&device));
    (to_channels_first(model.forward(x)), fixture)
}

/// Arm A of CM1.8 trains the crate's FNO in 2.0.0 as `CrateFNO`: the two agree within D3.
#[test]
fn fno2d_crate_matches_crate_fno() {
    let (y, mut fixture) = crate_fno_output(&crate_fno_map(2));
    check_d3(y, &mut fixture);
}

/// The control: layer 0's corners loaded into each other's places break the f32 bound.
#[test]
fn fno2d_crate_swapped_corners_fail_parity() {
    let mut map = crate_fno_map(2);
    swap_targets(&mut map, "conv.0.weights_re.0", "conv.0.weights_re.1");
    swap_targets(&mut map, "conv.0.weights_im.0", "conv.0.weights_im.1");
    let (y, mut fixture) = crate_fno_output(&map);
    let err = rel_max_error(y, &fixture.output());
    assert!(err > D3_F32, "swapped corners went unnoticed: {err:.3e}");
}

/// Loads the parameters bound for `a` and `b` into each other's places.
fn swap_targets(map: &mut [MapEntry], a: &'static str, b: &'static str) {
    for (_, to, _) in map.iter_mut() {
        *to = match *to {
            t if t == a => b,
            t if t == b => a,
            other => other,
        };
    }
}

// The harness's own checks (CM0.5, ported from the retired `Fno1dRef` in CM1.5f).

/// The harness can fail: one converted weight moved by 1e-3 (layer 0's bias) breaks the
/// f32 bound.
#[test]
fn perturbed_weight_fails_parity() {
    let mut loading = load::<3>(&FNO1D, F32, &Device::default());
    let bias = loading
        .converted
        .iter_mut()
        .find(|c| c.from == "fno_blocks.convs.0.bias")
        .expect("layer 0's bias is converted");
    bias.parts[0].1 += 1e-3;
    let (y, mut fixture) = loading.run();
    let err = rel_max_error(y, &fixture.output());
    assert!(err > D3_F32, "a 1e-3 shift went unnoticed: {err:.3e}");
}

#[test]
#[should_panic(expected = "parameters the map leaves out")]
fn load_rejects_an_unmapped_fixture_parameter() {
    let mut loading = load::<3>(&FNO1D, F32, &Device::default());
    loading.map.remove(0);
    loading.run();
}

#[test]
#[should_panic(expected = "map paths not in the module")]
fn load_rejects_a_path_the_module_lacks() {
    let mut loading = load::<3>(&FNO1D, F32, &Device::default());
    loading.map[0].1 = "nowhere.weight";
    loading.run();
}

#[test]
#[should_panic(expected = "once each Re and Im")]
fn load_rejects_half_a_complex_parameter() {
    let mut loading = load::<3>(&FNO1D, F32, &Device::default());
    loading.map.retain(|e| e.1 != "conv.0.weights_im.0");
    loading.run();
}

/// A map entry still naming the 2.0.0 parameter a conversion replaced is refused by name,
/// not read from the file behind the conversion's back (the target, layer 0's bias, is any
/// path the module has).
#[test]
#[should_panic(expected = "map names that are not fixture parameters")]
fn load_rejects_a_converted_away_parameter() {
    let mut loading = load::<3>(&FNO1D, F32, &Device::default());
    loading.map.push((
        "fno_blocks.convs.0.weight.tensor",
        "conv_biases.0",
        Take::Whole,
    ));
    loading.run();
}

#[test]
#[should_panic(expected = "no parameter `missing` to convert")]
fn load_rejects_a_conversion_of_a_missing_parameter() {
    let mut loading = load::<3>(&FNO1D, F32, &Device::default());
    loading.converted[0].from = "missing".into();
    loading.run();
}

/// A conversion part may not take the name of a parameter still in the fixture: the
/// converted array would silently win over it.
#[test]
#[should_panic(expected = "shadows a parameter")]
fn load_rejects_a_conversion_part_shadowing_a_parameter() {
    let mut loading = load::<3>(&FNO1D, F32, &Device::default());
    let bias = &mut loading.converted[1];
    assert_eq!(bias.from, "fno_blocks.convs.0.bias");
    bias.parts[0].0 = "fno_blocks.convs.1.bias".into();
    loading.run();
}

#[test]
fn take_splits_the_trailing_complex_axis() {
    // [[1+2i, 3+4i]] stored as shape (1, 2, 2).
    let a = ArrayD::from_shape_vec(IxDyn(&[1, 2, 2]), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(
        take(a.clone(), Take::Re).into_raw_vec_and_offset().0,
        [1.0, 3.0]
    );
    assert_eq!(
        take(a.clone(), Take::Im).into_raw_vec_and_offset().0,
        [2.0, 4.0]
    );
    assert_eq!(take(a.clone(), Take::Whole), a);
}

#[test]
fn rel_max_error_is_relative_to_the_reference_scale() {
    let expected = ArrayD::from_shape_vec(IxDyn(&[1, 1, 3]), vec![2.0, -4.0, 0.0]).unwrap();
    let actual = Tensor::<3>::from_data([[[2.0_f32, -4.5, 0.25]]], &Device::default());
    // max |a − e| = 0.5, max |e| = 4.
    assert!((rel_max_error(actual, &expected) - 0.125).abs() < 1e-7);
}

#[test]
#[should_panic(expected = "the output has a non-finite value")]
fn rel_max_error_rejects_nan() {
    let expected = ArrayD::from_shape_vec(IxDyn(&[1, 1, 2]), vec![1.0, 2.0]).unwrap();
    let actual = Tensor::<3>::from_data([[[1.0_f32, f32::NAN]]], &Device::default());
    rel_max_error(actual, &expected);
}
