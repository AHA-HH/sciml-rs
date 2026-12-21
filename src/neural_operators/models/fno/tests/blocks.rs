//! The block options (library CM1.3b): what they build, and AdaIN's embedding. Parity with
//! 2.0.0's `FNOBlocks` is `tests/parity_fno_blocks.rs`.

use super::*;
use crate::neural_operators::layers::{
    norm::{Norm, NormKind},
    resample::resample_separable,
    skip::Skip,
};

fn config() -> FNOConfig {
    FNOConfig::new(vec![2, 2], 1, 1)
        .with_hidden_channels(6)
        .with_n_layers(3)
}

/// With every option absent, no block parameters beyond today's `conv` and `w`.
#[test]
fn absent_options_build_today_s_block() {
    let fno: FNO<4> = config().init(&Device::default());
    assert_eq!((fno.conv.len(), fno.w.len()), (3, 3));
    assert!(fno.fno_skips.is_empty() && fno.channel_mlp.is_empty());
    assert!(fno.channel_mlp_skips.is_empty() && fno.norms.is_empty());
    assert_eq!(fno.activation, Activation::Relu);
    assert!(!fno.preactivation && !fno.repeat_activation);
}

#[test]
fn options_build_2_0_0_s_layers() {
    let fno: FNO<4> = config()
        .with_fno_skip(Some(SkipKind::Linear))
        .with_channel_mlp(Some(BlockMlpConfig::new()))
        .with_norm(Some(NormKind::Group))
        .init(&Device::default());
    assert!(fno.w.is_empty());
    assert_eq!(fno.fno_skips.len(), 3);
    assert_eq!(fno.channel_mlp_skips.len(), 3);
    assert_eq!(fno.norms.len(), 6);
    // Hidden width round(6 · 0.5) = 3, as 2.0.0's `round(out_channels * expansion)`:
    // 6 → 3 → 6 with biases is 6·3 + 3 + 3·6 + 6 = 45 parameters.
    for mlp in &fno.channel_mlp {
        assert_eq!(mlp.num_params(), 45);
    }
}

/// 2.0.0's `fno_skip=None` (library CM1.5c): neither `w` nor a configured skip, and the
/// forward runs; with a channel MLP the activation still repeats, as 2.0.0's.
#[test]
fn disabled_fno_skip_builds_none() {
    let device = Device::default();
    let fno: FNO<4> = config()
        .with_fno_skip(Some(SkipKind::Disabled))
        .with_norm(Some(NormKind::Batch))
        .init(&device);
    assert!(fno.w.is_empty() && fno.fno_skips.is_empty());
    assert!(fno.repeat_activation);
    let y = fno.forward(Tensor::<4>::random(
        [2, 8, 8, 1],
        Distribution::Default,
        &device,
    ));
    assert_eq!(y.dims(), [2, 8, 8, 1]);
}

fn ada_in_fno() -> FNO<4> {
    config()
        .with_norm(Some(NormKind::AdaIn { embed_dim: 2 }))
        .init(&Device::default())
}

#[test]
fn ada_in_conditions_on_the_embedding() {
    let device = Device::default();
    let fno = ada_in_fno();
    let x = Tensor::<4>::random([2, 8, 8, 1], Distribution::Default, &device);
    let y =
        |e: [f32; 2]| fno.forward_with_embedding(x.clone(), Some(Tensor::from_data(e, &device)));
    let (a, b) = (y([1.0, -1.0]), y([0.5, 2.0]));
    assert_eq!(a.dims(), [2, 8, 8, 1]);
    assert_ne!(
        a.into_data(),
        b.into_data(),
        "the output must depend on the embedding"
    );
}

#[test]
#[should_panic(expected = "an AdaIN norm needs an embedding")]
fn ada_in_forward_needs_an_embedding() {
    let x = Tensor::<4>::zeros([1, 8, 8, 1], &Device::default());
    ada_in_fno().forward(x);
}

/// Python's `round` takes a tie to the even neighbour: width 5 at expansion 0.5 has 2 hidden
/// channels in 2.0.0, not 3. 5 → 2 → 5 with biases is 5·2 + 2 + 2·5 + 5 = 27 parameters.
#[test]
fn mlp_width_rounds_half_to_even() {
    let fno: FNO<4> = config()
        .with_hidden_channels(5)
        .with_channel_mlp(Some(BlockMlpConfig::new()))
        .init(&Device::default());
    assert_eq!(fno.channel_mlp[0].num_params(), 27);
}

/// Without a 2.0.0 block option the activation is applied once (the original block, CO1.1's
/// GELU included); for ReLU a second application would change nothing, bit for bit.
#[test]
fn skipped_relu_repeat_is_relu_twice() {
    let device = Device::default();
    let fno: FNO<4> = config().init(&device);
    assert!(!fno.repeat_activation);
    let x = Tensor::<4>::random([2, 6, 8, 8], Distribution::Default, &device);
    let once = fno.fourier_layers(x.clone(), None);
    let mut twice = fno.clone();
    twice.repeat_activation = true;
    assert_eq!(once.into_data(), twice.fourier_layers(x, None).into_data());
}

// Main's block options (library CM2.0d); parity is `tests/parity_fno.rs`.

/// A kernel of 1 is the pointwise linear skip, a larger one a convolution of that kernel.
#[test]
fn conv_bias_kernel_builds_the_linear_skip() {
    let device = Device::default();
    let build = |k| -> FNO<4> {
        config()
            .with_fno_skip(Some(SkipKind::Linear))
            .with_conv_bias_kernel(k)
            .init(&device)
    };
    for k in [None, Some(1)] {
        let fno = build(k);
        assert!(fno.fno_skips.iter().all(|s| matches!(s, Skip::Linear(_))));
    }
    let fno = build(Some(4));
    assert_eq!(fno.fno_skips.len(), 3);
    for skip in &fno.fno_skips {
        let Skip::Local(weight) = skip else {
            panic!("not a local skip: {skip:?}")
        };
        assert_eq!(weight.dims(), [6, 6, 4, 4]);
    }
}

#[test]
#[should_panic(expected = "a local skip's kernel must be at least 1")]
fn conv_bias_kernel_of_0_panics() {
    let _: FNO<4> = config()
        .with_fno_skip(Some(SkipKind::Linear))
        .with_conv_bias_kernel(Some(0))
        .init(&Device::default());
}

#[test]
#[should_panic(expected = "conv_bias_kernel needs fno_skip = Some(Linear)")]
fn conv_bias_kernel_with_another_skip_panics() {
    let _: FNO<4> = config()
        .with_fno_skip(Some(SkipKind::SoftGating))
        .with_conv_bias_kernel(Some(3))
        .init(&Device::default());
}

/// The crate's own skip (`fno_skip` unset, a 1×1 convolution with bias) takes no kernel.
#[test]
#[should_panic(expected = "conv_bias_kernel needs fno_skip = Some(Linear)")]
fn conv_bias_kernel_without_a_skip_panics() {
    let _: FNO<4> = config()
        .with_conv_bias_kernel(Some(3))
        .init(&Device::default());
}

#[test]
fn norm_groups_builds_every_norm() {
    let fno: FNO<4> = config()
        .with_norm(Some(NormKind::Group))
        .with_norm_groups(Some(3))
        .init(&Device::default());
    assert_eq!(fno.norms.len(), 6);
    for norm in &fno.norms {
        let Norm::Group(norm) = norm else {
            panic!("not a group norm")
        };
        assert_eq!((norm.num_groups, norm.num_channels), (3, 6));
    }
}

#[test]
#[should_panic(expected = "norm_groups needs a group norm, not Instance")]
fn norm_groups_with_another_norm_panics() {
    let _: FNO<4> = config()
        .with_norm(Some(NormKind::Instance))
        .with_norm_groups(Some(3))
        .init(&Device::default());
}

#[test]
#[should_panic(expected = "norm_groups needs a group norm, not None")]
fn norm_groups_without_a_norm_panics() {
    let _: FNO<4> = config().with_norm_groups(Some(3)).init(&Device::default());
}

/// With no option set, a block that changes the width and the resolution is its convolution
/// plus its biased pointwise skip resampled by `resample_separable` (library CM2.2f), with no
/// activation after (library CM2.2b).
#[test]
fn the_original_block_with_different_widths_is_conv_plus_skip() {
    let device = Device::default();
    let block: FNOBlock<4> = config().init_block(3, 5, &device);
    let x = Tensor::<4>::random([2, 3, 8, 6], Distribution::Default, &device);
    let Some(Skip::Linear(w)) = &block.fno_skip else {
        panic!("not a linear skip")
    };
    assert!(w.bias.is_some());
    let out = [4, 9];
    let expected =
        block.conv.forward_to(x.clone(), &out) + resample_separable(conv1x1(w, x.clone()), &out);
    let y = block.forward_to(x, &out);
    assert_eq!(y.dims(), [2, 5, 4, 9]);
    assert_eq!(bits(y), bits(expected));
}

/// A pre-activation block's first norm takes the input's width (main's takes the output's, and
/// fails: library CM2.2b).
#[test]
fn a_pre_activation_block_norms_its_input_s_width() {
    let device = Device::default();
    let block: FNOBlock<4> = config()
        .with_preactivation(Some(true))
        .with_norm(Some(NormKind::Group))
        .with_norm_groups(Some(3))
        .init_block(3, 6, &device);
    let x = Tensor::<4>::random([2, 3, 8, 6], Distribution::Default, &device);
    assert_eq!(block.forward_to(x, &[8, 6]).dims(), [2, 6, 8, 6]);
}

#[test]
#[should_panic(expected = "a separable convolution keeps the width")]
fn a_separable_block_with_different_widths_panics() {
    let _: FNOBlock<4> = config()
        .with_separable(Some(true))
        .init_block(3, 5, &Device::default());
}

/// `init_block` runs `init`'s checks: the convolution's builder would take this pair.
#[test]
#[should_panic(expected = "a factorised separable weight is not supported")]
fn init_block_validates_the_options() {
    let _: FNOBlock<4> = config()
        .with_separable(Some(true))
        .with_factorization(Some(Factorization::Tucker))
        .init_block(4, 4, &Device::default());
}

/// `forward_to` has no embedding to give it (library CM2.2b).
#[test]
#[should_panic(expected = "a block of its own takes no AdaIN embedding")]
fn an_ada_in_block_panics() {
    let _: FNOBlock<4> = config()
        .with_norm(Some(NormKind::AdaIn { embed_dim: 2 }))
        .init_block(4, 4, &Device::default());
}
