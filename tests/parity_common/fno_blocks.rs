//! Library CM1.3b: 2.0.0's `FNOBlocks` against the FNO's Fourier layers built from the
//! block options (`FNO::fourier_layers`), on the `fno_blocks_*` fixtures of
//! `tools/parity/generate.py`. 2.0.0's block runs the legacy corner-layout convolution without
//! its bias there (the crate's `SpectralConv` has none). The fixtures hold no lifting or
//! projection, so only the FNO's block parameters are loaded and checked complete. Since library
//! CM2.2b also one block of its own, `FNOBlock`, on the `fno_block_widths_*` fixtures, with main's
//! centred convolution and its bias.

use burn::{module::Param, prelude::*, store::PathFilter};
use sciml_rs::neural_operators::{
    layers::{norm::NormKind, skip::SkipKind, spectral_convolution::Factorization},
    models::fno::{Activation, BlockMlpConfig, FNO, FNOConfig},
};

use crate::{
    fno,
    fno_map::{block_defaults as defaults, block_parts, leak},
    parity_common::{Fixture, MapEntry, Precision, Take, check_d3, load_into, load_into_part},
};

/// The FNO and, for AdaIN, the fixture's embedding as a test-only parameter.
#[derive(Module, Debug)]
pub struct Blocks<const R: usize> {
    pub fno: FNO<R>,
    pub embedding: Option<Param<Tensor<1>>>,
}

/// A fixture's configuration, as `generate.py`'s `CONFIGS`.
pub struct Case {
    /// The fixture's name without `_f32`.
    pub stem: &'static str,
    /// Channels in and out of every layer (2.0.0's `in_channels = out_channels`).
    pub channels: usize,
    pub n_layers: usize,
    /// 2.0.0's `n_modes`; the crate keeps half per axis (CM1.1).
    pub n_modes: &'static [usize],
    /// The block options on top of `FNOConfig`'s; the map follows them.
    pub options: fn(FNOConfig) -> FNOConfig,
}

fn pre(c: FNOConfig) -> FNOConfig {
    c.with_preactivation(Some(true))
}

fn instance(c: FNOConfig) -> FNOConfig {
    defaults(c).with_norm(Some(NormKind::Instance))
}

fn ada_in(c: FNOConfig) -> FNOConfig {
    defaults(c).with_norm(Some(NormKind::AdaIn { embed_dim: 2 }))
}

pub const POST_1D: Case = Case {
    stem: "fno_blocks_post1d",
    channels: 4,
    n_layers: 2,
    n_modes: &[8],
    options: defaults,
};
pub const PRE_1D: Case = Case {
    stem: "fno_blocks_pre1d",
    options: |c| pre(defaults(c)),
    ..POST_1D
};
pub const INSTANCE_POST_2D: Case = Case {
    stem: "fno_blocks_instance_post2d",
    channels: 4,
    n_layers: 2,
    n_modes: &[6, 4],
    options: instance,
};
pub const INSTANCE_PRE_2D: Case = Case {
    stem: "fno_blocks_instance_pre2d",
    options: |c| pre(instance(c)),
    ..INSTANCE_POST_2D
};
pub const GROUP_POST_3D: Case = Case {
    stem: "fno_blocks_group_post3d",
    channels: 4,
    n_layers: 2,
    n_modes: &[4, 4, 4],
    options: |c| {
        defaults(c)
            .with_norm(Some(NormKind::Group))
            .with_fno_skip(Some(SkipKind::SoftGating))
            .with_channel_mlp(Some(
                BlockMlpConfig::new()
                    .with_expansion(1.0)
                    .with_skip(Some(SkipKind::Linear)),
            ))
    },
};
pub const GROUP_PRE_3D: Case = Case {
    stem: "fno_blocks_group_pre3d",
    options: |c| {
        pre(defaults(c))
            .with_norm(Some(NormKind::Group))
            .with_fno_skip(Some(SkipKind::Identity))
            .with_channel_mlp(Some(
                BlockMlpConfig::new().with_skip(Some(SkipKind::Identity)),
            ))
    },
    ..GROUP_POST_3D
};
pub const ADA_IN_POST_2D: Case = Case {
    stem: "fno_blocks_ada_in_post2d",
    channels: 2,
    n_layers: 1,
    n_modes: &[6, 4],
    options: ada_in,
};
pub const ADA_IN_PRE_2D: Case = Case {
    stem: "fno_blocks_ada_in_pre2d",
    options: |c| pre(ada_in(c)),
    ..ADA_IN_POST_2D
};
/// No channel MLP, no norm, tanh: 2.0.0 applies the activation twice per layer.
pub const PLAIN_1D: Case = Case {
    stem: "fno_blocks_plain1d",
    options: |c| {
        c.with_activation(Some(Activation::Tanh))
            .with_fno_skip(Some(SkipKind::SoftGating))
    },
    ..POST_1D
};

/// The crate's corner of 2.0.0's legacy weight `i`: 2.0.0 runs its `2^(D-1)` corners in
/// `itertools.product` order, axis 0 most significant; the crate has axis `j` in bit `j`
/// (CONVENTIONS §5), so the bits reverse.
fn corner(i: usize, d: usize) -> usize {
    (0..d - 1).fold(0, |c, j| c | ((i >> (d - 2 - j)) & 1) << j)
}

/// The map, for the block `options` build, from 2.0.0's `FNOBlocksRun` names to the
/// `Blocks` paths: the legacy convolution's corners, then the shared block parts.
fn map(d: usize, options: &FNOConfig) -> Vec<MapEntry> {
    let mut m = Vec::new();
    for l in 0..options.n_layers {
        for i in 0..1 << (d - 1) {
            let from = leak(format!("fno_blocks.convs.{l}.weight.{i}.tensor"));
            let c = corner(i, d);
            m.push((from, leak(format!("fno.conv.{l}.weights_re.{c}")), Take::Re));
            m.push((from, leak(format!("fno.conv.{l}.weights_im.{c}")), Take::Im));
        }
    }
    m.extend(block_parts(options, "fno."));
    if embed_dim(options).is_some() {
        m.push(("embedding", "embedding", Take::Whole));
    }
    m
}

/// AdaIN's embedding length, when the norm is AdaIN.
fn embed_dim(options: &FNOConfig) -> Option<usize> {
    match options.norm {
        Some(NormKind::AdaIn { embed_dim }) => Some(embed_dim),
        _ => None,
    }
}

/// Runs `case`'s f32 fixture through the FNO's Fourier layers and returns the relative max
/// error, asserted within D3 and printed for the record.
///
/// # Panics
/// If the load is incomplete or the error exceeds D3.
pub fn check<const R: usize>(case: &Case, device: &Device) -> f64 {
    let d = R - 2;
    let modes: Vec<usize> = case.n_modes.iter().map(|m| m / 2).collect();
    let config = (case.options)(
        FNOConfig::new(modes, 1, 1)
            .with_hidden_channels(case.channels)
            .with_n_layers(case.n_layers),
    );
    let mut blocks = Blocks::<R> {
        fno: config.init(device),
        embedding: embed_dim(&config).map(|e| Param::from_tensor(Tensor::zeros([e], device))),
    };
    let mut fixture = Fixture::open_as(case.stem, Precision::F32);
    // Every block path; the lifting `fc0` and projection `fc1`, `fc2` are not in the fixture.
    let filter = PathFilter::new()
        .with_regex(r"^(embedding|fno\.(conv|w|fno_skips|channel_mlp|channel_mlp_skips|norms)\.)");
    load_into_part(
        &mut blocks,
        &mut fixture,
        &map(d, &config),
        &[],
        Some(filter),
    );
    let embedding = blocks.embedding.as_ref().map(Param::val);
    let out = blocks
        .fno
        .fourier_layers(fixture.input::<R>(device), embedding);
    check_d3(out, &mut fixture)
}

/// A fixture of one block whose width and resolution change (library CM2.2b).
pub struct WidthsCase {
    /// The fixture's name without `_f32`.
    pub stem: &'static str,
    /// 2.0.0's `in_channels` and `out_channels`.
    pub channels: (usize, usize),
    /// 2.0.0's `n_modes`.
    pub n_modes: &'static [usize],
    /// The options on top of [`widths_defaults`].
    pub options: fn(FNOConfig) -> FNOConfig,
}

/// 2.0.0's `FNOBlocks` defaults with the convolution's bias, but a linear MLP skip: soft gating
/// keeps the width.
fn widths_defaults(c: FNOConfig) -> FNOConfig {
    let mlp = BlockMlpConfig::new().with_skip(Some(SkipKind::Linear));
    defaults(c)
        .with_channel_mlp(Some(mlp))
        .with_conv_bias(Some(true))
}

pub const WIDTHS_POST_1D: WidthsCase = WidthsCase {
    stem: "fno_block_widths_post1d",
    channels: (3, 5),
    n_modes: &[8],
    options: |c| c,
};
pub const WIDTHS_PRE_2D: WidthsCase = WidthsCase {
    stem: "fno_block_widths_pre2d",
    channels: (3, 6),
    n_modes: &[6, 4],
    options: |c| pre(c).with_norm(Some(NormKind::Instance)),
};
pub const WIDTHS_GROUP_3D: WidthsCase = WidthsCase {
    stem: "fno_block_widths_group3d",
    channels: (4, 6),
    n_modes: &[4, 4, 4],
    options: |c| {
        c.with_norm(Some(NormKind::Group))
            .with_norm_groups(Some(3))
            .with_factorization(Some(Factorization::Tucker))
            .with_rank(Some(0.5))
    },
};

/// The map of the FNO's layer 0 with the paths of an `FNOBlock`, which holds single parts where
/// the FNO holds lists.
pub fn block_map(config: &FNOConfig, d: usize) -> Vec<MapEntry> {
    let block_path = |path: &str| {
        for (list, part) in [
            ("conv.0.", "conv."),
            ("conv_biases.0", "conv_bias"),
            ("fno_skips.0.", "fno_skip."),
            ("channel_mlp.0.", "channel_mlp."),
            ("channel_mlp_skips.0.", "channel_mlp_skip."),
        ] {
            if let Some(rest) = path.strip_prefix(list) {
                return leak(format!("{part}{rest}"));
            }
        }
        leak(path.to_owned()) // the norms: `norms.0` and `norms.1` in both
    };
    fno::layers(config, d)
        .into_iter()
        .map(|(from, to, take)| (from, block_path(to), take))
        .collect()
}

/// Runs `case`'s f32 fixture through `FNOConfig::init_block`'s block, onto the fixture
/// output's extents, and returns the relative max error, asserted within D3 and printed.
///
/// # Panics
/// If the load is incomplete or the error exceeds D3.
pub fn check_widths<const R: usize>(case: &WidthsCase, device: &Device) -> f64 {
    let d = R - 2;
    let config = FNOConfig::new(fno::used_modes(case.n_modes), 1, 1).with_n_layers(1);
    let config = (case.options)(widths_defaults(config));
    let (i, o) = case.channels;
    let mut block = config.init_block::<R>(i, o, device);
    let mut fixture = Fixture::open_as(case.stem, Precision::F32);
    let converted = fno::convert(&mut fixture, &config, d, "fno_blocks");
    load_into(&mut block, &mut fixture, &block_map(&config, d), &converted);
    let out = fixture.output().shape()[2..].to_vec();
    let y = block.forward_to(fixture.input::<R>(device), &out);
    check_d3(y, &mut fixture)
}
