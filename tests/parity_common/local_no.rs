//! Library CM2.3b2: `neuraloperator` main's `LocalNO`, end to end, against the crate's on the
//! `localno*` fixtures of `tools/parity/generate.py` and `generate_factorized.py`. Each block's
//! FNO parts are converted and mapped as `fno_blocks.rs`'s, renamed to main's `LocalNOBlocks`.

use std::collections::BTreeMap;

use burn::prelude::*;
use sciml_rs::neural_operators::{
    layers::{
        differential_conv::ConvPadding, embedding::GridEmbeddingNd, norm::NormKind,
        spectral_convolution::Factorization,
    },
    models::{
        fno::{BlockMlpConfig, FNOConfig, PositionalEmbedding},
        local_no::{LocalNO, LocalNOConfig},
    },
};

use crate::{
    fno::{check_gradients, convert, factor_modes, used_modes},
    fno_blocks::block_map,
    fno_map::{leak, to_channels_first, to_channels_last},
    parity_common::{Conversion, Fixture, MapEntry, Precision, Take, check_d3, load_into},
};

/// A fixture's configuration, as the generators'.
pub struct Case {
    /// The fixture's name without `_f32`.
    pub stem: &'static str,
    /// Main's `in_channels` and `out_channels`.
    pub channels: (usize, usize),
    /// Main's `n_modes`, `default_in_shape` and `n_layers`.
    pub n_modes: &'static [usize],
    pub default_in_shape: &'static [usize],
    pub n_layers: usize,
    /// The other options, on main's unit grid.
    pub options: fn(LocalNOConfig) -> LocalNOConfig,
}

pub const LOCALNO2D: Case = Case {
    stem: "localno2d",
    channels: (1, 1),
    n_modes: &[4, 4],
    default_in_shape: &[16, 16],
    n_layers: 2,
    options: |c| c,
};

pub const LOCALNO2D_MIXED: Case = Case {
    stem: "localno2d_mixed",
    channels: (2, 1),
    n_modes: &[4, 4],
    default_in_shape: &[16, 16],
    n_layers: 3,
    options: |c| {
        c.with_disco_layers(Some(vec![true, false, true]))
            .with_diff_layers(Some(vec![false, true, true]))
            .with_disco_kernel_shape([3, 4])
            .with_radius_cutoff(Some(0.3))
            .with_mix_derivatives(false)
            .with_conv_padding(ConvPadding::Zeros)
            .with_norm(Some(NormKind::Group))
            .with_norm_groups(Some(2))
            .with_channel_mlp(Some(BlockMlpConfig::new()))
            .with_domain_padding(Some(vec![0.1, 0.2]))
    },
};

pub const LOCALNO2D_SCALED: Case = Case {
    stem: "localno2d_scaled",
    channels: (1, 1),
    n_modes: &[4, 4],
    default_in_shape: &[16, 16],
    n_layers: 3,
    options: |c| {
        c.with_resolution_scaling_factor(Some(vec![vec![1.0, 1.0], vec![0.5, 0.5], vec![2.0, 2.0]]))
    },
};

pub const LOCALNO1D: Case = Case {
    stem: "localno1d",
    channels: (1, 1),
    n_modes: &[8],
    default_in_shape: &[32],
    n_layers: 2,
    options: |c| {
        c.with_disco_layers(Some(vec![false; 2]))
            .with_conv_padding(ConvPadding::Replicate)
    },
};

pub const LOCALNO3D: Case = Case {
    stem: "localno3d",
    channels: (2, 1),
    n_modes: &[4, 4, 4],
    default_in_shape: &[8, 6, 9],
    n_layers: 2,
    options: |c| {
        c.with_disco_layers(Some(vec![false; 2]))
            .with_fin_diff_kernel_size(5)
            .with_norm(Some(NormKind::Group))
            .with_norm_groups(Some(2))
            .with_positional_embedding(Some(PositionalEmbedding::Disabled))
    },
};

pub const LOCALNO2D_TUCKER: Case = Case {
    stem: "localno2d_tucker",
    channels: (1, 1),
    n_modes: &[4, 4],
    default_in_shape: &[16, 14],
    n_layers: 2,
    options: |c| {
        c.with_diff_layers(Some(vec![false; 2]))
            .with_preactivation(true)
            .with_norm(Some(NormKind::Instance))
            .with_tanh_stabilizer(true)
            .with_factorization(Some(Factorization::Tucker))
            .with_rank(Some(0.5))
    },
};

impl Case {
    fn config(&self) -> LocalNOConfig {
        let d = self.n_modes.len();
        let config = LocalNOConfig::new(
            self.channels.0,
            self.channels.1,
            4,
            used_modes(self.n_modes),
            self.default_in_shape.to_vec(),
        )
        .with_n_layers(self.n_layers)
        .with_positional_embedding(Some(PositionalEmbedding::GridNd(GridEmbeddingNd::unit(d))));
        (self.options)(config)
    }
}

/// The FNO options that the converters and the block map read, for `layers` blocks of `c`.
fn fno_options(c: &LocalNOConfig, layers: usize) -> FNOConfig {
    FNOConfig::new(Vec::new(), 1, 1)
        .with_n_layers(layers)
        .with_fno_skip(Some(c.local_no_skip.clone()))
        .with_channel_mlp(c.channel_mlp.clone())
        .with_factorization(c.factorization)
}

/// Main's name of a one-layer `FNOBlocks` part (`fno_blocks.<list>.0.<rest>`) in block `l` of
/// `LocalNOBlocks`.
fn local_no_name(from: &str, l: usize) -> String {
    let part = from.strip_prefix("fno_blocks.").expect("a block's name");
    for (fno, local_no) in [
        ("convs.0.", "convs"),
        ("fno_skips.0.", "local_no_skips"),
        ("channel_mlp.0.", "mlp"),
        ("channel_mlp_skips.0.", "channel_mlp_skips"),
    ] {
        if let Some(rest) = part.strip_prefix(fno) {
            return format!("local_no_blocks.{local_no}.{l}.{rest}");
        }
    }
    panic!("unexpected block part `{from}`")
}

/// The positions of the blocks whose flag is set, counted as main's index lists.
fn indices(flags: &Option<Vec<bool>>, n: usize) -> Vec<Option<usize>> {
    let flags = flags.clone().unwrap_or_else(|| vec![true; n]);
    let mut j = 0;
    flags
        .iter()
        .map(|&f| {
            f.then(|| {
                j += 1;
                j - 1
            })
        })
        .collect()
}

/// The whole map, from main's `LocalNO` names to the crate's paths.
fn map(c: &LocalNOConfig, d: usize) -> Vec<MapEntry> {
    let mut m = Vec::new();
    for part in ["lifting", "projection"] {
        for p in ["fcs.0.weight", "fcs.0.bias", "fcs.1.weight", "fcs.1.bias"] {
            let path = leak(format!("{part}.{p}"));
            m.push((path, path, Take::Whole));
        }
    }
    let n = c.n_layers;
    let n_norms = if c.channel_mlp.is_some() { 2 } else { 1 };
    let (diff, disco) = (indices(&c.diff_layers, n), indices(&c.disco_layers, n));
    for l in 0..n {
        for (from, to, take) in block_map(&fno_options(c, 1), d) {
            m.push((
                leak(local_no_name(from, l)),
                leak(format!("blocks.{l}.block.{to}")),
                take,
            ));
        }
        if matches!(c.norm, Some(NormKind::Group)) {
            for j in 0..n_norms {
                let from = format!("local_no_blocks.norm.{}", n_norms * l + j);
                for (p, q) in [("weight", "gamma"), ("bias", "beta")] {
                    m.push((
                        leak(format!("{from}.{p}")),
                        leak(format!("blocks.{l}.norms.{j}.Group.{q}")),
                        Take::Whole,
                    ));
                }
            }
        }
        if let Some(j) = diff[l] {
            m.push((
                leak(format!("local_no_blocks.differential.{j}.weight")),
                leak(format!("blocks.{l}.differential.weight")),
                Take::Whole,
            ));
        }
        if let Some(j) = disco[l] {
            let biases: &[&str] = if c.disco_bias {
                &["weight", "bias"]
            } else {
                &["weight"]
            };
            for p in biases {
                m.push((
                    leak(format!("local_no_blocks.local_convs.{j}.{p}")),
                    leak(format!("blocks.{l}.disco.{p}")),
                    Take::Whole,
                ));
            }
        }
    }
    m
}

/// A loaded case: the model, its map, its fixture and its output, channels first.
struct Run<const R: usize> {
    model: LocalNO<R>,
    map: Vec<MapEntry>,
    fixture: Fixture,
    y: Tensor<R>,
}

/// Loads `case`'s f32 fixture into the crate's `LocalNO` on `device` and runs it.
///
/// # Panics
/// If the load is incomplete, or a differential weight's alias (`conv.weight`, the same
/// parameter in main's state dict) differs from it.
fn run<const R: usize>(case: &Case, device: &Device) -> Run<R> {
    let d = R - 2;
    let config = case.config();
    let mut model = config.init::<R>(device);
    let mut fixture = Fixture::open_as(case.stem, Precision::F32);
    let mut converted = convert(
        &mut fixture,
        &fno_options(&config, config.n_layers),
        d,
        "local_no_blocks",
    );
    for j in indices(&config.diff_layers, config.n_layers)
        .into_iter()
        .flatten()
    {
        let name = format!("local_no_blocks.differential.{j}");
        let alias = fixture.array(&format!("param.{name}.conv.weight"));
        assert_eq!(alias, fixture.array(&format!("param.{name}.weight")));
        converted.push(Conversion {
            from: format!("{name}.conv.weight"),
            parts: Vec::new(),
        });
    }
    let map = map(&config, d);
    load_into(&mut model, &mut fixture, &map, &converted);
    let y = model.forward(to_channels_last(fixture.input::<R>(device)));
    Run {
        model,
        map,
        fixture,
        y: to_channels_first(y),
    }
}

/// Asserts `case`'s output within D3; prints and returns the relative max error.
///
/// # Panics
/// If the load is incomplete or the error exceeds D3.
pub fn check<const R: usize>(case: &Case, device: &Device) -> f64 {
    let mut run = run::<R>(case, device);
    check_d3(run.y, &mut run.fixture)
}

/// Asserts a factorised `case`'s output and every parameter's gradient within D3; prints and
/// returns the largest gradient error. `device` is the plain device.
///
/// # Panics
/// As [`check`], or if the case is not factorised.
pub fn check_with_gradients<const R: usize>(case: &Case, device: &Device) -> f64 {
    let mut run = run::<R>(case, &device.clone().autodiff());
    let config = case.config();
    let modes: BTreeMap<String, usize> =
        factor_modes(&fno_options(&config, config.n_layers), R, "local_no_blocks");
    let (name, f32) = (format!("{}_f32", case.stem), Precision::F32);
    check_gradients(
        &name,
        f32,
        &run.model,
        run.y,
        &mut run.fixture,
        &run.map,
        &modes,
    )
}
