//! Library CM2.2c: `neuraloperator` main's `UNO`, end to end, against the crate's on the `uno*`
//! fixtures of `tools/parity/generate.py` and `generate_factorized.py`. Each of its blocks is a
//! one-layer `FNOBlocks`, converted and mapped as `fno_blocks.rs`'s.

use std::collections::BTreeMap;

use burn::prelude::*;
use sciml_rs::neural_operators::{
    layers::{
        activation::Activation, embedding::GridEmbeddingNd, norm::NormKind, skip::SkipKind,
        spectral_convolution::Factorization,
    },
    models::{
        fno::{BlockMlpConfig, FNOConfig, PositionalEmbedding},
        uno::{UNO, UNOConfig},
    },
};

use crate::{
    fno::{check_gradients, convert, factor_modes, used_modes},
    fno_blocks::block_map,
    fno_map::{leak, to_channels_first, to_channels_last},
    parity_common::{Conversion, Fixture, MapEntry, Precision, Take, check_d3, load_into},
};

/// A fixture's configuration, as `generate.py`'s.
pub struct Case {
    /// The fixture's name without `_f32`.
    pub stem: &'static str,
    /// Main's `in_channels` and `out_channels`.
    pub channels: (usize, usize),
    /// Main's `uno_out_channels`, `uno_n_modes` and `uno_scalings`.
    pub layer_channels: &'static [usize],
    pub n_modes: &'static [&'static [usize]],
    pub scalings: &'static [&'static [f64]],
    /// The other options, on main's unit grid.
    pub options: fn(UNOConfig) -> UNOConfig,
}

/// `generate.py`'s `UNO_SMALL`.
fn small(c: UNOConfig) -> UNOConfig {
    c.with_lifting_channels(8).with_projection_channels(8)
}

pub const UNO1D: Case = Case {
    stem: "uno1d",
    channels: (1, 1),
    layer_channels: &[4, 6, 6, 4],
    n_modes: &[&[8], &[6], &[6], &[8]],
    scalings: &[&[1.0], &[0.5], &[1.0], &[2.0]],
    options: |c| c,
};

pub const UNO2D_SKIPS: Case = Case {
    stem: "uno2d_skips",
    channels: (1, 1),
    layer_channels: &[4, 6, 6, 4, 4],
    n_modes: &[&[6, 4], &[4, 4], &[4, 4], &[4, 4], &[6, 4]],
    scalings: &[
        &[1.0, 1.0],
        &[0.5, 0.75],
        &[1.0, 1.0],
        &[1.5, 1.0],
        &[1.0, 2.0],
    ],
    options: |c| {
        small(c)
            .with_horizontal_skips(Some(vec![None, None, Some(0), Some(1), Some(0)]))
            .with_norm(Some(NormKind::Group))
            .with_norm_groups(Some(2))
            .with_domain_padding(Some(vec![0.2, 0.1]))
    },
};

pub const UNO2D_PRE: Case = Case {
    stem: "uno2d_pre",
    channels: (2, 3),
    layer_channels: &[4, 5, 5, 4],
    n_modes: &[&[6, 4], &[6, 4], &[6, 4], &[6, 4]],
    scalings: &[&[1.0, 1.0], &[0.5, 0.5], &[1.0, 1.0], &[2.0, 2.0]],
    options: |c| {
        small(c)
            .with_norm(Some(NormKind::Instance))
            .with_preactivation(true)
            .with_horizontal_skip(SkipKind::SoftGating)
            .with_activation(Activation::Tanh)
    },
};

pub const UNO3D: Case = Case {
    stem: "uno3d",
    channels: (2, 1),
    layer_channels: &[4, 4, 4],
    n_modes: &[&[4, 4, 4], &[4, 4, 4], &[4, 4, 4]],
    scalings: &[&[1.0, 1.0, 1.0], &[0.5, 1.0, 0.75], &[2.0, 1.0, 1.5]],
    options: |c| {
        small(c)
            .with_norm(Some(NormKind::Group))
            .with_norm_groups(Some(2))
            .with_domain_padding(Some(vec![0.25, 0.0, 0.1]))
            .with_positional_embedding(Some(PositionalEmbedding::Disabled))
    },
};

pub const UNO2D_TUCKER: Case = Case {
    stem: "uno2d_tucker",
    channels: (1, 1),
    layer_channels: &[4, 6, 6, 4],
    n_modes: &[&[6, 4], &[6, 4], &[6, 4], &[6, 4]],
    scalings: &[&[1.0, 1.0], &[0.5, 0.5], &[1.0, 1.0], &[2.0, 2.0]],
    options: |c| {
        small(c)
            .with_factorization(Some(Factorization::Tucker))
            .with_rank(Some(0.5))
    },
};

impl Case {
    fn config(&self, d: usize) -> UNOConfig {
        let grid = PositionalEmbedding::GridNd(GridEmbeddingNd::unit(d));
        let config = UNOConfig::new(
            self.channels.0,
            self.channels.1,
            4,
            self.layer_channels.to_vec(),
            self.n_modes.iter().map(|n| used_modes(n)).collect(),
            self.scalings.iter().map(|f| f.to_vec()).collect(),
        )
        .with_positional_embedding(Some(grid));
        (self.options)(config)
    }
}

/// The options that the FNO's converters and maps read, of any one layer of `uno`.
fn layer_options(uno: &UNOConfig) -> FNOConfig {
    FNOConfig::new(Vec::new(), 1, 1)
        .with_n_layers(1)
        .with_fno_skip(Some(uno.fno_skip.clone()))
        .with_channel_mlp(Some(
            BlockMlpConfig::new().with_skip(uno.channel_mlp.skip.clone()),
        ))
        .with_norm(uno.norm.clone())
        .with_factorization(uno.factorization)
}

/// The whole map, from main's `UNO` names to the crate's `UNO` paths.
fn map(uno: &UNOConfig, d: usize) -> Vec<MapEntry> {
    let mut m = Vec::new();
    for part in ["lifting", "projection"] {
        for p in ["fcs.0.weight", "fcs.0.bias", "fcs.1.weight", "fcs.1.bias"] {
            let path = leak(format!("{part}.{p}"));
            m.push((path, path, Take::Whole));
        }
    }
    let n = uno.layer_channels.len();
    for i in 0..n {
        for (from, to, take) in block_map(&layer_options(uno), d) {
            let part = from.strip_prefix("fno_blocks.").expect("a block's name");
            m.push((
                leak(format!("fno_blocks.{i}.{part}")),
                leak(format!("blocks.{i}.{to}")),
                take,
            ));
        }
    }
    let default = || (0..n / 2).map(Some).collect();
    let mut sources: Vec<usize> = uno
        .horizontal_skips
        .clone()
        .unwrap_or_else(default)
        .into_iter()
        .flatten()
        .collect();
    sources.sort();
    sources.dedup();
    for a in sources {
        let (from, to) = match uno.horizontal_skip {
            SkipKind::Linear => ("conv.weight", "Linear.weight"),
            SkipKind::SoftGating => ("weight", "SoftGating"),
            _ => unreachable!("no fixture"),
        };
        m.push((
            leak(format!("horizontal_skips.{a}.{from}")),
            leak(format!("horizontal_skips.{a}.{to}")),
            Take::Whole,
        ));
    }
    m
}

/// A loaded case: the model, its map, its fixture and its output, channels first.
struct Run<const R: usize> {
    uno: UNO<R>,
    map: Vec<MapEntry>,
    fixture: Fixture,
    y: Tensor<R>,
}

/// Loads `case`'s f32 fixture into the crate's `UNO` on `device` and runs it.
///
/// # Panics
/// If the load is incomplete.
fn run<const R: usize>(case: &Case, device: &Device) -> Run<R> {
    let d = R - 2;
    let config = case.config(d);
    let mut uno = config.init::<R>(device);
    let mut fixture = Fixture::open_as(case.stem, Precision::F32);
    let converted: Vec<Conversion> = (0..case.layer_channels.len())
        .flat_map(|i| {
            let blocks = format!("fno_blocks.{i}");
            convert(&mut fixture, &layer_options(&config), d, &blocks)
        })
        .collect();
    let map = map(&config, d);
    load_into(&mut uno, &mut fixture, &map, &converted);
    let y = uno.forward(to_channels_last(fixture.input::<R>(device)));
    Run {
        uno,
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
    let options = layer_options(&case.config(R - 2));
    let modes: BTreeMap<String, usize> = (0..case.layer_channels.len())
        .flat_map(|i| factor_modes(&options, R, &format!("fno_blocks.{i}")))
        .collect();
    let (name, f32) = (format!("{}_f32", case.stem), Precision::F32);
    check_gradients(
        &name,
        f32,
        &run.uno,
        run.y,
        &mut run.fixture,
        &run.map,
        &modes,
    )
}
