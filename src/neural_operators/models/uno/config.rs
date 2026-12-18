//! The UNO's hyperparameters, [`UNOConfig`], and [`UNOConfig::init`] (library CM2.2c).

// Burn's `#[derive(Config)]` writes `field: field` in the `new` it generates.
#![allow(clippy::redundant_field_names)]

use burn::{config::Config, tensor::Device};

use super::UNO;
use crate::neural_operators::{
    layers::{
        activation::Activation,
        channel_mlp::ChannelMlpConfig,
        embedding::{PositionalEmbedding, coord_channels},
        norm::NormKind,
        skip::SkipKind,
        spectral_convolution::{Factorization, SpectralInit},
    },
    models::fno::{BlockMlpConfig, FNOConfig},
};

/// Hyperparameters of a [`UNO`], main's `UNO` (`neuraloperator` at `a6648ee`, `models/uno.py`).
///
/// The spatial dimension `D` is the length of each entry of [`UNOConfig::modes`];
/// [`UNOConfig::init`] builds a `UNO<R>` with `R = D + 2`. The number of Fourier layers is the
/// length of [`UNOConfig::layer_channels`]; the other per-layer lists have the same length.
///
/// A field shared with [`FNOConfig`] has its name and meaning. The defaults are main's but for
/// the channel MLP's skip and the coordinate grid ([`UNOConfig::channel_mlp`],
/// [`UNOConfig::positional_embedding`]).
#[derive(Config, Debug)]
pub struct UNOConfig {
    /// Input data channels `C`, without coordinates ([`FNOConfig::data_channels`]).
    pub data_channels: usize,
    /// Output channels of the projection.
    pub out_channels: usize,
    /// Width of the lifting's output, the first layer's input.
    pub hidden_channels: usize,
    /// Each layer's output width (main's `uno_out_channels`).
    pub layer_channels: Vec<usize>,
    /// Each layer's modes, one per spatial axis, counted as [`FNOConfig::modes`] (CONVENTIONS
    /// §5): main's `uno_n_modes` count K is K − K/2 here on a non-last axis and K/2 + 1 on the
    /// last.
    pub modes: Vec<Vec<usize>>,
    /// Each layer's scaling factors, one per spatial axis (main's `uno_scalings`): a layer maps
    /// extent `s` to `round(s · r)`, half to even. The last layer instead gives
    /// `round(s₀ · Π r)`, `s₀` the extent after the lifting and the domain padding and `Π r` the
    /// product of the axis's factors over every layer, as main.
    pub resolution_scaling_factor: Vec<Vec<f64>>,
    /// The layer whose output each layer also takes, if any (main's `horizontal_skips_map`
    /// `{b: a}` is `Some(a)` at `b`): an earlier one, resized by [`resample_separable`] and
    /// appended to the channels. `None` is main's default, layer `n - 1 - i` taking layer `i`'s for `i < n / 2`.
    ///
    /// [`resample_separable`]: crate::neural_operators::layers::resample::resample_separable
    pub horizontal_skips: Option<Vec<Option<usize>>>,
    /// The map on an output that a horizontal skip carries, one per source layer;
    /// [`SkipKind::Disabled`] only without sources (main refuses it with one).
    #[config(default = "SkipKind::Linear")]
    pub horizontal_skip: SkipKind,
    /// Hidden width of the lifting, a two-layer [`ChannelMlp`] with GELU.
    ///
    /// [`ChannelMlp`]: crate::neural_operators::layers::channel_mlp::ChannelMlp
    #[config(default = 256)]
    pub lifting_channels: usize,
    /// Hidden width of the projection, a two-layer channel MLP with [`UNOConfig::activation`].
    #[config(default = 256)]
    pub projection_channels: usize,
    /// The coordinate channels, as [`FNOConfig::positional_embedding`]: `None` is CONVENTIONS
    /// §2's grid. Main's default is [`PositionalEmbedding::GridNd`] on the unit grid.
    pub positional_embedding: Option<PositionalEmbedding>,
    /// Zeros on both ends of each axis, a fraction of its extent
    /// ([`FNOConfig::domain_padding`]). Cropped by the product of the layers' factors, so any
    /// layer may scale. `None` is none.
    pub domain_padding: Option<Vec<f64>>,
    // The block options, the same for every layer.
    /// The nonlinearity of the blocks and the projection.
    #[config(default = "Activation::Gelu")]
    pub activation: Activation,
    /// The skip added to each layer's convolution ([`FNOConfig::fno_skip`]).
    #[config(default = "SkipKind::Linear")]
    pub fno_skip: SkipKind,
    /// Each layer's channel MLP. Its skip is linear by default: main's, soft gating, cannot be
    /// built in a layer that changes the width, as one with a horizontal skip nearly always does.
    #[config(default = "BlockMlpConfig::new().with_skip(Some(SkipKind::Linear))")]
    pub channel_mlp: BlockMlpConfig,
    /// A norm, two per layer ([`FNOConfig::norm`]); not [`NormKind::AdaIn`].
    pub norm: Option<NormKind>,
    /// The groups of [`NormKind::Group`] ([`FNOConfig::norm_groups`]): a divisor of every
    /// layer's output width and, with [`UNOConfig::preactivation`], of its input width, a
    /// horizontal skip's channels included.
    pub norm_groups: Option<usize>,
    /// Activation and norm before the convolution ([`FNOConfig::preactivation`]).
    #[config(default = false)]
    pub preactivation: bool,
    /// Separable spectral weights ([`FNOConfig::separable`]): every layer's output is then as
    /// wide as its input, a horizontal skip's channels included.
    #[config(default = false)]
    pub separable: bool,
    /// Factorised spectral weights ([`FNOConfig::factorization`]).
    pub factorization: Option<Factorization>,
    /// Their rank ([`FNOConfig::rank`]).
    pub rank: Option<f64>,
}

impl UNOConfig {
    /// Builds a `UNO<R>` on `device`, with freshly initialised weights from main's
    /// distributions ([`SpectralInit::NeuralopAuto`] for the spectral ones).
    ///
    /// # Panics
    /// If there is no layer or the per-layer lists differ in length; if a list per axis
    /// (modes, factors, padding, grid boundaries) has not `R - 2` entries; if a factor is not
    /// positive; if a horizontal skip's source is not an earlier layer, or
    /// [`UNOConfig::horizontal_skip`] is [`SkipKind::Disabled`] with a source; and as
    /// [`FNOConfig::init_block`] for each layer.
    pub fn init<const R: usize>(&self, device: &Device) -> UNO<R> {
        self.validate(R - 2);
        let n = self.layer_channels.len();
        let sources = self.sources();
        let mut width = self.hidden_channels;
        let (mut blocks, mut horizontal_skips) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (i, &out) in self.layer_channels.iter().enumerate() {
            let skipped = sources[i].map_or(0, |a| self.layer_channels[a]);
            let layer = self.layer_config(i);
            blocks.push(layer.init_block(width + skipped, out, device));
            let source = sources.contains(&Some(i));
            horizontal_skips.push(
                source
                    .then(|| self.horizontal_skip.init(out, out, device))
                    .flatten(),
            );
            width = out;
        }
        let coordinates = coord_channels(self.positional_embedding.as_ref(), R - 2);
        UNO {
            lifting: ChannelMlpConfig::new(
                self.data_channels + coordinates,
                self.hidden_channels,
                self.lifting_channels,
            )
            .init(device),
            blocks,
            horizontal_skips,
            projection: ChannelMlpConfig::new(width, self.out_channels, self.projection_channels)
                .with_activation(self.activation.clone())
                .init(device),
            data_channels: self.data_channels,
            sources,
            positional_embedding: self.positional_embedding.clone(),
            domain_padding: self.domain_padding.clone(),
            scaling: self.resolution_scaling_factor.clone(),
        }
    }

    /// Layer `i` as a one-layer FNO, whose block options [`FNOConfig::init_block`] reads. The
    /// grid and the padding are only checked there.
    fn layer_config(&self, i: usize) -> FNOConfig {
        FNOConfig::new(self.modes[i].clone(), self.data_channels, self.out_channels)
            .with_n_layers(1)
            .with_spectral_init(Some(SpectralInit::NeuralopAuto))
            .with_conv_bias(Some(true))
            .with_activation(Some(self.activation.clone()))
            .with_fno_skip(Some(self.fno_skip.clone()))
            .with_channel_mlp(Some(self.channel_mlp.clone()))
            .with_norm(self.norm.clone())
            .with_norm_groups(self.norm_groups)
            .with_preactivation(Some(self.preactivation))
            .with_separable(Some(self.separable))
            .with_factorization(self.factorization)
            .with_rank(self.rank)
            .with_positional_embedding(self.positional_embedding.clone())
            .with_domain_padding(self.domain_padding.clone())
    }

    /// [`UNOConfig::horizontal_skips`], or its default.
    fn sources(&self) -> Vec<Option<usize>> {
        let n = self.layer_channels.len();
        self.horizontal_skips
            .clone()
            .unwrap_or_else(|| (0..n).rev().map(|a| (a < n / 2).then_some(a)).collect())
    }

    /// The checks of [`UNOConfig::init`] for `d` spatial axes that no layer makes itself.
    fn validate(&self, d: usize) {
        let n = self.layer_channels.len();
        assert!(n > 0, "a UNO needs at least one layer");
        assert!(
            self.modes.len() == n && self.modes.iter().all(|m| m.len() == d),
            "modes needs {n} layers of {d} counts"
        );
        assert!(
            self.resolution_scaling_factor.len() == n
                && self
                    .resolution_scaling_factor
                    .iter()
                    .all(|f| f.len() == d && f.iter().all(|&r| r > 0.0)),
            "resolution_scaling_factor needs {n} layers of {d} positive factors"
        );
        let sources = self.sources();
        assert_eq!(sources.len(), n, "horizontal_skips needs {n} layers");
        for (b, a) in sources.iter().enumerate() {
            assert!(
                a.is_none_or(|a| a < b),
                "layer {b} takes a horizontal skip from {a:?}, not an earlier layer"
            );
        }
        assert!(
            !matches!(self.horizontal_skip, SkipKind::Disabled)
                || sources.iter().all(Option::is_none),
            "a Disabled horizontal_skip takes no source; give horizontal_skips without sources"
        );
    }
}
