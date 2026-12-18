//! The FNO's hyperparameters: [`FNOConfig`], its block and embedding options, and
//! [`FNOConfig::init`] (library CM1.9b2, moved from `mod.rs`).

// Burn's `#[derive(Config)]` writes `field: field` in the `new` it generates, in an
// impl block outside the struct's attributes (burn-derive `config/analyzer_struct.rs`).
#![allow(clippy::redundant_field_names)]

use burn::{
    config::Config,
    module::Param,
    nn::{
        Initializer, LinearConfig,
        conv::{Conv1d, Conv1dConfig},
    },
    tensor::{Device, Tensor},
};

use super::{FNO, FNOBlock};
use crate::neural_operators::layers::{
    activation::Activation,
    channel_mlp::{ChannelMlp, ChannelMlpConfig},
    embedding::GridEmbeddingNd,
    norm::{Norm, NormKind},
    skip::{Skip, SkipKind},
    spectral_convolution::{BlockPrecision, Factorization, SpectralConv, SpectralInit},
};

/// The channel MLP after each Fourier layer's convolution, as 2.0.0's `FNOBlocks` builds it
/// (library CM1.3b): 2.0.0's two-layer `ChannelMLP` with GELU, of the layer's width in and
/// out, and a skip from the layer's input added to its output.
#[derive(Config, Debug)]
pub struct BlockMlpConfig {
    /// Hidden width as a fraction of the layer's, rounded half to even as Python's `round`
    /// (2.0.0's `channel_mlp_expansion`).
    #[config(default = 0.5)]
    pub expansion: f64,
    /// The skip added to the MLP's output (2.0.0's `channel_mlp_skip`); `None` is none, and so
    /// is `Some(SkipKind::Disabled)`.
    #[config(default = "Some(SkipKind::SoftGating)")]
    pub skip: Option<SkipKind>,
    /// Dropout after each of the MLP's layers in training (2.0.0's `channel_mlp_dropout`;
    /// library CM1.9b3); `None` is 0. An `Option` so that saved configs load.
    pub dropout: Option<f64>,
}

/// Hyperparameters of an [`FNO`], saved with every run
/// ([`RunDir::save_configs`](crate::neural_operators::runs::RunDir::save_configs)).
///
/// The spatial dimension `D` is `modes.len()`; [`FNOConfig::init`] builds an `FNO<R>`
/// with `R = D + 2`.
///
/// Every option added after the first runs is an `Option`, `None` being the model before it,
/// so that a `model_cfg.json` written without the field still loads: Burn's `Config` derive
/// gives fields no serde default. A boolean option is therefore `Option<bool>` with `None`
/// meaning `false`, never a `bool` with `#[config(default = false)]` (the author's rule,
/// 2026-11-27).
#[derive(Config, Debug)]
pub struct FNOConfig {
    /// Fourier modes kept per spatial axis, one entry per axis (length `D = R - 2`;
    /// CONVENTIONS §5).
    pub modes: Vec<usize>,
    /// Width of the hidden activations between the lifting `fc0` and the projection `fc1`.
    #[config(default = 32)]
    pub hidden_channels: usize,
    /// Input data channels `C`, problem specific: 1 (coefficients), 10 (3D
    /// problem, stacked timesteps). Grid coordinates are not counted:
    /// [`FNO::forward`] appends the `D` coordinate channels itself, so the
    /// lifting `fc0` takes `C + D` channels (`C` with [`PositionalEmbedding::Disabled`]).
    pub data_channels: usize,
    /// Output channels of the projection `fc2`. Any width builds; the trainer's
    /// `flatten_pair` accepts only 1.
    pub out_channels: usize,
    /// Number of Fourier layers (a spectral convolution and a skip each, with the block
    /// options' parts).
    #[config(default = 4)]
    pub n_layers: usize,
    /// Initialisation of every spectral layer's weights. `None` is the Li et
    /// al. default, [`SpectralInit::LiUniform`]. An `Option` so that saved
    /// configs without this field still load (as `None`).
    pub spectral_init: Option<SpectralInit>,
    /// Domain padding `p` for non-periodic problems (CONVENTIONS §3). `None` (the
    /// default) and `Some(0)` both mean no padding. An `Option` so that saved configs
    /// without this field still load (as `None`).
    pub padding: Option<usize>,
    /// The nonlinearity after each Fourier layer but the last and after `fc1`. `None` (the
    /// default, and every config before optimisers CO1.1) is [`Activation::Relu`]. An
    /// `Option` so that saved configs without this field still load.
    pub activation: Option<Activation>,
    // The block options of 2.0.0's `FNOBlocks` (library CM1.3b; [`FNO::fourier_layers`]).
    // Each `None` is the original block, and an `Option` so that saved configs load as `None`.
    // The activation is `activation` above (2.0.0's `non_linearity`, default GELU).
    /// The skip added to each layer's convolution (2.0.0's `fno_skip`, default
    /// [`SkipKind::Linear`], without bias); [`SkipKind::Disabled`] is none (2.0.0's
    /// `fno_skip=None`, library CM1.5c); `None` is the original pointwise convolution with
    /// bias.
    pub fno_skip: Option<SkipKind>,
    /// A channel MLP in each layer (2.0.0's `use_channel_mlp`, default on); `None` is none.
    pub channel_mlp: Option<BlockMlpConfig>,
    /// A norm, two per layer (2.0.0's `norm`); `None` is none.
    pub norm: Option<NormKind>,
    /// Activation and norm before the convolution (2.0.0's `preactivation`); `None` is
    /// `false`.
    pub preactivation: Option<bool>,
    // The lifting, projection and embedding of 2.0.0's `FNO` (library CM1.4). Each `None` is
    // today's model, and an `Option` so that saved configs load as `None`.
    /// The lifting as 2.0.0's two-layer channel MLP (`lifting_channel_ratio`, default 2):
    /// `fc0` `(C + D) → L`, the activation, then `L → W`, with `L = ⌊r · W⌋`; `L = 0` keeps
    /// one layer. `None` is `fc0` alone, `(C + D) → W`.
    pub lifting_channel_ratio: Option<f64>,
    /// The projection's hidden width `⌊r · W⌋` (2.0.0's `projection_channel_ratio`, default
    /// 2); `None` is 128.
    pub projection_channel_ratio: Option<f64>,
    /// The coordinate channels (2.0.0's `positional_embedding`); `None` is CONVENTIONS §2's
    /// grid.
    pub positional_embedding: Option<PositionalEmbedding>,
    // The options of 2.0.0's centred `SpectralConv` and its stabiliser (library CM1.5a).
    // Each `None` is today's model, and an `Option` so that saved configs load as `None`.
    /// The spectral convolution's bias (2.0.0's `SpectralConv` `bias`, default on): `[W]` per
    /// layer, added to the convolution's output, before the norm. `None` is `false`.
    pub conv_bias: Option<bool>,
    /// Separable spectral weights (2.0.0's `separable`): one weight per channel and mode
    /// ([`SpectralConv::new_separable`]). `None` is `false`.
    pub separable: Option<bool>,
    /// The modes stored per axis (2.0.0's `max_n_modes`), counted as [`FNOConfig::modes`],
    /// of which the leading `modes` are used ([`SpectralConv::with_modes`]). `None` is
    /// `modes`.
    pub max_modes: Option<Vec<usize>>,
    /// `tanh` on each convolution's input (2.0.0's `stabilizer="tanh"`); the skips take the
    /// input before it. `None` is `false`.
    pub tanh_stabilizer: Option<bool>,
    // 2.0.0's domain padding and resolution scaling (library CM1.5b). Each `None` is today's
    // model, and an `Option` so that saved configs load as `None`.
    /// 2.0.0's `domain_padding`, one fraction `f` per spatial axis: after the lifting,
    /// `round(f · s)` zeros (half to even, as Python) on **both** ends of each axis, cropped
    /// before the projection. With CONVENTIONS §3's one-sided [`FNOConfig::padding`] `p`, the
    /// end of each axis gets `round(f · s) + p`. `None` is none.
    pub domain_padding: Option<Vec<f64>>,
    /// 2.0.0's `resolution_scaling_factor`, one factor per spatial axis for each layer
    /// (`n_layers` × `D`): layer `l` maps extent `s` to `round(s · r)` (half to even), its
    /// convolution by [`SpectralConv::forward_to`], its skips by
    /// [`resample`](crate::neural_operators::layers::resample::resample) (an [`FNOBlock`]'s by
    /// `resample_separable`, library CM2.2f). Domain padding `d` is cropped as `round(d · r)` per side, `r` the product
    /// of the axis's factors over the layers, as 2.0.0; CONVENTIONS §3's [`FNOConfig::padding`]
    /// changes no extent (library CM1.5d). Scaling with
    /// [`FNOConfig::domain_padding`] works only in a one-layer FNO (as 2.0.0, whose crop fails
    /// otherwise; [`FNOConfig::init`] panics). `None` is every factor 1.
    pub resolution_scaling_factor: Option<Vec<Vec<f64>>>,
    /// 2.0.0's `fno_block_precision` (library CM1.7g): each layer's spectral convolution
    /// with its frequency path in f16 ([`SpectralConv::with_precision`]). `None` is 2.0.0's
    /// `"full"`, f32 throughout, and an `Option` so that saved configs load as `None`.
    pub fno_block_precision: Option<BlockPrecision>,
    // 2.0.0's factorised spectral weights (library CM2.1b). Each `None` is today's model, and
    // an `Option` so that saved configs load as `None`.
    /// 2.0.0's `factorization`: each layer's spectral weight held as a Tucker, CP or TT
    /// decomposition ([`SpectralConv::new_factorized`]), drawn as tltorch draws it (2.0.0's
    /// `init_std="auto"`; [`FNOConfig::spectral_init`] applies to dense weights only).
    /// `None` is a dense weight.
    pub factorization: Option<Factorization>,
    /// 2.0.0's `rank` for [`FNOConfig::factorization`], a fraction of the dense weight's
    /// parameters (tensorly's rank rule); only with a factorisation ([`FNOConfig::init`]
    /// panics otherwise, where 2.0.0 ignores it). `None` is 2.0.0's `FNO` default, 1.0.
    pub rank: Option<f64>,
    // The block options `neuraloperator` main (`a6648ee`) adds to 2.0.0's (library CM2.0d). Each
    // `None` is today's model, and an `Option` so that saved configs load as `None`.
    /// Main's `conv_bias_kernel`: with [`FNOConfig::fno_skip`] `Some(SkipKind::Linear)`, the
    /// skip as a convolution of this kernel on every axis instead of a pointwise one
    /// ([`Skip::local`]; 1D to 3D). `None` and `Some(1)` leave every skip as it is.
    pub conv_bias_kernel: Option<usize>,
    /// Main's `norm_groups`: the groups of [`NormKind::Group`], a divisor of
    /// [`FNOConfig::hidden_channels`]; only with that norm ([`FNOConfig::init`] panics
    /// otherwise, where main ignores it). `None` is 1.
    pub norm_groups: Option<usize>,
}

/// The FNO's coordinate channels other than CONVENTIONS §2's grid
/// ([`FNOConfig::positional_embedding`], library CM1.4).
#[derive(Config, Debug)]
pub enum PositionalEmbedding {
    /// 2.0.0's `GridEmbeddingND`, its boundaries one per spatial axis: `D` channels in axis
    /// order, `j / s` on `[0, 1)` for [`GridEmbeddingNd::unit`] (2.0.0's `"grid"`).
    GridNd(GridEmbeddingNd),
    /// None (2.0.0's `positional_embedding=None`): `fc0` takes the `C` data channels only.
    Disabled,
}

impl FNOConfig {
    /// `self` with `neuraloperator` 2.0.0's `FNO` defaults for every option its forward
    /// depends on (library CM1.8a): GELU, the linear FNO skip, the channel MLP of expansion
    /// 0.5 with a soft-gating skip, lifting and projection ratios 2, the grid on the unit
    /// square ([`GridEmbeddingNd::unit`]) and the convolution's bias; and since library
    /// CM1.8c its spectral initialisation, [`SpectralInit::NeuralopAuto`] (every other
    /// parameter already draws from 2.0.0's distribution: `docs/operators/tasks/CM1.8c.md`).
    /// The modes, widths and layer count are left as they are.
    pub fn with_neuralop_defaults(self) -> Self {
        let d = self.modes.len();
        self.with_activation(Some(Activation::Gelu))
            .with_fno_skip(Some(SkipKind::Linear))
            .with_channel_mlp(Some(BlockMlpConfig::new()))
            .with_lifting_channel_ratio(Some(2.0))
            .with_projection_channel_ratio(Some(2.0))
            .with_positional_embedding(Some(PositionalEmbedding::GridNd(GridEmbeddingNd::unit(d))))
            .with_conv_bias(Some(true))
            .with_spectral_init(Some(SpectralInit::NeuralopAuto))
    }

    /// `self` with `neuraloperator` 2.0.0's `TFNO` defaults (library CM2.1b): 2.0.0's `FNO`
    /// defaults ([`with_neuralop_defaults`](Self::with_neuralop_defaults)) with Tucker
    /// spectral weights of rank 0.1, as 2.0.0's `TFNO` sets them. Saved under the kind
    /// `"fno"`: a TFNO is an FNO with these options.
    pub fn with_tfno_defaults(self) -> Self {
        self.with_neuralop_defaults()
            .with_factorization(Some(Factorization::Tucker))
            .with_rank(Some(0.1))
    }

    /// Builds an `FNO<R>` on `device`, with freshly initialised weights.
    ///
    /// # Panics
    /// If `modes.len() != R - 2`, if a [`PositionalEmbedding::GridNd`] has not `R - 2`
    /// boundaries, if [`FNOConfig::projection_channel_ratio`] gives a width of 0, or if
    /// [`FNOConfig::max_modes`] has a count below `modes`' or not `R - 2` entries
    /// ([`SpectralConv::with_modes`]), if [`FNOConfig::domain_padding`] has not `R - 2`
    /// entries, or if [`FNOConfig::resolution_scaling_factor`] is not `n_layers` × `(R - 2)`
    /// positive factors or scales (a factor other than 1) with [`FNOConfig::domain_padding`]
    /// in an FNO of more than one layer, if [`FNOConfig::rank`] is set without
    /// [`FNOConfig::factorization`], or if the factorisation is set with
    /// [`FNOConfig::separable`] (not supported), or the rank is not positive or gives a CP rank of 0
    /// ([`SpectralConv::new_factorized`]), or if [`BlockMlpConfig::dropout`] is not in [0, 1),
    /// if [`FNOConfig::conv_bias_kernel`] is 0, or above 1 without the linear
    /// [`FNOConfig::fno_skip`] or above 3D, or if [`FNOConfig::norm_groups`] is set without
    /// [`NormKind::Group`] or does not divide the width.
    /// Modes that do not fit the grid panic later, in [`FNO::forward`].
    pub fn init<const R: usize>(&self, device: &Device) -> FNO<R> {
        self.validate(R - 2);
        let coord_channels = coord_channels(self.positional_embedding.as_ref(), R - 2);
        let width = self.hidden_channels;
        let lifting = self
            .lifting_channel_ratio
            .map(|r| self.ratio_width(r))
            .filter(|&l| l > 0);
        let projection = self.projection_width();
        let n = self.n_layers;
        // `n` parts, or none when `build` gives none.
        fn each<T>(n: usize, build: impl Fn() -> Option<T>) -> Vec<T> {
            (0..n).filter_map(|_| build()).collect()
        }

        // The spectral weights are drawn here, in this order. Burn draws the other parameters at
        // their first use, so the forward's order of use fixes theirs.
        FNO {
            fc0: LinearConfig::new(
                self.data_channels + coord_channels,
                lifting.unwrap_or(self.hidden_channels),
            )
            .init(device),
            conv: each(n, || Some(self.init_conv(width, width, device))),
            w: each(n, || self.init_original_skip(width, width, device)),
            fc1: LinearConfig::new(self.hidden_channels, projection).init(device),
            fc2: LinearConfig::new(projection, self.out_channels).init(device),
            padding: self.padding.unwrap_or(0),
            activation: self.activation.clone().unwrap_or(Activation::Relu),
            fno_skips: each(n, || self.init_fno_skip(width, width, device)),
            channel_mlp: each(n, || self.init_channel_mlp(width, device)),
            channel_mlp_skips: each(n, || self.init_channel_mlp_skip(width, width, device)),
            norms: each(2 * n, || self.init_norm(width, device)),
            preactivation: self.preactivation.unwrap_or(false),
            repeat_activation: self.fno_skip.is_some()
                || self.channel_mlp.is_some()
                || self.norm.is_some(),
            lifting_out: lifting
                .map(|l| vec![LinearConfig::new(l, width).init(device)])
                .unwrap_or_default(),
            positional_embedding: self.positional_embedding.clone(),
            conv_biases: each(n, || self.init_conv_bias(width, width, device)),
            tanh_stabilizer: self.tanh_stabilizer == Some(true),
            domain_padding: self.nonzero_domain_padding(),
            scaling: self.resolution_scaling_factor.clone().unwrap_or_default(),
        }
    }

    /// Builds one Fourier layer from `in_channels` to `out_channels` on `device` with these
    /// block options and modes, main's `FNOBlocks(in, out, n_layers=1)` (library CM2.2b). The
    /// options of the whole model (its widths, layer count, lifting, projection, embedding,
    /// padding and scaling) are checked but not used: the caller gives
    /// [`FNOBlock::forward_to`] the output's extents.
    ///
    /// A pre-activation block's first norm has `in_channels` channels, as it runs on the input;
    /// main builds it with `out_channels`, and its group and batch norms then fail when the two
    /// differ.
    ///
    /// # Panics
    /// As [`FNOConfig::init`] for the block options; if `in_channels != out_channels` with
    /// [`FNOConfig::separable`] or a skip that keeps the width (the identity or soft gating;
    /// [`BlockMlpConfig::skip`]'s default is soft gating); if [`FNOConfig::norm_groups`]
    /// does not divide a norm's channels; or if the norm is [`NormKind::AdaIn`]
    /// ([`FNOBlock::forward_to`] takes no embedding, as main's `UNO` gives none).
    pub fn init_block<const R: usize>(
        &self,
        in_channels: usize,
        out_channels: usize,
        device: &Device,
    ) -> FNOBlock<R> {
        self.validate(R - 2);
        assert!(
            !matches!(self.norm, Some(NormKind::AdaIn { .. })),
            "a block of its own takes no AdaIN embedding"
        );
        let preactivation = self.preactivation == Some(true);
        let first_norm = if preactivation {
            in_channels
        } else {
            out_channels
        };
        FNOBlock {
            conv: self.init_conv(in_channels, out_channels, device),
            conv_bias: self.init_conv_bias(in_channels, out_channels, device),
            fno_skip: self
                .init_original_skip(in_channels, out_channels, device)
                .map(Skip::Linear)
                .or_else(|| self.init_fno_skip(in_channels, out_channels, device)),
            channel_mlp: self.init_channel_mlp(out_channels, device),
            channel_mlp_skip: self.init_channel_mlp_skip(in_channels, out_channels, device),
            norms: self
                .init_norm(first_norm, device)
                .zip(self.init_norm(out_channels, device))
                .map(<[Norm; 2]>::from),
            activation: self.activation.clone().unwrap_or(Activation::Relu),
            tanh_stabilizer: self.tanh_stabilizer == Some(true),
            preactivation,
        }
    }

    // One layer's parts, from `i` to `o` channels, after `validate`; `None` where the options
    // ask for none.

    /// The spectral convolution.
    ///
    /// # Panics
    /// If it is separable and `i != o`; as [`SpectralConv::new_factorized`] and
    /// [`SpectralConv::with_modes`].
    fn init_conv<const R: usize>(&self, i: usize, o: usize, device: &Device) -> SpectralConv<R> {
        let stored = self.max_modes.as_deref().unwrap_or(&self.modes);
        let init = self.spectral_init.clone().unwrap_or_default();
        // `validate` rejects a factorisation with `separable`.
        let conv = match self.factorization {
            Some(f) => {
                SpectralConv::new_factorized(device, i, o, stored, f, self.rank.unwrap_or(1.0))
            }
            None if self.separable == Some(true) => {
                assert_eq!(i, o, "a separable convolution keeps the width");
                SpectralConv::new_separable(device, i, stored, init)
            }
            None => SpectralConv::new_with_init(device, i, o, stored, init),
        };
        let conv = conv.with_precision(self.fno_block_precision.clone());
        match self.max_modes {
            Some(_) => conv.with_modes(&self.modes),
            None => conv,
        }
    }

    /// The convolution's bias, `[o]`: 2.0.0's `init_std="auto"`, √(2 / (in + out)), times a
    /// standard normal.
    fn init_conv_bias(&self, i: usize, o: usize, device: &Device) -> Option<Param<Tensor<1>>> {
        (self.conv_bias == Some(true)).then(|| {
            let std = (2.0 / (i + o) as f64).sqrt();
            Initializer::Normal { mean: 0.0, std }.init([o], device)
        })
    }

    /// The original block's skip, a pointwise convolution with bias, when none is configured.
    fn init_original_skip(&self, i: usize, o: usize, device: &Device) -> Option<Conv1d> {
        (self.fno_skip.is_none()).then(|| Conv1dConfig::new(i, o, 1).init(device))
    }

    /// The configured FNO skip ([`FNOConfig::fno_skip`], [`FNOConfig::conv_bias_kernel`]).
    fn init_fno_skip<const R: usize>(
        &self,
        i: usize,
        o: usize,
        device: &Device,
    ) -> Option<Skip<R>> {
        match self.conv_bias_kernel.unwrap_or(1) {
            1 => self.fno_skip.as_ref()?.init(i, o, device),
            k => Some(Skip::local(i, o, k, device)),
        }
    }

    /// The channel MLP, on the layer's output width `o`.
    fn init_channel_mlp(&self, o: usize, device: &Device) -> Option<ChannelMlp> {
        let mlp = self.channel_mlp.as_ref()?;
        let hidden = (o as f64 * mlp.expansion).round_ties_even() as usize;
        Some(
            ChannelMlpConfig::new(o, o, hidden)
                .with_dropout(mlp.dropout.unwrap_or(0.0))
                .init(device),
        )
    }

    /// The channel MLP's skip, from the layer's input to its output.
    fn init_channel_mlp_skip<const R: usize>(
        &self,
        i: usize,
        o: usize,
        device: &Device,
    ) -> Option<Skip<R>> {
        self.channel_mlp.as_ref()?.skip.as_ref()?.init(i, o, device)
    }

    /// One of the layer's two norms.
    fn init_norm(&self, channels: usize, device: &Device) -> Option<Norm> {
        let kind = self.norm.as_ref()?;
        Some(kind.init_grouped(channels, self.norm_groups, device))
    }

    /// The option checks of [`FNOConfig::init`] and [`FNOConfig::init_block`] for `d` spatial axes, before any weight is
    /// drawn. The layers check their own arguments (`init`'s Panics lists both).
    ///
    /// # Panics
    /// On the first rule broken.
    fn validate(&self, d: usize) {
        assert_eq!(
            self.modes.len(),
            d,
            "FNO<{}> needs {d} modes, config has {}",
            d + 2,
            self.modes.len()
        );
        if let Some(PositionalEmbedding::GridNd(grid)) = &self.positional_embedding {
            assert_eq!(grid.boundaries.len(), d, "the grid needs {d} axes");
        }
        if let Some(fractions) = &self.domain_padding {
            assert_eq!(fractions.len(), d, "domain_padding needs {d} axes");
        }
        if let Some(factors) = &self.resolution_scaling_factor {
            assert!(
                factors.len() == self.n_layers
                    && factors
                        .iter()
                        .all(|f| f.len() == d && f.iter().all(|&r| r > 0.0)),
                "resolution_scaling_factor needs {} layers of {d} positive factors",
                self.n_layers
            );
            // 2.0.0 crops by one layer's factor: its unpad lookup fails with several layers.
            let scales = factors.iter().flatten().any(|&r| r != 1.0);
            assert!(
                self.nonzero_domain_padding().is_empty() || !scales || self.n_layers == 1,
                "domain_padding with resolution_scaling_factor needs a one-layer FNO (as 2.0.0)"
            );
        }
        assert!(
            self.projection_width() > 0,
            "the projection ratio gives a width of 0"
        );
        assert!(
            self.rank.is_none() || self.factorization.is_some(),
            "rank is set without a factorization"
        );
        assert!(
            self.conv_bias_kernel.unwrap_or(1) == 1
                || matches!(self.fno_skip, Some(SkipKind::Linear)),
            "conv_bias_kernel needs fno_skip = Some(Linear)"
        );
        assert!(
            self.norm_groups.is_none() || self.norm.is_some(),
            "norm_groups needs a group norm, not None"
        );
        assert!(
            self.factorization.is_none() || self.separable != Some(true),
            "a factorised separable weight is not supported"
        );
    }

    /// [`FNOConfig::domain_padding`], empty when unset or when the fractions do not sum above
    /// 0: 2.0.0 then builds no `DomainPadding`.
    fn nonzero_domain_padding(&self) -> Vec<f64> {
        self.domain_padding
            .clone()
            .filter(|f| f.iter().sum::<f64>() > 0.0)
            .unwrap_or_default()
    }

    /// `⌊r · W⌋`: Python's `int(r · W)`, truncated, as 2.0.0.
    fn ratio_width(&self, r: f64) -> usize {
        (r * self.hidden_channels as f64) as usize
    }

    /// The projection's hidden width ([`FNOConfig::projection_channel_ratio`]).
    fn projection_width(&self) -> usize {
        self.projection_channel_ratio
            .map_or(128, |r| self.ratio_width(r))
    }
}

/// The coordinate channels `embedding` appends in `d` spatial dimensions: `d`, or 0 when
/// [`PositionalEmbedding::Disabled`].
pub(crate) fn coord_channels(embedding: Option<&PositionalEmbedding>, d: usize) -> usize {
    match embedding {
        Some(PositionalEmbedding::Disabled) => 0,
        None | Some(PositionalEmbedding::GridNd(_)) => d,
    }
}
