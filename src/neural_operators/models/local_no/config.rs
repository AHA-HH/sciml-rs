//! [`LocalNOConfig`]: the hyperparameters of a [`LocalNO`] and its `init` (library CM2.3b2).

use burn::{config::Config, tensor::Device};

use super::{LocalNO, LocalNOBlock};
use crate::neural_operators::{
    layers::{
        activation::Activation,
        channel_mlp::{ChannelMlp, ChannelMlpConfig},
        differential_conv::{ConvPadding, FiniteDiffConvConfig},
        disco::EquidistantDiscoConv2dConfig,
        embedding::{PositionalEmbedding, coord_channels},
        norm::NormKind,
        skip::SkipKind,
        spectral_convolution::{Factorization, SpectralInit},
    },
    models::fno::{BlockMlpConfig, FNOConfig},
};

/// Hyperparameters of a [`LocalNO`], main's `LocalNO` (`neuraloperator` at `a6648ee`,
/// `models/local_no.py`).
///
/// The spatial dimension `D` is the length of [`LocalNOConfig::modes`]; [`LocalNOConfig::init`]
/// builds a `LocalNO<R>` with `R = D + 2`. A field shared with [`FNOConfig`] has its name and
/// meaning. The defaults are main's but for the coordinate grid
/// ([`LocalNOConfig::positional_embedding`]).
#[derive(Config, Debug)]
pub struct LocalNOConfig {
    /// Input data channels `C`, without coordinates ([`FNOConfig::data_channels`]).
    pub data_channels: usize,
    /// Output channels of the projection.
    pub out_channels: usize,
    /// The blocks' width `W`.
    pub hidden_channels: usize,
    /// Modes per spatial axis, counted as [`FNOConfig::modes`] (CONVENTIONS §5; main's
    /// `n_modes` counts both signs).
    pub modes: Vec<usize>,
    /// Main's `default_in_shape`, one extent per spatial axis: the grid the DISCO filters are
    /// built for, and whose first extent sets the differential's grid width,
    /// `1 / (s / default_in_shape[0])` for an input whose last axis has `s` points.
    pub default_in_shape: Vec<usize>,
    /// Number of blocks.
    #[config(default = 4)]
    pub n_layers: usize,
    /// Which blocks have a DISCO convolution, one flag per block; `None` is every block (main's
    /// `True`). 2D only.
    pub disco_layers: Option<Vec<bool>>,
    /// Which blocks have a finite-difference convolution, one flag per block; `None` is every
    /// block (main's `True`). 1D to 3D.
    pub diff_layers: Option<Vec<bool>>,
    /// The DISCO basis's radial and angular counts
    /// ([`EquidistantDiscoConv2dConfig::kernel_shape`]).
    #[config(default = "[2, 4]")]
    pub disco_kernel_shape: [usize; 2],
    /// The DISCO filters' support radius ([`EquidistantDiscoConv2dConfig::radius_cutoff`]);
    /// `None` is main's default.
    pub radius_cutoff: Option<f64>,
    /// The domain's extent per axis ([`EquidistantDiscoConv2dConfig::domain_length`]).
    #[config(default = "[2.0, 2.0]")]
    pub domain_length: [f64; 2],
    /// The DISCO convolutions' groups.
    #[config(default = 1)]
    pub disco_groups: usize,
    /// Whether the DISCO convolutions have a bias.
    #[config(default = true)]
    pub disco_bias: bool,
    /// The finite-difference convolutions' padding (main's `conv_padding_mode`; the DISCO
    /// convolutions always pad with zeros, as main's).
    #[config(default = "ConvPadding::Periodic")]
    pub conv_padding: ConvPadding,
    /// The finite-difference kernel's extent, odd (main's `fin_diff_kernel_size`).
    #[config(default = 3)]
    pub fin_diff_kernel_size: usize,
    /// Whether a finite-difference convolution mixes the channels (main's `mix_derivatives`);
    /// without, one group per channel.
    #[config(default = true)]
    pub mix_derivatives: bool,
    /// The lifting's hidden width as a multiple of [`LocalNOConfig::hidden_channels`], truncated
    /// (main's `int`); 0 makes the lifting one layer.
    #[config(default = 2.0)]
    pub lifting_channel_ratio: f64,
    /// The projection's hidden width as a multiple of [`LocalNOConfig::hidden_channels`],
    /// truncated.
    #[config(default = 2.0)]
    pub projection_channel_ratio: f64,
    /// The coordinate channels, as [`FNOConfig::positional_embedding`]: `None` is CONVENTIONS
    /// §2's grid. Main's default is [`PositionalEmbedding::GridNd`] on the unit grid.
    pub positional_embedding: Option<PositionalEmbedding>,
    /// The nonlinearity of the blocks, the lifting and the projection (main's
    /// `non_linearity`).
    #[config(default = "Activation::Gelu")]
    pub activation: Activation,
    /// A norm, one per block, two with a channel MLP ([`FNOConfig::norm`]); not
    /// [`NormKind::AdaIn`].
    pub norm: Option<NormKind>,
    /// The groups of [`NormKind::Group`] ([`FNOConfig::norm_groups`]).
    pub norm_groups: Option<usize>,
    /// Each block's channel MLP ([`FNOConfig::channel_mlp`]); `None` is none, main's
    /// `use_channel_mlp=False`.
    pub channel_mlp: Option<BlockMlpConfig>,
    /// The skip added to each block's convolution (main's `local_no_skip`).
    #[config(default = "SkipKind::Linear")]
    pub local_no_skip: SkipKind,
    /// Each block's scaling factors, one per spatial axis: block `i` maps extent `s` to
    /// `round(s · r)`, half to even. `None` is none.
    pub resolution_scaling_factor: Option<Vec<Vec<f64>>>,
    /// Zeros on both ends of each axis, a fraction of its extent ([`FNOConfig::domain_padding`]),
    /// cropped by the product of the blocks' factors. `None` is none.
    pub domain_padding: Option<Vec<f64>>,
    /// `tanh` before each block's convolution (main's `stabilizer="tanh"`); with
    /// post-activation the local terms take it too, as main's.
    #[config(default = false)]
    pub tanh_stabilizer: bool,
    /// The modes stored ([`FNOConfig::max_modes`]).
    pub max_modes: Option<Vec<usize>>,
    /// Factorised spectral weights ([`FNOConfig::factorization`]).
    pub factorization: Option<Factorization>,
    /// Their rank ([`FNOConfig::rank`]).
    pub rank: Option<f64>,
    /// Separable spectral weights ([`FNOConfig::separable`]).
    #[config(default = false)]
    pub separable: bool,
    /// Activation and norm before the convolution ([`FNOConfig::preactivation`]); not with a
    /// finite-difference convolution, where main's block fails (`default_grid_res`).
    #[config(default = false)]
    pub preactivation: bool,
}

impl LocalNOConfig {
    /// Builds a `LocalNO<R>` on `device`, with freshly initialised weights from main's
    /// distributions ([`SpectralInit::NeuralopAuto`] for the spectral ones).
    ///
    /// # Panics
    /// If there is no block; if [`LocalNOConfig::modes`], [`LocalNOConfig::default_in_shape`] or
    /// a list per axis (factors, padding, grid boundaries) has not `R - 2` entries, or a per-block
    /// list not [`LocalNOConfig::n_layers`]; if a factor is not positive; if a block has a DISCO
    /// convolution outside 2D, a finite-difference one above 3D or with
    /// [`LocalNOConfig::preactivation`]; with [`NormKind::AdaIn`]; and as
    /// [`FNOConfig::init_block`], [`FiniteDiffConvConfig::init`] and
    /// [`EquidistantDiscoConv2dConfig::init`] for each block.
    pub fn init<const R: usize>(&self, device: &Device) -> LocalNO<R> {
        let d = R - 2;
        self.validate(d);
        let w = self.hidden_channels;
        let disco = flags(&self.disco_layers, self.n_layers);
        let diff = flags(&self.diff_layers, self.n_layers);
        let layer = self.layer_config();
        let n_norms = if self.channel_mlp.is_some() { 2 } else { 1 };
        let blocks = (0..self.n_layers)
            .map(|i| LocalNOBlock {
                block: layer.init_block(w, w, device),
                norms: (self.norm.iter())
                    .flat_map(|kind| {
                        (0..n_norms).map(|_| kind.init_grouped(w, self.norm_groups, device))
                    })
                    .collect(),
                differential: diff[i].then(|| {
                    FiniteDiffConvConfig::new(w, w)
                        .with_kernel_size(self.fin_diff_kernel_size)
                        .with_groups(if self.mix_derivatives { 1 } else { w })
                        .with_padding(self.conv_padding)
                        .init(device)
                }),
                disco: disco[i].then(|| {
                    let shape = [self.default_in_shape[0], self.default_in_shape[1]];
                    EquidistantDiscoConv2dConfig::new(w, w, shape, shape)
                        .with_kernel_shape(self.disco_kernel_shape)
                        .with_domain_length(self.domain_length)
                        .with_radius_cutoff(self.radius_cutoff)
                        .with_groups(self.disco_groups)
                        .with_bias(self.disco_bias)
                        .init(device)
                }),
                default_extent: self.default_in_shape[0],
            })
            .collect();
        let coordinates = coord_channels(self.positional_embedding.as_ref(), d);
        LocalNO {
            lifting: self.lifting(self.data_channels + coordinates, device),
            blocks,
            projection: ChannelMlpConfig::new(w, self.out_channels, self.ratio_width(false))
                .with_activation(self.activation.clone())
                .init(device),
            data_channels: self.data_channels,
            positional_embedding: self.positional_embedding.clone(),
            domain_padding: (self.domain_padding.clone())
                .filter(|fractions| fractions.iter().sum::<f64>() > 0.0),
            scaling: self.resolution_scaling_factor.clone().unwrap_or_default(),
        }
    }

    /// Main's lifting from `i` channels: two layers through `int(ratio · W)`, or one without.
    fn lifting(&self, i: usize, device: &Device) -> ChannelMlp {
        let w = self.hidden_channels;
        let hidden = self.ratio_width(true);
        let config = if hidden > 0 {
            ChannelMlpConfig::new(i, w, hidden)
        } else {
            ChannelMlpConfig::new(i, w, w).with_n_layers(1)
        };
        config.with_activation(self.activation.clone()).init(device)
    }

    /// The lifting's (`lifting`) or the projection's hidden width, `int(ratio · W)`.
    fn ratio_width(&self, lifting: bool) -> usize {
        let ratio = if lifting {
            self.lifting_channel_ratio
        } else {
            self.projection_channel_ratio
        };
        (ratio * self.hidden_channels as f64) as usize
    }

    /// A block as a one-layer FNO, without norms (the LocalNO builds its own), whose options
    /// [`FNOConfig::init_block`] reads.
    fn layer_config(&self) -> FNOConfig {
        FNOConfig::new(self.modes.clone(), self.data_channels, self.out_channels)
            .with_n_layers(1)
            .with_spectral_init(Some(SpectralInit::NeuralopAuto))
            .with_conv_bias(Some(true))
            .with_activation(Some(self.activation.clone()))
            .with_fno_skip(Some(self.local_no_skip.clone()))
            .with_channel_mlp(self.channel_mlp.clone())
            .with_tanh_stabilizer(Some(self.tanh_stabilizer))
            .with_preactivation(Some(self.preactivation))
            .with_max_modes(self.max_modes.clone())
            .with_separable(Some(self.separable))
            .with_factorization(self.factorization)
            .with_rank(self.rank)
    }

    /// The checks of [`LocalNOConfig::init`] for `d` spatial axes that no layer makes itself.
    fn validate(&self, d: usize) {
        let n = self.n_layers;
        assert!(n > 0, "a LocalNO needs at least one layer");
        assert_eq!(self.modes.len(), d, "LocalNO<{}> needs {d} modes", d + 2);
        assert_eq!(
            self.default_in_shape.len(),
            d,
            "default_in_shape needs {d} extents"
        );
        for (name, list) in [("disco", &self.disco_layers), ("diff", &self.diff_layers)] {
            if let Some(list) = list {
                assert_eq!(list.len(), n, "{name}_layers needs {n} flags");
            }
        }
        let disco = flags(&self.disco_layers, n).contains(&true);
        let diff = flags(&self.diff_layers, n).contains(&true);
        assert!(!disco || d == 2, "DISCO layers are 2D only (main's)");
        assert!(
            !diff || d <= 3,
            "differential layers are 1D to 3D only (main's)"
        );
        assert!(
            !(diff && self.preactivation),
            "pre-activation with a differential layer: main's block fails (`default_grid_res`)"
        );
        assert!(
            !matches!(self.norm, Some(NormKind::AdaIn { .. })),
            "a LocalNO takes no AdaIN embedding"
        );
        if let Some(PositionalEmbedding::GridNd(grid)) = &self.positional_embedding {
            assert_eq!(grid.boundaries.len(), d, "the grid needs {d} axes");
        }
        if let Some(fractions) = &self.domain_padding {
            assert_eq!(fractions.len(), d, "domain_padding needs {d} axes");
        }
        if let Some(factors) = &self.resolution_scaling_factor {
            assert!(
                factors.len() == n
                    && factors
                        .iter()
                        .all(|f| f.len() == d && f.iter().all(|&r| r > 0.0)),
                "resolution_scaling_factor needs {n} layers of {d} positive factors"
            );
        }
    }
}

/// The per-block `flags`, `None` every one of `n` blocks.
fn flags(flags: &Option<Vec<bool>>, n: usize) -> Vec<bool> {
    flags.clone().unwrap_or_else(|| vec![true; n])
}
