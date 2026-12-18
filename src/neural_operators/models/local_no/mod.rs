//! The local neural operator (Liu-Schiaffini, Berner, Bonev, Kurth, Azizzadenesheli, Anandkumar,
//! ICML 2024, arXiv:2402.16845) as `neuraloperator` main builds it (`models/local_no.py`,
//! `layers/local_no_block.py`; library CM2.3b2): Fourier layers with a finite-difference and a
//! DISCO convolution beside each spectral one.

use burn::{Tensor, module::Module, tensor::ops::PadMode};

use super::fno::{BlockRef, FNOBlock, LocalTerms};
use crate::neural_operators::layers::{
    channel_mlp::ChannelMlp,
    differential_conv::FiniteDiffConv,
    disco::EquidistantDiscoConv2d,
    domain_padding::{crop_ranges, domain_pads, total_scaling},
    embedding::{PositionalEmbedding, append_coordinates},
    layout::{to_channels_first, to_channels_last},
    norm::Norm,
    resample::scaled_extents,
};

mod config;
pub use config::LocalNOConfig;

#[cfg(test)]
mod tests;

/// A local neural operator on rank-`R` channels-last tensors `[B, s_1..s_D, C]` (CONVENTIONS
/// §1): a lifting, [`LocalNOConfig::n_layers`] blocks, a projection. Built by
/// [`LocalNOConfig::init`].
#[derive(Module, Debug)]
pub struct LocalNO<const R: usize> {
    lifting: ChannelMlp,
    blocks: Vec<LocalNOBlock<R>>,
    projection: ChannelMlp,
    data_channels: usize,
    /// [`LocalNOConfig::positional_embedding`].
    #[module(skip)]
    positional_embedding: Option<PositionalEmbedding>,
    /// [`LocalNOConfig::domain_padding`], `None` when unset or all zero.
    #[module(skip)]
    domain_padding: Option<Vec<f64>>,
    /// [`LocalNOConfig::resolution_scaling_factor`], empty when unset.
    #[module(skip)]
    scaling: Vec<Vec<f64>>,
}

/// One layer of a [`LocalNO`], main's `LocalNOBlocks` at one index: an [`FNOBlock`] without its
/// norms, the block's norms (one, or two with a channel MLP, as main's), and the local terms.
#[derive(Module, Debug)]
pub struct LocalNOBlock<const R: usize> {
    block: FNOBlock<R>,
    norms: Vec<Norm>,
    differential: Option<FiniteDiffConv<R>>,
    disco: Option<EquidistantDiscoConv2d>,
    /// [`LocalNOConfig::default_in_shape`]'s first extent.
    default_extent: usize,
}

impl<const R: usize> LocalNO<R> {
    /// `[B, spatial.., data_channels]` → `[B, spatial'.., out_channels]`, each extent `s`
    /// scaled layer by layer to `round(s · r)` with [`LocalNOConfig::resolution_scaling_factor`].
    ///
    /// The input carries data channels only: the model appends the coordinates for the input's
    /// own resolution ([`LocalNOConfig::positional_embedding`]). Any resolution runs; the DISCO
    /// filters and the differential's grid width are those of
    /// [`LocalNOConfig::default_in_shape`], as main's.
    ///
    /// # Panics
    /// If the input's last axis is not [`LocalNOConfig::data_channels`] wide, if the modes do not
    /// fit a layer's grid
    /// ([`SpectralConv::forward_to`](crate::neural_operators::layers::spectral_convolution::SpectralConv::forward_to)),
    /// or if the domain padding's crop leaves nothing.
    pub fn forward(&self, x: Tensor<R>) -> Tensor<R> {
        let channels = x.dims()[R - 1];
        assert_eq!(
            channels, self.data_channels,
            "LocalNO<{R}> expects data_channels = {} input channels, got {channels}; the model \
             generates the grid coordinates, so inputs must not include them",
            self.data_channels
        );
        let x = append_coordinates(x, self.positional_embedding.as_ref());
        let mut x = self.lifting.forward(to_channels_first(x));

        let pads = (self.domain_padding.as_ref()).map(|fractions| domain_pads(x.dims(), fractions));
        if let Some(pads) = pads {
            x = x.pad(pads.map(|p| (p, p)), PadMode::Constant(0.0));
        }
        let last = self.blocks.len() - 1;
        for (i, block) in self.blocks.iter().enumerate() {
            let out = match self.scaling.get(i) {
                Some(factors) => scaled_extents(&x.dims()[2..], factors),
                None => x.dims()[2..].to_vec(),
            };
            x = block.forward(x, i == last, &out);
        }
        if let Some(pads) = pads {
            let ranges = crop_ranges(x.dims(), pads, &total_scaling(&self.scaling, R - 2));
            x = x.slice(ranges);
        }
        to_channels_last(self.projection.forward(x))
    }
}

impl<const R: usize> LocalNOBlock<R> {
    /// `[B, W, s..]` → `[B, W, out..]`; `last` for the model's last layer, after which main
    /// activates only a post-activation block with a channel MLP.
    fn forward(&self, x: Tensor<R>, last: bool, out: &[usize]) -> Tensor<R> {
        let b = &self.block;
        let (activate, activate_again) =
            activations(b.preactivation, b.channel_mlp.is_some(), last);
        BlockRef {
            norms: [self.norms.first(), self.norms.get(1)],
            local: Some(LocalTerms {
                differential: self.differential.as_ref(),
                disco: self.disco.as_ref(),
                default_extent: self.default_extent,
            }),
            activate,
            activate_again,
            ..b.block_ref()
        }
        .forward(x, None, out)
    }
}

/// Main's `LocalNOBlocks` activations of a block, `(activate, activate_again)`: post-activation
/// activates after the skip unless it is the `last` block without a channel MLP (`mlp`), and
/// again after the MLP unless last; pre-activation activates before the MLP's norm unless last.
fn activations(preactivation: bool, mlp: bool, last: bool) -> (bool, bool) {
    if preactivation {
        (mlp && !last, false)
    } else {
        (mlp || !last, mlp && !last)
    }
}
