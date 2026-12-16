//! The U-shaped neural operator (Rahman, Ross, Azizzadenesheli, TMLR 2023, arXiv:2204.11127)
//! as `neuraloperator` main builds it (`models/uno.py`; library CM2.2c): Fourier layers that
//! change the width and the resolution, with horizontal skips between them.

use burn::{Tensor, module::Module, tensor::ops::PadMode};

use super::fno::{
    FNOBlock, PositionalEmbedding, append_coordinates, to_channels_first, to_channels_last,
};
use crate::neural_operators::layers::{
    channel_mlp::ChannelMlp,
    resample::{resample, scaled},
    skip::Skip,
};

mod config;
pub use config::UNOConfig;

/// A U-shaped neural operator on rank-`R` channels-last tensors `[B, s_1..s_D, C]`
/// (CONVENTIONS §1): a lifting, one [`FNOBlock`] per layer, a projection. Built by
/// [`UNOConfig::init`].
///
/// It differs from main's default (`enforce_hermitian_symmetry`) in a layer that changes the
/// resolution and whose kept modes fill its output's last axis ([`FNOBlock`]).
#[derive(Module, Debug)]
pub struct UNO<const R: usize> {
    lifting: ChannelMlp,
    blocks: Vec<FNOBlock<R>>,
    /// The map on layer `i`'s output, if a later layer takes it.
    horizontal_skips: Vec<Option<Skip<R>>>,
    projection: ChannelMlp,
    data_channels: usize,
    /// The layer whose output layer `i` also takes ([`UNOConfig::horizontal_skips`]).
    #[module(skip)]
    sources: Vec<Option<usize>>,
    /// [`UNOConfig::positional_embedding`].
    #[module(skip)]
    positional_embedding: Option<PositionalEmbedding>,
    /// [`UNOConfig::domain_padding`].
    #[module(skip)]
    domain_padding: Option<Vec<f64>>,
    /// [`UNOConfig::resolution_scaling_factor`].
    #[module(skip)]
    scaling: Vec<Vec<f64>>,
}

impl<const R: usize> UNO<R> {
    /// `[B, spatial.., data_channels]` → `[B, scaled spatial.., out_channels]`: each extent `s`
    /// times the product `r` of its axis's factors, `round(s · r)` half to even. With
    /// [`UNOConfig::domain_padding`], `p` zeros per side, `round((s + 2p) · r) − 2 round(p · r)`.
    ///
    /// The input carries data channels only: the model appends the coordinates for the input's
    /// own resolution ([`UNOConfig::positional_embedding`]).
    ///
    /// # Panics
    /// If the input's last axis is not [`UNOConfig::data_channels`] wide, if a layer's modes do
    /// not fit its input's grid
    /// ([`SpectralConv::forward_to`](crate::neural_operators::layers::spectral_convolution::SpectralConv::forward_to)),
    /// or if a factor takes an extent to 0.
    pub fn forward(&self, x: Tensor<R>) -> Tensor<R> {
        let channels = x.dims()[R - 1];
        assert_eq!(
            channels, self.data_channels,
            "UNO<{R}> expects data_channels = {} input channels, got {channels}; the model \
             generates the grid coordinates, so inputs must not include them",
            self.data_channels
        );
        let x = append_coordinates(x, self.positional_embedding.as_ref());
        let mut x = self.lifting.forward(to_channels_first(x));

        let dims = x.dims();
        let pads: Option<[usize; R]> = self.domain_padding.as_ref().map(|fractions| {
            core::array::from_fn(|i| {
                if i < 2 {
                    0
                } else {
                    scaled(dims[i], fractions[i - 2])
                }
            })
        });
        if let Some(pads) = pads {
            x = x.pad(pads.map(|p| (p, p)), PadMode::Constant(0.0));
        }

        let factor: Vec<f64> = (0..R - 2)
            .map(|a| self.scaling.iter().map(|f| f[a]).product())
            .collect();
        x = self.layers(x, &factor);

        if let Some(pads) = pads {
            let dims = x.dims();
            let kept: [core::ops::Range<usize>; R] = core::array::from_fn(|i| {
                let lo = if i < 2 {
                    0
                } else {
                    scaled(pads[i], factor[i - 2])
                };
                lo..dims[i] - lo
            });
            x = x.slice(kept);
        }
        to_channels_last(self.projection.forward(x))
    }

    /// The Fourier layers with their horizontal skips, `[B, W, s..]` → `[B, last width, s'..]`:
    /// each on its own scaled extents, the last on the input's times `factor`, the product of
    /// the layers' factors per axis.
    fn layers(&self, mut x: Tensor<R>, factor: &[f64]) -> Tensor<R> {
        let extents = |x: &Tensor<R>, factor: &[f64]| -> Vec<usize> {
            let spatial = x.dims().into_iter().skip(2);
            spatial.zip(factor).map(|(s, &r)| scaled(s, r)).collect()
        };
        let last = extents(&x, factor);
        let mut skipped: Vec<Option<Tensor<R>>> = Vec::with_capacity(self.blocks.len());
        for (i, block) in self.blocks.iter().enumerate() {
            let out = if i + 1 == self.blocks.len() {
                last.clone()
            } else {
                extents(&x, &self.scaling[i])
            };
            if let Some(a) = self.sources[i] {
                let skip = skipped[a].clone().expect("a source has a horizontal skip");
                let skip = resample(skip, &x.dims()[2..]);
                x = Tensor::cat(vec![x, skip], 1);
            }
            x = block.forward_to(x, &out);
            let skip = self.horizontal_skips[i].as_ref();
            skipped.push(skip.map(|skip| skip.forward(x.clone())));
        }
        x
    }
}

#[cfg(test)]
mod tests;
