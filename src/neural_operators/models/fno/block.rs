//! One Fourier layer, 2.0.0's `FNOBlocks` at one index (`fno_block.py`): its forward on
//! borrowed parts, [`BlockRef`], and [`FNOBlock`], one block that owns them (library CM2.2b).
//!
//! The [`FNO`](super::FNO) keeps its layers' parts in flat lists, whose names are its saved
//! weights' paths, and borrows them as a `BlockRef` per layer; a model of blocks that change
//! the width (main's `UNO`) holds [`FNOBlock`]s. Both run the one forward here.

use burn::{
    Tensor,
    module::{Module, Param},
    nn::conv::Conv1d,
    tensor::activation::tanh,
};

#[cfg(doc)]
use super::FNOConfig;
#[cfg(doc)]
use crate::neural_operators::layers::resample::resample;
use crate::neural_operators::layers::{
    activation::Activation, channel_mlp::ChannelMlp, norm::Norm, pointwise::conv1x1,
    resample::resample_separable, skip::Skip, spectral_convolution::SpectralConv,
};

/// A block's FNO skip.
pub(super) enum FnoSkip<'a, const R: usize> {
    /// The original block's pointwise convolution with bias ([`FNOConfig::fno_skip`] `None`).
    Original(&'a Conv1d),
    /// The configured one.
    Configured(&'a Skip<R>),
}

/// One block's parts, borrowed from the model that owns them, and the block's forward.
pub(super) struct BlockRef<'a, const R: usize> {
    pub conv: &'a SpectralConv<R>,
    /// The convolution's bias, `[out]` ([`FNOConfig::conv_bias`]).
    pub conv_bias: Option<&'a Param<Tensor<1>>>,
    /// `None` when [`SkipKind::Disabled`](crate::neural_operators::layers::skip::SkipKind).
    pub fno_skip: Option<FnoSkip<'a, R>>,
    pub channel_mlp: Option<&'a ChannelMlp>,
    pub channel_mlp_skip: Option<&'a Skip<R>>,
    /// The block's two norms.
    pub norms: Option<[&'a Norm; 2]>,
    /// The skips' resize onto the output's extents (library CM2.2f): [`resample`] in the
    /// FNO's layers (their bits), [`resample_separable`] in an [`FNOBlock`] (a backward on
    /// every backend).
    pub resize: fn(Tensor<R>, &[usize]) -> Tensor<R>,
    pub activation: &'a Activation,
    /// [`FNOConfig::tanh_stabilizer`].
    pub tanh_stabilizer: bool,
    /// [`FNOConfig::preactivation`].
    pub preactivation: bool,
    /// Whether the sum of the convolution and the skip is activated: not in a model's last
    /// block (2.0.0's `index == n_layers - 1`).
    pub activate: bool,
    /// Whether a post-activation block activates again after its channel MLP.
    pub activate_again: bool,
}

impl<const R: usize> BlockRef<'_, R> {
    /// `[B, in, s..]` → `[B, out, extents..]`, the output on the spatial extents `out`;
    /// `embedding` (`[embed_dim]`) conditions AdaIN, the other norms ignore it.
    ///
    /// # Panics
    /// If the norm is AdaIN and `embedding` is `None`; as [`SpectralConv::forward_to`].
    pub fn forward(&self, x: Tensor<R>, embedding: Option<&Tensor<1>>, out: &[usize]) -> Tensor<R> {
        if self.preactivation {
            self.pre_activation(x, embedding, out)
        } else {
            self.post_activation(x, embedding, out)
        }
    }

    /// 2.0.0's `forward_with_postactivation`. With every option absent: `act(conv(x) + w(x))`,
    /// the activation skipped after the last block.
    fn post_activation(
        &self,
        x: Tensor<R>,
        embedding: Option<&Tensor<1>>,
        out: &[usize],
    ) -> Tensor<R> {
        let mlp_skip = self.channel_mlp_skip(&x, out);
        let x_fno = self.norm(0, self.spectral(x.clone(), out), embedding);
        let mut x = plus(x_fno, self.fno_skip(x).map(|s| (self.resize)(s, out)));
        if self.activate {
            x = self.activation.apply(x);
        }
        x = self.norm(1, self.channel_mlp(x, mlp_skip), embedding);
        if self.activate_again {
            x = self.activation.apply(x);
        }
        x
    }

    /// 2.0.0's `forward_with_preactivation`.
    fn pre_activation(
        &self,
        x: Tensor<R>,
        embedding: Option<&Tensor<1>>,
        out: &[usize],
    ) -> Tensor<R> {
        let x = self.norm(0, self.activation.apply(x), embedding);
        let mlp_skip = self.channel_mlp_skip(&x, out);
        let x_fno = self.spectral(x.clone(), out);
        let mut x = plus(x_fno, self.fno_skip(x).map(|s| (self.resize)(s, out)));
        if self.activate {
            x = self.activation.apply(x);
        }
        let x = self.norm(1, x, embedding);
        self.channel_mlp(x, mlp_skip)
    }

    /// The spectral convolution of `x` onto the extents `out`: `tanh` first with
    /// [`FNOConfig::tanh_stabilizer`], the bias after with [`FNOConfig::conv_bias`], as in
    /// 2.0.0's `FNOBlocks`; the convolution alone with neither.
    fn spectral(&self, x: Tensor<R>, out: &[usize]) -> Tensor<R> {
        let x = if self.tanh_stabilizer { tanh(x) } else { x };
        let y = self.conv.forward_to(x, out);
        match self.conv_bias {
            Some(bias) => {
                let mut shape = [1; R];
                shape[1] = bias.dims()[0];
                y + bias.val().reshape(shape)
            }
            None => y,
        }
    }

    /// The FNO skip of `x`, on `x`'s extents, if the block has one.
    fn fno_skip(&self, x: Tensor<R>) -> Option<Tensor<R>> {
        self.fno_skip.as_ref().map(|skip| match skip {
            FnoSkip::Original(w) => conv1x1(w, x),
            FnoSkip::Configured(skip) => skip.forward(x),
        })
    }

    /// The channel MLP's skip of `x`, resampled onto the extents `out`, if the block has one.
    fn channel_mlp_skip(&self, x: &Tensor<R>, out: &[usize]) -> Option<Tensor<R>> {
        self.channel_mlp_skip
            .map(|skip| (self.resize)(skip.forward(x.clone()), out))
    }

    /// The channel MLP plus its skip, or `x` unchanged without an MLP.
    fn channel_mlp(&self, x: Tensor<R>, skip: Option<Tensor<R>>) -> Tensor<R> {
        match self.channel_mlp {
            Some(mlp) => plus(mlp.forward(x), skip),
            None => x,
        }
    }

    /// Norm `k` of the block's two, or `x` unchanged without a norm.
    fn norm(&self, k: usize, x: Tensor<R>, embedding: Option<&Tensor<1>>) -> Tensor<R> {
        match self.norms {
            Some(norms) => norms[k].forward(x, embedding),
            None => x,
        }
    }
}

/// `x + skip`, or `x` without a skip.
fn plus<const R: usize>(x: Tensor<R>, skip: Option<Tensor<R>>) -> Tensor<R> {
    match skip {
        Some(skip) => x + skip,
        None => x,
    }
}

/// One Fourier layer from `in` to `out` channels, main's `FNOBlocks(in, out, n_layers=1)`:
/// the layer a model stacks when the width or the resolution changes between layers (library
/// CM2.2b). As main's, it is its own last layer, so no activation closes it. Built by
/// [`FNOConfig::init_block`].
///
/// It differs from main's default (`enforce_hermitian_symmetry`) where the output's extents
/// change and the kept modes fill its last axis (library CM2.0c).
#[derive(Module, Debug)]
pub struct FNOBlock<const R: usize> {
    pub(super) conv: SpectralConv<R>,
    pub(super) conv_bias: Option<Param<Tensor<1>>>,
    /// The configured skip, or the original block's as a [`Skip::Linear`] with a bias.
    pub(super) fno_skip: Option<Skip<R>>,
    pub(super) channel_mlp: Option<ChannelMlp>,
    pub(super) channel_mlp_skip: Option<Skip<R>>,
    pub(super) norms: Option<[Norm; 2]>,
    #[module(skip)]
    pub(super) activation: Activation,
    pub(super) tanh_stabilizer: bool,
    pub(super) preactivation: bool,
}

impl<const R: usize> FNOBlock<R> {
    /// `[B, in, s..]` → `[B, out, extents..]`, channels first, the output on the spatial
    /// extents `out`: the convolution by [`SpectralConv::forward_to`], the skips by
    /// [`resample_separable`], which every backend differentiates (in 2D not the FNO's
    /// resize, Burn's bicubic: the two agree up to rounding; library CM2.2f).
    ///
    /// # Panics
    /// If `x` is not `in` channels wide, if `out` has not `R - 2` positive entries, if the
    /// modes do not fit `x`'s grid ([`SpectralConv::forward_to`]).
    pub fn forward_to(&self, x: Tensor<R>, out: &[usize]) -> Tensor<R> {
        BlockRef {
            conv: &self.conv,
            conv_bias: self.conv_bias.as_ref(),
            fno_skip: self.fno_skip.as_ref().map(FnoSkip::Configured),
            channel_mlp: self.channel_mlp.as_ref(),
            channel_mlp_skip: self.channel_mlp_skip.as_ref(),
            norms: self.norms.as_ref().map(|norms| norms.each_ref()),
            resize: resample_separable,
            activation: &self.activation,
            tanh_stabilizer: self.tanh_stabilizer,
            preactivation: self.preactivation,
            activate: false,
            activate_again: false,
        }
        .forward(x, None, out)
    }
}
