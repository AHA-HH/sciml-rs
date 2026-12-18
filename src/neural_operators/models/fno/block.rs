//! One Fourier layer, 2.0.0's `FNOBlocks` at one index (`fno_block.py`): its forward on
//! borrowed parts, [`BlockRef`], and [`FNOBlock`], one block that owns them (library CM2.2b).
//!
//! The [`FNO`](super::FNO) keeps its layers' parts in flat lists, whose names are its saved
//! weights' paths, and borrows them as a `BlockRef` per layer; a model of blocks that change
//! the width (main's `UNO`) holds [`FNOBlock`]s. Both run the one forward here, and so does
//! main's `LocalNO` (library CM2.3b2), whose blocks add a local term ([`LocalTerms`]).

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
    activation::Activation, channel_mlp::ChannelMlp, differential_conv::FiniteDiffConv,
    disco::EquidistantDiscoConv2d, norm::Norm, pointwise::conv1x1, resample::resample_separable,
    skip::Skip, spectral_convolution::SpectralConv,
};

/// A block's FNO skip.
pub(in crate::neural_operators::models) enum FnoSkip<'a, const R: usize> {
    /// The original block's pointwise convolution with bias ([`FNOConfig::fno_skip`] `None`).
    Original(&'a Conv1d),
    /// The configured one.
    Configured(&'a Skip<R>),
}

/// One block's parts, borrowed from the model that owns them, and the block's forward.
pub(in crate::neural_operators::models) struct BlockRef<'a, const R: usize> {
    pub conv: &'a SpectralConv<R>,
    /// The convolution's bias, `[out]` ([`FNOConfig::conv_bias`]).
    pub conv_bias: Option<&'a Param<Tensor<1>>>,
    /// `None` when [`SkipKind::Disabled`](crate::neural_operators::layers::skip::SkipKind).
    pub fno_skip: Option<FnoSkip<'a, R>>,
    pub channel_mlp: Option<&'a ChannelMlp>,
    pub channel_mlp_skip: Option<&'a Skip<R>>,
    /// The block's norms: the first after the convolution (before it with
    /// [`FNOConfig::preactivation`]), the second after the channel MLP (before it).
    pub norms: [Option<&'a Norm>; 2],
    /// The local terms added to the convolution, a `LocalNO` block's; `None` in an FNO's.
    pub local: Option<LocalTerms<'a, R>>,
    /// The skips' and local terms' resize onto the output's extents (library CM2.2f):
    /// [`resample`] in the FNO's layers (their bits), [`resample_separable`] in an [`FNOBlock`]
    /// (a backward on every backend).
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
    pub(in crate::neural_operators::models) fn forward(
        &self,
        x: Tensor<R>,
        embedding: Option<&Tensor<1>>,
        out: &[usize],
    ) -> Tensor<R> {
        if self.preactivation {
            self.pre_activation(x, embedding, out)
        } else {
            self.post_activation(x, embedding, out)
        }
    }

    /// 2.0.0's `forward_with_postactivation`. With every option absent: `act(conv(x) + w(x))`,
    /// the activation skipped after the last block. A local term takes the convolution's
    /// (stabilised) input and is resampled onto `out`, then added before the first norm, as
    /// main's `LocalNOBlocks`.
    fn post_activation(
        &self,
        x: Tensor<R>,
        embedding: Option<&Tensor<1>>,
        out: &[usize],
    ) -> Tensor<R> {
        let mlp_skip = self.channel_mlp_skip(&x, out);
        let input = self.stabilised(x.clone());
        let mut x_fno = self.spectral(input.clone(), out);
        if let Some(local) = &self.local {
            for term in local.terms(&input).into_iter().flatten() {
                x_fno = x_fno + (self.resize)(term, out);
            }
        }
        let x_fno = self.norm(0, x_fno, embedding);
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

    /// 2.0.0's `forward_with_preactivation`. A local term takes the normed input, unstabilised,
    /// and is added to the skip before its resampling; without a skip it is dropped, as main's
    /// `LocalNOBlocks`.
    fn pre_activation(
        &self,
        x: Tensor<R>,
        embedding: Option<&Tensor<1>>,
        out: &[usize],
    ) -> Tensor<R> {
        let x = self.norm(0, self.activation.apply(x), embedding);
        let mlp_skip = self.channel_mlp_skip(&x, out);
        let x_fno = self.spectral(self.stabilised(x.clone()), out);
        let skip = self.fno_skip(x.clone()).map(|s| {
            // Main adds the local terms of the unstabilised input to the skip, not alone.
            let terms = self
                .local
                .as_ref()
                .map_or([None, None], |local| local.terms(&x));
            let s = terms.into_iter().flatten().fold(s, |s, t| s + t);
            (self.resize)(s, out)
        });
        let mut x = plus(x_fno, skip);
        if self.activate {
            x = self.activation.apply(x);
        }
        let x = self.norm(1, x, embedding);
        self.channel_mlp(x, mlp_skip)
    }

    /// The spectral convolution of `x` (already [`Self::stabilised`]) onto the extents `out`,
    /// the bias after with [`FNOConfig::conv_bias`], as in 2.0.0's `FNOBlocks`.
    fn spectral(&self, x: Tensor<R>, out: &[usize]) -> Tensor<R> {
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

    /// `tanh(x)` with [`FNOConfig::tanh_stabilizer`], else `x`: the convolution's input.
    fn stabilised(&self, x: Tensor<R>) -> Tensor<R> {
        if self.tanh_stabilizer { tanh(x) } else { x }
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

    /// Norm `k` of the block's two, or `x` unchanged without it.
    fn norm(&self, k: usize, x: Tensor<R>, embedding: Option<&Tensor<1>>) -> Tensor<R> {
        match self.norms[k] {
            Some(norm) => norm.forward(x, embedding),
            None => x,
        }
    }
}

/// A `LocalNO` block's local terms (main's `LocalNOBlocks`, library CM2.3b2): a finite-difference
/// and a DISCO convolution, either optional, of the block's input.
pub(in crate::neural_operators::models) struct LocalTerms<'a, const R: usize> {
    pub differential: Option<&'a FiniteDiffConv<R>>,
    /// Only in 2D (`R = 4`).
    pub disco: Option<&'a EquidistantDiscoConv2d>,
    /// Main's `default_in_shape[0]`: the differential's grid width is
    /// `1 / (s / default_in_shape[0])`, `s` the last axis's extent, as main's.
    pub default_extent: usize,
}

impl<const R: usize> LocalTerms<'_, R> {
    /// The differential and the DISCO term of `x` (`[B, C, s..]`), each on `x`'s extents.
    fn terms(&self, x: &Tensor<R>) -> [Option<Tensor<R>>; 2] {
        let differential = self.differential.map(|conv| {
            let s = x.dims()[R - 1];
            conv.forward(x.clone(), 1.0 / (s as f64 / self.default_extent as f64))
        });
        let disco = self.disco.map(|conv| {
            let d = x.dims();
            let y = conv.forward(x.clone().reshape([d[0], d[1], d[2], d[3]]));
            let e = y.dims();
            y.reshape(core::array::from_fn::<usize, R, _>(|i| e[i]))
        });
        [differential, disco]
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
    pub(in crate::neural_operators::models) conv: SpectralConv<R>,
    pub(in crate::neural_operators::models) conv_bias: Option<Param<Tensor<1>>>,
    /// The configured skip, or the original block's as a [`Skip::Linear`] with a bias.
    pub(in crate::neural_operators::models) fno_skip: Option<Skip<R>>,
    pub(in crate::neural_operators::models) channel_mlp: Option<ChannelMlp>,
    pub(in crate::neural_operators::models) channel_mlp_skip: Option<Skip<R>>,
    pub(in crate::neural_operators::models) norms: Option<[Norm; 2]>,
    #[module(skip)]
    pub(in crate::neural_operators::models) activation: Activation,
    pub(in crate::neural_operators::models) tanh_stabilizer: bool,
    pub(in crate::neural_operators::models) preactivation: bool,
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
        self.block_ref().forward(x, None, out)
    }

    /// The block on its borrowed parts: its norms, no local terms, the skips resized by
    /// [`resample_separable`], neither activation (as one `FNOBlocks` layer of main's alone).
    pub(in crate::neural_operators::models) fn block_ref(&self) -> BlockRef<'_, R> {
        BlockRef {
            conv: &self.conv,
            conv_bias: self.conv_bias.as_ref(),
            fno_skip: self.fno_skip.as_ref().map(FnoSkip::Configured),
            channel_mlp: self.channel_mlp.as_ref(),
            channel_mlp_skip: self.channel_mlp_skip.as_ref(),
            norms: self
                .norms
                .as_ref()
                .map_or([None, None], |norms| norms.each_ref().map(Some)),
            local: None,
            resize: resample_separable,
            activation: &self.activation,
            tanh_stabilizer: self.tanh_stabilizer,
            preactivation: self.preactivation,
            activate: false,
            activate_again: false,
        }
    }
}
