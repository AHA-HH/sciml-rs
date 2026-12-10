//! The Fourier Neural Operator, generic over tensor rank `R = D + 2`: [`FNOConfig`] and
//! [`FNO`].

use burn::{
    Tensor,
    module::{Module, Param},
    nn::{Linear, conv::Conv1d},
    tensor::{DType, Device, FloatDType, Int, activation::tanh, ops::PadMode},
};

use crate::neural_operators::layers::{
    channel_mlp::ChannelMlp,
    embedding::coordinate_channels,
    norm::Norm,
    pointwise::{conv1x1, linear_cf},
    resample::resample,
    skip::Skip,
    spectral_convolution::SpectralConv,
};

mod config;
/// The FNO's nonlinearity, [`FNOConfig::activation`]; defined in
/// [`layers::activation`](crate::neural_operators::layers::activation).
pub use crate::neural_operators::layers::activation::Activation;
use config::coord_channels;
pub use config::{BlockMlpConfig, FNOConfig, PositionalEmbedding};

/// A Fourier Neural Operator on rank-`R` channels-last tensors `[B, s_1..s_D, C]`
/// (CONVENTIONS §1): lifting `fc0`, [`FNOConfig::n_layers`] Fourier layers, projection
/// `fc1`, `fc2`. Built by [`FNOConfig::init`].
#[derive(Module, Debug)]
pub struct FNO<const R: usize> {
    fc0: Linear,
    conv: Vec<SpectralConv<R>>,
    /// The original FNO skip, a pointwise convolution with bias; empty when
    /// [`FNOConfig::fno_skip`] is set (then `fno_skips` holds the skips, none if disabled).
    w: Vec<Conv1d>,
    fc1: Linear,
    fc2: Linear,
    /// Zero cells appended to each spatial axis; 0 disables padding.
    /// Not a parameter, so it is not part of a saved checkpoint.
    padding: usize,
    /// The nonlinearity ([`FNOConfig::activation`]); not a parameter either.
    #[module(skip)]
    activation: Activation,
    // The block options (library CM1.3b), after the fields above so that their checkpoint
    // paths and parameter order are unchanged; empty with every option absent.
    /// The FNO skip of each layer when [`FNOConfig::fno_skip`] is set (`w` is then empty).
    fno_skips: Vec<Skip<R>>,
    /// The channel MLP of each layer, when [`FNOConfig::channel_mlp`] is set.
    channel_mlp: Vec<ChannelMlp>,
    /// The channel MLP's skip of each layer.
    channel_mlp_skips: Vec<Skip<R>>,
    /// Two per layer, `2i` and `2i + 1`, when [`FNOConfig::norm`] is set.
    norms: Vec<Norm>,
    preactivation: bool,
    /// Whether post-activation applies the activation a second time after the norm slot, as
    /// 2.0.0 does: only when a 2.0.0 block option (FNO skip, channel MLP, norm) is set. The
    /// original block, ReLU or GELU, applies it once.
    repeat_activation: bool,
    /// The lifting's second layer, `L → W` after `fc0`'s `(C + D) → L`, when
    /// [`FNOConfig::lifting_channel_ratio`] gives it one (library CM1.4); empty otherwise.
    lifting_out: Vec<Linear>,
    /// [`FNOConfig::positional_embedding`]; not a parameter.
    #[module(skip)]
    positional_embedding: Option<PositionalEmbedding>,
    /// Each layer's convolution bias, `[W]`, when [`FNOConfig::conv_bias`] is set (library
    /// CM1.5a); empty otherwise.
    conv_biases: Vec<Param<Tensor<1>>>,
    /// [`FNOConfig::tanh_stabilizer`].
    tanh_stabilizer: bool,
    /// [`FNOConfig::domain_padding`], empty when unset or all zero; not a parameter.
    #[module(skip)]
    domain_padding: Vec<f64>,
    /// [`FNOConfig::resolution_scaling_factor`], empty when unset; not a parameter.
    #[module(skip)]
    scaling: Vec<Vec<f64>>,
}

impl<const R: usize> FNO<R> {
    /// The zeros `(lo, hi)` before and after each axis of a `[B, C, spatial..]` tensor
    /// (none on the first two): CONVENTIONS §3's `(0, p)` plus 2.0.0's domain padding,
    /// `round(f · s)` on both ends.
    fn pads(&self, dims: [usize; R]) -> [(usize, usize); R] {
        core::array::from_fn(|i| {
            if i < 2 {
                return (0, 0);
            }
            let f = self.domain_padding.get(i - 2).copied().unwrap_or(0.0);
            let d = (f * dims[i] as f64).round_ties_even() as usize;
            (d, d + self.padding)
        })
    }

    /// `x` with `pads[i]` zeros before and after axis `i`.
    fn pad_spatial(x: Tensor<R>, pads: [(usize, usize); R]) -> Tensor<R> {
        x.pad(pads, PadMode::Constant(0.0))
    }

    /// What survives of each axis of the layers' output once the padding `pads` of an input
    /// of extents `dims` is cropped. 2.0.0's domain padding `d` loses `round(d · r)` per side,
    /// `r` the product of the axis's scaling factors (half to even, as 2.0.0's unpad); the
    /// rest keeps the extent the layers give the domain-padded input, so CONVENTIONS §3's
    /// `p` changes no extent, with or without scaling. Without scaling: `d..d + s`.
    fn crop_ranges(
        &self,
        dims: [usize; R],
        pads: [(usize, usize); R],
    ) -> [core::ops::Range<usize>; R] {
        core::array::from_fn(|i| {
            if i < 2 {
                return 0..dims[i];
            }
            let d = pads[i].0;
            let r: f64 = self.scaling.iter().map(|f| f[i - 2]).product();
            let lo = (d as f64 * r).round_ties_even() as usize;
            lo..self.scaled_extent(dims[i] + 2 * d, i - 2) - lo
        })
    }

    /// Extent `n` of spatial axis `a` after every layer's scaling, `round(n · r)` per layer.
    fn scaled_extent(&self, n: usize, a: usize) -> usize {
        self.scaling
            .iter()
            .fold(n, |n, f| (n as f64 * f[a]).round_ties_even() as usize)
    }

    /// The coordinate channels of CONVENTIONS §2 for a channels-last `[B, s_1..s_D, C]`
    /// tensor of shape `dims`: returns `[B, s_1..s_D, D]` in `dtype` on `device`, the
    /// same value in every batch row. Each channel is one `arange` along its axis,
    /// divided by `n - 1` and broadcast over the other axes.
    ///
    /// Channels-last so that `forward` concatenates it with the input before its one
    /// permute: a channels-first concatenation after the permute was observed to zero
    /// some grid entries on the Metal backend.
    ///
    /// Values match the old loaders' f64 `linspace` rounded to `dtype` to
    /// within 1 ulp at 1.0 (the B2 contract); bit for bit under correctly
    /// rounded division while `n - 1` is exact in `dtype` (`n <= 2^24` for
    /// f32), as on flex.
    ///
    /// Built from scratch, so it is a constant: never tracked by autodiff.
    fn grid_cl(dims: [usize; R], dtype: DType, device: &Device) -> Tensor<R> {
        let lines = (1..R - 1).rev().map(|axis| {
            let n = dims[axis];
            let coords =
                Tensor::<1, Int>::arange(0..n as i64, device).cast(FloatDType::from(dtype));
            let coords = if n > 1 {
                coords.div_scalar((n - 1) as f64)
            } else {
                coords // [0], as linspace(0, 1, 1); avoids 0 / 0
            };
            (axis, coords)
        });
        coordinate_channels(dims, R - 1, lines)
    }

    /// The configured nonlinearity ([`FNOConfig::activation`]).
    fn activate(&self, x: Tensor<R>) -> Tensor<R> {
        self.activation.apply(x)
    }

    /// `[B, spatial.., data_channels]` → `[B, spatial.., out_channels]`.
    ///
    /// The input carries data channels only: the model appends the `D` coordinate
    /// channels of CONVENTIONS §2 (or of [`FNOConfig::positional_embedding`]) for the
    /// input's own resolution before the lifting `fc0`, so a change of resolution needs no
    /// new grid from the caller.
    ///
    /// Channels-first inside: the input is permuted once while it is only
    /// `C_in` wide, and the output once while it is one channel wide, so the
    /// hidden-width activations are never permuted or copied for layout.
    ///
    /// With [`FNOConfig::padding`] `p > 0`, the lifted activation is padded and cropped
    /// as in CONVENTIONS §3; the output shape is unchanged. So with
    /// [`FNOConfig::domain_padding`], alone or beside it; with
    /// [`FNOConfig::resolution_scaling_factor`] the output's extents are the scaled ones.
    ///
    /// # Panics
    /// If the input's last axis is not [`FNOConfig::data_channels`] wide, e.g.
    /// an input that still carries grid channels, or if [`FNOConfig::modes`] do not fit
    /// the (padded) grid ([`SpectralConv::forward`]), or if the norm is AdaIN (which needs
    /// [`FNO::forward_with_embedding`]).
    pub fn forward(&self, x: Tensor<R>) -> Tensor<R> {
        self.forward_with_embedding(x, None)
    }

    /// Fourier layer `layer`'s spectral convolution (library CM1.7c).
    ///
    /// # Panics
    /// If `layer` is not below [`FNOConfig::n_layers`].
    pub(crate) fn layer(&self, layer: usize) -> &SpectralConv<R> {
        &self.conv[layer]
    }

    /// [`FNO::forward`] with an `embedding` (`[embed_dim]`) for the AdaIN norms
    /// ([`FNOConfig::norm`]); the other norms ignore it.
    ///
    /// # Panics
    /// As [`FNO::forward`], and for AdaIN without an embedding.
    pub fn forward_with_embedding(&self, x: Tensor<R>, embedding: Option<Tensor<1>>) -> Tensor<R> {
        self.forward_full(x, embedding, &[])
    }

    /// [`FNO::forward`] with the last layer's output on the spatial extents `output_shape`
    /// (2.0.0's `forward(x, output_shape=…)` with a tuple; library CM1.5b): `[B, spatial..,
    /// data_channels]` → `[B, output_shape.., out_channels]`.
    ///
    /// # Panics
    /// As [`FNO::forward`]; if `output_shape` has not `R - 2` positive entries, or with
    /// [`FNOConfig::domain_padding`] (2.0.0 finds no crop for a shape it did not compute) or
    /// [`FNOConfig::padding`] (its crop keeps the extents the layers give the unpadded input).
    pub fn forward_with_output_shape(&self, x: Tensor<R>, output_shape: &[usize]) -> Tensor<R> {
        let mut shapes = vec![None; self.conv.len()];
        if let Some(last) = shapes.last_mut() {
            *last = Some(output_shape);
        }
        self.forward_with_layer_output_shapes(x, &shapes)
    }

    /// [`FNO::forward`] with each layer's output on the spatial extents of its entry in
    /// `shapes`, `None` keeping the layer's own (its [`FNOConfig::resolution_scaling_factor`],
    /// else its input's): 2.0.0's `forward(x, output_shape=…)` with a list (library CM1.9b3).
    /// `[B, spatial.., data_channels]` → `[B, last shape.., out_channels]`.
    ///
    /// # Panics
    /// As [`FNO::forward_with_output_shape`], and if `shapes` has not one entry per layer.
    pub fn forward_with_layer_output_shapes(
        &self,
        x: Tensor<R>,
        shapes: &[Option<&[usize]>],
    ) -> Tensor<R> {
        assert_eq!(
            shapes.len(),
            self.conv.len(),
            "one output shape per layer: {} for {} layers",
            shapes.len(),
            self.conv.len()
        );
        assert!(
            self.domain_padding.is_empty() && self.padding == 0,
            "an output shape with domain padding or padding is not supported"
        );
        self.forward_full(x, None, shapes)
    }

    /// The forward of [`FNO::forward_with_embedding`] and
    /// [`FNO::forward_with_layer_output_shapes`]; `shapes` empty is no output shape.
    fn forward_full(
        &self,
        x: Tensor<R>,
        embedding: Option<Tensor<1>>,
        shapes: &[Option<&[usize]>],
    ) -> Tensor<R> {
        let dims = x.dims();
        let data_channels =
            self.fc0.weight.dims()[0] - coord_channels(self.positional_embedding.as_ref(), R - 2);
        assert_eq!(
            dims[R - 1],
            data_channels,
            "FNO<{R}> expects data_channels = {data_channels} input channels, got {}; \
             the model generates the grid coordinates, so inputs must not include them",
            dims[R - 1]
        );
        // [B, s.., C] ++ [B, s.., D] -> [B, s.., C + D]
        let (dtype, device) = (x.dtype(), x.device());
        let x = match &self.positional_embedding {
            None => Tensor::cat(vec![x, Self::grid_cl(dims, dtype, &device)], R - 1),
            Some(PositionalEmbedding::GridNd(grid)) => {
                Tensor::cat(vec![x, grid.grid(dims, R - 1, dtype, &device)], R - 1)
            }
            Some(PositionalEmbedding::Disabled) => x,
        };

        let mut x = linear_cf(&self.fc0, to_channels_first(x));
        for layer in &self.lifting_out {
            x = linear_cf(layer, self.activate(x));
        }

        let dims = x.dims();
        let pads = self.pads(dims);
        let padded = pads.iter().any(|&(lo, hi)| lo + hi > 0);
        if padded {
            x = Self::pad_spatial(x, pads);
        }

        x = self.layers_to(x, embedding, shapes);

        if padded {
            x = x.slice(self.crop_ranges(dims, pads));
        }

        let x = self.activate(linear_cf(&self.fc1, x));
        let x = linear_cf(&self.fc2, x);

        to_channels_last(x)
    }

    /// The Fourier layers alone, on the lifted channels-first activation: `[B, W, s..]` →
    /// `[B, W, s..]`, `W` = [`FNOConfig::hidden_channels`]. Each layer is 2.0.0's `FNOBlocks`
    /// at that index (`fno_block.py`), post- or pre-activation by
    /// [`FNOConfig::preactivation`]; with every block option absent, the original block:
    /// `act(conv(x) + w(x))`, `act` ReLU or GELU ([`FNOConfig::activation`]), without the
    /// activation after the last layer.
    ///
    /// `embedding` (`[embed_dim]`) conditions every AdaIN norm, as 2.0.0's
    /// `set_ada_in_embeddings` with one embedding; the other norms ignore it.
    ///
    /// # Panics
    /// If the norm is AdaIN and `embedding` is `None`; as [`SpectralConv::forward`] if the
    /// modes do not fit the grid.
    pub fn fourier_layers(&self, x: Tensor<R>, embedding: Option<Tensor<1>>) -> Tensor<R> {
        self.layers_to(x, embedding, &[])
    }

    /// [`FNO::fourier_layers`], layer `i`'s output on `shapes[i]` if given (`shapes` empty:
    /// none), else on its scaled extents ([`FNOConfig::resolution_scaling_factor`]).
    fn layers_to(
        &self,
        mut x: Tensor<R>,
        embedding: Option<Tensor<1>>,
        shapes: &[Option<&[usize]>],
    ) -> Tensor<R> {
        debug_assert!(shapes.is_empty() || shapes.len() == self.conv.len());
        let embedding = embedding.as_ref();
        for idx in 0..self.conv.len() {
            let dims = x.dims();
            let out: Vec<usize> = match (shapes.get(idx).copied().flatten(), self.scaling.get(idx))
            {
                (Some(shape), _) => shape.to_vec(),
                (_, Some(factors)) => dims[2..]
                    .iter()
                    .zip(factors)
                    .map(|(&s, r)| (s as f64 * r).round_ties_even() as usize)
                    .collect(),
                _ => dims[2..].to_vec(),
            };
            x = if self.preactivation {
                self.pre_block(idx, x, embedding, &out)
            } else {
                self.post_block(idx, x, embedding, &out)
            };
        }
        x
    }

    /// Layer `idx`, 2.0.0's `forward_with_postactivation`, its output on the spatial extents
    /// `out`. With every option absent: `act(conv(x) + w(x))`, the activation skipped after
    /// the last layer.
    fn post_block(
        &self,
        idx: usize,
        x: Tensor<R>,
        embedding: Option<&Tensor<1>>,
        out: &[usize],
    ) -> Tensor<R> {
        let last = idx + 1 == self.conv.len();
        let mlp_skip = self.channel_mlp_skip(idx, &x, out);
        let x_fno = self.norm(2 * idx, self.spectral(idx, x.clone(), out), embedding);
        let mut x = plus(x_fno, self.fno_skip(idx, x).map(|s| resample(s, out)));
        if !last {
            x = self.activate(x);
        }
        x = self.norm(2 * idx + 1, self.channel_mlp(idx, x, mlp_skip), embedding);
        if !last && self.repeat_activation {
            x = self.activate(x);
        }
        x
    }

    /// Layer `idx`, 2.0.0's `forward_with_preactivation`, its output on the extents `out`.
    fn pre_block(
        &self,
        idx: usize,
        x: Tensor<R>,
        embedding: Option<&Tensor<1>>,
        out: &[usize],
    ) -> Tensor<R> {
        let last = idx + 1 == self.conv.len();
        let x = self.norm(2 * idx, self.activate(x), embedding);
        let mlp_skip = self.channel_mlp_skip(idx, &x, out);
        let x_fno = self.spectral(idx, x.clone(), out);
        let mut x = plus(x_fno, self.fno_skip(idx, x).map(|s| resample(s, out)));
        if !last {
            x = self.activate(x);
        }
        let x = self.norm(2 * idx + 1, x, embedding);
        self.channel_mlp(idx, x, mlp_skip)
    }

    /// Layer `idx`'s spectral convolution of `x` (`[B, W, s..]`) onto the extents `out`:
    /// `tanh` first with [`FNOConfig::tanh_stabilizer`], the bias after with
    /// [`FNOConfig::conv_bias`], as in 2.0.0's `FNOBlocks`; the convolution alone with neither.
    fn spectral(&self, idx: usize, x: Tensor<R>, out: &[usize]) -> Tensor<R> {
        let x = if self.tanh_stabilizer { tanh(x) } else { x };
        let y = self.conv[idx].forward_to(x, out);
        match self.conv_biases.get(idx) {
            Some(bias) => {
                let mut shape = [1; R];
                shape[1] = bias.dims()[0];
                y + bias.val().reshape(shape)
            }
            None => y,
        }
    }

    /// Layer `idx`'s FNO skip: the configured one, the original `w`, or none when
    /// [`SkipKind::Disabled`].
    fn fno_skip(&self, idx: usize, x: Tensor<R>) -> Option<Tensor<R>> {
        // `init` builds one list or neither; indexing keeps a length mismatch a panic.
        if !self.fno_skips.is_empty() {
            Some(self.fno_skips[idx].forward(x))
        } else if !self.w.is_empty() {
            Some(conv1x1(&self.w[idx], x))
        } else {
            None
        }
    }

    /// Layer `idx`'s channel-MLP skip of `x`, resampled onto the extents `out`, if it has one.
    fn channel_mlp_skip(&self, idx: usize, x: &Tensor<R>, out: &[usize]) -> Option<Tensor<R>> {
        self.channel_mlp_skips
            .get(idx)
            .map(|skip| resample(skip.forward(x.clone()), out))
    }

    /// Layer `idx`'s channel MLP plus its skip, or `x` unchanged without an MLP.
    fn channel_mlp(&self, idx: usize, x: Tensor<R>, skip: Option<Tensor<R>>) -> Tensor<R> {
        let Some(mlp) = self.channel_mlp.get(idx) else {
            return x;
        };
        plus(mlp.forward(x), skip)
    }

    /// Norm `k` (two per layer), or `x` unchanged without a norm.
    fn norm(&self, k: usize, x: Tensor<R>, embedding: Option<&Tensor<1>>) -> Tensor<R> {
        match self.norms.get(k) {
            Some(norm) => norm.forward(x, embedding),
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

/// `[B, s.., C] -> [B, C, s..]` (CONVENTIONS §1).
pub(crate) fn to_channels_first<const R: usize>(x: Tensor<R>) -> Tensor<R> {
    x.permute(core::array::from_fn::<usize, R, _>(|i| match i {
        0 => 0,
        1 => R - 1,
        i => i - 1,
    }))
}

/// `[B, C, s..] -> [B, s.., C]` (CONVENTIONS §1), the inverse of [`to_channels_first`].
pub(crate) fn to_channels_last<const R: usize>(x: Tensor<R>) -> Tensor<R> {
    x.permute(core::array::from_fn::<usize, R, _>(|i| match i {
        0 => 0,
        i if i == R - 1 => 1,
        i => i + 1,
    }))
}

mod spectral_layers;
pub use spectral_layers::SpectralLayers;

#[cfg(test)]
mod tests;
