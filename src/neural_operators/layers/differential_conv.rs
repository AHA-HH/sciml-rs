//! Main's finite-difference convolution (`layers/differential_conv.py`,
//! `FiniteDifferenceConvolution`; Liu-Schiaffini et al. 2024), 1D to 3D (library CM2.3a): a
//! learnt stencil with its mean removed, so it converges to a directional derivative as the
//! grid is refined.

use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    tensor::{Device, ops::PadMode},
};

use super::pointwise::{conv_nd, torch_conv_weight};

/// How the input is padded to keep its extents, main's `conv_padding_mode`.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum ConvPadding {
    /// `"periodic"` (torch's `"circular"`), main's default.
    Periodic,
    /// `"replicate"`: the edge value repeated.
    Replicate,
    /// `"reflect"`: mirrored about the edge, the edge not repeated.
    Reflect,
    /// `"zeros"`.
    Zeros,
}

impl ConvPadding {
    /// `x` (`[B, C, s..]`) padded by `p` points at both ends of every spatial axis.
    ///
    /// # Panics
    /// With [`Reflect`](Self::Reflect), if `p` is not below every extent (as torch); with
    /// [`Periodic`](Self::Periodic), if `p` exceeds an extent.
    pub fn pad<const R: usize>(self, x: Tensor<R>, p: usize) -> Tensor<R> {
        let pairs: [(usize, usize); R] =
            core::array::from_fn(|i| if i < 2 { (0, 0) } else { (p, p) });
        match self {
            Self::Zeros => x.pad(pairs, PadMode::Constant(0.0)),
            Self::Replicate => x.pad(pairs, PadMode::Edge),
            Self::Reflect => x.pad(pairs, PadMode::Reflect),
            Self::Periodic => (2..R).fold(x, |x, axis| {
                let n = x.dims()[axis];
                assert!(p <= n, "periodic padding of {p} exceeds the extent {n}");
                let tail = x.clone().slice_dim(axis, n - p..n);
                let head = x.clone().slice_dim(axis, 0..p);
                Tensor::cat(vec![tail, x, head], axis)
            }),
        }
    }
}

/// Main's `FiniteDifferenceConvolution(in_channels, out_channels, n_dim, kernel_size=3,
/// groups=1, padding="periodic")`, `n_dim` the layer's rank `R - 2`; [`FiniteDiffConvConfig::init`]
/// builds it.
#[derive(Config, Debug)]
pub struct FiniteDiffConvConfig {
    /// Input channels.
    pub in_channels: usize,
    /// Output channels.
    pub out_channels: usize,
    /// The stencil's odd extent along every axis.
    #[config(default = 3)]
    pub kernel_size: usize,
    /// Channel groups; main's LocalNO sets `in_channels` without `mix_derivatives`.
    #[config(default = 1)]
    pub groups: usize,
    /// How the input is padded.
    #[config(default = "ConvPadding::Periodic")]
    pub padding: ConvPadding,
}

impl FiniteDiffConvConfig {
    /// The layer of rank `R` (1D to 3D), weight `[out, in / groups, k, …, k]` drawn as torch's
    /// `Conv` (uniform within `1/√fan_in`).
    ///
    /// # Panics
    /// If `R - 2` is not 1, 2 or 3, `kernel_size` is even, or `groups` does not divide both
    /// widths (as main and torch).
    pub fn init<const R: usize>(&self, device: &Device) -> FiniteDiffConv<R> {
        assert!(
            (3..=5).contains(&R),
            "a differential convolution is 1D to 3D, not {}D",
            R - 2
        );
        assert!(self.kernel_size % 2 == 1, "Kernel size should be odd");
        let (c_in, c_out, groups) = (self.in_channels, self.out_channels, self.groups);
        assert!(
            groups > 0 && c_in.is_multiple_of(groups) && c_out.is_multiple_of(groups),
            "groups {groups} must divide {c_in} and {c_out}"
        );
        let mut shape = [self.kernel_size; R];
        (shape[0], shape[1]) = (c_out, c_in / groups);
        FiniteDiffConv {
            weight: torch_conv_weight(shape, device),
            groups,
            padding: self.padding,
        }
    }
}

/// Main's `FiniteDifferenceConvolution`: weight `[out, in / groups, k, …, k]` of rank `R`
/// (`R - 2` spatial axes, 1 to 3), no bias. Built by [`FiniteDiffConvConfig::init`].
#[derive(Module, Debug)]
pub struct FiniteDiffConv<const R: usize> {
    /// The stencil, `[out, in / groups, k, …, k]`.
    pub weight: Param<Tensor<R>>,
    groups: usize,
    #[module(skip)]
    padding: ConvPadding,
}

impl<const R: usize> FiniteDiffConv<R> {
    /// `[B, in, s..]` → `[B, out, s..]`: `(conv(x, w) − conv(x, Σw)) / grid_width`, the
    /// convolution padded by [`ConvPadding`] to keep the extents, `Σw` the stencil summed over
    /// its spatial axes (a pointwise weight).
    ///
    /// # Panics
    /// If `x` is not `in` channels wide, or as [`ConvPadding::pad`].
    pub fn forward(&self, x: Tensor<R>, grid_width: f64) -> Tensor<R> {
        let w = self.weight.val();
        let p = w.dims()[2] / 2;
        let conv = conv_nd(
            self.padding.pad(x.clone(), p),
            w.clone(),
            (0, 0),
            self.groups,
        );
        let sum = (2..R).fold(w, |w, axis| w.sum_dim(axis));
        (conv - conv_nd(x, sum, (0, 0), self.groups)) / grid_width
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;

    use super::*;

    /// On `f(x, y) = a·i + b·j` (grid indices) a stencil with its mean removed gives `a·Σ_k w_k
    /// d_i(k) + b·Σ_k w_k d_j(k)` away from the boundary, `d(k)` the offset of tap `k`: a
    /// directional derivative of `f`.
    #[test]
    fn linear_field_gives_the_stencils_directional_derivative() {
        let device = Device::default();
        let conv = FiniteDiffConvConfig::new(1, 1)
            .with_padding(ConvPadding::Zeros)
            .init::<4>(&device);
        let w = conv.weight.val().into_data().try_to_vec::<f32>().unwrap();
        let (a, b, n, h) = (0.5f32, -2.0f32, 6usize, 0.25);
        let field: Vec<f32> = (0..n * n)
            .map(|k| a * (k / n) as f32 + b * (k % n) as f32)
            .collect();
        let x = Tensor::<4>::from_data(TensorData::new(field, [1, 1, n, n]), &device);
        let y = conv.forward(x, h).into_data().try_to_vec::<f32>().unwrap();
        // Tap (r, c) reads the point at offset (r − 1, c − 1).
        let expected: f32 = (0..9)
            .map(|t| w[t] * (a * (t / 3) as f32 - a + b * (t % 3) as f32 - b))
            .sum::<f32>()
            / h as f32;
        for i in 1..n - 1 {
            for j in 1..n - 1 {
                let got = y[i * n + j];
                assert!(
                    (got - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                    "{got} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn periodic_padding_wraps() {
        let device = Device::default();
        let x = Tensor::<3>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [1, 1, 4]),
            &device,
        );
        let y = ConvPadding::Periodic
            .pad(x, 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(y, [4.0, 1.0, 2.0, 3.0, 4.0, 1.0]);
    }

    #[test]
    #[should_panic(expected = "Kernel size should be odd")]
    fn even_kernel_is_rejected() {
        FiniteDiffConvConfig::new(2, 2)
            .with_kernel_size(4)
            .init::<3>(&Device::default());
    }
}
