//! The skip connections of `neuraloperator` 2.0.0 (`layers/skip_connections.py`,
//! `skip_connection`): identity, linear and soft-gating, on channels-first tensors of any rank
//! (library CM1.3a), and none (CM1.5c); and main's local convolution in the linear skip's place
//! (`conv_bias_kernel`, CM2.0d).

use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    nn::{
        Identity,
        conv::{Conv1d, Conv1dConfig, Conv2d, Conv2dConfig, Conv3d, Conv3dConfig},
    },
    tensor::{Device, ops::PadMode},
};

use super::pointwise::conv1x1;

/// Which skip connection, as 2.0.0's `skip_type`; [`SkipKind::init`] builds it.
#[derive(Config, Debug)]
pub enum SkipKind {
    /// `"identity"`: the input unchanged.
    Identity,
    /// `"linear"`: a pointwise convolution without bias (2.0.0's `Flattened1dConv`).
    Linear,
    /// `"soft-gating"`: each channel scaled by a learnt weight, initially 1, without bias
    /// (2.0.0's `SoftGating`; no 2.0.0 caller sets its bias).
    SoftGating,
    /// `None`: no skip at all, nothing added (library CM1.5c).
    Disabled,
}

/// A skip connection on channels-first `[B, C, s_1..s_D]` tensors of rank `R`, built by
/// [`SkipKind::init`] or [`Skip::local`].
#[derive(Module, Debug)]
pub enum Skip<const R: usize> {
    /// The input unchanged.
    Identity(Identity),
    /// A kernel-size-1 `Conv1d` without bias, weight `[out, in, 1]`.
    Linear(Conv1d),
    /// The per-channel weight, `[1, C, 1, …, 1]` of rank `R`.
    SoftGating(Param<Tensor<R>>),
    /// [`Skip::local`] in 1D, weight `[out, in, k]`.
    Local1d(Conv1d),
    /// [`Skip::local`] in 2D, weight `[out, in, k, k]`.
    Local2d(Conv2d),
    /// [`Skip::local`] in 3D, weight `[out, in, k, k, k]`.
    Local3d(Conv3d),
}

impl SkipKind {
    /// Builds the skip from `in_channels` to `out_channels` on `device`; the linear skip has
    /// Burn's default `Conv1d` initialisation, soft gating weights of 1. `None` for
    /// [`SkipKind::Disabled`].
    ///
    /// # Panics
    /// If `in_channels != out_channels` for the identity or soft gating, which keep the
    /// width (2.0.0 raises for soft gating).
    pub fn init<const R: usize>(
        &self,
        in_channels: usize,
        out_channels: usize,
        device: &Device,
    ) -> Option<Skip<R>> {
        let same_width = || {
            assert_eq!(
                in_channels, out_channels,
                "a {self:?} skip keeps the width: in_channels must equal out_channels"
            )
        };
        Some(match self {
            SkipKind::Identity => {
                same_width();
                Skip::Identity(Identity::new())
            }
            SkipKind::Linear => Skip::Linear(
                Conv1dConfig::new(in_channels, out_channels, 1)
                    .with_bias(false)
                    .init(device),
            ),
            SkipKind::SoftGating => {
                same_width();
                let mut shape = [1; R];
                shape[1] = in_channels;
                Skip::SoftGating(Param::from_tensor(Tensor::ones(shape, device)))
            }
            SkipKind::Disabled => return None,
        })
    }
}

impl<const R: usize> Skip<R> {
    /// A convolution without bias of kernel `kernel` on each of the `R - 2` spatial axes, which
    /// keeps their extents by zeros at the ends (`"same"`; an even kernel's extra zero after
    /// the axis, as torch): main's linear skip with `conv_bias_kernel` above 1 (library
    /// CM2.0d). Burn's default initialisation, which is torch's.
    ///
    /// # Panics
    /// If `kernel` is 0, or above 3D (`R > 5`), as main.
    pub fn local(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        device: &Device,
    ) -> Skip<R> {
        assert!(kernel > 0, "a local skip's kernel must be at least 1");
        match R - 2 {
            1 => Skip::Local1d(
                Conv1dConfig::new(in_channels, out_channels, kernel)
                    .with_bias(false)
                    .init(device),
            ),
            2 => Skip::Local2d(
                Conv2dConfig::new([in_channels, out_channels], [kernel; 2])
                    .with_bias(false)
                    .init(device),
            ),
            3 => Skip::Local3d(
                Conv3dConfig::new([in_channels, out_channels], [kernel; 3])
                    .with_bias(false)
                    .init(device),
            ),
            d => panic!("a local skip is 1D to 3D, not {d}D"),
        }
    }

    /// `[B, in_channels, s..]` → `[B, out_channels, s..]`.
    ///
    /// # Panics
    /// If the input's channel axis (1) is not `in_channels` wide (all but the identity).
    pub fn forward(&self, x: Tensor<R>) -> Tensor<R> {
        match self {
            Skip::Identity(identity) => identity.forward(x),
            Skip::Linear(conv) => conv1x1(conv, x),
            Skip::SoftGating(weight) => x * weight.val(),
            Skip::Local1d(conv) => at_rank(pad_same(x, conv.kernel_size), |x| conv.forward(x)),
            Skip::Local2d(conv) => at_rank(pad_same(x, conv.kernel_size[0]), |x| conv.forward(x)),
            Skip::Local3d(conv) => at_rank(pad_same(x, conv.kernel_size[0]), |x| conv.forward(x)),
        }
    }
}

/// `x` with the zeros torch's `"same"` adds for `kernel` on every spatial axis: `kernel - 1`,
/// an even kernel's extra one after the axis. Explicit because Burn's `Conv3d` rejects its
/// `Same` padding for an even kernel.
fn pad_same<const R: usize>(x: Tensor<R>, kernel: usize) -> Tensor<R> {
    let pads = core::array::from_fn::<_, R, _>(|i| match i {
        0 | 1 => (0, 0),
        _ => ((kernel - 1) / 2, kernel / 2),
    });
    x.pad(pads, PadMode::Constant(0.0))
}

/// `f`, a map of rank-`N` tensors, on a tensor of rank `R` = `N`: the two are one rank that
/// the type system cannot equate. The reshapes change no shape.
fn at_rank<const R: usize, const N: usize>(
    x: Tensor<R>,
    f: impl Fn(Tensor<N>) -> Tensor<N>,
) -> Tensor<R> {
    let dims: [usize; N] = x.dims()[..].try_into().expect("R = N");
    let y = f(x.reshape(dims));
    let dims: [usize; R] = y.dims()[..].try_into().expect("R = N");
    y.reshape(dims)
}

#[cfg(test)]
mod tests {
    use burn::tensor::Tolerance;

    use super::*;

    #[test]
    fn identity_returns_its_input() {
        let device = Device::default();
        let x = Tensor::<4>::random([2, 3, 4, 5], burn::tensor::Distribution::Default, &device);
        let y = SkipKind::Identity
            .init::<4>(3, 3, &device)
            .unwrap()
            .forward(x.clone());
        assert_eq!(y.into_data(), x.into_data());
    }

    /// Soft gating scales channel c by its weight, whatever the grid point.
    #[test]
    fn soft_gating_scales_each_channel() {
        let device = Device::default();
        let mut skip = SkipKind::SoftGating.init::<3>(2, 2, &device).unwrap();
        if let Skip::SoftGating(w) = &mut skip {
            *w = Param::from_tensor(Tensor::from_data([[[2.0], [-0.5]]], &device));
        }
        let x = Tensor::<3>::from_data([[[1.0, 3.0], [4.0, -2.0]]], &device);
        let expected = Tensor::<3>::from_data([[[2.0, 6.0], [-2.0, 1.0]]], &device);
        skip.forward(x)
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    fn linear_changes_the_width() {
        let device = Device::default();
        let skip = SkipKind::Linear.init::<5>(3, 5, &device).unwrap();
        let Skip::Linear(conv) = &skip else {
            panic!("not linear")
        };
        assert!(conv.bias.is_none());
        let y = skip.forward(Tensor::<5>::zeros([2, 3, 4, 3, 2], &device));
        assert_eq!(y.dims(), [2, 5, 4, 3, 2]);
    }

    /// Unit weights of kernel 2: y_n = x_n + x_{n+1}, so the one zero "same" adds is after the
    /// axis, as torch's (before it, y_n would be x_{n-1} + x_n).
    #[test]
    fn an_even_kernel_pads_on_the_high_side() {
        let device = Device::default();
        let mut skip = Skip::<3>::local(1, 1, 2, &device);
        if let Skip::Local1d(conv) = &mut skip {
            conv.weight = Param::from_tensor(Tensor::ones([1, 1, 2], &device));
        }
        let x = Tensor::<3>::from_data([[[1.0, 2.0, 4.0, 8.0]]], &device);
        let expected = Tensor::<3>::from_data([[[3.0, 6.0, 12.0, 8.0]]], &device);
        skip.forward(x)
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    #[should_panic(expected = "a local skip is 1D to 3D, not 4D")]
    fn a_local_skip_above_3d_panics() {
        Skip::<6>::local(2, 2, 3, &Device::default());
    }

    #[test]
    fn disabled_builds_no_skip() {
        assert!(
            SkipKind::Disabled
                .init::<4>(3, 4, &Device::default())
                .is_none()
        );
    }

    #[test]
    #[should_panic(expected = "keeps the width")]
    fn soft_gating_needs_equal_widths() {
        SkipKind::SoftGating.init::<4>(3, 4, &Device::default());
    }

    #[test]
    #[should_panic(expected = "keeps the width")]
    fn identity_needs_equal_widths() {
        SkipKind::Identity.init::<4>(3, 4, &Device::default());
    }
}
