//! The skip connections of `neuraloperator` 2.0.0 (`layers/skip_connections.py`,
//! `skip_connection`): identity, linear and soft-gating, on channels-first tensors of any rank
//! (library CM1.3a), and none (CM1.5c); and main's local convolution in the linear skip's place
//! (`conv_bias_kernel`, CM2.0d).

use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    nn::{
        Identity, Initializer,
        conv::{Conv1d, Conv1dConfig},
    },
    tensor::{
        Device,
        module::{conv1d, conv2d, conv3d},
        ops::ConvOptions,
    },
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
    /// A kernel-size-1 `Conv1d`, weight `[out, in, 1]`, without bias from [`SkipKind::init`]
    /// (an `FNOBlock` holds its original skip here, with one).
    Linear(Conv1d),
    /// The per-channel weight, `[1, C, 1, …, 1]` of rank `R`.
    SoftGating(Param<Tensor<R>>),
    /// [`Skip::local`]'s weight, `[out, in, k, …, k]` of rank `R`.
    Local(Param<Tensor<R>>),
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
    /// If `kernel` is 0, or above 3D (`R > 5`), whatever the kernel.
    pub fn local(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        device: &Device,
    ) -> Skip<R> {
        assert!(kernel > 0, "a local skip's kernel must be at least 1");
        assert!(R <= 5, "a local skip is 1D to 3D, not {}D", R - 2);
        let mut shape = [kernel; R];
        (shape[0], shape[1]) = (out_channels, in_channels);
        let fan_in = in_channels * kernel.pow(R as u32 - 2);
        // Burn's `Conv{1,2,3}dConfig` default.
        let init = Initializer::KaimingUniform {
            gain: 1.0 / 3f64.sqrt(),
            fan_out_only: false,
        };
        Skip::Local(init.init_with(shape, Some(fan_in), None, device))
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
            Skip::Local(weight) => conv_same(x, weight.val()),
        }
    }
}

/// The convolution of `x` (`[B, in, s..]`) with `weight` (`[out, in, k, …, k]`), 1D to 3D, its
/// extents kept as torch's `"same"`: `k - 1` zeros per axis, an even kernel's extra one after
/// it. By Burn's functions, as its `Conv3d` module rejects an even kernel there.
fn conv_same<const R: usize>(x: Tensor<R>, weight: Tensor<R>) -> Tensor<R> {
    fn options<const D: usize>(k: usize) -> ConvOptions<D> {
        ConvOptions::new_with_padding([1; D], [((k - 1) / 2, k / 2); D], [1; D], 1)
    }
    let k = weight.dims()[2];
    match R - 2 {
        1 => at_rank(conv1d(at_rank(x), at_rank(weight), None, options(k))),
        2 => at_rank(conv2d(at_rank(x), at_rank(weight), None, options(k))),
        3 => at_rank(conv3d(at_rank(x), at_rank(weight), None, options(k))),
        d => unreachable!("Skip::local builds no {d}D weight"),
    }
}

/// `x` typed as rank `N` = `R`, one rank the type system cannot equate; the shape is unchanged.
fn at_rank<const R: usize, const N: usize>(x: Tensor<R>) -> Tensor<N> {
    let dims: [usize; N] = x.dims()[..].try_into().expect("R = N");
    x.reshape(dims)
}

#[cfg(test)]
mod tests {
    use burn::tensor::{TensorData, Tolerance};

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

    /// Unit weights of kernel 2 in 1D: y_n = x_n + x_{n+1}, so the one zero "same" adds is
    /// after the axis, as torch's (before it, y_n would be x_{n-1} + x_n).
    #[test]
    fn an_even_kernel_pads_on_the_high_side() {
        let device = Device::default();
        let skip = Skip::<3>::Local(Param::from_tensor(Tensor::ones([1, 1, 2], &device)));
        let x = Tensor::<3>::from_data([[[1.0, 2.0, 4.0, 8.0]]], &device);
        let expected = Tensor::<3>::from_data([[[3.0, 6.0, 12.0, 8.0]]], &device);
        skip.forward(x)
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());
    }

    /// The gradients of Σ y under unit weights of kernel 2 on a unit input, extent 3 per axis,
    /// rank `R`, in closed form. With d axes, a weight at offset o (0 or 1 per axis) meets
    /// Π (3 − o) inputs, and an input at index n is read by Π min(n + 1, 2) outputs.
    fn check_even_kernel_gradients<const R: usize>() {
        let device = Device::default().autodiff();
        let dims = |n: usize| core::array::from_fn::<_, R, _>(|i| if i < 2 { 1 } else { n });
        let weight = Param::from_tensor(Tensor::<R>::ones(dims(2), &device));
        let x = Tensor::<R>::ones(dims(3), &device).require_grad();
        let grads = Skip::Local(weight.clone())
            .forward(x.clone())
            .sum()
            .backward();
        // The product of `line` over every spatial axis, row-major.
        let product = |line: &[f32]| {
            (2..R).fold(vec![1.0], |acc: Vec<f32>, _| {
                acc.iter()
                    .flat_map(|a| line.iter().map(move |b| a * b))
                    .collect()
            })
        };
        for (grad, line, n) in [
            (weight.val().grad(&grads), &[3.0, 2.0][..], 2),
            (x.grad(&grads), &[1.0, 2.0, 2.0][..], 3),
        ] {
            let expected = TensorData::new(product(line), dims(n));
            grad.unwrap()
                .into_data()
                .assert_approx_eq::<f32>(&expected, Tolerance::default());
        }
    }

    #[test]
    fn even_kernel_gradients_match_the_closed_form() {
        check_even_kernel_gradients::<3>();
        check_even_kernel_gradients::<4>();
        check_even_kernel_gradients::<5>();
    }

    /// The draw is U(−b, b), b = 1 / √(in · k²), torch's default for `nn.Conv2d`.
    #[test]
    fn a_local_skip_draws_torch_s_default() {
        let Skip::Local(w) = Skip::<4>::local(32, 32, 3, &Device::default()) else {
            panic!("not local")
        };
        let bound = 1.0 / (32.0f32 * 9.0).sqrt();
        let max = w.val().abs().max().into_scalar::<f32>();
        assert!(max <= bound && max > 0.99 * bound, "{max} for {bound}");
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
