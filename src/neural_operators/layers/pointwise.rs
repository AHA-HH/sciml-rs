//! Pointwise (kernel-size-1) maps on channels-first tensors of any rank, shared by the block
//! parts (library CM1.3a) and the FNO (CM1.3b): one batched matmul over the flattened grid.
//! Also the layers' shared 1D–3D convolution and torch's `Conv` initialisation (CM2.3a).

use burn::{
    Tensor,
    module::Param,
    nn::{Initializer, Linear, conv::Conv1d},
    tensor::{
        Device,
        module::{conv1d, conv2d, conv3d},
        ops::ConvOptions,
    },
};

/// The unit-stride convolution of `x` (`[B, in, s..]`) with `weight` (`[out, in / groups, k..]`),
/// 1D to 3D, `pad` zeros (before, after) on every spatial axis. By Burn's functions, as its
/// `Conv3d` module rejects an even kernel there.
///
/// # Panics
/// If `R - 2` is not 1, 2 or 3, or as Burn's `conv{1,2,3}d`.
pub(crate) fn conv_nd<const R: usize>(
    x: Tensor<R>,
    weight: Tensor<R>,
    pad: (usize, usize),
    groups: usize,
) -> Tensor<R> {
    fn options<const D: usize>(pad: (usize, usize), groups: usize) -> ConvOptions<D> {
        ConvOptions::new_with_padding([1; D], [pad; D], [1; D], groups)
    }
    match R - 2 {
        1 => at_rank(conv1d(
            at_rank(x),
            at_rank(weight),
            None,
            options(pad, groups),
        )),
        2 => at_rank(conv2d(
            at_rank(x),
            at_rank(weight),
            None,
            options(pad, groups),
        )),
        3 => at_rank(conv3d(
            at_rank(x),
            at_rank(weight),
            None,
            options(pad, groups),
        )),
        d => panic!("a convolution is 1D to 3D, not {d}D"),
    }
}

/// `x` typed as rank `N` = `R`, one rank the type system cannot equate; the shape is unchanged.
fn at_rank<const R: usize, const N: usize>(x: Tensor<R>) -> Tensor<N> {
    let dims: [usize; N] = x.dims()[..].try_into().expect("R = N");
    x.reshape(dims)
}

/// A convolution weight of `shape` (`[out, in / groups, k..]`) drawn as torch's `Conv` (and
/// Burn's `Conv{1,2,3}dConfig` default): uniform within `1/√fan_in`, `fan_in` the product of
/// `shape[1..]`.
pub(crate) fn torch_conv_weight<const R: usize>(
    shape: [usize; R],
    device: &Device,
) -> Param<Tensor<R>> {
    let fan_in = shape[1..].iter().product();
    Initializer::KaimingUniform {
        gain: 1.0 / 3f64.sqrt(),
        fan_out_only: false,
    }
    .init_with(shape, Some(fan_in), None, device)
}

/// `y[b, o, n] = Σ_i w[o, i] · x[b, i, n] + bias[o]` on channels-first `x`
/// (`[B, I, s..]` → `[B, O, s..]`), as one batched matmul. The reshape to `[B, I, N]` is free
/// on a contiguous tensor.
///
/// # Panics
/// If `x` is not `I` channels wide.
fn pointwise<const R: usize>(w_oi: Tensor<2>, bias: Option<Tensor<1>>, x: Tensor<R>) -> Tensor<R> {
    let mut dims = x.dims();
    let [o, i] = w_oi.dims();
    assert_eq!(dims[1], i, "expected {i} input channels, got {}", dims[1]);
    let n: usize = dims[2..].iter().product();
    let y = w_oi.unsqueeze::<3>().matmul(x.reshape([dims[0], i, n])); // [1,O,I] @ [B,I,N]
    let y = match bias {
        Some(bias) => y + bias.reshape([1, o, 1]),
        None => y,
    };
    dims[1] = o;
    y.reshape(dims)
}

/// A kernel-size-1 `Conv1d` on a channels-first `[B, I, s..]` tensor of any rank:
/// `[B, I, s..]` → `[B, O, s..]`, with the layer's own `[O, I, 1]` weight read as `[O, I]`.
///
/// # Panics
/// If `conv`'s kernel size is not 1 or the input is not `I` channels wide.
pub(crate) fn conv1x1<const R: usize>(conv: &Conv1d, x: Tensor<R>) -> Tensor<R> {
    let [o, i, k] = conv.weight.dims();
    assert_eq!(k, 1, "a pointwise convolution needs kernel size 1, got {k}");
    pointwise(
        conv.weight.val().reshape([o, i]),
        conv.bias.as_ref().map(|b| b.val()),
        x,
    )
}

/// A `Linear` along the channel axis of a channels-first `[B, I, s..]` tensor:
/// `[B, I, s..]` → `[B, O, s..]`. `Linear` stores `[I, O]` (its default row layout), hence the
/// transpose to `[O, I]`.
///
/// # Panics
/// If the input is not `I` channels wide.
pub(crate) fn linear_cf<const R: usize>(layer: &Linear, x: Tensor<R>) -> Tensor<R> {
    pointwise(
        layer.weight.val().transpose(),
        layer.bias.as_ref().map(|b| b.val()),
        x,
    )
}

#[cfg(test)]
mod tests {
    use burn::{
        nn::LinearConfig,
        tensor::{Device, Distribution, Tolerance},
    };

    use super::*;

    /// `linear_cf` is `Linear::forward` with the channel axis moved last and back.
    #[test]
    fn linear_cf_is_linear_on_the_channel_axis() {
        let device = Device::default();
        let layer = LinearConfig::new(3, 5).init(&device);
        let x = Tensor::<4>::random([2, 3, 4, 6], Distribution::Default, &device);
        let expected = layer
            .forward(x.clone().permute([0, 2, 3, 1]))
            .permute([0, 3, 1, 2]);
        linear_cf(&layer, x)
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    #[should_panic(expected = "expected 3 input channels, got 4")]
    fn linear_cf_checks_the_width() {
        let device = Device::default();
        let layer = LinearConfig::new(3, 5).init(&device);
        linear_cf(&layer, Tensor::<3>::zeros([1, 4, 2], &device));
    }
}
