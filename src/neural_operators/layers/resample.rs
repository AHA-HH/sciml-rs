//! `neuraloperator` 2.0.0's `resample` (`layers/resample.py`, library CM1.5b): a
//! channels-first activation brought to other spatial extents, as 2.0.0's FNO blocks do to
//! their skips when a layer changes the resolution.

use std::ops::Range;

use burn::{
    Tensor,
    tensor::module::{CoordinateTransformMode, InterpolateMode, InterpolateOptions, interpolate},
};
use ndarray::Array2;

use crate::neural_operators::utils::{
    axis::{contract_axis, upload_transposed},
    fft::{fft_ctensor, ifft_ctensor_to},
};

/// Extent `n` scaled by `r`: Python's `round(n · r)`, half to even.
pub(crate) fn scaled(n: usize, r: f64) -> usize {
    (n as f64 * r).round_ties_even() as usize
}

/// Each extent scaled by its factor ([`scaled`]).
pub(crate) fn scaled_extents(extents: &[usize], factors: &[f64]) -> Vec<usize> {
    extents
        .iter()
        .zip(factors)
        .map(|(&n, &r)| scaled(n, r))
        .collect()
}

/// `[B, C, s..]` → `[B, C, out..]` by 2.0.0's method for the rank: linear interpolation in
/// 1D and bicubic (`a = −0.75`, edges clamped) in 2D, both with `align_corners=True` (torch's
/// `F.interpolate`, here Burn's `interpolate`); for three or more axes a Fourier resize, the
/// lowest `min(s, out)` modes of each axis kept (on a non-last axis `m / 2` non-negative and
/// `⌈m / 2⌉` negative frequencies) at 2.0.0's `norm="forward"` amplitude (as
/// [`SpectralConv::forward_to`](super::spectral_convolution::SpectralConv::forward_to);
/// CONVENTIONS §4 for the transforms). `x` itself when
/// `out` is its own spatial extent (2.0.0 compares a list with a tuple there and always
/// resamples, an exact identity in 1D and 2D). The FNO's resize; the UNO's is
/// [`resample_separable`], which differs in 2D by rounding and has a GPU backward.
///
/// # Panics
/// If `out` has not `R - 2` entries or one is 0.
pub fn resample<const R: usize>(x: Tensor<R>, out: &[usize]) -> Tensor<R> {
    let dims = x.dims();
    check_extents::<R>(out);
    if out == &dims[2..] {
        return x;
    }
    let shape: [usize; R] = core::array::from_fn(|i| if i < 2 { dims[i] } else { out[i - 2] });
    let (b, c) = (dims[0], dims[1]);
    let coordinate_transform = CoordinateTransformMode::AlignCorners;
    match R {
        3 => {
            let mode = InterpolateMode::Bilinear {
                coordinate_transform,
            };
            let x = x.reshape([b, c, 1, dims[2]]);
            interpolate(
                x,
                InterpolateOptions::new(mode).with_output_size([1, out[0]]),
            )
            .reshape(shape)
        }
        4 => {
            let mode = InterpolateMode::Bicubic {
                coordinate_transform,
                a: -0.75,
            };
            let x = x.reshape([b, c, dims[2], dims[3]]);
            interpolate(
                x,
                InterpolateOptions::new(mode).with_output_size([out[0], out[1]]),
            )
            .reshape(shape)
        }
        _ => fourier(x, shape),
    }
}

/// [`resample`] with a backward on every backend (library CM2.2f), for the UNO's resizes and
/// [`FNOBlock`](crate::neural_operators::models::fno::FNOBlock)'s skips; the FNO's layers keep
/// [`resample`] and its bits.
///
/// In 2D the bicubic resize is two products, `A_h · x · A_wᵀ`, each `A` the `[out, s]` matrix
/// of torch's bicubic weights (`align_corners=True`, `a = −0.75`, a tap outside the grid added
/// to the edge's), built on the host in f64 and uploaded in the default float type, as
/// `utils::axis`'s other maps (so an f64 input gets f32-rounded weights). [`resample`] calls Burn's bicubic `interpolate`
/// there, which Burn's GPU backends cannot differentiate; the two agree up to rounding, as the
/// sums run in another order. In 1D and 3D it is [`resample`]: linear interpolation and the
/// Fourier resize have a backward everywhere.
///
/// # Panics
/// As [`resample`].
pub fn resample_separable<const R: usize>(x: Tensor<R>, out: &[usize]) -> Tensor<R> {
    let dims = x.dims();
    if R != 4 || out == &dims[2..] {
        return resample(x, out);
    }
    check_extents::<R>(out);
    let (device, dtype) = (x.device(), x.dtype());
    let a_t = |s: usize, n: usize| upload_transposed(&bicubic_matrix(s, n), &device).cast(dtype);
    let x = contract_axis(x, 2, &a_t(dims[2], out[0]));
    contract_axis(x, 3, &a_t(dims[3], out[1]))
}

/// Checks `out` as output extents for `R - 2` spatial axes.
///
/// # Panics
/// If `out` has not `R - 2` entries or one is 0.
fn check_extents<const R: usize>(out: &[usize]) {
    assert!(
        out.len() == R - 2 && out.iter().all(|&n| n > 0),
        "resample: output extents {out:?} for {} spatial axes",
        R - 2
    );
}

/// torch's bicubic weights from `s` points to `n` with `align_corners=True` (`a = −0.75`), an
/// `[n, s]` matrix: output `i` at input coordinate `i (s − 1) / (n − 1)` (0 when `n = 1`), its
/// four taps clamped to the grid.
fn bicubic_matrix(s: usize, n: usize) -> Array2<f64> {
    const A: f64 = -0.75;
    let near = |x: f64| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f64| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let scale = if n > 1 {
        (s - 1) as f64 / (n - 1) as f64
    } else {
        0.0
    };
    let mut m = Array2::zeros((n, s));
    for i in 0..n {
        let real = scale * i as f64;
        let floor = real.floor();
        let t = real - floor;
        let weights = [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)];
        for (k, w) in weights.into_iter().enumerate() {
            let j = (floor as i64 - 1 + k as i64).clamp(0, s as i64 - 1) as usize;
            m[[i, j]] += w;
        }
    }
    m
}

/// The Fourier resize of [`resample`] to the full shape `shape` (`[B, C, out..]`).
fn fourier<const R: usize>(x: Tensor<R>, shape: [usize; R]) -> Tensor<R> {
    let dims = x.dims();
    let device = x.device();
    let (re, im) = fft_ctensor(x);
    let old = re.dims();
    let spec: [usize; R] = core::array::from_fn(|i| {
        if i == R - 1 {
            shape[i] / 2 + 1
        } else {
            shape[i]
        }
    });
    let mut out_re = Tensor::<R>::zeros(spec, &device);
    let mut out_im = Tensor::<R>::zeros(spec, &device);
    // One corner per sign pattern of the non-last axes; the last (rfft) axis is non-negative.
    // Not `SpectralConv`'s corners: 2.0.0 splits m modes as m / 2 low and ⌈m / 2⌉ high here.
    for corner in 0..1usize << (R - 3) {
        let mut src: [Range<usize>; R] = core::array::from_fn(|i| 0..old[i]);
        let mut dst = src.clone();
        for axis in 2..R {
            let m = old[axis].min(spec[axis]);
            let low = axis == R - 1 || (corner >> (axis - 2)) & 1 == 0;
            (src[axis], dst[axis]) = if low {
                let n = if axis == R - 1 { m } else { m / 2 };
                (0..n, 0..n)
            } else {
                let n = m - m / 2;
                (old[axis] - n..old[axis], spec[axis] - n..spec[axis])
            };
        }
        if src.iter().any(|r| r.is_empty()) {
            continue;
        }
        out_re = out_re.slice_assign(dst.clone(), re.clone().slice(src.clone()));
        out_im = out_im.slice_assign(dst, im.clone().slice(src));
    }
    ifft_ctensor_to(out_re, out_im, &dims, &shape)
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Device, Distribution, Tensor, TensorData, Tolerance};

    use super::{bicubic_matrix, resample, resample_separable};

    #[test]
    fn same_extent_is_the_identity() {
        let device = Device::default();
        let x = Tensor::<5>::random([1, 2, 4, 3, 5], Distribution::Default, &device);
        resample(x.clone(), &[4, 3, 5])
            .into_data()
            .assert_eq(&x.into_data(), true);
    }

    /// Linear with `align_corners` reproduces a linear function at any size.
    #[test]
    fn linear_1d_is_exact_on_a_line() {
        let device = Device::default();
        let line = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| 3.0 * i as f32 / (n - 1) as f32 - 1.0)
                .collect()
        };
        let x = Tensor::<3>::from_data(TensorData::new(line(5), [1, 1, 5]), &device);
        resample(x, &[9]).into_data().assert_approx_eq::<f32>(
            &TensorData::new(line(9), [1, 1, 9]),
            Tolerance::absolute(1e-6),
        );
    }

    /// The Fourier resize keeps a band-limited signal: `cos(2π x) · sin(2π z)` on a periodic
    /// 6 × 4 × 8 grid, upsampled to 12 × 5 × 10, is the same function there.
    #[test]
    fn fourier_3d_keeps_a_band_limited_signal() {
        let device = Device::default();
        let field = |[a, b, c]: [usize; 3]| -> Vec<f32> {
            let mut v = Vec::new();
            for i in 0..a {
                for _ in 0..b {
                    for k in 0..c {
                        let (x, z) = (i as f64 / a as f64, k as f64 / c as f64);
                        v.push(
                            ((2.0 * std::f64::consts::PI * x).cos()
                                * (2.0 * std::f64::consts::PI * z).sin())
                                as f32,
                        );
                    }
                }
            }
            v
        };
        let x = Tensor::<5>::from_data(TensorData::new(field([6, 4, 8]), [1, 1, 6, 4, 8]), &device);
        resample(x, &[12, 5, 10])
            .into_data()
            .assert_approx_eq::<f32>(
                &TensorData::new(field([12, 5, 10]), [1, 1, 12, 5, 10]),
                Tolerance::absolute(1e-5),
            );
    }

    /// The matrices agree with Burn's bicubic `interpolate` (Flex, the trusted path; torch's
    /// method) up to rounding: up, down, mixed, to and from one point, and factors whose taps
    /// fall outside the grid.
    #[test]
    fn separable_2d_matches_burn_s_bicubic() {
        let device = Device::default();
        for (s, out) in [
            ([8, 6], [12, 9]),
            ([9, 7], [4, 3]),
            ([5, 10], [11, 4]),
            ([1, 4], [3, 1]),
            ([6, 6], [6, 13]),
            ([3, 2], [16, 15]),
        ] {
            let x = Tensor::<4>::random([2, 3, s[0], s[1]], Distribution::Default, &device);
            resample_separable(x.clone(), &out)
                .into_data()
                .assert_approx_eq::<f32>(&resample(x, &out).into_data(), Tolerance::absolute(1e-6));
        }
    }

    /// Each row of the weights sums to 1, so a constant stays constant.
    #[test]
    fn bicubic_rows_sum_to_one() {
        for (s, n) in [(7, 12), (12, 7), (1, 5), (5, 1), (2, 9)] {
            for row in bicubic_matrix(s, n).rows() {
                assert!((row.sum() - 1.0).abs() < 1e-12, "{s} → {n}: {row:?}");
            }
        }
    }

    /// In 1D and 3D it is `resample`, bit for bit.
    #[test]
    fn separable_1d_and_3d_are_resample() {
        let device = Device::default();
        let x = Tensor::<3>::random([2, 3, 7], Distribution::Default, &device);
        resample_separable(x.clone(), &[11])
            .into_data()
            .assert_eq(&resample(x, &[11]).into_data(), true);
        let x = Tensor::<5>::random([1, 2, 4, 6, 5], Distribution::Default, &device);
        resample_separable(x.clone(), &[6, 3, 8])
            .into_data()
            .assert_eq(&resample(x, &[6, 3, 8]).into_data(), true);
    }

    #[test]
    #[should_panic(expected = "output extents")]
    fn wrong_rank_of_extents_panics() {
        let x = Tensor::<4>::zeros([1, 1, 4, 4], &Device::default());
        resample(x, &[4]);
    }
}
