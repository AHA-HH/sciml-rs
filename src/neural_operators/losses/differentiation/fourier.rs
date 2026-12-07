//! [`FourierDiff`]: 2.0.0's spectral derivatives (library CM1.6c, its options CM2.4b).

use burn::tensor::{Tensor, TensorData, signal};
use std::f64::consts::TAU;

use super::GridDiff;
use crate::neural_operators::layers::fourier_continuation::FourierContinuation;
use crate::neural_operators::utils::fft::{cfft_axes, icfft_axes};

/// Spectral derivatives on a uniform grid, as 2.0.0's `FourierDiff` (library CM1.6c; its
/// options `use_fc`, `low_pass_filter_ratio`, `derivative` and `compute_multiple_derivatives`
/// since CM2.4b).
///
/// Along an axis of n points on a domain of length L (step L / n, the point L left out), the
/// derivative of order p multiplies the Fourier coefficient of wavenumber k = 2π m / L by
/// (i k)ᵖ. Without options, [`GridDiff::partial`] transforms along its one axis by `rfft` and
/// back by `irfft` (CM1.6c): 2.0.0 takes `fftn` and the real part of `ifftn` in 2D and 3D,
/// for a derivative along one axis the same per-axis transform; at the Nyquist bin of an even
/// n an odd order contributes nothing to the real part, so its multiplier is 0 there.
///
/// With an option set, `partial` is [`derivative`](Self::derivative), which follows 2.0.0's
/// paths: in 1D `rfft` and `irfft`; in 2D and 3D the complex transform over every spatial
/// axis and the real part of the inverse. With [`fc`](Self::fc), every spatial axis is
/// extended first, each length scaled by (n + added) / n, and restricted after; this
/// differentiates non-periodic fields.
#[derive(Clone, Debug)]
pub struct FourierDiff<const D: usize> {
    /// The length of the periodic domain along each spatial axis (2.0.0's `L`; its default
    /// is 2π, [`TAU`]).
    pub l: [f64; D],
    /// Fourier continuation along every spatial axis (2.0.0's `use_fc`, `fc_degree`,
    /// `fc_n_additional_pts`; its `use_fc="Legendre"` with the defaults is
    /// `FourierContinuation::legendre(4, 50)`, `"Gram"` `FourierContinuation::gram(4, 50)`).
    /// Each length is scaled by the points the continuation adds; 2.0.0 scales by the
    /// requested `fc_n_additional_pts`, one more for `FCGram` with an odd count (which it
    /// rounds down).
    pub fc: Option<FourierContinuation>,
    /// 2.0.0's `low_pass_filter_ratio` r, as it is written: in 1D the `rfft` bins from
    /// ⌊bins · r⌋ zeroed; in 2D and 3D, along each axis, the `fftn` indices from a cutoff
    /// zeroed, negative frequencies included, the cutoff of x being ⌊n_y · r⌋ and of y
    /// ⌊n_x · r⌋ (exchanged in 2.0.0), of z ⌊n_z · r⌋, each n after any continuation.
    pub low_pass_filter_ratio: Option<f64>,
}

impl<const D: usize> FourierDiff<D> {
    /// Periodic derivatives on domains of lengths `l`, without options.
    pub fn new(l: [f64; D]) -> Self {
        Self {
            l,
            fc: None,
            low_pass_filter_ratio: None,
        }
    }

    /// The mixed derivative of `u` (`[.., n_x, …]`, the last D axes spatial) of `orders`
    /// along x, y, … (2.0.0's `derivative`), each order from 0; same shape as `u`.
    ///
    /// # Panics
    /// If `R < D`, or with `fc` an axis shorter than its d.
    pub fn derivative<const R: usize>(&self, u: Tensor<R>, orders: [usize; D]) -> Tensor<R> {
        let mut out = self.derivatives(u, &[orders]);
        out.pop().expect("one derivative")
    }

    /// The mixed derivatives of `u` of each entry of `orders`, from one forward transform
    /// (2.0.0's `compute_multiple_derivatives`); each the same shape as `u`.
    ///
    /// # Panics
    /// As [`derivative`](Self::derivative).
    pub fn derivatives<const R: usize>(
        &self,
        u: Tensor<R>,
        orders: &[[usize; D]],
    ) -> Vec<Tensor<R>> {
        assert!(R >= D, "FourierDiff: rank {R} below the {D} spatial axes");
        let spatial: [usize; D] = std::array::from_fn(|a| R - D + a);
        let given = spatial.map(|dim| u.dims()[dim]);
        let (u, l) = match &self.fc {
            Some(fc) => {
                let added = fc.n_additional_pts();
                let l = std::array::from_fn(|a| {
                    self.l[a] * ((given[a] + added) as f64 / given[a] as f64)
                });
                (fc.extend(u, &spatial), l)
            }
            None => (u, self.l),
        };
        let n = spatial.map(|dim| u.dims()[dim]);
        let out = match D {
            1 => {
                let filter = self.low_pass_filter_ratio;
                spectral_1d(u, R - 1, l[0], filter, orders.iter().map(|o| o[0]))
            }
            _ => self.derivatives_nd(u, &spatial, n, l, orders),
        };
        match &self.fc {
            Some(fc) => out.into_iter().map(|t| fc.restrict(t, &spatial)).collect(),
            None => out,
        }
    }

    /// 2.0.0's 2D and 3D path: the complex transform over the spatial axes, the filter,
    /// Πₐ (i kₐ)^{pₐ} with kₐ at the `fftfreq` frequencies (an even n's Nyquist index
    /// negative), the inverse, its real part. Each transform runs on the last axis, its axis
    /// swapped there and back (`utils/fft.rs`).
    fn derivatives_nd<const R: usize>(
        &self,
        u: Tensor<R>,
        spatial: &[usize; D],
        n: [usize; D],
        l: [f64; D],
        orders: &[[usize; D]],
    ) -> Vec<Tensor<R>> {
        let device = u.device();
        let zeros = u.zeros_like();
        let (re, im) = cfft_axes(u, zeros, spatial, &n);
        // 2.0.0's cutoffs: x at ⌊n_y r⌋, y at ⌊n_x r⌋, z at ⌊n_z r⌋.
        let cutoffs: [usize; D] = std::array::from_fn(|a| match a {
            0 => self.cutoff(n[1]),
            1 => self.cutoff(n[0]),
            _ => self.cutoff(n[a]),
        });
        // Per axis the wavenumbers at the `fftfreq` frequencies, None where the filter zeroes.
        let k: [Vec<Option<f64>>; D] = std::array::from_fn(|a| {
            (0..n[a])
                .map(|i| {
                    let f = if 2 * i < n[a] {
                        i as f64
                    } else {
                        i as f64 - n[a] as f64
                    };
                    (i < cutoffs[a]).then_some(TAU * f / l[a])
                })
                .collect()
        });
        orders
            .iter()
            .map(|p| {
                let factor = (0..D)
                    .map(|a| {
                        let values: Vec<f64> = k[a]
                            .iter()
                            .map(|k| k.map_or(0.0, |k| k.powi(p[a] as i32)))
                            .collect();
                        let mut shape = [1; R];
                        shape[spatial[a]] = n[a];
                        Tensor::<1>::from_data(TensorData::new(values, [n[a]]), &device)
                            .reshape(shape)
                    })
                    .reduce(|f, axis| f * axis)
                    .expect("D ≥ 2 axes");
                let total: usize = p.iter().sum();
                let (re, im) = times_i_pow(re.clone() * factor.clone(), im.clone() * factor, total);
                icfft_axes(re, im, spatial, &n).0
            })
            .collect()
    }

    /// The first index the low-pass filter zeroes on an axis whose cutoff 2.0.0 takes from
    /// `len` points: ⌊len · r⌋, or none (`usize::MAX`) without the filter.
    fn cutoff(&self, len: usize) -> usize {
        low_pass_cutoff(self.low_pass_filter_ratio, len)
    }
}

/// ⌊len · r⌋ for a filter ratio r, or `usize::MAX` (nothing zeroed) without one.
fn low_pass_cutoff(ratio: Option<f64>, len: usize) -> usize {
    ratio.map_or(usize::MAX, |r| (len as f64 * r) as usize)
}

/// The derivatives of `u` along tensor axis `dim` (n points on a domain of length `l`) of
/// each order in `orders`, from one `rfft`: with a low-pass `filter` r the bins from
/// ⌊bins · r⌋ zeroed (2.0.0's 1D filter), and for an odd
/// order an even n's Nyquist bin (`irfft` drops its imaginary part, the only one an odd
/// order leaves), the rest times (i k)ᵖ, then `irfft`. The 1D kernel of
/// [`GridDiff::partial`] without options (CM1.6c) and of 2.0.0's 1D path (CM2.4b).
fn spectral_1d<const R: usize>(
    u: Tensor<R>,
    dim: usize,
    l: f64,
    filter: Option<f64>,
    orders: impl Iterator<Item = usize>,
) -> Vec<Tensor<R>> {
    let n = u.dims()[dim];
    let bins = n / 2 + 1;
    let cutoff = low_pass_cutoff(filter, bins);
    let device = u.device();
    let (re, im) = signal::rfft(u, dim, None);
    orders
        .map(|p| {
            let odd = p % 2 == 1;
            let factor: Vec<f64> = (0..bins)
                .map(|m| match (odd && 2 * m == n) || m >= cutoff {
                    true => 0.0,
                    false => (TAU * m as f64 / l).powi(p as i32),
                })
                .collect();
            let mut shape = [1; R];
            shape[dim] = bins;
            let factor =
                Tensor::<1>::from_data(TensorData::new(factor, [bins]), &device).reshape(shape);
            let (re, im) = times_i_pow(re.clone() * factor.clone(), im.clone() * factor, p);
            signal::irfft(re, im, dim, Some(n))
        })
        .collect()
}

/// iᵖ (re + i im).
fn times_i_pow<const R: usize>(re: Tensor<R>, im: Tensor<R>, p: usize) -> (Tensor<R>, Tensor<R>) {
    match p % 4 {
        0 => (re, im),
        1 => (im.neg(), re),
        2 => (re.neg(), im.neg()),
        _ => (im, re.neg()),
    }
}

impl<const D: usize> GridDiff<D> for FourierDiff<D> {
    /// Any order from 1. Without options CM1.6c's per-axis transform; with `fc` or
    /// `low_pass_filter_ratio`, [`FourierDiff::derivative`] along `axis`.
    ///
    /// # Panics
    /// If `R < D`, `axis >= D` or `order == 0`.
    fn partial<const R: usize>(&self, u: Tensor<R>, axis: usize, order: usize) -> Tensor<R> {
        assert!(R >= D, "FourierDiff: rank {R} below the {D} spatial axes");
        assert!(axis < D, "FourierDiff: axis {axis} of {D}");
        assert!(order >= 1, "FourierDiff: order 0");
        if self.fc.is_some() || self.low_pass_filter_ratio.is_some() {
            let orders = std::array::from_fn(|a| if a == axis { order } else { 0 });
            return self.derivative(u, orders);
        }
        let dim = R - D + axis;
        let mut out = spectral_1d(u, dim, self.l[axis], None, [order].into_iter());
        out.pop().expect("one derivative")
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{max_abs_diff, row, values};
    use super::*;
    use burn::tensor::Device;
    use std::f64::consts::PI;

    /// A trigonometric polynomial below the Nyquist mode, u = sin(3ωx) + cos(5ωx) with
    /// ω = 2π / L, on odd and even grids: orders 1–3 equal the closed forms up to f32 rounding
    /// (relative 1e-4).
    #[test]
    fn fourier_exact_on_a_trigonometric_polynomial() {
        let l = 2.0;
        let w = TAU / l;
        for n in [15, 16] {
            let xs: Vec<f64> = (0..n).map(|i| i as f64 * l / n as f64).collect();
            let u = row(xs
                .iter()
                .map(|x| (3.0 * w * x).sin() + (5.0 * w * x).cos())
                .collect());
            let fd = FourierDiff::new([l]);
            // d^p/dx^p sin(ax) = a^p sin(ax + pπ/2), and cos likewise.
            for p in 1..=3 {
                let shift = p as f64 * PI / 2.0;
                let exact: Vec<f64> = xs
                    .iter()
                    .map(|x| {
                        (3.0 * w).powi(p) * (3.0 * w * x + shift).sin()
                            + (5.0 * w).powi(p) * (5.0 * w * x + shift).cos()
                    })
                    .collect();
                let got = values(fd.dx(u.clone(), p as usize));
                let scale = exact.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
                let err = max_abs_diff(&got, &exact) / scale;
                assert!(err < 1e-4, "n {n}, order {p}: {err:e}");
            }
        }
    }

    /// The Nyquist mode (−1)ʲ of an even grid: odd orders give 0 (2.0.0's real part), order 2
    /// gives −k² u with k = π n / L.
    #[test]
    fn fourier_nyquist_mode() {
        let (n, l) = (8, 2.0);
        let u: Vec<f64> = (0..n)
            .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let fd = FourierDiff::new([l]);
        let k = PI * n as f64 / l;
        for p in [1, 3] {
            let got = values(fd.dx(row(u.clone()), p));
            assert!(got.iter().all(|x| x.abs() < 1e-4), "order {p}: {got:?}");
        }
        let got = values(fd.dx(row(u.clone()), 2));
        let exact: Vec<f64> = u.iter().map(|x| -k * k * x).collect();
        assert!(max_abs_diff(&got, &exact) < 1e-4 * k * k, "{got:?}");
    }

    #[test]
    #[should_panic(expected = "order 0")]
    fn fourier_order_zero_panics() {
        FourierDiff::new([1.0]).partial(row(vec![0.0; 4]), 0, 0);
    }

    #[test]
    #[should_panic(expected = "axis 1 of 1")]
    fn fourier_axis_beyond_d_panics() {
        FourierDiff::new([1.0]).partial(row(vec![0.0; 4]), 1, 1);
    }

    /// A smooth field on a 2D periodic grid, `[1, 1, nx, ny]`.
    fn field_2d(nx: usize, ny: usize) -> Tensor<4> {
        let values: Vec<f64> = (0..nx * ny)
            .map(|i| {
                let (x, y) = ((i / ny) as f64 / nx as f64, (i % ny) as f64 / ny as f64);
                (TAU * x).sin() * (2.0 * TAU * y).cos() + (3.0 * TAU * x + 1.0).cos()
            })
            .collect();
        Tensor::from_data(TensorData::new(values, [1, 1, nx, ny]), &Device::default())
    }

    fn rel_diff<const R: usize>(a: Tensor<R>, b: Tensor<R>) -> f64 {
        let scale = b.clone().abs().max().into_scalar::<f64>();
        (a - b).abs().max().into_scalar::<f64>() / scale
    }

    /// 2.0.0's complex N-d path at one nonzero order is CM1.6c's per-axis path, within f32
    /// rounding, even and odd extents, odd and even orders.
    #[test]
    fn derivative_along_one_axis_is_partial() {
        let fd = FourierDiff::new([1.0, 2.0]);
        let u = field_2d(12, 9);
        for (axis, order) in [(0, 1), (0, 2), (1, 1), (1, 3)] {
            let orders = std::array::from_fn(|a| if a == axis { order } else { 0 });
            let err = rel_diff(
                fd.derivative(u.clone(), orders),
                fd.partial(u.clone(), axis, order),
            );
            assert!(err < 1e-5, "axis {axis}, order {order}: {err:.3e}");
        }
        let identity = rel_diff(fd.derivative(u.clone(), [0, 0]), u);
        assert!(identity < 1e-6, "order (0, 0): {identity:.3e}");
    }

    /// `derivatives` is `derivative` entry by entry (one forward transform): bit for bit on
    /// Flex, within f32 rounding where a GPU backend fuses the two differently.
    #[test]
    fn derivatives_are_derivative_one_by_one() {
        let fd = FourierDiff::new([1.0, 2.0]);
        let u = field_2d(8, 7);
        let orders = [[1, 0], [0, 2], [1, 1]];
        for (t, o) in fd.derivatives(u.clone(), &orders).into_iter().zip(orders) {
            let err = rel_diff(t, fd.derivative(u.clone(), o));
            assert!(err < 1e-6, "{o:?}: {err:.3e}");
        }
    }

    /// The 1D low-pass filter at r = 0.5 on 32 points (17 bins) zeroes bins 8 and up: of
    /// sin(3t) + sin(10t) only the first mode's derivative 3 cos(3t) is left.
    #[test]
    fn low_pass_removes_the_high_mode() {
        let n = 32;
        let t: Vec<f64> = (0..n).map(|j| TAU * j as f64 / n as f64).collect();
        let u = row(t
            .iter()
            .map(|&t| (3.0 * t).sin() + (10.0 * t).sin())
            .collect());
        let fd = FourierDiff {
            low_pass_filter_ratio: Some(0.5),
            ..FourierDiff::new([TAU])
        };
        let want: Vec<f64> = t.iter().map(|&t| 3.0 * (3.0 * t).cos()).collect();
        let err = max_abs_diff(&values(fd.partial(u, 0, 1)), &want);
        assert!(err < 1e-5, "{err:.3e}");
    }

    /// Fourier continuation differentiates a non-periodic field: t² on [0, 1) (32 points,
    /// the point 1 left out) against 2t, within 5e-3 with Legendre (degree 4, 50 points;
    /// measured 2.2e-3), where the periodic transform is off by more than 1 (its jump at the
    /// ends).
    #[test]
    fn continuation_differentiates_a_non_periodic_field() {
        let n = 32;
        let t: Vec<f64> = (0..n).map(|j| j as f64 / n as f64).collect();
        let u = row(t.iter().map(|&t| t * t).collect());
        let want: Vec<f64> = t.iter().map(|&t| 2.0 * t).collect();
        let fc = FourierDiff {
            fc: Some(FourierContinuation::legendre(4, 50)),
            ..FourierDiff::new([1.0])
        };
        let with_fc = max_abs_diff(&values(fc.partial(u.clone(), 0, 1)), &want);
        let periodic = max_abs_diff(&values(FourierDiff::new([1.0]).partial(u, 0, 1)), &want);
        assert!(with_fc < 5e-3, "with continuation: {with_fc:.3e}");
        assert!(periodic > 1.0, "periodic: {periodic:.3e}");
    }
}
