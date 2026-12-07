//! [`FiniteDiff`]: 2.0.0's finite differences (library CM1.6a).

use burn::tensor::Tensor;

use super::GridDiff;

/// First and second derivatives on a uniform grid of `D` spatial axes.
///
/// Coefficients, step h along the axis, first derivative: periodic and interior
/// (u₊ − u₋) / 2h; non-periodic ends (−11u₀ + 18u₁ − 9u₂ + 2u₃) / 6h and its mirror (third
/// order). Second derivative: periodic and interior (u₊ − 2u + u₋) / h²; non-periodic ends
/// (2u₀ − 5u₁ + 4u₂ − u₃) / h² and its mirror (second order).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FiniteDiff<const D: usize> {
    /// The grid step along each spatial axis.
    pub h: [f64; D],
    /// Whether each spatial axis is periodic; a non-periodic one needs at least 4 points.
    pub periodic: [bool; D],
}

impl<const D: usize> FiniteDiff<D> {
    /// The derivative of order `order` (1 or 2) of `u` along spatial axis `axis` (0 = x).
    ///
    /// `u`: `[.., s_1, .., s_D]`; the result has the same shape.
    ///
    /// # Panics
    /// If `R < D`, `axis >= D`, `order` is not 1 or 2, or the axis is non-periodic with fewer
    /// than 4 points.
    pub fn partial<const R: usize>(&self, u: Tensor<R>, axis: usize, order: usize) -> Tensor<R> {
        assert!(R >= D, "FiniteDiff: rank {R} below the {D} spatial axes");
        assert!(axis < D, "FiniteDiff: axis {axis} of {D}");
        assert!(
            order == 1 || order == 2,
            "FiniteDiff: order {order}; only 1 and 2"
        );
        let dim = R - D + axis;
        let h = self.h[axis];
        if self.periodic[axis] {
            let next = u.clone().roll_dim(-1, dim);
            let prev = u.clone().roll_dim(1, dim);
            return match order {
                1 => (next - prev).div_scalar(2.0 * h),
                _ => (next - u.mul_scalar(2.0) + prev).div_scalar(h * h),
            };
        }
        let n = u.dims()[dim];
        assert!(
            n >= 4,
            "FiniteDiff: non-periodic axis {axis} has {n} points; needs at least 4"
        );
        let at = |start: usize, len: usize| u.clone().narrow(dim, start, len);
        // a·u[i] + b·u[i+1] + c·u[i+2] + d·u[i+3], one point wide.
        let four = |i: usize, [a, b, c, d]: [f64; 4]| {
            at(i, 1).mul_scalar(a)
                + at(i + 1, 1).mul_scalar(b)
                + at(i + 2, 1).mul_scalar(c)
                + at(i + 3, 1).mul_scalar(d)
        };
        let (first, inside, last) = match order {
            1 => (
                four(0, [-11.0, 18.0, -9.0, 2.0]).div_scalar(6.0 * h),
                (at(2, n - 2) - at(0, n - 2)).div_scalar(2.0 * h),
                four(n - 4, [-2.0, 9.0, -18.0, 11.0]).div_scalar(6.0 * h),
            ),
            _ => (
                four(0, [2.0, -5.0, 4.0, -1.0]).div_scalar(h * h),
                (at(2, n - 2) - at(1, n - 2).mul_scalar(2.0) + at(0, n - 2)).div_scalar(h * h),
                four(n - 4, [-1.0, 4.0, -5.0, 2.0]).div_scalar(h * h),
            ),
        };
        Tensor::cat(vec![first, inside, last], dim)
    }
}

impl<const D: usize> GridDiff<D> for FiniteDiff<D> {
    fn partial<const R: usize>(&self, u: Tensor<R>, axis: usize, order: usize) -> Tensor<R> {
        FiniteDiff::partial(self, u, axis, order)
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{max_abs_diff, row, values};
    use super::*;
    use std::f64::consts::PI;

    /// sin on a periodic grid of n points over [0, 2π): the central differences are within
    /// their truncation error h²/6 (first) and h²/12 (second) of cos and −sin.
    #[test]
    fn periodic_derivatives_of_sin_within_truncation_error() {
        let n = 64;
        let h = 2.0 * PI / n as f64;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 * h).collect();
        let u = row(xs.iter().map(|x| x.sin()).collect());
        let fd = FiniteDiff {
            h: [h],
            periodic: [true],
        };
        let cos: Vec<f64> = xs.iter().map(|x| x.cos()).collect();
        let neg_sin: Vec<f64> = xs.iter().map(|x| -x.sin()).collect();
        let e1 = max_abs_diff(&values(fd.dx(u.clone(), 1)), &cos);
        let e2 = max_abs_diff(&values(fd.dx(u, 2)), &neg_sin);
        assert!(
            e1 <= h * h / 6.0 && e1 > 0.0,
            "first derivative error {e1:e}"
        );
        assert!(
            e2 <= h * h / 12.0 && e2 > 0.0,
            "second derivative error {e2:e}"
        );
    }

    /// The one-sided ends are exact on a cubic (first derivative, third order) and the whole
    /// second derivative on a quadratic; the interior first derivative on a quadratic. The
    /// tests run in f32 on the default device: 1e-4 covers its rounding over h² = 1/16.
    #[test]
    fn one_sided_ends_exact_on_polynomials() {
        let h = 0.25;
        let xs: Vec<f64> = (0..7).map(|i| i as f64 * h).collect();
        let fd = FiniteDiff {
            h: [h],
            periodic: [false],
        };

        let cubic = row(xs.iter().map(|x| x * x * x - 2.0 * x).collect());
        let d1 = values(fd.dx(cubic, 1));
        let exact = |x: f64| 3.0 * x * x - 2.0;
        assert!((d1[0] - exact(xs[0])).abs() < 1e-4, "{}", d1[0]);
        assert!((d1[6] - exact(xs[6])).abs() < 1e-4, "{}", d1[6]);

        let quad = row(xs.iter().map(|x| 3.0 * x * x + x).collect());
        let d1 = values(fd.dx(quad.clone(), 1));
        let d2 = values(fd.dx(quad, 2));
        let exact1: Vec<f64> = xs.iter().map(|x| 6.0 * x + 1.0).collect();
        assert!(max_abs_diff(&d1, &exact1) < 1e-4, "{d1:?}");
        assert!(max_abs_diff(&d2, &[6.0; 7]) < 1e-4, "{d2:?}");
    }

    #[test]
    #[should_panic(expected = "needs at least 4")]
    fn non_periodic_axis_needs_four_points() {
        FiniteDiff {
            h: [1.0],
            periodic: [false],
        }
        .dx(row(vec![0.0, 1.0, 2.0]), 1);
    }

    #[test]
    #[should_panic(expected = "axis 1 of 1")]
    fn axis_beyond_d_panics() {
        FiniteDiff {
            h: [1.0],
            periodic: [true],
        }
        .dy(row(vec![0.0; 4]), 1);
    }

    #[test]
    #[should_panic(expected = "only 1 and 2")]
    fn third_order_panics() {
        FiniteDiff {
            h: [1.0],
            periodic: [true],
        }
        .dx(row(vec![0.0; 4]), 3);
    }
}
