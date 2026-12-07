//! Derivatives on a uniform grid, as `neuraloperator` 2.0.0's `FiniteDiff` (library CM1.6a)
//! and `FourierDiff` (CM1.6c; `neuralop/losses/differentiation.py`).
//!
//! The last `D` axes of a tensor are the spatial axes x, y, z, …; every axis before them is a
//! batch-like axis the stencils leave alone. Along a periodic axis the stencils wrap round;
//! along a non-periodic one they are central inside and one-sided at the two ends, with
//! 2.0.0's coefficients. 2.0.0's `central_diff_{1,2,3}d` are [`FiniteDiff::partial`] on each
//! axis. [`FourierDiff`] differentiates spectrally on a periodic grid. [`GridDiff`] is any such
//! operator, with the vector-calculus operators on top; [`MatrixDiff`] one by a matrix per axis
//! (library CM2.5).

mod finite;
mod fourier;
mod matrix;

pub use finite::FiniteDiff;
pub use fourier::FourierDiff;
pub use matrix::MatrixDiff;

use burn::tensor::Tensor;

/// Partial derivatives along the spatial axes of a grid: the last `D` axes of a tensor, x
/// first, as [`FiniteDiff`], [`FourierDiff`] and [`MatrixDiff`] (library CM2.5, for the
/// equation losses), and the vector-calculus operators built on them (CM1.6c).
pub trait GridDiff<const D: usize> {
    /// The derivative of order `order` of `u` along spatial axis `axis` (0 = x), for the
    /// orders the operator supports (each implementor says which). `u`: `[.., s_1, .., s_D]`;
    /// the result has the same shape.
    ///
    /// # Panics
    /// If `R < D`, `axis >= D`, the operator has no derivative of that order, or the axis
    /// does not fit the operator.
    fn partial<const R: usize>(&self, u: Tensor<R>, axis: usize, order: usize) -> Tensor<R>;

    /// Σₐ ∂ᵏu/∂xₐᵏ over every spatial axis, k = `order`: for k = 1 the sum of the first
    /// partials (2.0.0's `HdivLoss` term), for k = 2 the Laplacian. `u`: `[.., s_1, .., s_D]`;
    /// the result has the same shape.
    ///
    /// # Panics
    /// As [`partial`](Self::partial).
    fn partial_sum<const R: usize>(&self, u: Tensor<R>, order: usize) -> Tensor<R> {
        (1..D).fold(self.partial(u.clone(), 0, order), |acc, a| {
            acc + self.partial(u.clone(), a, order)
        })
    }

    /// The Laplacian Σₐ ∂²u/∂xₐ², [`partial_sum`](Self::partial_sum) of order 2.
    ///
    /// # Panics
    /// As [`partial`](Self::partial).
    fn laplacian<const R: usize>(&self, u: Tensor<R>) -> Tensor<R> {
        self.partial_sum(u, 2)
    }

    /// ∂u/∂x: [`partial`](Self::partial) on axis 0.
    ///
    /// # Panics
    /// As [`partial`](Self::partial).
    fn dx<const R: usize>(&self, u: Tensor<R>, order: usize) -> Tensor<R> {
        self.partial(u, 0, order)
    }

    /// ∂u/∂y: [`partial`](Self::partial) on axis 1.
    ///
    /// # Panics
    /// As [`partial`](Self::partial).
    fn dy<const R: usize>(&self, u: Tensor<R>, order: usize) -> Tensor<R> {
        self.partial(u, 1, order)
    }

    /// ∂u/∂z: [`partial`](Self::partial) on axis 2.
    ///
    /// # Panics
    /// As [`partial`](Self::partial).
    fn dz<const R: usize>(&self, u: Tensor<R>, order: usize) -> Tensor<R> {
        self.partial(u, 2, order)
    }

    /// The gradient: `u` `[.., s_1, .., s_D]` to `[.., D, s_1, .., s_D]`, the components
    /// stacked on a new axis before the spatial ones. 2.0.0's `FiniteDiff` omits that axis in
    /// 1D only (its `FourierDiff` keeps it); here it is always present.
    ///
    /// # Panics
    /// If `S != R + 1`, or as [`partial`](Self::partial).
    fn gradient<const R: usize, const S: usize>(&self, u: Tensor<R>) -> Tensor<S> {
        assert_eq!(S, R + 1, "GridDiff::gradient: output rank must be R + 1");
        let parts = (0..D).map(|a| self.partial(u.clone(), a, 1)).collect();
        Tensor::stack(parts, R - D)
    }

    /// The divergence Σₐ ∂vₐ/∂xₐ of a vector field `v` `[.., D, s_1, .., s_D]`, to
    /// `[.., s_1, .., s_D]`.
    ///
    /// # Panics
    /// If `S + 1 != R`, the component axis is not of length `D`, or as
    /// [`partial`](Self::partial).
    fn divergence<const R: usize, const S: usize>(&self, v: Tensor<R>) -> Tensor<S> {
        assert_eq!(S + 1, R, "GridDiff::divergence: output rank must be R − 1");
        let c = component_axis::<D, R>(&v);
        (1..D)
            .fold(self.partial(v.clone().narrow(c, 0, 1), 0, 1), |acc, a| {
                acc + self.partial(v.clone().narrow(c, a, 1), a, 1)
            })
            .squeeze_dim(c)
    }

    /// The 2D curl ∂v₁/∂x − ∂v₀/∂y of a vector field `v` `[.., 2, s_1, s_2]`, to
    /// `[.., s_1, s_2]`.
    ///
    /// # Panics
    /// If `D != 2`, `S + 1 != R`, the component axis is not of length 2, or as
    /// [`partial`](Self::partial).
    fn curl_2d<const R: usize, const S: usize>(&self, v: Tensor<R>) -> Tensor<S> {
        assert_eq!(D, 2, "GridDiff::curl_2d in {D}D");
        assert_eq!(S + 1, R, "GridDiff::curl_2d: output rank must be R − 1");
        let c = component_axis::<D, R>(&v);
        let d = |i: usize, axis: usize| self.partial(v.clone().narrow(c, i, 1), axis, 1);
        (d(1, 0) - d(0, 1)).squeeze_dim(c)
    }

    /// The 3D curl (∂v₂/∂y − ∂v₁/∂z, ∂v₀/∂z − ∂v₂/∂x, ∂v₁/∂x − ∂v₀/∂y) of a vector field `v`
    /// `[.., 3, s_1, s_2, s_3]`, the same shape.
    ///
    /// # Panics
    /// If `D != 3`, the component axis is not of length 3, or as [`partial`](Self::partial).
    fn curl_3d<const R: usize>(&self, v: Tensor<R>) -> Tensor<R> {
        assert_eq!(D, 3, "GridDiff::curl_3d in {D}D");
        let c = component_axis::<D, R>(&v);
        let d = |i: usize, axis: usize| self.partial(v.clone().narrow(c, i, 1), axis, 1);
        Tensor::cat(
            vec![d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)],
            c,
        )
    }
}

/// The axis of a vector field's components, just before the spatial axes.
fn component_axis<const D: usize, const R: usize>(v: &Tensor<R>) -> usize {
    assert!(R > D, "GridDiff: a vector field needs a component axis");
    let c = R - D - 1;
    assert_eq!(
        v.dims()[c],
        D,
        "GridDiff: {} components on axis {c}, expected {D}",
        v.dims()[c]
    );
    c
}

#[cfg(test)]
mod test_support {
    use burn::tensor::{Device, Tensor, TensorData};

    pub(super) fn row(values: Vec<f64>) -> Tensor<2> {
        let n = values.len();
        Tensor::from_data(TensorData::new(values, [1, n]), &Device::default())
    }

    pub(super) fn values(t: Tensor<2>) -> Vec<f64> {
        t.into_data().convert::<f64>().try_to_vec::<f64>().unwrap()
    }

    pub(super) fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    /// A 2D field: each axis differentiates only its own direction, the Laplacian sums them,
    /// and curl ∘ gradient vanishes up to f32 rounding (periodic central differences commute).
    #[test]
    fn axes_laplacian_and_curl_of_gradient() {
        let (nx, ny) = (8, 6);
        let data: Vec<f64> = (0..nx * ny).map(|k| ((k * 37 % 11) as f64).sin()).collect();
        let u: Tensor<3> =
            Tensor::from_data(TensorData::new(data, [1, nx, ny]), &Device::default());
        let fd = FiniteDiff {
            h: [0.1, 0.3],
            periodic: [true, true],
        };
        let lap = fd.laplacian(u.clone());
        let sum = fd.dx(u.clone(), 2) + fd.dy(u.clone(), 2);
        let err = (lap - sum).abs().max().into_scalar::<f64>();
        assert_eq!(err, 0.0);

        let grad: Tensor<4> = fd.gradient(u);
        assert_eq!(grad.dims(), [1, 2, nx, ny]);
        let curl: Tensor<3> = fd.curl_2d(grad);
        let err = curl.abs().max().into_scalar::<f64>();
        assert!(err < 1e-4, "curl of a gradient: {err:e}");
    }

    #[test]
    #[should_panic(expected = "curl_2d in 1D")]
    fn curl_in_1d_panics() {
        let v: Tensor<3> = Tensor::zeros([1, 1, 4], &Device::default());
        let _: Tensor<3> = FiniteDiff {
            h: [1.0],
            periodic: [true],
        }
        .curl_2d(v);
    }
}
