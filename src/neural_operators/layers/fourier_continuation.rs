//! Fourier continuation, as `neuraloperator` 2.0.0's `FCLegendre` and `FCGram`
//! (`layers/fourier_continuation.py`, library CM2.4a).
//!
//! A non-periodic function sampled on an axis of n points is extended by `n_additional_pts`
//! points, c = ⌊n_additional_pts / 2⌋ before its first point and c after its last, computed
//! from the d values at each end so that the extended function is close to periodic: spectral
//! methods then apply on the extended axis, and [`FourierContinuation::restrict`] removes the
//! c points at each end again. Along one axis the extension is the matrix of
//! [`FourierContinuation::extension_matrix`].

use std::io::Cursor;
use std::sync::{Arc, Mutex};

use burn::{Tensor, prelude::Device, tensor::TensorData};
use ndarray::{Array2, s};
use ndarray_npy::NpzReader;

/// 2.0.0's precomputed FC-Gram matrices `FCGram_data_d{d}_c25.npz`, d = 2–8, unchanged
/// (`fcgram_matrices/LICENSE`).
const GRAM_MATRICES: [&[u8]; 7] = [
    include_bytes!("fcgram_matrices/FCGram_data_d2_c25.npz"),
    include_bytes!("fcgram_matrices/FCGram_data_d3_c25.npz"),
    include_bytes!("fcgram_matrices/FCGram_data_d4_c25.npz"),
    include_bytes!("fcgram_matrices/FCGram_data_d5_c25.npz"),
    include_bytes!("fcgram_matrices/FCGram_data_d6_c25.npz"),
    include_bytes!("fcgram_matrices/FCGram_data_d7_c25.npz"),
    include_bytes!("fcgram_matrices/FCGram_data_d8_c25.npz"),
];

/// The c of the vendored FC-Gram matrices: 50 continuation points.
const GRAM_C: usize = 25;

/// Fourier continuation by Legendre polynomials or by FC-Gram (2.0.0's `FCLegendre`,
/// `FCGram`, and their base class `FourierContinuation`).
#[derive(Clone, Debug)]
pub struct FourierContinuation {
    /// The matching points at each end.
    d: usize,
    /// The points added along an extended axis.
    n_additional_pts: usize,
    boundary: Boundary,
    /// The transposed extension matrices already uploaded, per axis length and device, so
    /// that `extend` builds and uploads each once (shared by clones).
    uploaded: Arc<Mutex<Vec<(usize, Tensor<2>)>>>,
}

/// The map from the end values to the continuation values.
#[derive(Clone, Debug, PartialEq)]
enum Boundary {
    /// 2.0.0's `FCLegendre.ext_mat`, `[n_additional_pts, 2d]`.
    Legendre(Array2<f64>),
    /// The first c rows of 2.0.0's `FCGram.ArQr` (right end) and `AlQl` (left end), each
    /// `[c, d]`.
    Gram {
        ar_qr: Array2<f64>,
        al_ql: Array2<f64>,
    },
}

impl FourierContinuation {
    /// 2.0.0's `FCLegendre(d, n_additional_pts)`: on 2d + `n_additional_pts` equispaced
    /// nodes of [−1, 1], the polynomial of degree below 2d through the d values at each end,
    /// evaluated at the `n_additional_pts` nodes between them. 2.0.0 computes that map as
    /// `Q pinv(X)` (normalised Legendre polynomials at the continuation and fitting nodes);
    /// here it is the Lagrange basis of the fitting nodes at the continuation nodes, the same
    /// map in exact arithmetic while no singular value of X falls below `rcond · σ_max`.
    /// X's condition number at 50 points is 8.2e6 for d = 8 and 4.8e12 for d = 20, far from
    /// 2.0.0's default `rcond` of 1e-15, so `rcond` is not offered. An odd
    /// `n_additional_pts` is kept, as 2.0.0's: one zero row then separates the middle from
    /// the right continuation, and `restrict` keeps n + 1 points.
    ///
    /// # Panics
    /// If `d` is 0 or `n_additional_pts` below 2 (2.0.0's `restrict` would return an empty
    /// tensor).
    pub fn legendre(d: usize, n_additional_pts: usize) -> Self {
        assert!(d > 0, "FourierContinuation::legendre: d = 0");
        assert!(
            n_additional_pts >= 2,
            "FourierContinuation::legendre: {n_additional_pts} additional points, below 2"
        );
        let total = 2 * d + n_additional_pts;
        let h = 2.0 / (total - 1) as f64;
        // As numpy's `a + h * np.arange(total)`.
        let node = |i: usize| -1.0 + h * i as f64;
        let fit: Vec<f64> = (0..d).chain(total - d..total).map(node).collect();
        let lagrange = |x: f64, j: usize| -> f64 {
            fit.iter()
                .enumerate()
                .filter(|&(k, _)| k != j)
                .map(|(_, &f)| (x - f) / (fit[j] - f))
                .product()
        };
        let boundary =
            Array2::from_shape_fn((n_additional_pts, 2 * d), |(i, j)| lagrange(node(d + i), j));
        Self {
            d,
            n_additional_pts,
            boundary: Boundary::Legendre(boundary),
            uploaded: Arc::default(),
        }
    }

    /// 2.0.0's `FCGram(d, n_additional_pts)` with its precomputed matrices, vendored for
    /// d = 2–8 and 50 points (c = 25). An odd `n_additional_pts` is rounded down, as 2.0.0's
    /// (which warns).
    ///
    /// # Panics
    /// If no matrices are vendored for (d, ⌊n_additional_pts / 2⌋) (2.0.0's
    /// `FileNotFoundError`).
    pub fn gram(d: usize, n_additional_pts: usize) -> Self {
        let c = n_additional_pts / 2;
        assert!(
            (2..=8).contains(&d) && c == GRAM_C,
            "FourierContinuation::gram: no FC-Gram matrices for d = {d}, c = {c} \
             (vendored: d = 2–8, c = {GRAM_C}); use gram_from_matrices"
        );
        let mut npz =
            NpzReader::new(Cursor::new(GRAM_MATRICES[d - 2])).expect("vendored FC-Gram matrices");
        let mut read = |name: &str| -> Array2<f64> {
            npz.by_name(name)
                .unwrap_or_else(|e| panic!("vendored FC-Gram matrix {name}: {e}"))
        };
        let ar_qr = read("ArQr.npy");
        let al_ql = read("AlQl.npy");
        Self::gram_from_matrices(d, n_additional_pts, ar_qr, al_ql)
    }

    /// FC-Gram from given matrices (2.0.0's `FCGram` with `matrices_path`): `ar_qr` maps the
    /// last d values to the right continuation, `al_ql` the first d values to the left one,
    /// each `[rows, d]` of which the first c = ⌊n_additional_pts / 2⌋ rows are used. An odd
    /// `n_additional_pts` is rounded down, as 2.0.0's.
    ///
    /// # Panics
    /// If `d` is 0, the rounded `n_additional_pts` below 2, or a matrix has not d columns or
    /// fewer than c rows.
    pub fn gram_from_matrices(
        d: usize,
        n_additional_pts: usize,
        ar_qr: Array2<f64>,
        al_ql: Array2<f64>,
    ) -> Self {
        let n_additional_pts = n_additional_pts - n_additional_pts % 2;
        let c = n_additional_pts / 2;
        assert!(d > 0, "FourierContinuation::gram: d = 0");
        assert!(
            c > 0,
            "FourierContinuation::gram: {n_additional_pts} additional points, below 2"
        );
        for (name, m) in [("ArQr", &ar_qr), ("AlQl", &al_ql)] {
            assert!(
                m.ncols() == d && m.nrows() >= c,
                "FourierContinuation::gram: {name} is {:?}, needs {d} columns and {c} rows",
                m.dim()
            );
        }
        Self {
            d,
            n_additional_pts,
            boundary: Boundary::Gram {
                ar_qr: ar_qr.slice_move(s![..c, ..]),
                al_ql: al_ql.slice_move(s![..c, ..]),
            },
            uploaded: Arc::default(),
        }
    }

    /// The points added along an extended axis (for `gram`, after rounding down).
    pub fn n_additional_pts(&self) -> usize {
        self.n_additional_pts
    }

    /// The extension along an axis of `n` points, `[n + n_additional_pts, n]`: the identity
    /// in rows c..c + n, the continuations in the first and last c rows, from the first and
    /// last d columns. Assembled with 2.0.0's slice assignments in its order, so where the
    /// two ends' columns overlap (n < 2d) the later one wins, as there.
    ///
    /// # Panics
    /// If `n < d`.
    pub fn extension_matrix(&self, n: usize) -> Array2<f64> {
        let (d, c) = (self.d, self.n_additional_pts / 2);
        assert!(
            n >= d,
            "FourierContinuation: an axis of {n} points, below d = {d}"
        );
        let rows = n + self.n_additional_pts;
        let mut m = Array2::zeros((rows, n));
        for i in 0..n {
            m[[c + i, i]] = 1.0;
        }
        match &self.boundary {
            Boundary::Legendre(b) => {
                let k = b.nrows();
                m.slice_mut(s![..c, ..d]).assign(&b.slice(s![k - c.., d..]));
                m.slice_mut(s![..c, n - d..])
                    .assign(&b.slice(s![k - c.., ..d]));
                m.slice_mut(s![rows - c.., ..d])
                    .assign(&b.slice(s![..c, d..]));
                m.slice_mut(s![rows - c.., n - d..])
                    .assign(&b.slice(s![..c, ..d]));
            }
            Boundary::Gram { ar_qr, al_ql } => {
                m.slice_mut(s![..c, ..d]).assign(al_ql);
                m.slice_mut(s![rows - c.., n - d..]).assign(ar_qr);
            }
        }
        m
    }

    /// `x` extended along each of `dims` in turn (2.0.0's `extend` with a tuple `dim`; its
    /// integer form, the last k axes, is `dims = [R − k, …, R − 1]`): `x` of any shape
    /// `[n_0, …, n_{R−1}]` gives the same shape with each listed `n_a` replaced by
    /// `n_a + n_additional_pts`. Differentiable in `x`.
    ///
    /// # Panics
    /// If a dim is not below `R`, or an axis has fewer than d points.
    pub fn extend<const R: usize>(&self, x: Tensor<R>, dims: &[usize]) -> Tensor<R> {
        dims.iter().fold(x, |x, &dim| {
            assert!(
                dim < R,
                "FourierContinuation::extend: dim {dim} of rank {R}"
            );
            let (n, device) = (x.dims()[dim], x.device());
            contract_axis(x, dim, &self.uploaded_matrix(n, &device))
        })
    }

    /// The transposed extension matrix for an axis of `n` points on `device`, `[n, n +
    /// n_additional_pts]`, uploaded on its first use.
    fn uploaded_matrix(&self, n: usize, device: &Device) -> Tensor<2> {
        let mut uploaded = self
            .uploaded
            .lock()
            .expect("extension matrix cache poisoned");
        if let Some((_, m_t)) = uploaded
            .iter()
            .find(|(len, m_t)| *len == n && m_t.device() == *device)
        {
            return m_t.clone();
        }
        let m_t = upload_transposed(&self.extension_matrix(n), device);
        uploaded.push((n, m_t.clone()));
        m_t
    }

    /// `x` with the c = ⌊n_additional_pts / 2⌋ points at each end of each of `dims` removed
    /// (2.0.0's `restrict`): `[n_0, …, n_{R−1}]` gives each listed `n_a` replaced by
    /// `n_a − 2c`; the inverse of [`extend`](Self::extend) for an even
    /// `n_additional_pts`.
    ///
    /// # Panics
    /// If a dim is not below `R`, or an axis has no more than 2c points.
    pub fn restrict<const R: usize>(&self, x: Tensor<R>, dims: &[usize]) -> Tensor<R> {
        let c = self.n_additional_pts / 2;
        dims.iter().fold(x, |x, &dim| {
            assert!(
                dim < R,
                "FourierContinuation::restrict: dim {dim} of rank {R}"
            );
            let n = x.dims()[dim];
            assert!(
                n > 2 * c,
                "FourierContinuation::restrict: an axis of {n} points, not above 2c = {}",
                2 * c
            );
            x.narrow(dim, c, n - 2 * c)
        })
    }
}

/// `m`'s transpose `[cols, rows]` on `device`, for [`contract_axis`].
pub(crate) fn upload_transposed(m: &Array2<f64>, device: &Device) -> Tensor<2> {
    let (rows, cols) = m.dim();
    Tensor::from_data(
        TensorData::new(m.t().iter().copied().collect(), [cols, rows]),
        device,
    )
}

/// `u` with axis `dim` (n points) mapped by the matrix M whose transpose is `m_t` (`[n, m]`):
/// `out[.., i, ..] = Σⱼ M[i, j] u[.., j, ..]`, the axis then of m points. A contraction over
/// the last axis after moving `dim` there, and back.
pub(crate) fn contract_axis<const R: usize>(
    u: Tensor<R>,
    dim: usize,
    m_t: &Tensor<2>,
) -> Tensor<R> {
    let [n, m] = m_t.dims();
    let moved = u.swap_dims(dim, R - 1);
    let mut shape = moved.dims();
    shape[R - 1] = m;
    let rows: Tensor<2> = moved.reshape([-1, n as i32]);
    rows.matmul(m_t.clone())
        .reshape(shape)
        .swap_dims(dim, R - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;

    /// The polynomial of degree 2d − 1 through the values at the fitting nodes is reproduced
    /// at the continuation nodes.
    #[test]
    fn legendre_reproduces_a_polynomial() {
        for (d, n_add) in [(2, 10), (5, 50), (3, 21)] {
            let fc = FourierContinuation::legendre(d, n_add);
            let Boundary::Legendre(b) = &fc.boundary else {
                unreachable!()
            };
            let total = 2 * d + n_add;
            let node = |i: usize| -1.0 + 2.0 * i as f64 / (total - 1) as f64;
            let p = |x: f64| {
                (0..2 * d)
                    .map(|k| (k as f64 + 1.0) * x.powi(k as i32))
                    .sum::<f64>()
            };
            let ends: Vec<f64> = (0..d).chain(total - d..total).map(|i| p(node(i))).collect();
            for i in 0..n_add {
                let got: f64 = (0..2 * d).map(|j| b[[i, j]] * ends[j]).sum();
                let want = p(node(d + i));
                assert!(
                    (got - want).abs() <= 1e-10 * want.abs().max(1.0),
                    "d = {d}, node {i}: {got} against {want}"
                );
            }
        }
    }

    fn sample<const R: usize>(shape: [usize; R], device: &Device) -> Tensor<R> {
        let len: usize = shape.iter().product();
        let values: Vec<f32> = (0..len)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
            .collect();
        Tensor::from_data(TensorData::new(values, shape), device)
    }

    /// The identity block makes `restrict ∘ extend` exact, along any axes.
    #[test]
    fn restrict_undoes_extend_bit_for_bit() {
        let device = Device::default();
        let x = sample([12, 3, 9, 2], &device);
        for fc in [
            FourierContinuation::legendre(4, 20),
            FourierContinuation::gram(5, 50),
        ] {
            let e = fc.extend(x.clone(), &[0, 2]);
            assert_eq!(
                e.dims(),
                [12 + fc.n_additional_pts, 3, 9 + fc.n_additional_pts, 2]
            );
            let back = fc.restrict(e, &[0, 2]);
            assert_eq!(back.into_data(), x.clone().into_data());
        }
    }

    #[test]
    fn vendored_gram_matrices_load() {
        for d in 2..=8 {
            let Boundary::Gram { ar_qr, al_ql } = FourierContinuation::gram(d, 50).boundary else {
                unreachable!()
            };
            assert_eq!(al_ql.dim(), (GRAM_C, d));
            assert_eq!(ar_qr.dim(), (GRAM_C, d));
        }
        // An odd count is rounded down, as 2.0.0's.
        assert_eq!(FourierContinuation::gram(3, 51).n_additional_pts, 50);
    }

    /// The gradient of Σ extend(x) is each column's sum of the extension matrix.
    #[test]
    fn extend_is_differentiable() {
        let device = Device::default().autodiff();
        let fc = FourierContinuation::legendre(3, 10);
        let x = Tensor::<2>::ones([1, 8], &device).require_grad();
        let grads = fc.extend(x.clone(), &[1]).sum().backward();
        let got = x
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let m = fc.extension_matrix(8);
        for (j, g) in got.iter().enumerate() {
            let want = m.column(j).sum() as f32;
            assert!(
                (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                "{j}: {g} against {want}"
            );
        }
    }

    /// FC-Gram's left continuation reads only the first d values and its right one only the
    /// last d (a swap of `ArQr` and `AlQl` would mirror them), each its matrix's first c rows.
    #[test]
    fn gram_ends_read_their_own_values() {
        let (d, c, n) = (3, 2, 9);
        let ar_qr = Array2::from_shape_fn((4, d), |(i, j)| (10 * i + j + 1) as f64);
        let al_ql = ar_qr.mapv(|v| -v);
        let fc =
            FourierContinuation::gram_from_matrices(d, 2 * c + 1, ar_qr.clone(), al_ql.clone());
        let m = fc.extension_matrix(n);
        assert_eq!(m.dim(), (n + 2 * c, n));
        assert_eq!(m.slice(s![..c, ..d]), al_ql.slice(s![..c, ..]));
        assert_eq!(m.slice(s![n + c.., n - d..]), ar_qr.slice(s![..c, ..]));
        assert!(m.slice(s![..c, d..]).iter().all(|&v| v == 0.0));
        assert!(m.slice(s![n + c.., ..n - d]).iter().all(|&v| v == 0.0));
    }

    /// `extend` uploads each axis length's matrix once, and clones share the uploads.
    #[test]
    fn extension_matrices_are_uploaded_once() {
        let device = Device::default();
        let fc = FourierContinuation::legendre(3, 10);
        let copy = fc.clone();
        let x = sample([2, 12, 9], &device);
        let first = fc.extend(x.clone(), &[1, 2]);
        let again = copy.extend(x, &[1, 2]);
        assert_eq!(first.into_data(), again.into_data());
        let lengths: Vec<usize> = fc
            .uploaded
            .lock()
            .unwrap()
            .iter()
            .map(|(n, _)| *n)
            .collect();
        assert_eq!(lengths, [12, 9]);
    }

    #[test]
    #[should_panic(expected = "no FC-Gram matrices for d = 9")]
    fn gram_without_matrices_panics() {
        FourierContinuation::gram(9, 50);
    }

    #[test]
    #[should_panic(expected = "no FC-Gram matrices for d = 5, c = 20")]
    fn gram_with_other_points_panics() {
        FourierContinuation::gram(5, 40);
    }

    #[test]
    #[should_panic(expected = "below 2")]
    fn one_additional_point_panics() {
        FourierContinuation::legendre(3, 1);
    }

    #[test]
    #[should_panic(expected = "below d = 5")]
    fn short_axis_panics() {
        FourierContinuation::legendre(5, 10).extension_matrix(4);
    }
}
