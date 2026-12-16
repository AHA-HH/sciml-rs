//! Clenshaw–Curtis weights in closed form and the relative Clenshaw–Curtis L² error
//! (CONVENTIONS §12, design §3.4).
//!
//! The weights follow Trefethen's `clencurt` (*Spectral Methods in MATLAB*, ch. 12), so
//! this module needs only ndarray and is built without the `datagen` feature: evaluation
//! on the Chebyshev grid needs no RLST, BLAS or FFTW (design §12, decision 15). They agree
//! with the RLST-backed `quadrature::clenshaw_curtis` test oracle (feature `datagen`) to
//! round-off.

use ndarray::{Array1, ArrayView, ArrayView1, ArrayView2, Dimension, Zip};
use std::f64::consts::PI;

use super::check_n;
use super::tensor::{as_matrix, check_per_axis, kron, rank2};

/// Clenshaw–Curtis weights w, shape `[n]`, on the ascending CGL nodes (CONVENTIONS §12),
/// in closed form (Trefethen, *Spectral Methods in MATLAB*, ch. 12, `clencurt`):
/// Σ_j w_j f(x_j) approximates ∫_{−1}^{1} f(x) dx, exactly for polynomials of degree
/// ≤ n − 1 (design §3.4). The weights are positive, symmetric and sum to 2.
///
/// With N = n − 1 and θ_j = πj/N, the end weights are w_0 = w_N = 1/(N² − 1) for even N
/// and 1/N² for odd N, and for 0 < j < N
///
/// w_j = (2/N) (1 − Σ_{k=1}^{⌊(N−1)/2⌋} 2 cos(2kθ_j)/(4k² − 1) − [N even] cos(Nθ_j)/(N² − 1)).
///
/// Trefethen's nodes are descending; the weights are symmetric, so the same array serves
/// the ascending nodes. Only j ≤ N/2 is computed and mirrored, so w_j = w_{N−j} exactly.
/// O(n²). Agrees with the `clenshaw_curtis` test oracle (feature `datagen`) to round-off.
///
/// # Panics
/// If `n < 2`.
pub fn clencurt(n: usize) -> Array1<f64> {
    check_n("clencurt", n);
    let nn = n - 1;
    let nf = nn as f64;
    let mut w = Array1::zeros(n);
    let end = if nn.is_multiple_of(2) {
        1.0 / (nf * nf - 1.0)
    } else {
        1.0 / (nf * nf)
    };
    w[0] = end;
    w[nn] = end;
    for j in 1..=nn / 2 {
        let theta = PI * j as f64 / nf;
        let mut v = 1.0;
        for k in 1..=(nn - 1) / 2 {
            let k2 = (k * k) as f64;
            v -= 2.0 * (2.0 * k as f64 * theta).cos() / (4.0 * k2 - 1.0);
        }
        if nn.is_multiple_of(2) {
            // cos(Nθ_j) = cos(πj) = (−1)^j.
            let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
            v -= sign / (nf * nf - 1.0);
        }
        w[j] = 2.0 * v / nf;
        w[nn - j] = w[j];
    }
    w
}

/// Squared Clenshaw–Curtis L² norm of `v: [n_0, …, n_{r−1}]`, a field of any rank on the
/// CGL tensor grid (CONVENTIONS §12, design §3.4): Σ w0_i · w1_j · … · v[i, j, …]², with
/// `ws[a]: [n_a]` the weights along axis a, e.g. [`clencurt`]. `v` is stored 'ij' ('ijk')
/// (`v[i, j] = v(x_i, y_j)`). Rank 2 is the 2D sum itself (3D D1, D2); otherwise `v` is read
/// as `[n_0, rest]` with w0 and the Kronecker product of the other weights. Unscaled:
/// entries beyond about 1e154 in magnitude overflow when squared, and below about 1e-154
/// underflow.
///
/// # Panics
/// If `ws.len()` is not the rank of `v` (at least 1), or `ws[a]` has not `n_a` entries.
pub fn cc_norm_sq<D: Dimension>(v: ArrayView<f64, D>, ws: &[ArrayView1<f64>]) -> f64 {
    check_per_axis(
        "cc_norm_sq",
        ("weight vector", "ws", "entries"),
        v.shape(),
        ws.iter().map(|w| w.len()),
    );
    if let [wx, wy] = ws {
        return norm_sq_2d(rank2(v), *wx, *wy);
    }
    let w_rest = kron(&ws[1..]);
    norm_sq_2d(as_matrix(v).view(), ws[0], w_rest.view())
}

/// The 2D kernel of [`cc_norm_sq`]: Σ_{i,j} wx_i · wy_j · v[i, j]² for `v: [n_x, n_y]`.
fn norm_sq_2d(v: ArrayView2<f64>, wx: ArrayView1<f64>, wy: ArrayView1<f64>) -> f64 {
    // The callers check the shapes per axis; `[n_0, rest]` matches by construction.
    debug_assert_eq!(
        (wx.len(), wy.len()),
        v.dim(),
        "norm_sq_2d: weights per axis"
    );
    let mut sum = 0.0;
    Zip::indexed(v).for_each(|(i, j), &x| sum += wx[i] * wy[j] * x * x);
    sum
}

/// Relative Clenshaw–Curtis L² error ‖a − b‖ / ‖b‖ on the CGL tensor grid, `b` the
/// reference (CONVENTIONS §12, design §3.4), for fields `a`, `b: [n_0, …, n_{r−1}]` of any
/// rank: the norm of [`cc_norm_sq`] with [`clencurt`] weights on every axis. In 2D,
///
/// ‖v‖² ≈ Σ_{i,j} wx_i · wy_j · v[i, j]², with wx = [`clencurt`]`(n_x)`, wy = [`clencurt`]`(n_y)`.
///
/// Before squaring, a − b is divided by max |a − b| and b by max |b|, so fields far from
/// unit size (below about 1e-154 or above about 1e154) neither underflow nor overflow, even
/// when `a` and `b` differ greatly in magnitude. Returns NaN or infinity when ‖b‖ = 0.
/// Builds the weights on every call; a caller that already holds them uses
/// [`cc_rel_l2_error_weighted`].
///
/// # Panics
/// If `a` and `b` differ in shape, have rank 0, or an axis has fewer than 2 nodes.
pub fn cc_rel_l2_error<D: Dimension>(a: ArrayView<f64, D>, b: ArrayView<f64, D>) -> f64 {
    assert_eq!(a.shape(), b.shape(), "cc_rel_l2_error: shapes differ");
    for &n in b.shape() {
        check_n("cc_rel_l2_error", n);
    }
    let w: Vec<_> = b.shape().iter().map(|&n| clencurt(n)).collect();
    let ws: Vec<_> = w.iter().map(|w| w.view()).collect();
    cc_rel_l2_error_weighted(a, b, &ws)
}

/// [`cc_rel_l2_error`] with the weights given, `ws[a]: [n_a]` along axis a, e.g.
/// [`clencurt`]: with `clencurt` weights the two agree exactly. Rank 2 is the 2D kernel
/// itself (3D D1, D2); otherwise that kernel on `a` and `b` read as `[n_0, rest]`, with w0
/// and the Kronecker product of the other weights.
///
/// # Panics
/// If `a` and `b` differ in shape, `ws.len()` is not their rank (at least 1), or `ws[a]`
/// has not `n_a` entries.
pub fn cc_rel_l2_error_weighted<D: Dimension>(
    a: ArrayView<f64, D>,
    b: ArrayView<f64, D>,
    ws: &[ArrayView1<f64>],
) -> f64 {
    assert_eq!(
        a.shape(),
        b.shape(),
        "cc_rel_l2_error_weighted: shapes differ"
    );
    check_per_axis(
        "cc_rel_l2_error_weighted",
        ("weight vector", "ws", "entries"),
        b.shape(),
        ws.iter().map(|w| w.len()),
    );
    if let [wx, wy] = ws {
        return rel_l2_weighted_2d(rank2(a), rank2(b), *wx, *wy);
    }
    let w_rest = kron(&ws[1..]);
    rel_l2_weighted_2d(
        as_matrix(a).view(),
        as_matrix(b).view(),
        ws[0],
        w_rest.view(),
    )
}

/// The 2D kernel of [`cc_rel_l2_error_weighted`], `a`, `b: [n_x, n_y]`: the squared norms
/// are [`norm_sq_2d`] of the scaled a − b and b.
fn rel_l2_weighted_2d(
    a: ArrayView2<f64>,
    b: ArrayView2<f64>,
    wx: ArrayView1<f64>,
    wy: ArrayView1<f64>,
) -> f64 {
    debug_assert_eq!(a.dim(), b.dim(), "rel_l2_weighted_2d: shapes differ");
    // ‖a − b‖ / ‖b‖ = (sd / sb) · ‖(a − b)/sd‖ / ‖b/sb‖, with each scaled norm of unit
    // size. Dividing (not multiplying by 1/s) keeps a subnormal s finite. A scale of 0 or
    // infinity is replaced by 1, so ‖b‖ = 0 still gives NaN or infinity.
    let (mut sd, mut sb) = (0.0_f64, 0.0_f64);
    Zip::from(a).and(b).for_each(|&ai, &bi| {
        sd = sd.max((ai - bi).abs());
        sb = sb.max(bi.abs());
    });
    let unit = |s: f64| if s > 0.0 && s.is_finite() { s } else { 1.0 };
    let (sd, sb) = (unit(sd), unit(sb));
    let num = norm_sq_2d(((&a - &b) / sd).view(), wx, wy);
    let den = norm_sq_2d(b.mapv(|bi| bi / sb).view(), wx, wy);
    (sd / sb) * (num / den).sqrt()
}

#[cfg(test)]
mod tests {
    use super::super::nodes;
    use super::*;
    use ndarray::{Array2, Array3, s};

    fn sample(nx: usize, ny: usize, f: impl Fn(f64, f64) -> f64) -> Array2<f64> {
        let (x, y) = (nodes(nx), nodes(ny));
        Array2::from_shape_fn((nx, ny), |(i, j)| f(x[i], y[j]))
    }

    #[test]
    fn clencurt_integrates_polynomials() {
        for n in [2, 3, 9, 33, 65] {
            let x = nodes(n);
            let w = clencurt(n);
            for k in 0..n {
                let quad: f64 = (0..n).map(|j| w[j] * x[j].powi(k as i32)).sum();
                let exact = if k.is_multiple_of(2) {
                    2.0 / (k as f64 + 1.0)
                } else {
                    0.0
                };
                assert!(
                    (quad - exact).abs() <= 1e-14,
                    "n={n} k={k}: {quad} vs {exact}"
                );
            }
        }
    }

    #[test]
    fn clencurt_is_symmetric_and_sums_to_two() {
        for n in [2, 3, 4, 9, 33, 65, 129, 257] {
            let w = clencurt(n);
            for j in 0..n {
                assert!(w[j] > 0.0, "n={n} j={j}: {}", w[j]);
                assert_eq!(w[j], w[n - 1 - j], "n={n} j={j}");
            }
            let sum = w.sum();
            assert!((sum - 2.0).abs() <= 1e-14, "n={n}: {sum}");
        }
        assert_eq!(clencurt(2).to_vec(), [1.0, 1.0]);
        // n = 3 is Simpson's rule.
        let w = clencurt(3);
        for (v, e) in w.iter().zip([1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0]) {
            assert!((v - e).abs() <= 1e-15, "{w}");
        }
    }

    #[test]
    fn cc_rel_l2_error_known_pair() {
        // Non-square, so an axis swap would change the weights.
        let b = sample(17, 33, |x, y| x.exp() * (2.0 * y).cos() + 0.5);
        for eps in [1e-3, 0.25, -0.5] {
            let a = (1.0 + eps) * &b;
            let err = cc_rel_l2_error(a.view(), b.view());
            // Absolute: a − b = ε b carries round-off of order 1e-16 in b, not in ε.
            assert!((err - eps.abs()).abs() <= 1e-14, "eps={eps}: {err}");
        }
        assert_eq!(cc_rel_l2_error(b.view(), b.view()), 0.0);
    }

    #[test]
    fn cc_rel_l2_error_accepts_strided_views() {
        let b = sample(9, 17, |x, y| x.exp() * (2.0 * y).cos() + 0.5);
        let a = 1.25 * &b;
        let expected = cc_rel_l2_error(a.view(), b.view());
        // Every other row of a larger array, offset by one column: a strided view.
        let embed = |v: &Array2<f64>| {
            let mut big = Array2::<f64>::zeros((2 * 9, 17 + 3));
            big.slice_mut(s![..;2, 1..=17]).assign(v);
            big
        };
        let (big_a, big_b) = (embed(&a), embed(&b));
        let (va, vb) = (big_a.slice(s![..;2, 1..=17]), big_b.slice(s![..;2, 1..=17]));
        let err = cc_rel_l2_error(va, vb);
        assert!((err - expected).abs() <= 1e-15, "{err} vs {expected}");
        // A transposed view swaps the axes and their weights; the error is unchanged.
        let err = cc_rel_l2_error(a.t(), b.t());
        assert!((err - expected).abs() <= 1e-14, "{err} vs {expected}");
    }

    #[test]
    fn cc_rel_l2_error_extreme_magnitudes() {
        // Squaring unscaled values would underflow (1e-170) or overflow (1e170) to 0/0 or
        // ∞/∞, both NaN.
        let b = sample(9, 5, |x, y| x.exp() * (2.0 * y).cos() + 0.5);
        for scale in [1e-170, 1e170] {
            let bs = scale * &b;
            let a = 1.25 * &bs;
            let err = cc_rel_l2_error(a.view(), bs.view());
            assert!((err - 0.25).abs() <= 1e-14, "scale={scale}: {err}");
        }
        // a far larger than b: with max |b| as the only scale, (a − b)/s ≈ 1e200 would
        // overflow when squared and give infinity instead of about 1e200.
        for (sa, sb) in [(1e200, 1.0), (1.0, 1e-200)] {
            let (a, bs) = (sa * &b, sb * &b);
            let err = cc_rel_l2_error(a.view(), bs.view());
            let expected = sa / sb - 1.0;
            assert!(
                (err - expected).abs() <= 1e-14 * expected,
                "sa={sa} sb={sb}: {err}"
            );
        }
        let z = Array2::<f64>::zeros((3, 3));
        assert!(cc_rel_l2_error(z.view(), z.view()).is_nan());
        let one = Array2::from_elem((3, 3), 1.0);
        assert_eq!(cc_rel_l2_error(one.view(), z.view()), f64::INFINITY);
    }

    #[test]
    fn cc_norm_sq_matches_cc_rel_l2_error() {
        let b = sample(17, 33, |x, y| x.exp() * (2.0 * y).cos() + 0.5);
        let a = sample(17, 33, |x, y| x.exp() * (2.0 * y).cos() + 0.5 + 0.1 * x * y);
        let (wx, wy) = (clencurt(17), clencurt(33));
        let from_norms = (cc_norm_sq((&a - &b).view(), &[wx.view(), wy.view()])
            / cc_norm_sq(b.view(), &[wx.view(), wy.view()]))
        .sqrt();
        let err = cc_rel_l2_error(a.view(), b.view());
        assert!(
            (from_norms - err).abs() <= 1e-14 * err,
            "{from_norms} vs {err}"
        );
        assert_eq!(
            cc_rel_l2_error_weighted(a.view(), b.view(), &[wx.view(), wy.view()]),
            err
        );
        // ∫∫ 1 dA = 4, and ∫∫ x² y⁴ dA = (2/3)(2/5), both exact at these n
        let one = Array2::from_elem((17, 33), 1.0);
        assert!((cc_norm_sq(one.view(), &[wx.view(), wy.view()]) - 4.0).abs() <= 1e-14);
        let p = sample(17, 33, |x, y| x * y * y);
        let exact = 4.0 / 15.0;
        assert!((cc_norm_sq(p.view(), &[wx.view(), wy.view()]) - exact).abs() <= 1e-14);
    }

    fn sample3(dim: (usize, usize, usize), f: impl Fn(f64, f64, f64) -> f64) -> Array3<f64> {
        let (x, y, z) = (nodes(dim.0), nodes(dim.1), nodes(dim.2));
        Array3::from_shape_fn(dim, |(i, j, k)| f(x[i], y[j], z[k]))
    }

    // ∫ 1 dV = 8 and ∫ x² y⁴ z² dV = (2/3)(2/5)(2/3), exact at these n (CONVENTIONS §12).
    #[test]
    fn cc_norm_sq_nd_integrates_3d_polynomials() {
        let dim = (5, 9, 7);
        let w = [clencurt(dim.0), clencurt(dim.1), clencurt(dim.2)];
        let ws = [w[0].view(), w[1].view(), w[2].view()];
        let one = Array3::from_elem(dim, 1.0);
        assert!((cc_norm_sq(one.view(), &ws) - 8.0).abs() <= 1e-14);
        let p = sample3(dim, |x, y, z| x * y * y * z);
        let exact = (2.0 / 3.0) * (2.0 / 5.0) * (2.0 / 3.0);
        let got = cc_norm_sq(p.view(), &ws);
        assert!((got - exact).abs() <= 1e-14, "{got} vs {exact}");
        // rank 1: Σ w x² = ∫ x² = 2/3
        let x = nodes(5);
        let got = cc_norm_sq(x.view(), &ws[..1]);
        assert!((got - 2.0 / 3.0).abs() <= 1e-15, "{got}");
    }

    #[test]
    fn cc_rel_l2_error_nd_known_pair_3d() {
        let b = sample3((9, 17, 5), |x, y, z| x.exp() * (2.0 * y).cos() + z + 0.5);
        for eps in [1e-3, 0.25, -0.5] {
            let a = (1.0 + eps) * &b;
            let err = cc_rel_l2_error(a.view(), b.view());
            assert!((err - eps.abs()).abs() <= 1e-14, "eps={eps}: {err}");
        }
        assert_eq!(cc_rel_l2_error(b.view(), b.view()), 0.0);
        // Scaled as the 2D function: no underflow or overflow at extreme magnitudes.
        for scale in [1e-170, 1e170] {
            let bs = scale * &b;
            let err = cc_rel_l2_error((1.25 * &bs).view(), bs.view());
            assert!((err - 0.25).abs() <= 1e-14, "scale={scale}: {err}");
        }
    }

    // Weights follow the axes: a permuted view gives the same error.
    #[test]
    fn cc_rel_l2_error_nd_follows_permuted_axes() {
        let b = sample3((9, 17, 5), |x, y, z| (x + 2.0 * y).sin() + z * z);
        let a = sample3((9, 17, 5), |x, y, z| {
            (x + 2.0 * y).sin() + z * z + 0.1 * x * y
        });
        let expected = cc_rel_l2_error(a.view(), b.view());
        let err = cc_rel_l2_error(
            a.view().permuted_axes([2, 0, 1]),
            b.view().permuted_axes([2, 0, 1]),
        );
        assert!(
            (err - expected).abs() <= 1e-14 * expected,
            "{err} vs {expected}"
        );
        // and the weighted form with clencurt weights equals the unweighted one
        let w = [clencurt(9), clencurt(17), clencurt(5)];
        let ws = [w[0].view(), w[1].view(), w[2].view()];
        assert_eq!(cc_rel_l2_error_weighted(a.view(), b.view(), &ws), expected);
    }

    /// The D2 oracle (3D CL3.6b): the 2D `cc_norm_sq` as it was at e7735b6, before the
    /// rank-generic function took its name. Do not edit.
    fn cc_norm_sq_frozen(v: ArrayView2<f64>, wx: ArrayView1<f64>, wy: ArrayView1<f64>) -> f64 {
        assert_eq!(wx.len(), v.nrows(), "cc_norm_sq: wx must have n_x entries");
        assert_eq!(wy.len(), v.ncols(), "cc_norm_sq: wy must have n_y entries");
        let mut sum = 0.0;
        Zip::indexed(v).for_each(|(i, j), &x| sum += wx[i] * wy[j] * x * x);
        sum
    }

    /// The D2 oracle's `cc_rel_l2_error` (e7735b6). Do not edit.
    fn cc_rel_l2_error_frozen(a: ArrayView2<f64>, b: ArrayView2<f64>) -> f64 {
        assert_eq!(a.dim(), b.dim(), "cc_rel_l2_error: shapes differ");
        let (nx, ny) = b.dim();
        check_n("cc_rel_l2_error", nx);
        check_n("cc_rel_l2_error", ny);
        cc_rel_l2_error_weighted_frozen(a, b, clencurt(nx).view(), clencurt(ny).view())
    }

    /// The D2 oracle's `cc_rel_l2_error_weighted` (e7735b6). Do not edit.
    fn cc_rel_l2_error_weighted_frozen(
        a: ArrayView2<f64>,
        b: ArrayView2<f64>,
        wx: ArrayView1<f64>,
        wy: ArrayView1<f64>,
    ) -> f64 {
        assert_eq!(a.dim(), b.dim(), "cc_rel_l2_error_weighted: shapes differ");
        // ‖a − b‖ / ‖b‖ = (sd / sb) · ‖(a − b)/sd‖ / ‖b/sb‖, with each scaled norm of unit
        // size. Dividing (not multiplying by 1/s) keeps a subnormal s finite. A scale of 0 or
        // infinity is replaced by 1, so ‖b‖ = 0 still gives NaN or infinity.
        let (mut sd, mut sb) = (0.0_f64, 0.0_f64);
        Zip::from(a).and(b).for_each(|&ai, &bi| {
            sd = sd.max((ai - bi).abs());
            sb = sb.max(bi.abs());
        });
        let unit = |s: f64| if s > 0.0 && s.is_finite() { s } else { 1.0 };
        let (sd, sb) = (unit(sd), unit(sb));
        let num = cc_norm_sq_frozen(((&a - &b) / sd).view(), wx, wy);
        let den = cc_norm_sq_frozen(b.mapv(|bi| bi / sb).view(), wx, wy);
        (sd / sb) * (num / den).sqrt()
    }

    // D2: rank 2 reaches the 2D kernels, so the outputs are bit for bit the old ones (the
    // frozen 2D bodies above), for a contiguous grid and a transposed view alike, and at
    // the extreme magnitudes the scaling guards.
    #[test]
    fn rank_two_is_bit_identical_to_2d() {
        let b = sample(17, 33, |x, y| x.exp() * (2.0 * y).cos() + 0.5);
        let a = sample(17, 33, |x, y| x.exp() * (2.0 * y).cos() + 0.5 + 0.1 * x * y);
        for scale in [1.0, 1e-170, 1e170] {
            let (a, b) = (scale * &a, scale * &b);
            for (a, b) in [(a.view(), b.view()), (a.t(), b.t())] {
                let (wx, wy) = (clencurt(a.nrows()), clencurt(a.ncols()));
                let ws = [wx.view(), wy.view()];
                let pairs = [
                    (
                        cc_norm_sq(b, &ws),
                        cc_norm_sq_frozen(b, wx.view(), wy.view()),
                    ),
                    (cc_rel_l2_error(a, b), cc_rel_l2_error_frozen(a, b)),
                    (
                        cc_rel_l2_error_weighted(a, b, &ws),
                        cc_rel_l2_error_weighted_frozen(a, b, wx.view(), wy.view()),
                    ),
                ];
                for (new, old) in pairs {
                    assert_eq!(new.to_bits(), old.to_bits(), "{new:e} vs {old:e}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "cc_norm_sq: one weight vector per axis")]
    fn cc_norm_sq_nd_panics_on_weight_count() {
        let w = clencurt(3);
        cc_norm_sq(Array3::zeros((3, 3, 3)).view(), &[w.view(), w.view()]);
    }

    #[test]
    #[should_panic(expected = "cc_norm_sq: ws[1] must have 4 entries")]
    fn cc_norm_sq_nd_panics_on_weight_length() {
        let w = clencurt(3);
        cc_norm_sq(
            Array3::zeros((3, 4, 3)).view(),
            &[w.view(), w.view(), w.view()],
        );
    }

    #[test]
    #[should_panic(expected = "cc_rel_l2_error: shapes differ")]
    fn cc_rel_l2_error_nd_panics_on_shape_mismatch() {
        cc_rel_l2_error(
            Array3::zeros((3, 3, 3)).view(),
            Array3::zeros((3, 3, 4)).view(),
        );
    }

    #[test]
    #[should_panic(expected = "cc_rel_l2_error: n must be >= 2")]
    fn cc_rel_l2_error_nd_panics_for_n_below_2() {
        let v = Array3::zeros((3, 1, 3));
        cc_rel_l2_error(v.view(), v.view());
    }

    #[test]
    #[should_panic(expected = "cc_norm_sq: ws[1] must have 4 entries")]
    fn cc_norm_sq_panics_on_weight_length() {
        let (v, w) = (Array2::zeros((3, 4)), clencurt(3));
        cc_norm_sq(v.view(), &[w.view(), w.view()]);
    }

    #[test]
    #[should_panic(expected = "clencurt: n must be >= 2")]
    fn clencurt_panics_below_two() {
        clencurt(1);
    }

    #[test]
    #[should_panic(expected = "cc_rel_l2_error: shapes differ")]
    fn cc_rel_l2_error_panics_on_shape_mismatch() {
        cc_rel_l2_error(Array2::zeros((3, 3)).view(), Array2::zeros((3, 4)).view());
    }

    #[test]
    #[should_panic(expected = "cc_rel_l2_error: n must be >= 2")]
    fn cc_rel_l2_error_panics_for_n_below_2() {
        let v = Array2::zeros((1, 3));
        cc_rel_l2_error(v.view(), v.view());
    }

    #[test]
    #[should_panic(expected = "cc_rel_l2_error: n must be >= 2")]
    fn cc_rel_l2_error_panics_for_n_y_below_2() {
        let v = Array2::zeros((3, 1));
        cc_rel_l2_error(v.view(), v.view());
    }

    #[cfg(feature = "datagen")]
    #[test]
    fn clencurt_matches_rlst_weights() {
        use super::super::quadrature::clenshaw_curtis;
        for n in 2..=129 {
            let diff = (&clencurt(n) - &clenshaw_curtis(n))
                .iter()
                .fold(0.0_f64, |m, d| m.max(d.abs()));
            assert!(
                diff <= 1e-14,
                "n={n}: max |clencurt − clenshaw_curtis| = {diff}"
            );
        }
    }

    #[cfg(feature = "datagen")]
    #[test]
    fn cc_rel_l2_matches_gated() {
        use super::super::quadrature::clenshaw_curtis;
        type Field = fn(f64, f64) -> f64;
        let fields: [(usize, usize, Field, Field); 3] = [
            (9, 9, |x, y| x * x + y, |x, y| x * x + y + 0.1 * x * y),
            (
                17,
                33,
                |x, y| (x + 2.0 * y).sin(),
                |x, y| (x + 2.0 * y).sin() + 0.01 * x.exp(),
            ),
            (
                65,
                33,
                |x, y| (1.0 - x * x) * (1.0 - y * y),
                |x, y| (3.0 * x).cos() * y,
            ),
        ];
        for (nx, ny, fa, fb) in fields {
            let (a, b) = (sample(nx, ny, fa), sample(nx, ny, fb));
            let ours = cc_rel_l2_error(a.view(), b.view());
            let (wx, wy) = (clenshaw_curtis(nx), clenshaw_curtis(ny));
            // Unscaled Σ wx_i wy_j v² with the RLST weights.
            let naive = |v: ArrayView2<f64>| {
                v.indexed_iter()
                    .map(|((i, j), x)| wx[i] * wy[j] * x * x)
                    .sum::<f64>()
            };
            let gated = (naive((&a - &b).view()) / naive(b.view())).sqrt();
            assert!(
                (ours - gated).abs() <= 1e-14 * gated,
                "{nx}x{ny}: {ours} vs {gated}"
            );
        }
    }
}
