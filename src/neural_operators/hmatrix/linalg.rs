//! The dense LAPACK calls of `hmatrix`, through RLST's raw interface on column-major
//! copies: the thin SVD (`gesvd`, not `gesdd`: Accelerate's `dgesdd` returned wrong singular
//! values, `metrics::pod`) and the LU solve (`getrf`, `getrs`).

use ndarray::{Array1, Array2, ArrayView2, ShapeBuilder, s};
use rlst::dense::linalg::lapack::interface::gesvd::{Gesvd, JobU, JobVt};
use rlst::dense::linalg::lapack::interface::getrf::Getrf;
use rlst::dense::linalg::lapack::interface::getrs::{Getrs, GetrsTransMode};

/// A column-major copy of `a`.
fn fortran(a: ArrayView2<f64>) -> Array2<f64> {
    let mut f = Array2::zeros(a.dim().f());
    f.assign(&a);
    f
}

/// The thin SVD a = U diag(σ) Vᵀ of `a: [m, n]`: U `[m, r]`, σ `[r]` descending, Vᵀ
/// `[r, n]`, r = min(m, n), which may be 0.
///
/// # Panics
/// If LAPACK fails.
pub(super) fn svd(a: ArrayView2<f64>) -> (Array2<f64>, Array1<f64>, Array2<f64>) {
    let (m, n) = a.dim();
    let r = m.min(n);
    if r == 0 {
        return (
            Array2::zeros((m, 0)),
            Array1::zeros(0),
            Array2::zeros((0, n)),
        );
    }
    let mut work = fortran(a);
    let (mut sv, mut u, mut vt) = (vec![0.0; r], vec![0.0; m * r], vec![0.0; r * n]);
    f64::gesvd(
        JobU::S,
        JobVt::S,
        m,
        n,
        work.as_slice_memory_order_mut().expect("column-major"),
        m,
        &mut sv,
        Some(&mut u),
        m,
        Some(&mut vt),
        r,
    )
    .expect("hmatrix: gesvd failed");
    (
        Array2::from_shape_vec((m, r).f(), u).expect("U is [m, r]"),
        Array1::from(sv),
        Array2::from_shape_vec((r, n).f(), vt).expect("Vᵀ is [r, n]"),
    )
}

/// The number of singular values `sv` (descending) above `rel_tol · σ_1`, at most `max`;
/// 0 when σ_1 is 0.
pub(super) fn kept_rank(sv: &Array1<f64>, rel_tol: f64, max: usize) -> usize {
    let cut = sv.first().map_or(0.0, |s1| rel_tol * s1);
    sv.iter().take(max).take_while(|&&s| s > cut).count()
}

/// The SVD a ≈ U diag(σ) Vᵀ of `a: [m, n]` cut to its [`kept_rank`] r: U `[m, r]`, σ `[r]`,
/// V `[n, r]`.
///
/// # Panics
/// If LAPACK fails.
pub(super) fn truncated_svd(
    a: ArrayView2<f64>,
    rel_tol: f64,
    max: usize,
) -> (Array2<f64>, Array1<f64>, Array2<f64>) {
    let (u, sv, vt) = svd(a);
    let r = kept_rank(&sv, rel_tol, max);
    (
        u.slice(s![.., ..r]).to_owned(),
        sv.slice(s![..r]).to_owned(),
        vt.slice(s![..r, ..]).t().to_owned(),
    )
}

/// [`truncated_svd`] at the numerical rank: singular values below ε · max(m, n) · σ_1 are
/// treated as zero.
pub(super) fn full_rank_svd(a: ArrayView2<f64>) -> (Array2<f64>, Array1<f64>, Array2<f64>) {
    let tol = f64::EPSILON * a.nrows().max(a.ncols()) as f64;
    truncated_svd(a, tol, usize::MAX)
}

/// The pseudo-inverse of `a: [m, n]`, `[n, m]`, from its [`full_rank_svd`].
pub(super) fn pinv(a: ArrayView2<f64>) -> Array2<f64> {
    let (u, sv, v) = full_rank_svd(a);
    // Not v / sv: `peel`'s results stay bit for bit as they were.
    (v * sv.mapv(f64::recip)).dot(&u.t())
}

/// x = a⁻¹ b for `a: [n, n]` and `b: [n, m]`, by LU with partial pivoting.
///
/// OpenBLAS's threaded `getrf` (from n about 100) can overflow a 2 MB thread's stack
/// (`pde::poisson::collocation`): call it on a larger stack for such sizes.
///
/// # Panics
/// If `a` is not square, `b` has not n rows, or `a` is exactly singular.
pub(super) fn lu_solve(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Array2<f64> {
    let n = a.nrows();
    assert_eq!(a.ncols(), n, "lu_solve: a must be square");
    assert_eq!(b.nrows(), n, "lu_solve: b must have {n} rows");
    let mut lu = fortran(a);
    let mut x = fortran(b);
    if n == 0 || x.ncols() == 0 {
        return x;
    }
    let mut ipiv = vec![0; n];
    let lu = lu.as_slice_memory_order_mut().expect("column-major");
    f64::getrf(n, n, lu, n, &mut ipiv).expect("hmatrix: LU failed (singular matrix)");
    let nrhs = x.ncols();
    f64::getrs(
        GetrsTransMode::NoTranspose,
        n,
        nrhs,
        lu,
        n,
        &ipiv,
        x.as_slice_memory_order_mut().expect("column-major"),
        n,
    )
    .expect("hmatrix: LU solve failed");
    x
}
