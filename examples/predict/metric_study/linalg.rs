//! Dense host linear algebra through BLAS and LAPACK (ndarray's own products run on one
//! thread), on column-major matrices.

use ndarray::{Array1, Array2, ArrayView2, Axis, ShapeBuilder, s};
use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rlst::dense::linalg::lapack::interface::{
    ev::{Ev, EvUplo, JobZEv},
    getrf::Getrf,
    getrs::{Getrs, GetrsTransMode},
    posv::{Posv, PosvUplo},
};
use rlst::{Gemm, base_types::TransMode};

/// `a` as a column-major copy.
pub fn fortran(a: ArrayView2<f64>) -> Array2<f64> {
    let mut f = Array2::zeros(a.dim().f());
    f.assign(&a);
    f
}

/// a b by BLAS, column-major. A contiguous argument of either layout is not copied.
pub fn dot(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Array2<f64> {
    let ((m, k), n) = (a.dim(), b.ncols());
    assert_eq!(k, b.nrows(), "dot: the inner sizes differ");
    let mut c = Array2::zeros((m, n).f());
    // Column-major storage and its leading dimension; a row-major matrix is its transpose's.
    let store = |x: ArrayView2<f64>| -> (TransMode, Option<Array2<f64>>, usize) {
        if x.t().is_standard_layout() {
            (TransMode::NoTrans, None, x.nrows())
        } else if x.is_standard_layout() {
            (TransMode::Trans, None, x.ncols())
        } else {
            (TransMode::NoTrans, Some(fortran(x)), x.nrows())
        }
    };
    let ((ta, copy_a, la), (tb, copy_b, lb)) = (store(a), store(b));
    let slice_a = copy_a
        .as_ref()
        .map_or(a.as_slice_memory_order(), |x| x.as_slice_memory_order());
    let slice_b = copy_b
        .as_ref()
        .map_or(b.as_slice_memory_order(), |x| x.as_slice_memory_order());
    let (slice_a, slice_b) = (slice_a.expect("contiguous"), slice_b.expect("contiguous"));
    let out = c.as_slice_memory_order_mut().expect("contiguous");
    f64::gemm(
        ta, tb, m, n, k, 1.0, slice_a, 1, la, slice_b, 1, lb, 0.0, out, 1, m,
    );
    c
}

/// The eigenvalues of symmetric `a`, ascending, and its eigenvectors as columns.
pub fn eigh(a: ArrayView2<f64>) -> (Array1<f64>, Array2<f64>) {
    let n = a.nrows();
    let mut v = fortran(a);
    let mut w = vec![0.0; n];
    let buffer = v.as_slice_memory_order_mut().expect("contiguous");
    f64::ev(JobZEv::Compute, EvUplo::Lower, n, buffer, n, &mut w).expect("dsyev failed");
    (w.into(), v)
}

/// a⁻¹ b for symmetric `a`, `None` if `a` is not positive definite to working precision.
pub fn solve_spd(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Option<Array2<f64>> {
    let (n, c) = b.dim();
    let (mut a, mut x) = (fortran(a), fortran(b));
    let a = a.as_slice_memory_order_mut().expect("contiguous");
    let out = x.as_slice_memory_order_mut().expect("contiguous");
    f64::posv(PosvUplo::Lower, n, c, a, n, out, n).ok()?;
    Some(x)
}

/// a⁻¹ b by LU.
pub fn solve_lu(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Array2<f64> {
    let (n, c) = b.dim();
    let (mut a, mut x) = (fortran(a), fortran(b));
    let a = a.as_slice_memory_order_mut().expect("contiguous");
    let out = x.as_slice_memory_order_mut().expect("contiguous");
    let mut ipiv = vec![0; n];
    f64::getrf(n, n, a, n, &mut ipiv).expect("dgetrf failed");
    f64::getrs(GetrsTransMode::NoTranspose, n, c, a, n, &ipiv, out, n).expect("dgetrs failed");
    x
}

pub fn norm(a: ArrayView2<f64>) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Column-major standard normal draws from `seed`.
pub fn gaussian(m: usize, c: usize, seed: u64) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Array2::from_shape_simple_fn((m, c).f(), || StandardNormal.sample(&mut rng))
}

/// The largest eigenvalues of `count` symmetric operators on n unknowns at once: `apply` maps
/// `[n, count]`, column j by operator j. Lanczos with full reorthogonalisation, until each
/// settles to 1e-4 over five steps (at most 100). Lower bounds.
pub fn largest_eigenvalues(
    n: usize,
    count: usize,
    apply: impl Fn(ArrayView2<f64>) -> Array2<f64>,
) -> Vec<f64> {
    let mut next = gaussian(n, count, 1);
    let mut q: Vec<Array2<f64>> = Vec::new();
    let mut t = vec![Array2::<f64>::zeros((100, 100)); count];
    let mut last = vec![0.0; count];
    let dots = |a: &Array2<f64>, b: &Array2<f64>| -> Array1<f64> {
        let pairs = a.columns().into_iter().zip(b.columns());
        pairs.map(|(a, b)| a.dot(&b)).collect()
    };
    let steps = n.min(100);
    for j in 0..steps {
        let size = dots(&next, &next).mapv(f64::sqrt);
        // An exhausted Krylov space: go on with zero vectors, which add zero eigenvalues.
        let inverse = Array1::from_shape_fn(count, |c| {
            let gone = j > 0 && size[c] <= 1e-13 * t[c][[0, 0]].abs();
            if gone { 0.0 } else { size[c].recip() }
        });
        next *= &inverse;
        if j > 0 {
            for (c, t) in t.iter_mut().enumerate() {
                let beta = if inverse[c] == 0.0 { 0.0 } else { size[c] };
                t[[j, j - 1]] = beta;
                t[[j - 1, j]] = beta;
            }
        }
        q.push(next);
        next = apply(q[j].view());
        for (t, alpha) in t.iter_mut().zip(dots(&next, &q[j])) {
            t[[j, j]] = alpha;
        }
        for _ in 0..2 {
            for q in &q {
                let along = dots(&next, q);
                next.zip_mut_with(&(q * &along), |x, y| *x -= y);
            }
        }
        if j % 5 == 4 || j + 1 == steps {
            let top = |t: &Array2<f64>| eigh(t.slice(s![..=j, ..=j])).0[j];
            let found: Vec<f64> = t.iter().map(top).collect();
            let mut change = found.iter().zip(&last);
            let settled = change.all(|(a, b)| (a - b).abs() <= 1e-4 * a);
            last = found;
            if settled {
                break;
            }
            if j + 1 == steps && steps < n {
                eprintln!("warning: Lanczos unsettled after {steps} steps: {last:?}");
            }
        }
    }
    last
}

/// `a` with row p scaled by `left[p]` and column q by `right[q]`.
pub fn scaled(a: ArrayView2<f64>, left: &Array1<f64>, right: &Array1<f64>) -> Array2<f64> {
    let mut out = fortran(a);
    for (mut column, r) in out.axis_iter_mut(Axis(1)).zip(right) {
        column.zip_mut_with(left, |x, l| *x *= l * r);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &Array2<f64>, b: &Array2<f64>, tol: f64) {
        assert_eq!(a.dim(), b.dim());
        let error = norm((a - b).view()) / norm(b.view());
        assert!(error < tol, "{error:e}");
    }

    #[test]
    fn dot_takes_every_layout() {
        let (a, b) = (gaussian(7, 5, 1), gaussian(5, 4, 2));
        let expected = a.dot(&b);
        let row_major = |x: &Array2<f64>| x.as_standard_layout().into_owned();
        close(&dot(a.view(), b.view()), &expected, 1e-14);
        close(
            &dot(row_major(&a).view(), row_major(&b).view()),
            &expected,
            1e-14,
        );
        close(
            &dot(a.slice(s![1..4, ..]), b.slice(s![.., 1..3])),
            &expected.slice(s![1..4, 1..3]).to_owned(),
            1e-14,
        );
        close(&dot(b.t(), a.t()), &expected.t().to_owned(), 1e-14);
    }

    #[test]
    fn solves_and_eigenvalues() {
        let g = gaussian(20, 20, 3);
        let a = g.dot(&g.t()) + Array2::<f64>::eye(20);
        let x = gaussian(20, 2, 4);
        close(&solve_spd(a.view(), a.dot(&x).view()).unwrap(), &x, 1e-10);
        assert!(solve_spd((-&a).view(), x.view()).is_none());
        close(&solve_lu(g.view(), g.dot(&x).view()), &x, 1e-10);
        let (w, v) = eigh(a.view());
        close(&(&v * &w).dot(&v.t()), &a, 1e-12);
        let twice = |x: ArrayView2<f64>| a.dot(&x) * &Array1::from(vec![1.0, 2.0]);
        let top = largest_eigenvalues(20, 2, twice);
        assert!((top[0] / w[19] - 1.0).abs() < 1e-6 && (top[1] / w[19] - 2.0).abs() < 1e-6);
    }
}
