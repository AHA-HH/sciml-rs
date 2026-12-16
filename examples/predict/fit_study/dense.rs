//! Dense host linear algebra for the study: products on all cores, orthonormal bases, the
//! randomised truncated SVD and Lanczos for σ_max.

use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut1, Axis};
use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rlst::{DynArray, SymmEig};
use sciml_rs::neural_operators::hmatrix::{Hodlr, LowRank, Truncation};

/// Calls `f(i, row i)` for every row of `a`, on all cores.
pub fn par_rows(a: &mut Array2<f64>, f: impl Fn(usize, ArrayViewMut1<f64>) + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let chunk = a.nrows().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (c, mut rows) in a.axis_chunks_iter_mut(Axis(0), chunk).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (i, row) in rows.outer_iter_mut().enumerate() {
                    f(c * chunk + i, row);
                }
            });
        }
    });
}

/// a x, for a large dense `a: [n, n]`.
pub fn matvec(a: &Array2<f64>, x: &Array1<f64>) -> Array1<f64> {
    let mut y = Array2::zeros((a.nrows(), 1));
    par_rows(&mut y, |i, mut yi| yi[0] = a.row(i).dot(x));
    y.remove_axis(Axis(1))
}

/// aᵀ x, for a large dense row-major `a: [n, n]`.
pub fn matvec_t(a: &Array2<f64>, x: &Array1<f64>) -> Array1<f64> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let chunk = a.nrows().div_ceil(threads).max(1);
    let mut parts = Array2::zeros((a.nrows().div_ceil(chunk), a.ncols()));
    par_rows(&mut parts, |c, mut y| {
        let rows = c * chunk..((c + 1) * chunk).min(a.nrows());
        for i in rows {
            y.scaled_add(x[i], &a.row(i));
        }
    });
    parts.sum_axis(Axis(0))
}

pub fn norm(a: ArrayView2<f64>) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// `h` dense and row-major (`to_dense` gives either layout), as [`Problem`]'s methods need.
pub fn dense(h: &Hodlr) -> Array2<f64> {
    h.to_dense().as_standard_layout().into_owned()
}

/// The thin SVD a = Q diag(σ) Vᵀ of `a: [m, c]`, cut at 1e-13 σ_1 to rank r.
pub struct Basis {
    /// An orthonormal basis of a's columns, `[m, r]`.
    pub q: Array2<f64>,
    /// The singular values, descending, `[r]`.
    pub sv: Array1<f64>,
    /// The right singular vectors, `[c, r]`.
    pub v: Array2<f64>,
}

pub fn basis(a: ArrayView2<f64>) -> Basis {
    let LowRank { u: mut q, v } = LowRank::truncated(
        a,
        Truncation {
            max_rank: usize::MAX,
            rel_tol: 1e-13,
        },
    );
    let sv = q.map_axis(Axis(0), |c| c.dot(&c).sqrt());
    q /= &sv;
    Basis { q, sv, v }
}

pub fn gaussian(m: usize, c: usize) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    Array2::from_shape_simple_fn((m, c), || StandardNormal.sample(&mut rng))
}

/// The truncated SVD of `b` at rank `k`; for a large block by a randomised range finder with
/// two power iterations, since `gesvd` on an 8,000² block takes tens of minutes.
pub fn compress(b: ArrayView2<f64>, k: usize) -> LowRank {
    let truncation = Truncation {
        max_rank: k,
        rel_tol: 0.0,
    };
    if b.nrows().min(b.ncols()) <= 2 * (k + 10) {
        return LowRank::truncated(b, truncation);
    }
    let mut q = basis(b.dot(&gaussian(b.ncols(), k + 10)).view()).q;
    for _ in 0..2 {
        let z = basis(b.t().dot(&q).view()).q;
        q = basis(b.dot(&z).view()).q;
    }
    let v = b.t().dot(&q);
    LowRank { u: q, v }.recompress(truncation)
}

/// σ_max of an n × n operator A given by x ↦ A x and x ↦ Aᵀ x: Lanczos on AᵀA with full
/// reorthogonalisation, until σ_max settles to 1e-4 over five steps (at most 300, with a
/// warning). A lower bound, so κ is if anything slightly too small.
pub fn sigma_max(
    n: usize,
    apply: impl Fn(&Array1<f64>) -> Array1<f64>,
    apply_t: impl Fn(&Array1<f64>) -> Array1<f64>,
) -> f64 {
    let v0 = gaussian(n, 1).remove_axis(Axis(1));
    let mut q = vec![&v0 / v0.dot(&v0).sqrt()];
    let (mut alpha, mut beta) = (Vec::new(), Vec::<f64>::new());
    let mut last = 0.0;
    loop {
        let j = alpha.len();
        let mut w = apply_t(&apply(&q[j]));
        alpha.push(q[j].dot(&w));
        for _ in 0..2 {
            for p in &q {
                let c = p.dot(&w);
                w.scaled_add(-c, p);
            }
        }
        let b = w.dot(&w).sqrt();
        let done = j + 1 == n.min(300) || b <= 1e-12 * alpha[0].abs();
        if done || (j + 1) % 5 == 0 {
            let mut t = DynArray::<f64, 2>::from_shape([j + 1, j + 1]);
            for i in 0..=j {
                t[[i, i]] = alpha[i];
                if i < j {
                    t[[i, i + 1]] = beta[i];
                    t[[i + 1, i]] = beta[i];
                }
            }
            let ev = t.eigenvaluesh().expect("the Lanczos matrix's eigenvalues");
            let top = ev[[j]].max(0.0).sqrt();
            let settled = (top - last).abs() <= 1e-4 * top;
            if done || settled {
                if j + 1 == 300 && !settled {
                    eprintln!("warning: σ_max not settled after 300 Lanczos steps");
                }
                return top;
            }
            last = top;
        }
        beta.push(b);
        q.push(w / b);
    }
}
