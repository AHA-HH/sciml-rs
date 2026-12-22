//! Condition numbers under a preconditioner, and the approximations C1, C2, C3 and Nyström.

use ndarray::{Array1, Array2, ArrayView2, Axis, ShapeBuilder, concatenate, s};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};
use rlst::dense::linalg::lapack::interface::ev::{Ev, EvUplo, JobZEv};
use sciml_rs::neural_operators::hmatrix::{ClusterTree, Hodlr, LowRank, Truncation, peel};

use super::{BUDGET, CG_CAP, CG_TOL, LEAF, SEED, shifts};

/// κ and the CG iterations of [`conditioning`], one of each per shift.
#[derive(Debug, PartialEq)]
pub struct PerShift {
    pub kappa: Vec<f64>,
    pub cg: Vec<f64>,
}

impl PerShift {
    fn new(per_shift: impl Iterator<Item = (f64, f64)>) -> Self {
        let (kappa, cg) = per_shift.unzip();
        Self { kappa, cg }
    }
}

/// What [`Precond::measure`] finds.
#[derive(Debug, PartialEq)]
pub struct Arm {
    /// With P's shift the system's own, c.
    pub plain: PerShift,
    /// With P's shift max(c, δ).
    pub floored: PerShift,
    /// δ = ‖K − V diag(w) Vᵀ‖₂, the error P's approximation of K makes.
    pub delta: f64,
}

/// The eigenvalues of symmetric `a`, ascending, and its eigenvectors as columns if `vectors`.
pub fn eigh(a: ArrayView2<f64>, vectors: bool) -> (Array1<f64>, Array2<f64>) {
    let n = a.nrows();
    let mut f = Array2::zeros((n, n).f());
    f.assign(&a);
    let mut w = vec![0.0; n];
    let job = if vectors {
        JobZEv::Compute
    } else {
        JobZEv::None
    };
    let buffer = f.as_slice_memory_order_mut().expect("column-major");
    f64::ev(job, EvUplo::Lower, n, buffer, n, &mut w).expect("dsyev failed");
    (w.into(), f)
}

/// A preconditioner P = V (diag(w) + c) Vᵀ for any shift c, V orthogonal, w ≥ 0.
pub struct Precond {
    pub v: Array2<f64>,
    pub w: Array1<f64>,
}

impl Precond {
    /// From a symmetric approximation of the kernel, its negative eigenvalues set to 0.
    pub fn new(approx: ArrayView2<f64>) -> Self {
        let (w, v) = eigh(approx, true);
        Self {
            v,
            w: w.mapv(|x| x.max(0.0)),
        }
    }

    /// The block-diagonal preconditioner of `blocks`.
    pub fn block_diagonal(blocks: &[&Self]) -> Self {
        let m = blocks[0].w.len();
        let mut v = Array2::zeros((m * blocks.len(), m * blocks.len()));
        for (i, b) in blocks.iter().enumerate() {
            let r = i * m..(i + 1) * m;
            v.slice_mut(s![r.clone(), r]).assign(&b.v);
        }
        let w: Vec<_> = blocks.iter().map(|b| b.w.view()).collect();
        Self {
            v,
            w: concatenate(Axis(0), &w).expect("one axis"),
        }
    }

    /// [`conditioning`] of P^(−1/2) (K + cI) P^(−1/2) for each shift c.
    pub fn measure(&self, k: ArrayView2<f64>, shifts: &[f64]) -> Arm {
        let a = self.v.t().dot(&k).dot(&self.v);
        let (e, _) = eigh((&a - &Array2::from_diag(&self.w)).view(), false);
        let delta = e[0].abs().max(e[e.len() - 1].abs());
        let with_floor = |floor: f64| {
            PerShift::new(shifts.iter().map(|&c| {
                let d = self.w.mapv(|w| (w + c.max(floor)).sqrt().recip());
                let mut m = &a * &d * d.view().insert_axis(Axis(1));
                m.diag_mut().scaled_add(c, &d.mapv(|x| x * x));
                conditioning(&eigh(m.view(), false).0)
            }))
        };
        Arm {
            plain: with_floor(0.0),
            floored: with_floor(delta),
            delta,
        }
    }
}

/// κ of a symmetric positive definite matrix from its eigenvalues `w`, ascending, and the CG
/// iterations to a relative residual of [`CG_TOL`] on a right-hand side with equal parts in
/// every eigenvector (at most [`CG_CAP`]): CG depends on a matrix through those alone.
///
/// # Panics
/// If `w` is not positive.
pub fn conditioning(w: &Array1<f64>) -> (f64, f64) {
    assert!(w[0] > 0.0, "conditioning: eigenvalue {:e}", w[0]);
    let mut r = Array1::<f64>::ones(w.len());
    let mut p = r.clone();
    let mut rr = r.dot(&r);
    let target = CG_TOL * CG_TOL * rr;
    let mut iterations = 0;
    while rr > target && iterations < CG_CAP {
        let ap = w * &p;
        r.scaled_add(-rr / p.dot(&ap), &ap);
        let next = r.dot(&r);
        p = &r + &(p * (next / rr));
        rr = next;
        iterations += 1;
    }
    (w[w.len() - 1] / w[0], iterations as f64)
}

/// [`conditioning`] of K + cI from K's eigenvalues `w`, for each shift.
pub fn unpreconditioned(w: &Array1<f64>) -> PerShift {
    PerShift::new(shifts().into_iter().map(|c| conditioning(&(w + c))))
}

/// The orthogonal 1D basis of C1 on `s` uniform points: the s − 2 discrete sine modes, which
/// vanish at both ends, and the two end points' unit vectors.
pub fn sine_basis_1d(s: usize) -> Array2<f64> {
    let m = (s - 1) as f64;
    Array2::from_shape_fn((s, s), |(a, k)| match k {
        0 => f64::from(a == 0),
        k if k == s - 1 => f64::from(a == s - 1),
        k => (2.0 / m).sqrt() * (std::f64::consts::PI * (a * k % (2 * (s - 1))) as f64 / m).sin(),
    })
}

/// C1: the 2D sine basis (tensor product of [`sine_basis_1d`]) with the diagonal of `k` in it.
pub fn sine_diagonal(k: ArrayView2<f64>, s: usize) -> Precond {
    let s1 = sine_basis_1d(s);
    let v = Array2::from_shape_fn((s * s, s * s), |(p, q)| {
        s1[[p / s, q / s]] * s1[[p % s, q % s]]
    });
    let w = (&v * &k.dot(&v)).sum_axis(Axis(0));
    Precond { v, w }
}

/// The column-sampled Nyström approximation C W⁺ Cᵀ of `k` from `l` columns, those of
/// [`nystrom_factor`] at [`SEED`].
pub fn nystrom(k: ArrayView2<f64>, l: usize) -> Array2<f64> {
    let f = nystrom_factor(k, l, SEED);
    f.dot(&f.t())
}

/// F `[n, l]` with F Fᵀ = C W⁺ Cᵀ, C `l` distinct uniform columns of `k`, drawn by `seed`.
/// Eigenvalues of W below 1e-12 of its largest are dropped.
pub fn nystrom_factor(k: ArrayView2<f64>, l: usize, seed: u64) -> Array2<f64> {
    let n = k.nrows();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut columns: Vec<usize> = (0..n).collect();
    for i in 0..l {
        let j = i + (rng.next_u64() % (n - i) as u64) as usize;
        columns.swap(i, j);
    }
    columns.truncate(l);
    let c = k.select(Axis(1), &columns);
    let (w, u) = eigh(c.select(Axis(0), &columns).view(), true);
    let cut = 1e-12 * w[l - 1];
    let scale = w.mapv(|x| if x > cut { x.sqrt().recip() } else { 0.0 });
    c.dot(&u) * &scale
}

pub fn frobenius(a: ArrayView2<f64>) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// ‖a − b‖_F / ‖b‖_F.
pub fn rel_error(a: ArrayView2<f64>, b: ArrayView2<f64>) -> f64 {
    frobenius((&a - &b).view()) / frobenius(b)
}

/// The relative Frobenius error of `from_dense` with each off-diagonal block cut to the rank
/// `keep` gives for its singular values, from `full` = [`full_hodlr`] of a matrix of norm
/// `norm`: the leaves are exact and the blocks disjoint, so it is the discarded values' norm.
pub fn cut_error(full: &Hodlr, norm: f64, keep: impl Fn(&[f64]) -> usize) -> f64 {
    let blocks = full.blocks().iter().flatten();
    let tail = blocks.flat_map(|b| [&b.upper, &b.lower]).map(|b| {
        let sv = singular_values(b);
        sv[keep(&sv)..].iter().map(|x| x * x).sum::<f64>()
    });
    tail.sum::<f64>().sqrt() / norm
}

/// Those of a block of [`Hodlr::from_dense`]: the norms of U's columns.
pub fn singular_values(b: &LowRank) -> Vec<f64> {
    b.u.columns()
        .into_iter()
        .map(|c| c.dot(&c).sqrt())
        .collect()
}

pub fn above(sv: &[f64], cut: f64) -> usize {
    sv.iter().take_while(|&&x| x > cut).count()
}

/// The cluster tree of the s × s grid.
pub fn tree(s: usize) -> ClusterTree {
    ClusterTree::new(&[s, s], LEAF)
}

pub fn at_rank(max_rank: usize) -> Truncation {
    Truncation {
        max_rank,
        rel_tol: 0.0,
    }
}

/// `from_dense` with nothing truncated, whose singular values give the ranks and
/// [`cut_error`]s of every truncation.
pub fn full_hodlr(k: ArrayView2<f64>, s: usize) -> Hodlr {
    Hodlr::from_dense(k, tree(s), at_rank(usize::MAX))
}

/// [`peel`] of `k` at rank `rank`, densified and symmetrised (its leaves carry the sketches'
/// asymmetric error).
pub fn peeled(k: ArrayView2<f64>, s: usize, rank: usize, oversampling: usize) -> Array2<f64> {
    let a = peel(tree(s), at_rank(rank), oversampling, SEED, |x| k.dot(&x)).to_dense();
    (&a + &a.t()) / 2.0
}

/// The largest k + p that `peel` can take on an s × s grid within [`BUDGET`] single-sample
/// products at `b` samples per probe, halved into (k, p): on one kernel per grid, p = 8 was 4
/// to 7 times less accurate than k ≈ p at the same products (tasks/CK0.3.md).
pub fn affordable(s: usize, b: usize) -> (usize, usize) {
    let r = (BUDGET / b).saturating_sub(LEAF) / (2 * tree(s).levels());
    assert!(r >= 2, "no rank fits {BUDGET} products at b = {b}");
    (r / 2, r - r / 2)
}

/// How an arm approximates the kernel its preconditioner is built from.
#[derive(Clone, Copy)]
pub enum Approx {
    /// Not at all.
    Exact,
    Peel,
    /// `from_dense` at [`Approx::Peel`]'s rank.
    Truncated,
    Nystrom,
}

impl Approx {
    pub const ALL: [Self; 4] = [Self::Exact, Self::Peel, Self::Truncated, Self::Nystrom];

    /// Its stored measurements' key, `from` naming the kernel approximated ("own", "one" or
    /// "mean").
    pub fn key(self, from: &str) -> String {
        let name = match self {
            Self::Exact => "exact",
            Self::Peel => "peel",
            Self::Truncated => "truncated",
            Self::Nystrom => "nystrom",
        };
        format!("{from} {name}")
    }

    /// The preconditioner from `k`, a mean of `b` samples' kernels on the s × s grid, within
    /// [`BUDGET`] single-sample products.
    pub fn build(self, k: ArrayView2<f64>, s: usize, b: usize) -> Precond {
        let (rank, oversampling) = affordable(s, b);
        match self {
            Self::Exact => Precond::new(k),
            Self::Peel => Precond::new(peeled(k, s, rank, oversampling).view()),
            Self::Truncated => {
                let h = Hodlr::from_dense(k, tree(s), at_rank(rank));
                Precond::new(h.to_dense().view())
            }
            Self::Nystrom => Precond::new(nystrom(k, BUDGET / b).view()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(n: usize, m: usize, seed: u64) -> Array2<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        Array2::from_shape_simple_fn((n, m), || {
            f64::from(rng.next_u32()) / f64::from(u32::MAX) - 0.5
        })
    }

    /// κ is 1 under the kernel itself; with P = I and a diagonal kernel it is the ratio of the
    /// shifted ends, and CG needs one iteration per distinct eigenvalue at most.
    #[test]
    fn kappa_closed_forms() {
        let g = uniform(20, 20, 1);
        let k = g.dot(&g.t());
        let exact = Precond::new(k.view()).measure(k.view(), &[1e-3]);
        assert!((exact.plain.kappa[0] - 1.0).abs() < 1e-8 && exact.plain.cg[0] == 1.0);
        let k = Array2::from_diag(&Array1::from(vec![7.0, 1.0, 1.0]));
        let none = Precond {
            v: Array2::eye(3),
            w: Array1::zeros(3),
        };
        let measured = none.measure(k.view(), &[1.0]);
        assert!((measured.plain.kappa[0] - 4.0).abs() < 1e-12 && measured.plain.cg[0] == 2.0);
        assert!((measured.delta - 7.0).abs() < 1e-12);
    }

    /// C1's basis is orthogonal, so a kernel diagonal in it has κ = 1 under C1.
    #[test]
    fn sine_diagonal_inverts_a_sine_diagonal_kernel() {
        let s = 6;
        let s1 = sine_basis_1d(s);
        assert!(rel_error(s1.t().dot(&s1).view(), Array2::eye(s).view()) < 1e-14);
        let v = sine_diagonal(Array2::eye(s * s).view(), s).v;
        let w = Array1::from_iter((0..s * s).map(|i| (i + 1) as f64));
        let k = (&v * &w).dot(&v.t());
        let kappa = sine_diagonal(k.view(), s)
            .measure(k.view(), &[0.1])
            .plain
            .kappa[0];
        assert!((kappa - 1.0).abs() < 1e-10, "{kappa}");
    }

    /// Nyström from at least rank-many columns reproduces a low-rank kernel.
    #[test]
    fn nystrom_is_exact_at_the_rank() {
        let g = uniform(30, 5, 2);
        let k = g.dot(&g.t());
        assert!(rel_error(nystrom(k.view(), 10).view(), k.view()) < 1e-8);
    }

    /// The discarded singular values give the error of the truncated matrix itself.
    #[test]
    fn cut_error_is_the_truncated_matrix_s() {
        let s = 16;
        let g = uniform(s * s, 40, 3);
        let k = g.dot(&g.t());
        for rank in [1, 5] {
            let cut = Hodlr::from_dense(k.view(), tree(s), at_rank(rank)).to_dense();
            let expected = rel_error(cut.view(), k.view());
            let full = full_hodlr(k.view(), s);
            let error = cut_error(&full, frobenius(k.view()), |sv| rank.min(sv.len()));
            assert!(expected > 1e-3 && (error / expected - 1.0).abs() < 1e-10);
        }
    }
}
