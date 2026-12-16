//! The batch's system (K + cI) y = b at sizes where dense eigenvectors no longer fit: CG and κ
//! under a preconditioner given by a thin basis (CK0.4).

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};
use rlst::dense::linalg::lapack::interface::potrf::{Potrf, PotrfUplo};

use super::linalg::{Precond, eigh};
use super::{CG_TOL, THREADS};

/// K + cI, K symmetric positive semidefinite `[n, n]`, with its Cholesky factor, in one n × n
/// buffer: at B = 16, s = 32 that is 2.1 GB.
pub struct System {
    /// Below the diagonal K; on and above it R, K + cI = RᵀR.
    a: Array2<f64>,
    diagonal: Array1<f64>,
    c: f64,
}

impl System {
    /// K itself, c = 0: [`Self::apply`] works, [`Self::solve`] needs [`Self::shift`] first.
    pub fn new(k: Array2<f64>) -> Self {
        assert!(k.is_square() && k.is_standard_layout());
        let diagonal = k.diag().to_owned();
        Self {
            a: k,
            diagonal,
            c: 0.0,
        }
    }

    /// Sets the shift c and factorises K + cI.
    ///
    /// # Panics
    /// If K + cI is not positive definite.
    pub fn shift(&mut self, c: f64) {
        let n = self.a.nrows();
        self.c = c;
        for p in 0..n {
            let (upper, lower) = self.a.view_mut().split_at(Axis(0), p + 1);
            let mut row = upper.index_axis_move(Axis(0), p);
            row[p] = self.diagonal[p] + c;
            row.slice_mut(s![p + 1..]).assign(&lower.column(p));
        }
        let a = self.a.as_slice_mut().expect("row-major");
        // LAPACK is column-major: its lower triangle is the upper one here.
        f64::potrf(PotrfUplo::Lower, n, a, n).expect("K + cI is not positive definite");
    }

    /// (K + cI) x, from K's lower triangle.
    pub fn apply(&self, x: ArrayView1<f64>) -> Array1<f64> {
        const ROWS: usize = 32; // a thread's turn; the rows grow, so turns alternate
        let n = x.len();
        let mut y = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|t| {
                    scope.spawn(move || {
                        let mut y = Array1::<f64>::zeros(n);
                        for p in (0..n).filter(|p| p / ROWS % THREADS == t) {
                            let row = self.a.slice(s![p, ..p]);
                            y[p] += row.dot(&x.slice(s![..p]));
                            y.slice_mut(s![..p]).scaled_add(x[p], &row);
                        }
                        y
                    })
                })
                .collect();
            let parts = workers.into_iter().map(|w| w.join().expect("a product"));
            parts.reduce(|a, b| a + b).expect("≥ 1 thread")
        });
        y += &((&self.diagonal + self.c) * x);
        y
    }

    /// (K + cI)⁻¹ b for [`Self::shift`]'s c.
    fn solve(&self, mut b: Array1<f64>) -> Array1<f64> {
        let n = b.len();
        for p in 0..n {
            b[p] /= self.a[[p, p]];
            let z = b[p];
            b.slice_mut(s![p + 1..])
                .scaled_add(-z, &self.a.slice(s![p, p + 1..]));
        }
        for p in (0..n).rev() {
            let known = self.a.slice(s![p, p + 1..]).dot(&b.slice(s![p + 1..]));
            b[p] = (b[p] - known) / self.a[[p, p]];
        }
        b
    }
}

/// The approximation V diag(w) Vᵀ a preconditioner P = V diag(w) Vᵀ + c'I is made from, the
/// same on each of the n/m diagonal blocks: V `[m, r]` with orthonormal columns
/// (an orthogonal basis if m = r, as C1's), w ≥ 0.
pub struct Basis {
    v: Array2<f64>,
    pub w: Array1<f64>,
}

impl Basis {
    /// No preconditioner, on blocks of `m`: V has no columns.
    pub fn none(m: usize) -> Self {
        Self {
            v: Array2::zeros((m, 0)),
            w: Array1::zeros(0),
        }
    }

    /// F Fᵀ, for F `[n, l]` (C4).
    pub fn low_rank(f: ArrayView2<f64>) -> Self {
        let (w, q) = eigh(f.t().dot(&f).view(), true);
        let kept: Vec<usize> = (0..w.len()).filter(|&i| w[i] > 0.0).collect();
        let w = w.select(Axis(0), &kept);
        let v = f.dot(&q.select(Axis(1), &kept)) / w.mapv(f64::sqrt);
        Self { v, w }
    }

    /// `p`'s, on every sample's block (C1).
    pub fn per_sample(p: Precond) -> Self {
        Self { v: p.v, w: p.w }
    }

    /// Pᵉ x for the shift c' = `c`.
    fn power(&self, c: f64, e: f64, x: ArrayView1<f64>) -> Array1<f64> {
        // A square V leaves nothing outside its span: its I − VVᵀ is rounding, times c⁻¹.
        let outside = if self.v.is_square() { 0.0 } else { c.powf(e) };
        let gain = self.w.mapv(|w| (w + c).powf(e) - outside);
        let mut y = &x * outside;
        let blocks = y.axis_chunks_iter_mut(Axis(0), self.v.nrows());
        for (mut y, x) in blocks.zip(x.axis_chunks_iter(Axis(0), self.v.nrows())) {
            y += &self.v.dot(&(self.v.t().dot(&x) * &gain));
        }
        y
    }
}

/// Which CG [`cg`] counts.
#[derive(Clone, Copy, PartialEq)]
pub enum Arithmetic {
    /// As a training step runs it.
    Plain,
    /// Every residual reorthogonalised against all before it: the count of exact arithmetic,
    /// for two vectors of storage per iteration.
    Reorthogonalised,
}

/// CG's iterations on (K + cI) y = b, preconditioned by `basis` with the shift `c_p`, until
/// ‖b − (K + cI)y‖₂ ≤ [`CG_TOL`] ‖b‖₂; `cap` if that takes as many or more.
pub fn cg(
    system: &System,
    basis: &Basis,
    c_p: f64,
    b: &Array1<f64>,
    cap: usize,
    arithmetic: Arithmetic,
) -> usize {
    let mut r = b.clone();
    let target = CG_TOL * b.dot(b).sqrt();
    let mut z = basis.power(c_p, -1.0, r.view());
    let mut p = z.clone();
    let mut rz = r.dot(&z);
    // Each residual r and P⁻¹r / (r · P⁻¹r).
    let mut before: Vec<(Array1<f64>, Array1<f64>)> = Vec::new();
    for iteration in 1..cap {
        if arithmetic == Arithmetic::Reorthogonalised {
            before.push((r.clone(), &z / rz));
        }
        let ap = system.apply(p.view());
        r.scaled_add(-rz / p.dot(&ap), &ap);
        for _ in 0..2 {
            for (r_j, z_j) in &before {
                let along = r.dot(z_j);
                r.scaled_add(-along, r_j);
            }
        }
        if r.dot(&r).sqrt() <= target {
            return iteration;
        }
        z = basis.power(c_p, -1.0, r.view());
        let next = r.dot(&z);
        p = &z + &(p * (next / rz));
        rz = next;
    }
    cap
}

/// κ of P^(−1/2) (K + cI) P^(−1/2), P from `basis` with the shift `c_p`.
pub fn kappa(system: &System, basis: &Basis, c_p: f64) -> f64 {
    let n = system.a.nrows();
    let half = |e: f64, x: ArrayView1<f64>| basis.power(c_p, e, x);
    let top = largest_eigenvalue(n, |x| half(-0.5, system.apply(half(-0.5, x).view()).view()));
    let inverse = largest_eigenvalue(n, |x| half(0.5, system.solve(half(0.5, x)).view()));
    top * inverse
}

/// The largest eigenvalue of a symmetric positive definite operator on n unknowns, by Lanczos
/// with full reorthogonalisation, to a relative change of 1e-6 over 5 steps.
fn largest_eigenvalue(n: usize, apply: impl Fn(ArrayView1<f64>) -> Array1<f64>) -> f64 {
    const MAX: usize = 400;
    let mut q: Vec<Array1<f64>> = Vec::new();
    let mut t = Array2::<f64>::zeros((MAX, MAX));
    let mut next = white(n, 1);
    let mut last = 0.0;
    for j in 0..MAX.min(n) {
        let norm = next.dot(&next).sqrt();
        if j > 0 {
            t[[j, j - 1]] = norm;
            t[[j - 1, j]] = norm;
        }
        q.push(next / norm);
        next = apply(q[j].view());
        t[[j, j]] = next.dot(&q[j]);
        for _ in 0..2 {
            for v in &q {
                let along = next.dot(v);
                next.scaled_add(-along, v);
            }
        }
        // An invariant subspace: the Ritz values are eigenvalues.
        let exhausted = next.dot(&next).sqrt() <= 1e-13 * t[[0, 0]];
        if j % 5 == 4 || j + 1 == n || exhausted {
            let (w, _) = eigh(t.slice(s![..=j, ..=j]), false);
            let found = w[j];
            if exhausted || (found - last).abs() <= 1e-6 * found {
                return found;
            }
            last = found;
        }
    }
    assert!(n <= MAX, "Lanczos: no convergence in {MAX} steps");
    last
}

/// White noise on n points, uniform on [−½, ½), drawn by `seed`.
pub fn white(n: usize, seed: u64) -> Array1<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Array1::from_shape_simple_fn(n, || f64::from(rng.next_u32()) / 2f64.powi(32) - 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{conditioning, nystrom, nystrom_factor, sine_diagonal};

    /// A two-sample kernel on the s × s grid with eigenvalues from about 1 down to 0, and its
    /// samples' mean.
    fn kernel(s: usize) -> (Array2<f64>, Array2<f64>) {
        let n = 2 * s * s;
        let g = white(n * 40, 3).into_shape_with_order((n, 40)).unwrap();
        let g = g * Array1::from_shape_fn(40, |j| 0.7_f64.powi(j as i32));
        let k = g.dot(&g.t());
        let m = s * s;
        let mean = (&k.slice(s![..m, ..m]) + &k.slice(s![m.., m..])) / 2.0;
        (k.as_standard_layout().to_owned(), mean)
    }

    fn distance(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
        let d = a - b;
        (d.dot(&d) / b.dot(b)).sqrt()
    }

    #[test]
    fn one_buffer_holds_the_matrix_and_its_factor() {
        let (k, _) = kernel(8);
        let x = white(k.nrows(), 5);
        let mut system = System::new(k.clone());
        assert!(distance(&system.apply(x.view()), &k.dot(&x)) < 1e-14);
        for c in [1e-1, 1e-3] {
            system.shift(c);
            let b = k.dot(&x) + &(c * &x);
            assert!(distance(&system.apply(x.view()), &b) < 1e-14);
            assert!(distance(&system.solve(b), &x) < 1e-10);
        }
    }

    /// κ and the CG counts against the dense path of CK0.3: the eigenvalues and eigenvectors of
    /// P^(−1/2) (K + cI) P^(−1/2).
    #[test]
    fn matches_the_dense_path() {
        let (s, c) = (8, 1e-3);
        let (k, mean) = kernel(s);
        let n = k.nrows();
        let mut system = System::new(k.clone());
        system.shift(c);
        let none = Precond::new(Array2::zeros((n, n)).view());
        let c1 = sine_diagonal(mean.view(), s);
        let c1_dense = Precond::block_diagonal(&[&c1, &c1]);
        let c4 = Precond::new(nystrom(k.view(), 6).view());
        let cases = [
            (none, Basis::none(n)),
            (c1_dense, Basis::per_sample(c1)),
            (c4, Basis::low_rank(nystrom_factor(k.view(), 6, 0).view())),
        ];
        for (i, (dense, basis)) in cases.iter().enumerate() {
            for c_p in [c, 10.0 * c] {
                let d = dense.w.mapv(|w| (w + c_p).sqrt().recip());
                let half = (&dense.v * &d).dot(&dense.v.t());
                let shifted = &k + &(c * &Array2::eye(n));
                let m = half.dot(&shifted).dot(&half);
                let (w, _) = eigh(m.view(), false);
                let expected = w[n - 1] / w[0];
                let found = kappa(&system, basis, c_p);
                assert!(
                    (found / expected - 1.0).abs() < 1e-4,
                    "{i}: {found} {expected}"
                );
            }
        }
        // Without a preconditioner, on equal parts in every eigenvector, the count is
        // `conditioning`'s at a shift where CG ends before rounding costs it its orthogonality.
        use Arithmetic::{Plain, Reorthogonalised};
        let c = 0.1;
        system.shift(c);
        let (w, v) = eigh(k.view(), true);
        let b = v.sum_axis(Axis(1));
        let count = cg(&system, &cases[0].1, c, &b, 5000, Plain);
        assert_eq!(count as f64, conditioning(&(w + c)).1);
        assert_eq!(cg(&system, &cases[0].1, c, &b, 3, Plain), 3);
        // Under each preconditioner, the first Krylov space of P⁻¹(K + cI) in which the minimiser of
        // the energy norm, by a dense projection, has a residual within the tolerance.
        let b = white(n, 7);
        let shifted = &k + &(c * &Array2::eye(n));
        for (i, (dense, basis)) in cases.iter().enumerate() {
            let d = dense.w.mapv(|w| (w + c).recip());
            let inverse = (&dense.v * &d).dot(&dense.v.t());
            let expected = galerkin_count(&shifted, &inverse, &b);
            assert!(expected > 1, "{i}: {expected}");
            for arithmetic in [Plain, Reorthogonalised] {
                assert_eq!(cg(&system, basis, c, &b, 5000, arithmetic), expected, "{i}");
            }
        }
    }

    /// The smallest m for which y in span{(P⁻¹A)ʲ P⁻¹b, j < m} with Qᵀ(b − Ay) = 0 has ‖b − Ay‖ ≤
    /// [`CG_TOL`] ‖b‖, Q an orthonormal basis of that space: CG's count, in exact arithmetic.
    fn galerkin_count(a: &Array2<f64>, inverse: &Array2<f64>, b: &Array1<f64>) -> usize {
        let n = b.len();
        let mut q = Array2::<f64>::zeros((n, 0));
        let mut next = inverse.dot(b);
        for m in 1..=n {
            for _ in 0..2 {
                next = &next - &q.dot(&q.t().dot(&next));
            }
            next /= next.dot(&next).sqrt();
            q.push_column(next.view()).unwrap();
            let (w, u) = eigh(q.t().dot(a).dot(&q).view(), true);
            let y = q.dot(&u.dot(&(u.t().dot(&q.t().dot(b)) / w)));
            let r = b - &a.dot(&y);
            if r.dot(&r).sqrt() <= CG_TOL * b.dot(b).sqrt() {
                return m;
            }
            next = inverse.dot(&a.dot(&next));
        }
        n
    }

    /// On n distinct eigenvalues exact CG takes at most n iterations; with κ = 5e7 rounding
    /// makes the plain one take more.
    #[test]
    fn reorthogonalised_cg_ends_with_the_space() {
        let n = 24;
        let w = Array1::from_shape_fn(n, |i| 10f64.powf(i as f64 / 3.0));
        let system = System::new(Array2::from_diag(&w));
        let b = white(n, 2);
        let count = |arithmetic| cg(&system, &Basis::none(n), 1.0, &b, 5000, arithmetic);
        let plain = count(Arithmetic::Plain);
        let exact = count(Arithmetic::Reorthogonalised);
        assert!(exact <= n && plain > n, "{exact} {plain}");
    }
}
