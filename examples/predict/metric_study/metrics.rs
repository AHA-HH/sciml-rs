//! The map f → u on the learning grid, exact and from data, and the metrics made from it
//! (definitions: `docs/fitted-residual/tasks/CF0.3.md`).

use std::path::Path;
use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView2, Axis, ShapeBuilder, s};
use rlst::dense::linalg::lapack::interface::geev::{Geev, JobVl, JobVr};
use sciml_rs::neural_operators::{
    chebyshev::Transfers,
    data::{
        catalogue::PoissonSet,
        loaders::poisson::{PoissonField, load_poisson_cheb_field},
    },
    hmatrix::{ClusterTree, Hodlr, LowRank, Truncation, fit_then_compress, peel},
    pde::poisson::collocation::CollocationSolver,
};

use super::linalg::{dot, eigh, fortran, gaussian, norm, solve_lu};
use super::{ALPHAS, JUDGED_TAU, LEAF, OVERSAMPLING, RANK, RIDGES, TAUS};

/// Metrics that share their eigenvectors.
pub struct Family {
    /// `[s², s²]`, orthogonal.
    pub v: Array2<f64>,
    pub arms: Vec<Arm>,
}

/// One metric M = V diag(m) Vᵀ, with φ₁₁ᵀMφ₁₁ = 1.
pub struct Arm {
    pub name: &'static str,
    pub alpha: f64,
    /// NaN where the arm has none.
    pub tau: f64,
    /// m, one for every shift or one per shift, each `[s²]`.
    pub m: Vec<Array1<f64>>,
}

/// Named numbers of a run and grid, for the first table.
pub type Facts = Vec<(String, f64)>;

/// The rank-k truncation of a HODLR block.
fn at_rank() -> Truncation {
    Truncation {
        max_rank: RANK,
        rel_tol: 0.0,
    }
}

/// The orthogonal sine basis on the s × s grid, column k s + l the mode (k, l) for
/// 1 ≤ k, l ≤ s − 2; k or l = 0 and s − 1 are the end points' unit vectors, where every sine is
/// 0 (CK0.3's basis of C1).
pub fn sine_basis(s: usize) -> Array2<f64> {
    let m = (s - 1) as f64;
    let one = Array2::from_shape_fn((s, s), |(a, k)| match k {
        0 => f64::from(a == 0),
        k if k == s - 1 => f64::from(a == s - 1),
        k => (2.0 / m).sqrt() * (std::f64::consts::PI * (a * k % (2 * (s - 1))) as f64 / m).sin(),
    });
    Array2::from_shape_fn((s * s, s * s).f(), |(p, q)| {
        one[[p / s, q / s]] * one[[p % s, q % s]]
    })
}

/// φ₁₁, the lowest unit sine mode, `[s²]`.
fn lowest_mode(s: usize) -> Array1<f64> {
    let m = (s - 1) as f64;
    let one = |a: usize| (2.0 / m).sqrt() * (std::f64::consts::PI * a as f64 / m).sin();
    Array1::from_shape_fn(s * s, |p| one(p / s) * one(p % s))
}

/// `m` scaled to φ₁₁ᵀMφ₁₁ = 1, `weight` the squares of φ₁₁'s coefficients in V.
pub fn normalised(m: Array1<f64>, weight: &Array1<f64>) -> Array1<f64> {
    let scale = m.dot(weight);
    m / scale
}

/// The squares of φ₁₁'s coefficients in the basis `v`.
pub fn lowest_weight(v: ArrayView2<f64>, s: usize) -> Array1<f64> {
    v.t().dot(&lowest_mode(s)).mapv(|x| x * x)
}

/// The least-squares slope p and the correlation of log `diagonal` (of a kernel in
/// [`sine_basis`]) against log 1/μ_kl, over the modes k, l ≤ `most`.
pub fn decay(diagonal: &Array1<f64>, s: usize, most: usize) -> (f64, f64) {
    let modes = 1..=most.min(s - 2);
    let points = modes
        .clone()
        .flat_map(|k| modes.clone().map(move |l| (k, l)));
    let points: Vec<(f64, f64)> = points
        .map(|(k, l)| (-((k * k + l * l) as f64).ln(), diagonal[k * s + l].ln()))
        .collect();
    let n = points.len() as f64;
    let mean = points
        .iter()
        .fold((0.0, 0.0), |m, p| (m.0 + p.0 / n, m.1 + p.1 / n));
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for (x, y) in points {
        let (x, y) = (x - mean.0, y - mean.1);
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    (xy / xx, xy / (xx * yy).sqrt())
}

/// G = (T_cu ⊗ T_cu) S (T_uc ⊗ T_uc), `[s², s²]`: S the collocation solve on the n × n CGL grid.
pub fn exact_map(n: usize, s: usize) -> Array2<f64> {
    let (transfers, solver) = (Transfers::with_s(n, s), CollocationSolver::new(n, n));
    let mut g = Array2::zeros((s * s, s * s).f());
    for (j, mut column) in g.axis_iter_mut(Axis(1)).enumerate() {
        let mut f = Array2::zeros((s, s));
        f[[j / s, j % s]] = 1.0;
        let u = solver.solve_full(transfers.to_cheb(f.view()).view());
        column.assign(&transfers.to_uniform(u.view()).flatten());
    }
    g
}

/// Forcings and labels on the learning grid, `[s², count]`, a pair per column.
pub struct Pairs {
    pub f: Array2<f64>,
    pub u: Array2<f64>,
}

impl Pairs {
    /// The rows `rows` of the first `count` samples of a split, all of them if `None`.
    pub fn load(
        datasets: &Path,
        set: PoissonSet,
        split: &str,
        s: usize,
        count: usize,
        rows: Option<&[usize]>,
    ) -> Self {
        let transfers = Transfers::with_s(set.n, s);
        let load = |field| {
            let path = datasets.join(set.npz(split));
            let a = load_poisson_cheb_field(&path, field, set.n, count)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let a = match rows {
                Some(rows) => a.select(Axis(0), rows),
                None => a,
            };
            let a = transfers.to_uniform_all(a.view());
            let a = a.to_shape((a.dim().0, s * s)).expect("s² points a sample");
            fortran(a.t())
        };
        Self {
            f: load(PoissonField::F),
            u: load(PoissonField::U),
        }
    }

    /// The mean over the pairs of ‖ĝ f − u‖ / ‖u‖.
    fn mean_error(&self, g: &Hodlr) -> f64 {
        let e = g.apply(self.f.view()) - &self.u;
        let pairs = e.columns().into_iter().zip(self.u.columns());
        let each = pairs.map(|(e, u)| (e.dot(&e) / u.dot(&u)).sqrt());
        each.sum::<f64>() / self.u.ncols() as f64
    }
}

/// The arms (h + δ)^(−α/2) for each (τ, δ) of `damping`, h ≥ 0 the eigenvalues of a square of a
/// map, or of the labels' covariance.
fn power_family(
    name: &'static str,
    (h, v): (Array1<f64>, Array2<f64>),
    damping: &[(f64, f64)],
    s: usize,
) -> Family {
    let weight = lowest_weight(v.view(), s);
    let arm = |tau: f64, delta: f64, alpha: f64| Arm {
        name,
        alpha,
        tau,
        m: vec![normalised(
            h.mapv(|h| (h.max(0.0) + delta).powf(-alpha / 2.0)),
            &weight,
        )],
    };
    let arms = damping
        .iter()
        .flat_map(|&(tau, delta)| ALPHAS.map(|alpha| arm(tau, delta, alpha)))
        .collect();
    Family { v, arms }
}

/// Mex from the exact map: G Gᵀ's null directions (the boundary points) take its smallest
/// other eigenvalue. Also the number of null directions.
pub fn exact_family(g: ArrayView2<f64>, s: usize) -> (Family, usize) {
    let (mut h, v) = eigh(dot(g, g.t()).view());
    let cut = 1e-12 * h[h.len() - 1];
    let null = h.iter().filter(|&&h| h <= cut).count();
    let least = h[null];
    h.mapv_inplace(|h| h.max(least));
    (power_family("Mex", (h, v), &[(f64::NAN, 0.0)], s), null)
}

/// Mpod from the labels' covariance.
fn pod_family(pairs: &Pairs, s: usize) -> Family {
    let covariance = dot(pairs.u.view(), pairs.u.t()) / pairs.u.ncols() as f64;
    let (h, v) = eigh(covariance.view());
    let top = h[h.len() - 1];
    power_family("Mpod", (h, v), &TAUS.map(|tau| (tau, tau * top)), s)
}

/// The labels' span at one tolerance.
struct Span {
    /// An orthogonal basis of the grid, the span's part last.
    v: Array2<f64>,
    /// The squares of the map's gains on the span, 1/λ(WᵀW), `[r]`, descending.
    h: Array1<f64>,
}

impl Span {
    /// Per [`TAUS`]: F U⁺ on the columns of U's left singular vectors above τ σ₁.
    fn all(pairs: &Pairs) -> Vec<Self> {
        let least = TAUS.into_iter().fold(1.0, f64::min);
        let svd = LowRank::truncated(
            pairs.u.view(),
            Truncation {
                max_rank: usize::MAX,
                rel_tol: least,
            },
        );
        let sigma = svd.u.map_axis(Axis(0), |c| c.dot(&c).sqrt());
        let q = fortran((&svd.u / &sigma).view());
        let w = dot(pairs.f.view(), svd.v.view()) / &sigma;
        let of = |tau: f64| {
            let r = sigma.iter().filter(|&&x| x > tau * sigma[0]).count();
            let (q, w) = (q.slice(s![.., ..r]), fortran(w.slice(s![.., ..r])));
            let (lambda, p) = eigh(dot(w.t(), w.view()).view());
            let on = dot(q, p.view());
            // The full basis: on the span the eigenvectors of λ ≥ λ₁ > 0, off it those of 0.
            let (_, v) = eigh(dot((&on * &lambda).view(), on.t()).view());
            Self {
                v,
                h: lambda.mapv(f64::recip),
            }
        };
        TAUS.map(of).into()
    }

    /// δ: the square of the smallest gain on the span.
    fn delta(&self) -> f64 {
        self.h[self.h.len() - 1]
    }

    /// Mspan with the continued tail and with the control's.
    fn family(self, tau: f64, s: usize) -> Family {
        let off = self.v.nrows() - self.h.len();
        let weight = lowest_weight(self.v.view(), s);
        let on_weight = weight.slice(s![off..]);
        let arm = |continued: bool, alpha: f64| {
            let on = self.h.mapv(|h| h.powf(-alpha / 2.0));
            // Scaled on the span, so that a tail of 1 is the data loss off it.
            let on = &on * (on_weight.sum() / on.dot(&on_weight));
            let tail = if continued { on[on.len() - 1] } else { 1.0 };
            let mut m = Array1::from_elem(self.v.nrows(), tail);
            m.slice_mut(s![off..]).assign(&on);
            Arm {
                name: if continued { "Mspan" } else { "Mspan, c = 1" },
                alpha,
                tau,
                m: vec![normalised(m, &weight)],
            }
        };
        let arms = [true, false].map(|continued| ALPHAS.map(|alpha| arm(continued, alpha)));
        Family {
            arms: arms.into_iter().flatten().collect(),
            v: self.v,
        }
    }
}

/// `fit_then_compress` at the ridge of [`RIDGES`] with the least error on `held_out`, with that
/// ridge and error.
fn fit(pairs: &Pairs, held_out: &Pairs, s: usize) -> (Hodlr, f64, f64) {
    let size = norm(pairs.f.view()).powi(2);
    let fits = RIDGES.into_iter().map(|rho| {
        let tree = ClusterTree::new(&[s, s], LEAF);
        let (f, u) = (pairs.f.view(), pairs.u.view());
        let g = fit_then_compress(tree, f, u, rho * size, at_rank());
        let error = held_out.mean_error(&g);
        (g, rho, error)
    });
    fits.min_by(|a, b| a.2.total_cmp(&b.2)).expect("≥ 1 ridge")
}

/// The eigendecomposition of ĝ ĝᵀ.
fn squared(g: &Hodlr) -> (Array1<f64>, Array2<f64>) {
    let g = g.to_dense();
    eigh(dot(g.view(), g.t()).view())
}

/// `h` with δ added to its diagonal, for δ + h's solve.
fn shifted(h: &Hodlr, delta: f64) -> Hodlr {
    let leaves = h.leaves().iter().map(|leaf| {
        let mut leaf = leaf.clone();
        leaf.diag_mut().mapv_inplace(|x| x + delta);
        leaf
    });
    Hodlr::from_parts(h.tree().clone(), leaves.collect(), h.blocks().to_vec())
}

/// The shifted solve (ĝ + δI)⁻¹ in the format against the dense LU, on 20 right-hand sides, and
/// ĝ's least |eigenvalue|.
fn check_solve(h: &Hodlr, delta: f64, facts: &mut Facts) {
    let n = h.tree().len();
    let b = gaussian(n, 20, 3);
    let g = shifted(h, delta);
    let start = Instant::now();
    let fast = g.solve(b.view());
    let fast_s = start.elapsed().as_secs_f64();
    let dense = g.to_dense();
    let start = Instant::now();
    let exact = solve_lu(dense.view(), b.view());
    let dense_s = start.elapsed().as_secs_f64();
    let mut a = fortran(h.to_dense().view());
    let mut w = vec![Default::default(); n];
    let buffer = a.as_slice_memory_order_mut().expect("contiguous");
    f64::geev(
        JobVl::None,
        JobVr::None,
        n,
        buffer,
        n,
        &mut w,
        None,
        1,
        None,
        1,
    )
    .expect("dgeev failed");
    let least = w.iter().map(|w| w.re.hypot(w.im)).fold(f64::MAX, f64::min);
    for (name, value) in [
        ("shifted solve: δ", delta),
        (
            "shifted solve: relative error",
            norm((&fast - &exact).view()) / norm(exact.view()),
        ),
        ("shifted solve: hierarchical, s", fast_s),
        ("shifted solve: dense LU, s", dense_s),
        ("shifted solve: least |eigenvalue| of Ĝ", least),
    ] {
        facts.push((name.into(), value));
    }
}

/// Every family of the run's pairs and of the exact map `g`, and what the first table says of
/// them.
pub fn families(
    g: ArrayView2<f64>,
    pairs: &Pairs,
    held_out: &Pairs,
    s: usize,
) -> (Vec<Family>, Facts) {
    let rel = |a: ArrayView2<f64>, b: ArrayView2<f64>| norm((&a - &b).view()) / norm(b);
    let mut facts: Facts = Vec::new();
    let mut fact = |name: &str, value: f64| facts.push((name.into(), value));
    let interior: Vec<usize> = (0..s * s)
        .filter(|p| [p / s, p % s].iter().all(|&a| a > 0 && a < s - 1))
        .collect();
    let inner = g.select(Axis(0), &interior).select(Axis(1), &interior);
    fact("‖G − Gᵀ‖/2 over ‖G‖", rel(g.t(), g) / 2.0);
    fact(
        "the same, interior points",
        rel(inner.t(), inner.view()) / 2.0,
    );

    let (exact, null) = exact_family(g, s);
    fact("null directions of G Gᵀ", null as f64);
    let top = exact.arms.iter().find(|a| a.alpha == 1.0).expect("α = 1");
    fact(
        "Mex's largest eigenvalue, α = 1",
        top.m[0].iter().copied().fold(0.0, f64::max),
    );

    let spans = Span::all(pairs);
    for (tau, span) in TAUS.iter().zip(&spans) {
        fact(
            &format!("rank of the labels, τ = {tau:e}"),
            span.h.len() as f64,
        );
    }
    let damping: Vec<(f64, f64)> = TAUS
        .into_iter()
        .zip(spans.iter().map(Span::delta))
        .collect();

    let (fitted, rho, error) = fit(pairs, held_out, s);
    fact("Mfit: ridge ρ", rho);
    fact("Mfit: held-out error", error);
    fact("Mfit: ‖Ĝ − G‖/‖G‖", rel(fitted.to_dense().view(), g));

    let symmetric = fortran(((&g + &g.t()) / 2.0).view());
    let mut products = 0;
    let probed = peel(
        ClusterTree::new(&[s, s], LEAF),
        at_rank(),
        OVERSAMPLING,
        0,
        |x| {
            products += x.ncols();
            dot(symmetric.view(), x)
        },
    );
    fact("Mprobe: products", products as f64);
    fact(
        "Mprobe: error against (G + Gᵀ)/2",
        rel(probed.to_dense().view(), symmetric.view()),
    );
    fact("Mprobe: ‖Ĝ − G‖/‖G‖", rel(probed.to_dense().view(), g));

    let judged = damping.iter().find(|d| d.0 == JUDGED_TAU).expect("τ").1;
    check_solve(&fitted, judged.sqrt(), &mut facts);

    let mut families = vec![
        exact,
        pod_family(pairs, s),
        power_family("Mfit", squared(&fitted), &damping, s),
        power_family("Mprobe", squared(&probed), &damping, s),
    ];
    let spans = spans.into_iter().zip(TAUS);
    families.extend(spans.map(|(span, tau)| span.family(tau, s)));
    (families, facts)
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: usize = 8;

    fn dense(v: &Array2<f64>, m: &Array1<f64>) -> Array2<f64> {
        (v * m).dot(&v.t())
    }

    /// G on sampled forcings is the solver between the transfers, zero on the boundary rows, and
    /// takes the lowest mode to about 1/μ₁₁ of itself.
    #[test]
    fn exact_map_is_the_solver_between_the_transfers() {
        let n = 17;
        let g = exact_map(n, S);
        let (t, solver) = (Transfers::with_s(n, S), CollocationSolver::new(n, n));
        let f = gaussian(S * S, 1, 1)
            .into_shape_with_order((S * S, 1))
            .unwrap();
        let grid = Array2::from_shape_fn((S, S), |(i, j)| f[[i * S + j, 0]]);
        let u = t.to_uniform(solver.solve_full(t.to_cheb(grid.view()).view()).view());
        let found = g.dot(&f);
        for (p, u) in u.iter().enumerate() {
            assert!((found[[p, 0]] - u).abs() < 1e-12);
        }
        assert!(g.row(3).iter().all(|x| x.abs() < 1e-14));
        let phi = lowest_mode(S);
        let gain = phi.dot(&g.dot(&phi)) * std::f64::consts::PI.powi(2) / 2.0;
        assert!((gain - 1.0).abs() < 0.1, "{gain}");
    }

    /// Every arm has φ₁₁ᵀMφ₁₁ = 1 and an orthogonal V, and Mex_2 is (GGᵀ)⁻¹ up to scale away from
    /// the boundary.
    #[test]
    fn the_metrics_are_scaled_powers_of_the_map() {
        let g = exact_map(17, S);
        let f = gaussian(S * S, 200, 2);
        let pairs = Pairs {
            u: dot(g.view(), f.view()),
            f,
        };
        let (families, facts) = families(g.view(), &pairs, &pairs, S);
        let phi = lowest_mode(S);
        for family in &families {
            let v = &family.v;
            assert!(norm((v.t().dot(v) - Array2::<f64>::eye(S * S)).view()) < 1e-11);
            for arm in &family.arms {
                let m = dense(v, &arm.m[0]);
                assert!((phi.dot(&m.dot(&phi)) - 1.0).abs() < 1e-10, "{}", arm.name);
                assert!(arm.m[0].iter().all(|&m| m > 0.0));
            }
        }
        let fact = |name: &str| facts.iter().find(|f| f.0 == name).unwrap().1;
        assert_eq!(fact("null directions of G Gᵀ"), (4 * (S - 1)) as f64);
        assert!(fact("shifted solve: relative error") < 1e-8);
        let of = |name: &str, alpha: f64| {
            let family = families
                .iter()
                .find(|f| f.arms.iter().any(|a| a.name == name));
            let family = family.unwrap();
            let arm = family
                .arms
                .iter()
                .find(|a| a.name == name && a.alpha == alpha);
            dense(&family.v, &arm.unwrap().m[0])
        };
        let e = g.dot(&gaussian(S * S, 1, 3));
        let scale = |m: &Array2<f64>| m.dot(&g).dot(&g.t()).dot(&e) / &e;
        let ratio = scale(&of("Mex", 2.0));
        let inside = ratio.iter().filter(|x| x.is_finite());
        let (low, high) = inside.fold((f64::MAX, 0.0_f64), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(high / low - 1.0 < 1e-6, "{low} {high}");
    }

    /// With pairs that span the map's range, F U⁺ there is the exact inverse: Mspan_2 at a
    /// tolerance below the range's least direction is Mex_2 on it.
    #[test]
    fn the_span_of_enough_labels_gives_the_exact_metric() {
        // Symmetric and nonsingular on the interior: the 5-point Laplacian's inverse.
        let m = S - 2;
        let inside = |p: usize| (p / S).min(p % S) > 0 && (p / S).max(p % S) <= m;
        let laplacian = Array2::from_shape_fn((S * S, S * S), |(p, q)| {
            let distance = (p / S).abs_diff(q / S) + (p % S).abs_diff(q % S);
            match (inside(p) && inside(q), distance) {
                (_, 0) => 4.0,
                (true, 1) => -1.0,
                _ => 0.0,
            }
        });
        let mut g = solve_lu(laplacian.view(), Array2::eye(S * S).view());
        for p in (0..S * S).filter(|&p| !inside(p)) {
            g[[p, p]] = 0.0;
        }
        // One forcing per interior point.
        let interior: Vec<usize> = (0..S * S).filter(|&p| inside(p)).collect();
        let f = fortran(Array2::<f64>::eye(S * S).select(Axis(1), &interior).view());
        let pairs = Pairs {
            u: dot(g.view(), f.view()),
            f,
        };
        let exact = exact_family(g.view(), S).0;
        let span = Span::all(&pairs).pop().unwrap();
        assert_eq!(span.h.len(), m * m);
        let span = span.family(TAUS[2], S);
        for (a, b) in exact.arms.iter().zip(&span.arms) {
            let (a, b) = (dense(&exact.v, &a.m[0]), dense(&span.v, &b.m[0]));
            assert!(norm((&a - &b).view()) < 1e-8 * norm(a.view()));
        }
    }

    #[test]
    fn decay_finds_a_power_law() {
        let s = 16;
        let mut d = Array1::ones(s * s);
        for (k, l) in (1..s - 1).flat_map(|k| (1..s - 1).map(move |l| (k, l))) {
            d[k * s + l] = 3.0 * ((k * k + l * l) as f64).powf(-2.5);
        }
        for most in [5, 100] {
            let (p, r) = decay(&d, s, most);
            assert!((p - 2.5).abs() < 1e-10 && (r - 1.0).abs() < 1e-10);
        }
        let v = sine_basis(8);
        assert!(norm((v.t().dot(&v) - Array2::<f64>::eye(64)).view()) < 1e-12);
    }
}
