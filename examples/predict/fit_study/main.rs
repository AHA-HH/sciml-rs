//! The fitting study of the fitted residual preconditioner (fitted-residual CF0.2,
//! `docs/design/fitted-residual-preconditioner.md` §5, §10): a HODLR matrix Ĝ fitted to
//! n_ℓ ∈ {25, 100, 250} Poisson labels by both routes of `hmatrix`, against the exact
//! discrete inverse G = L⁻¹, and the condition number of the preconditioned residual P L.
//!
//! Run with: cargo run --release --features datagen --example fit_study -- <out.md> [<n> ...]
//! (n ∈ {65, 129}, default both; n = 129 needs about 9 GB of memory).
//!
//! Everything is on the interior CGL nodes in the Clenshaw–Curtis norm: vectors are scaled by
//! w^½ and matrices by W^½ · W^−½, so norms are Euclidean and G is nearly symmetric. Writes
//! the tables as Markdown to `<out.md>`, overwriting it: give a scratch path such as
//! `target/fit/CF0.2.md`. The judgement on them is
//! `docs/fitted-residual/results/CF0.2.md`. Needs the Poisson datasets: see
//! datasets/README.md.

mod dense;
mod problem;

use std::fs::File;
use std::io::Write as _;
use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use sciml_rs::neural_operators::{
    chebyshev::clencurt,
    data::loaders::poisson::subset_indices,
    hmatrix::{Hodlr, Truncation, fit_in_structure, fit_then_compress},
    pde::poisson::grf::k_default,
    utils::backend::git_commit,
};

use dense::{Basis, basis, dense, norm};
use problem::{Pairs, Problem};

/// The label budgets n_ℓ (proposal D6).
const LABELS: [usize; 3] = [25, 100, 250];
/// The seed of the nested label subsets (Phase 7's first).
const SUBSET_SEED: u64 = 0;
/// The train and test splits' sizes.
const N_TRAIN: usize = 1000;
const N_TEST: usize = 200;
/// The largest leaf and the off-diagonal rank (proposal §5.2).
const LEAF: usize = 64;
const RANK: usize = 20;
/// The ridge λ = ρ ‖F‖_F²: the ρ of the main table, and the one of the sweeps table.
const RIDGES: [f64; 5] = [1e-8, 1e-6, 1e-4, 1e-2, 1.0];
const SWEEPS_RIDGE: f64 = 1e-4;
/// Sweeps of the in-structure fit: the main table's, and the sweeps table's.
const SWEEPS: usize = 50;
const SWEEP_COUNTS: [usize; 6] = [1, 5, 10, 20, 50, 100];
/// The ranks of the rank table.
const RANKS: [usize; 4] = [5, 10, 20, 40];
/// The n whose study also has the sweeps at every n_ℓ, the rank table and the Euclidean norm:
/// cheap at 65, hours more at 129.
const FULL_STUDY: usize = 65;

// --- the fits ------------------------------------------------------------------------------

/// One label set with the SVD of its forcings.
struct Labels {
    pairs: Pairs,
    svd: Basis,
}

impl Labels {
    fn new(pairs: Pairs) -> Self {
        let svd = basis(pairs.f.view());
        Self { pairs, svd }
    }

    /// n_ℓ.
    fn count(&self) -> usize {
        self.pairs.f.ncols()
    }
}

/// D4's two routes.
#[derive(Clone, Copy, PartialEq)]
enum Route {
    Compress,
    InStructure,
}

impl Route {
    const ALL: [Self; 2] = [Self::Compress, Self::InStructure];

    fn name(self) -> &'static str {
        match self {
            Self::Compress => "compress",
            Self::InStructure => "in structure",
        }
    }

    /// Ĝ from `labels` at ridge `rho` ‖F‖_F² and rank `k`, with the fit's seconds.
    fn fit(self, p: &Problem, labels: &Labels, rho: f64, k: usize, sweeps: usize) -> (Hodlr, f64) {
        let start = Instant::now();
        let ridge = rho * norm(labels.pairs.f.view()).powi(2);
        let (f, u) = (labels.pairs.f.view(), labels.pairs.u.view());
        let truncation = Truncation {
            max_rank: k,
            rel_tol: 0.0,
        };
        let g = match self {
            Self::Compress => fit_then_compress(p.tree.clone(), f, u, ridge, truncation),
            Self::InStructure => fit_in_structure(p.tree.clone(), f, u, ridge, k, sweeps),
        };
        (g, start.elapsed().as_secs_f64())
    }
}

/// What the tables say of one Ĝ.
struct Score {
    misfit: f64,
    held_out: f64,
    on: f64,
    off: f64,
    kappa_a: f64,
    kappa_b: f64,
    kappa_labels: f64,
}

impl Score {
    const HEADS: [&str; 7] = [
        "misfit",
        "held-out",
        "on span",
        "off span",
        "κ P3a",
        "κ P3b",
        "κ labels' span",
    ];

    fn new(p: &Problem, g: &Hodlr, labels: &Labels, held_out: &Pairs) -> Self {
        let fit = dense(g);
        let (on, off) = p.split_error(&fit);
        let tail = p.with_tail(fit.clone());
        let q = &labels.svd.q;
        Self {
            misfit: labels.pairs.mean_error(g),
            held_out: held_out.mean_error(g),
            on,
            off,
            kappa_a: p.kappa(fit),
            kappa_b: p.kappa(tail),
            kappa_labels: p.kappa(p.on_span_of(q, g.apply(q.view()))),
        }
    }

    fn cells(&self) -> Vec<String> {
        let errors = [self.misfit, self.held_out, self.on, self.off].map(sci);
        let kappas = [self.kappa_a, self.kappa_b, self.kappa_labels].map(kappa_cell);
        [&errors[..], &kappas[..]].concat()
    }
}

fn sci(x: f64) -> String {
    format!("{x:.1e}")
}

fn kappa_cell(kappa: f64) -> String {
    if kappa.is_finite() {
        sci(kappa)
    } else {
        "singular".into()
    }
}

/// P = U F⁺ on the labels' own span and Jacobi off it: labels without a hierarchical matrix.
fn unstructured(p: &Problem, labels: &Labels) -> Array2<f64> {
    let Basis { q, sv, v } = &labels.svd;
    p.on_span_of(q, labels.pairs.u.dot(&(v / sv)))
}

/// Per level 0, …, L − 1 and for the leaves: the number of singular values of the labels'
/// inputs on a block's columns above 1e-2 and above 1e-4 of the largest, the mean over the
/// level's clusters.
fn excited(p: &Problem, inputs: &Array2<f64>) -> Vec<(f64, f64)> {
    let f = p.tree.to_tree(inputs.view());
    let level = |l: usize| {
        let count = 1 << l;
        let mut sum = (0.0, 0.0);
        for i in 0..count {
            let sv = basis(f.slice(s![p.tree.cluster(l, i), ..])).sv;
            let above = |tol: f64| sv.iter().filter(|&&x| x > tol * sv[0]).count() as f64;
            sum = (sum.0 + above(1e-2), sum.1 + above(1e-4));
        }
        (sum.0 / count as f64, sum.1 / count as f64)
    };
    let levels = p.tree.levels();
    // a block of level l has a cluster of level l + 1 as its columns; a leaf has itself
    (1..=levels).chain([levels]).map(level).collect()
}

/// ‖G (I − QQᵀ)‖_F / ‖G‖_F, the part of G the labels leave undetermined without structure,
/// and ‖(I − QQᵀ) G (I − QQᵀ)‖_F / ‖G‖_F, what is left of it if G is also symmetric.
fn undetermined(p: &Problem, labels: &Labels) -> (f64, f64) {
    let q = &labels.svd.q;
    let (gq, qg) = (p.g.dot(q), q.t().dot(&p.g));
    let sq = |a: ArrayView2<f64>| norm(a).powi(2);
    let total = sq(p.g.view());
    let right = total - sq(gq.view());
    let both = right - sq(qg.view()) + sq(q.t().dot(&gq).view());
    ((right / total).sqrt(), (both / total).sqrt())
}

/// `fine`'s leaves and levels ≥ `cut`, `coarse`'s levels < `cut`.
fn splice(coarse: &Hodlr, fine: &Hodlr, cut: usize) -> Hodlr {
    let blocks = [&coarse.blocks()[..cut], &fine.blocks()[cut..]].concat();
    Hodlr::from_parts(fine.tree().clone(), fine.leaves().to_vec(), blocks)
}

// --- the report ----------------------------------------------------------------------------

/// The report, written line by line and echoed to stderr.
struct Report(File);

impl Report {
    fn line(&mut self, line: &str) {
        eprintln!("{line}");
        writeln!(self.0, "{line}").expect("writing the report");
    }

    /// A table's header and rule.
    fn head<S: AsRef<str>>(&mut self, heads: &[S]) {
        self.row(heads);
        self.row(&vec!["---"; heads.len()]);
    }

    fn row<S: AsRef<str>>(&mut self, cells: &[S]) {
        let cells: Vec<&str> = cells.iter().map(AsRef::as_ref).collect();
        self.line(&format!("| {} |", cells.join(" | ")));
    }
}

/// `first`'s cells, then `rest`'s.
fn cells<const N: usize>(first: [&str; N], rest: Vec<String>) -> Vec<String> {
    first.into_iter().map(String::from).chain(rest).collect()
}

/// `first`, then [`Score::HEADS`].
fn score_heads<const N: usize>(first: [&str; N]) -> Vec<String> {
    cells(first, Score::HEADS.map(String::from).to_vec())
}

/// One (n_ℓ, route)'s fit at the ρ of least held-out error.
struct Best<'a> {
    labels: &'a Labels,
    route: Route,
    rho: f64,
    g: Hodlr,
}

/// One n in one norm, with its data and G's own HODLR form.
struct Study {
    p: Problem,
    /// One per entry of [`LABELS`].
    labels: Vec<Labels>,
    held_out: Pairs,
    exact: Hodlr,
}

impl Study {
    /// The problem at `n` in the norm of the 1D weights `w: [n]`, with its labels.
    ///
    /// # Panics
    /// If the stored solutions are not G f to 1e-6 on the held-out forcings.
    fn new(n: usize, w: ArrayView1<f64>) -> Self {
        let p = Problem::new(n, k_default(n), w, LEAF);
        let train = p.pairs(n, "train", N_TRAIN);
        let labels = LABELS.map(|l| {
            let rows = subset_indices(N_TRAIN, l, SUBSET_SEED);
            Labels::new(train.subset(&rows))
        });
        let held_out = p.pairs(n, "test", N_TEST);
        let e = norm((p.g.dot(&held_out.f) - &held_out.u).view()) / norm(held_out.u.view());
        assert!(e < 1e-6, "the data's solutions differ from G f by {e:.1e}");
        Self {
            exact: p.exact_hodlr(RANK),
            p,
            labels: labels.into(),
            held_out,
        }
    }

    fn score(&self, g: &Hodlr, labels: &Labels) -> Score {
        Score::new(&self.p, g, labels, &self.held_out)
    }

    /// κ of P0, P4 and the controls.
    fn references(&self, r: &mut Report) {
        let p = &self.p;
        r.head(&["P", "κ(P L)", "κ(L) / κ(P L)"]);
        let raw = p.kappa(Array2::eye(p.len()));
        let mut row = |name: &str, kappa: f64| {
            r.row(&[name, &kappa_cell(kappa), &sci(raw / kappa)]);
        };
        row("P0, the raw residual", raw);
        row("P4, Jacobi", p.kappa(Array2::from_diag(&p.jacobi)));
        let ceiling = p.kappa(p.with_tail(p.g.clone()));
        row("P3b's ceiling: G on the span, Jacobi off it", ceiling);
        let format = format!("format: G's HODLR form at rank {RANK}");
        row(&format, p.kappa(dense(&self.exact)));
        let tail = p.kappa(p.with_tail(dense(&self.exact)));
        row("format, with P3b's tail", tail);
        for set in &self.labels {
            let name = format!("no structure, {} labels", set.count());
            row(&name, p.kappa(unstructured(p, set)));
        }
    }

    /// How symmetric G is, and what symmetry would add to the labels.
    fn symmetry(&self, r: &mut Report) {
        let g = &self.p.g;
        let asymmetry = norm((g - &g.t()).view()) / norm(g.view());
        r.line(&format!("\n‖G − Gᵀ‖_F / ‖G‖_F = {asymmetry:.1e}.\n"));
        r.head(&["n_ℓ", "undetermined part of G", "left if G is symmetric"]);
        for set in &self.labels {
            let (right, both) = undetermined(&self.p, set);
            r.row(&[set.count().to_string(), sci(right), sci(both)]);
        }
    }

    /// The in-structure fit against its sweeps, for `sets`.
    fn sweeps(&self, r: &mut Report, sets: &[Labels]) {
        r.head(&[score_heads(["n_ℓ", "sweeps"]), vec!["fit, s".into()]].concat());
        for set in sets {
            for sweeps in SWEEP_COUNTS {
                let (g, time) = Route::InStructure.fit(&self.p, set, SWEEPS_RIDGE, RANK, sweeps);
                let first = [&*set.count().to_string(), &*sweeps.to_string()];
                let score = self.score(&g, set).cells();
                r.row(&[cells(first, score), vec![format!("{time:.1}")]].concat());
            }
        }
    }

    /// Both routes over n_ℓ and ρ; returns the best fits, (n_ℓ, route) in table order.
    fn fits(&self, r: &mut Report) -> Vec<Best<'_>> {
        r.head(&[score_heads(["n_ℓ", "route", "ρ"]), vec!["fit, s".into()]].concat());
        let mut best = Vec::new();
        for labels in &self.labels {
            for route in Route::ALL {
                let mut top: Option<(f64, Best)> = None;
                for rho in RIDGES {
                    let (g, time) = route.fit(&self.p, labels, rho, RANK, SWEEPS);
                    let score = self.score(&g, labels);
                    let count = labels.count().to_string();
                    let first = [&*count, route.name(), &*format!("{rho:.0e}")];
                    r.row(&[cells(first, score.cells()), vec![format!("{time:.1}")]].concat());
                    if top.as_ref().is_none_or(|t| score.held_out < t.0) {
                        let fit = Best {
                            labels,
                            route,
                            rho,
                            g,
                        };
                        top = Some((score.held_out, fit));
                    }
                }
                best.push(top.expect("RIDGES is not empty").1);
            }
        }
        best
    }

    /// The error of `best` per level, and the directions the labels excite there.
    fn per_level(&self, r: &mut Report, best: &[Best]) {
        let p = &self.p;
        let mut levels: Vec<String> = (0..p.tree.levels())
            .map(|l| format!("{l} ({})", p.block_columns(l)))
            .collect();
        levels.push("leaves".into());
        r.head(&cells(["n_ℓ", "route", "ρ"], levels.clone()));
        let errors = |g| p.level_errors(g).into_iter().map(sci).collect();
        let exact = format!("G at rank {RANK}");
        r.row(&cells(["–", &exact, "–"], errors(&self.exact)));
        for b in best {
            let (count, rho) = (b.labels.count().to_string(), format!("{:.0e}", b.rho));
            r.row(&cells([&count, b.route.name(), &rho], errors(&b.g)));
        }
        r.line("\nDirections the labels excite on a block's columns: the singular values of the");
        r.line("inputs there above 1e-2 / 1e-4 of the largest, the mean over the level.\n");
        r.head(&cells(["n_ℓ"], levels));
        for set in &self.labels {
            let counts = excited(p, &set.pairs.f).into_iter();
            let counts = counts.map(|(a, b)| format!("{a:.0} / {b:.0}")).collect();
            r.row(&cells([&set.count().to_string()], counts));
        }
    }

    /// The levels whose blocks have more columns than `most` labels, 0, …, cut − 1, replaced by
    /// G's own blocks in each fit of `best`, and the reverse.
    fn spliced(&self, r: &mut Report, best: &[Best], most: usize) {
        let levels = 0..self.p.tree.levels();
        let cut = levels.filter(|&l| self.p.block_columns(l) > most).count();
        let coarse = format!("levels 0–{}", cut - 1);
        r.head(&score_heads(["route", &coarse, "other levels"]));
        for b in best {
            for (coarse, fine, h) in [
                ("fitted", "fitted", b.g.clone()),
                ("exact", "fitted", splice(&self.exact, &b.g, cut)),
                ("fitted", "exact", splice(&b.g, &self.exact, cut)),
            ] {
                let score = self.score(&h, b.labels).cells();
                r.row(&cells([b.route.name(), coarse, fine], score));
            }
        }
    }

    /// The fits of `best` at other ranks.
    fn ranks(&self, r: &mut Report, best: &[Best]) {
        r.head(&score_heads(["route", "rank"]));
        for b in best {
            for k in RANKS {
                let (g, _) = b.route.fit(&self.p, b.labels, b.rho, k, SWEEPS);
                let score = self.score(&g, b.labels).cells();
                r.row(&cells([b.route.name(), &k.to_string()], score));
            }
        }
    }
}

/// Every table at one n.
fn study(r: &mut Report, n: usize) {
    let s = Study::new(n, clencurt(n).view());
    let (k, len, levels) = (k_default(n), s.p.len(), s.p.tree.levels());
    r.line(&format!(
        "\n## n = {n} (N = {len}, K = {k}, {} of {len} directions in the span, {levels} levels)",
        k * k
    ));
    r.line(&format!("\n### {n}.1 References and controls\n"));
    s.references(r);
    s.symmetry(r);

    let largest = LABELS.len() - 1;
    r.line(&format!(
        "\n### {n}.2 Sweeps of the in-structure fit (ρ = {SWEEPS_RIDGE:.0e})\n"
    ));
    let first = if n == FULL_STUDY { 0 } else { largest };
    s.sweeps(r, &s.labels[first..]);
    r.line(&format!(
        "\n### {n}.3 The fits (rank {RANK}, {SWEEPS} sweeps)\n"
    ));
    let best = s.fits(r);
    r.line(&format!(
        "\n### {n}.4 Relative error per level, at the ρ of least held-out error\n"
    ));
    s.per_level(r, &best);

    let last = &best[Route::ALL.len() * largest..];
    let most = LABELS[largest];
    r.line(&format!(
        "\n### {n}.5 What the undetermined levels cost (n_ℓ = {most})\n"
    ));
    s.spliced(r, last, most);
    if n == FULL_STUDY {
        r.line(&format!(
            "\n### {n}.6 Rank (n_ℓ = {most}, at the ρ of {n}.4)\n"
        ));
        s.ranks(r, last);
        r.line(&format!("\n### {n}.7 In the Euclidean norm (w = 1)\n"));
        let s = Study::new(n, Array1::ones(n).view());
        s.references(r);
        r.line("");
        s.fits(r);
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("usage: fit_study -- <out.md> [<n> ...]");
    let parse = |a: String| {
        a.parse()
            .unwrap_or_else(|_| panic!("n must be a number, got {a}"))
    };
    let mut ns: Vec<usize> = args.map(parse).collect();
    if ns.is_empty() {
        ns = vec![FULL_STUDY, 129];
    }
    let mut r = Report(File::create(&out).unwrap_or_else(|e| panic!("{out}: {e}")));
    r.line(&format!("Written by `fit_study` at {}.", git_commit()));
    for n in ns {
        let start = Instant::now();
        study(&mut r, n);
        let time = start.elapsed().as_secs_f64();
        r.line(&format!("\nn = {n} took {time:.0} s."));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::{gaussian, matvec, matvec_t};
    use ndarray::Axis;
    use sciml_rs::neural_operators::chebyshev::nodes;

    const N: usize = 9;
    const K: usize = 4;

    fn problem() -> Problem {
        Problem::new(N, K, clencurt(N).view(), 8)
    }

    /// L as a dense matrix, from its columns.
    fn dense_l(p: &Problem, transposed: bool) -> Array2<f64> {
        let n = p.len();
        let mut l = Array2::zeros((n, n));
        for (j, mut column) in l.columns_mut().into_iter().enumerate() {
            let mut e = Array1::zeros(n);
            e[j] = 1.0;
            column.assign(&p.laplacian(&e, transposed));
        }
        l
    }

    fn assert_close(a: ArrayView2<f64>, b: ArrayView2<f64>, tol: f64) {
        let e = norm((&a - &b).view()) / norm(b);
        assert!(e <= tol, "relative error {e:.1e} above {tol:.0e}");
    }

    /// Π as a dense matrix.
    fn dense_pi(p: &Problem) -> Array2<f64> {
        let eye = Array2::eye(p.len());
        let mut pi = Array2::zeros((p.len(), p.len()));
        for (mut row, e) in pi.outer_iter_mut().zip(eye.outer_iter()) {
            row.assign(&p.project(e));
        }
        pi
    }

    /// A well-conditioned nonsymmetric matrix.
    fn nonsymmetric(p: &Problem) -> Array2<f64> {
        gaussian(p.len(), p.len()) * 0.05 + Array2::from_diag(&p.jacobi) * 100.0
    }

    #[test]
    fn g_inverts_the_laplacian() {
        let p = problem();
        let l = dense_l(&p, false);
        assert_close(l.dot(&p.g).view(), Array2::eye(p.len()).view(), 1e-10);
        assert_close(dense_l(&p, true).view(), l.t(), 1e-13);
        let diagonal = l.diag().mapv(f64::recip);
        let e = (&diagonal - &p.jacobi).mapv(f64::abs);
        assert!(e.iter().all(|&e| e < 1e-13));
        // nearly symmetric, so the weights are w^½ on the left, not w^−½
        let skew = norm((&p.g - &p.g.t()).view()) / norm(p.g.view());
        assert!(skew < 0.05);
    }

    #[test]
    fn products_match_ndarrays() {
        let p = problem();
        let (a, x) = (nonsymmetric(&p), p.jacobi.clone());
        let column = |v: Array1<f64>| v.insert_axis(Axis(1));
        let (y, yt) = (a.dot(&x), a.t().dot(&x));
        assert_close(column(matvec(&a, &x)).view(), column(y).view(), 1e-14);
        assert_close(column(matvec_t(&a, &x)).view(), column(yt).view(), 1e-14);
    }

    #[test]
    fn kappa_matches_the_dense_svd() {
        let p = problem();
        let l = dense_l(&p, false);
        for dense in [
            Array2::eye(p.len()),
            Array2::from_diag(&p.jacobi),
            nonsymmetric(&p),
        ] {
            let sv = basis(dense.dot(&l).view()).sv;
            let exact = sv[0] / sv[sv.len() - 1];
            let kappa = p.kappa(dense);
            assert!(
                (kappa / exact - 1.0).abs() < 1e-3,
                "{kappa} against {exact}"
            );
        }
        assert!((p.kappa(p.g.clone()) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn pi_projects_on_the_sine_modes() {
        let p = problem();
        let pi = dense_pi(&p);
        assert_close(pi.t(), pi.view(), 1e-12);
        assert_close(pi.dot(&pi).view(), pi.view(), 1e-12);
        assert!((pi.diag().sum() - (K * K) as f64).abs() < 1e-10);
        let x = nodes(N);
        let sine =
            |k: usize, i: usize| (k as f64 * std::f64::consts::PI * (x[i + 1] + 1.0) / 2.0).sin();
        let mode =
            Array1::from_shape_fn(p.len(), |q| sine(2, q / p.m) * sine(K, q % p.m)) * &p.sqrt_w;
        let e = p.project(mode.view()) - &mode;
        assert!(e.dot(&e).sqrt() < 1e-12 * mode.dot(&mode).sqrt());
    }

    #[test]
    fn errors_and_tail_match_the_dense_ones() {
        let p = problem();
        let pi = dense_pi(&p);
        let off = Array2::eye(p.len()) - &pi;
        let a = nonsymmetric(&p);
        let e = &a - &p.g;
        let (on_span, off_span) = p.split_error(&a);
        let rel = |q: &Array2<f64>| norm(e.dot(q).view()) / norm(p.g.dot(q).view());
        assert!((on_span / rel(&pi) - 1.0).abs() < 1e-10);
        assert!((off_span / rel(&off) - 1.0).abs() < 1e-10);
        let tail = a.dot(&pi) + Array2::from_diag(&p.jacobi).dot(&off);
        assert_close(p.with_tail(a).view(), tail.view(), 1e-12);
    }

    #[test]
    fn unstructured_fits_the_labels_and_is_jacobi_off_them() {
        let p = problem();
        let f = gaussian(p.len(), 5);
        let labels = Labels::new(Pairs { u: p.g.dot(&f), f });
        let dense = unstructured(&p, &labels);
        let Pairs { f, u } = &labels.pairs;
        assert_close(dense.dot(f).view(), u.view(), 1e-10);
        let q = &labels.svd.q;
        let off = Array2::eye(p.len()) - q.dot(&q.t());
        let jacobi = Array2::from_diag(&p.jacobi).dot(&off);
        assert_close(dense.dot(&off).view(), jacobi.view(), 1e-12);
        let (right, both) = undetermined(&p, &labels);
        let total = norm(p.g.view());
        assert!((right - norm(p.g.dot(&off).view()) / total).abs() < 1e-10);
        assert!((both - norm(off.dot(&p.g).dot(&off).view()) / total).abs() < 1e-10);
    }

    #[test]
    fn exact_hodlr_matches_from_dense() {
        // n = 17: the root's blocks are 112 × 113, past the randomised path's threshold
        let p = Problem::new(17, 8, clencurt(17).view(), 16);
        let truncation = Truncation {
            max_rank: 5,
            rel_tol: 0.0,
        };
        let reference = Hodlr::from_dense(p.g.view(), p.tree.clone(), truncation);
        let exact = p.exact_hodlr(5);
        assert_close(exact.to_dense().view(), reference.to_dense().view(), 1e-8);

        let full = p.exact_hodlr(usize::MAX / 4);
        assert!(p.level_errors(&full).iter().all(|&e| e < 1e-12));
        let errors = p.level_errors(&splice(&exact, &full, 1));
        assert!(errors[1..].iter().all(|&e| e < 1e-12));
        // the spliced matrix differs from G on the root's two blocks only
        let g =
            p.g.select(Axis(0), p.tree.perm())
                .select(Axis(1), p.tree.perm());
        let (c1, c2) = p.tree.children(0, 0);
        let (a, b) = (g.slice(s![c1.clone(), c2.clone()]), g.slice(s![c2, c1]));
        let root = norm(a).hypot(norm(b));
        let difference = dense(&splice(&exact, &full, 1)) - &p.g;
        assert!((errors[0] / (norm(difference.view()) / root) - 1.0).abs() < 1e-8);
    }

    #[test]
    fn singular_preconditioners_have_infinite_kappa() {
        let p = problem();
        // zero off the span, up to rounding
        assert!(p.kappa(p.g.dot(&dense_pi(&p))).is_infinite());
    }

    #[test]
    fn mean_error_is_the_mean_relative_error() {
        let p = problem();
        let g = p.exact_hodlr(usize::MAX / 4);
        let f = gaussian(p.len(), 2);
        let mut u = p.g.dot(&f);
        // labels 1 and 3 times the true ones: errors 0 and 2/3
        u.column_mut(1).mapv_inplace(|x| 3.0 * x);
        assert!((Pairs { f, u }.mean_error(&g) - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn excited_counts_the_inputs_rank_on_each_cluster() {
        let p = problem();
        // 49 independent inputs fill every cluster: the mean cluster size, 49 / 2 at the root's
        // children, 49 / 2^L at the leaves and at the finest blocks
        let (f, levels) = (gaussian(p.len(), p.len()), p.tree.levels());
        let counts = excited(&p, &f);
        let leaf = 49.0 / (1 << levels) as f64;
        assert_eq!(counts.len(), levels + 1);
        assert_eq!(counts[0].1, 24.5);
        assert_eq!((counts[levels - 1].1, counts[levels].1), (leaf, leaf));
        // multiples of one input excite one direction everywhere
        let one = f.slice(s![.., ..1]).dot(&Array2::ones((1, 5)));
        assert!(excited(&p, &one).iter().all(|&c| c == (1.0, 1.0)));
    }
}
