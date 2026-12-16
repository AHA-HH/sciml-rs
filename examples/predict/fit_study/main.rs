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
//! the tables as Markdown to `<out.md>`; the judgement on them is
//! `docs/fitted-residual/results/CF0.2.md`. Needs the Poisson datasets: see
//! datasets/README.md.

mod dense;
mod problem;

use std::fmt::Write as _;
use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView2, s};
use sciml_rs::neural_operators::{
    chebyshev::clencurt,
    data::loaders::poisson::subset_indices,
    hmatrix::{Hodlr, Truncation, fit_in_structure, fit_then_compress},
    pde::poisson::grf::k_default,
    utils::backend::git_commit,
};

use dense::{basis, dense, norm};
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
/// A condition number above this is reported as singular to working precision.
const SINGULAR: f64 = 1e14;

// --- the fits ------------------------------------------------------------------------------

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
    fn fit(self, p: &Problem, labels: &Pairs, rho: f64, k: usize, sweeps: usize) -> (Hodlr, f64) {
        let start = Instant::now();
        let ridge = rho * norm(labels.f.view()).powi(2);
        let (f, u) = (labels.f.view(), labels.u.view());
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
    const HEADER: &str = "misfit | held-out | on span | off span | κ P3a | κ P3b | κ labels' span";
    const RULE: &str = "--- | --- | --- | --- | --- | --- | ---";

    fn new(p: &Problem, g: &Hodlr, labels: &Pairs, held_out: &Pairs) -> Self {
        let fit = dense(g);
        let (on, off) = p.split_error(&fit);
        let tail = p.with_tail(fit.clone());
        let q = basis(labels.f.view()).0;
        Self {
            misfit: labels.mean_error(g),
            held_out: held_out.mean_error(g),
            on,
            off,
            kappa_a: p.kappa(fit),
            kappa_b: p.kappa(tail),
            kappa_labels: p.kappa(p.on_span_of(&q, g.apply(q.view()))),
        }
    }

    fn cells(&self) -> String {
        format!(
            "{:.1e} | {:.1e} | {:.1e} | {:.1e} | {} | {} | {}",
            self.misfit,
            self.held_out,
            self.on,
            self.off,
            kappa_cell(self.kappa_a),
            kappa_cell(self.kappa_b),
            kappa_cell(self.kappa_labels)
        )
    }
}

fn kappa_cell(kappa: f64) -> String {
    if kappa < SINGULAR {
        format!("{kappa:.1e}")
    } else {
        "singular".into()
    }
}

/// P = U F⁺ on the labels' own span and Jacobi off it: labels without a hierarchical matrix.
fn unstructured(p: &Problem, labels: &Pairs) -> Array2<f64> {
    let (q, sv, v) = basis(labels.f.view());
    p.on_span_of(&q, labels.u.dot(&(v / &sv)))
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
            let sv = basis(f.slice(s![p.tree.cluster(l, i), ..])).1;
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
fn undetermined(p: &Problem, labels: &Pairs) -> (f64, f64) {
    let q = basis(labels.f.view()).0;
    let (gq, qg) = (p.g.dot(&q), q.t().dot(&p.g));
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

/// The report so far, echoed to stderr as it grows.
struct Report(String);

impl Report {
    fn line(&mut self, line: &str) {
        eprintln!("{line}");
        writeln!(self.0, "{line}").expect("writing to a String");
    }
}

/// The main table in `p`'s norm; returns each (n_ℓ, route)'s Ĝ at the ρ of least held-out
/// error.
fn main_table(
    r: &mut Report,
    p: &Problem,
    labels: &[Pairs],
    held_out: &Pairs,
) -> Vec<(usize, Route, f64, Hodlr)> {
    r.line(&format!("| n_ℓ | route | ρ | {} | fit, s |", Score::HEADER));
    r.line(&format!("| --- | --- | --- | {} | --- |", Score::RULE));
    let mut best = Vec::new();
    for set in labels {
        for route in Route::ALL {
            let mut top: Option<(f64, f64, Hodlr)> = None;
            for rho in RIDGES {
                let (g, time) = route.fit(p, set, rho, RANK, SWEEPS);
                let score = Score::new(p, &g, set, held_out);
                r.line(&format!(
                    "| {} | {} | {rho:.0e} | {} | {time:.1} |",
                    set.f.ncols(),
                    route.name(),
                    score.cells()
                ));
                if top.as_ref().is_none_or(|t| score.held_out < t.0) {
                    top = Some((score.held_out, rho, g));
                }
            }
            let (_, rho, g) = top.expect("RIDGES is not empty");
            best.push((set.f.ncols(), route, rho, g));
        }
    }
    best
}

/// κ of P0, P4 and the controls in `p`'s norm.
fn references(r: &mut Report, p: &Problem, labels: &[Pairs], exact: &Hodlr) {
    r.line("| P | κ(P L) | against κ(L) |");
    r.line("| --- | --- | --- |");
    let raw = p.kappa(Array2::eye(p.len()));
    let mut row = |name: &str, a: Array2<f64>| {
        let kappa = p.kappa(a);
        let cell = kappa_cell(kappa);
        r.line(&format!("| {name} | {cell} | {:.1e} |", raw / kappa));
    };
    row("P0, the raw residual", Array2::eye(p.len()));
    row("P4, Jacobi", Array2::from_diag(&p.jacobi));
    row(
        "P3b's ceiling: G on the span, Jacobi off it",
        p.with_tail(p.g.clone()),
    );
    row("format: G's HODLR form at rank 20", dense(exact));
    row("format, with P3b's tail", p.with_tail(dense(exact)));
    for set in labels {
        let name = format!("no structure, {} labels", set.f.ncols());
        row(&name, unstructured(p, set));
    }
}

/// Every table at one n.
fn study(r: &mut Report, n: usize) {
    let k = k_default(n);
    let p = Problem::new(n, k, clencurt(n).view(), LEAF);
    let load = |p: &Problem| {
        let train = p.pairs(n, "train", N_TRAIN);
        let labels = LABELS.map(|l| train.subset(&subset_indices(N_TRAIN, l, SUBSET_SEED)));
        (labels, p.pairs(n, "test", N_TEST))
    };
    let (labels, held_out) = load(&p);
    let levels = p.tree.levels();
    r.line(&format!(
        "\n## n = {n} (N = {}, K = {k}, {} of {} directions in the span, {levels} levels)\n",
        p.len(),
        k * k,
        p.len()
    ));

    r.line(&format!("### {n}.1 References and controls\n"));
    let exact = p.exact_hodlr(RANK);
    references(r, &p, &labels, &exact);

    let asymmetry = norm((&p.g - &p.g.t()).view()) / norm(p.g.view());
    r.line(&format!("\n‖G − Gᵀ‖_F / ‖G‖_F = {asymmetry:.1e}.\n"));
    r.line("| n_ℓ | undetermined part of G | left if G is symmetric |");
    r.line("| --- | --- | --- |");
    for set in &labels {
        let (right, both) = undetermined(&p, set);
        r.line(&format!("| {} | {right:.1e} | {both:.1e} |", set.f.ncols()));
    }

    r.line(&format!(
        "\n### {n}.2 Sweeps of the in-structure fit (ρ = {SWEEPS_RIDGE:.0e})\n"
    ));
    r.line(&format!("| n_ℓ | sweeps | {} | fit, s |", Score::HEADER));
    r.line(&format!("| --- | --- | {} | --- |", Score::RULE));
    // past n = 65 only the largest label set: about 5 s a sweep at n = 129
    let swept = if n == 65 {
        &labels[..]
    } else {
        &labels[LABELS.len() - 1..]
    };
    for set in swept {
        for sweeps in SWEEP_COUNTS {
            let (g, time) = Route::InStructure.fit(&p, set, SWEEPS_RIDGE, RANK, sweeps);
            let cells = Score::new(&p, &g, set, &held_out).cells();
            r.line(&format!(
                "| {} | {sweeps} | {cells} | {time:.1} |",
                set.f.ncols()
            ));
        }
    }

    r.line(&format!(
        "\n### {n}.3 The fits (rank {RANK}, {SWEEPS} sweeps)\n"
    ));
    let best = main_table(r, &p, &labels, &held_out);

    r.line(&format!(
        "\n### {n}.4 Relative error per level, at the ρ of least held-out error\n"
    ));
    let heads: Vec<String> = (0..levels)
        .map(|l| format!("{l} ({})", p.block_columns(l)))
        .collect();
    r.line(&format!(
        "| n_ℓ | route | ρ | {} | leaves |",
        heads.join(" | ")
    ));
    r.line(&format!(
        "| --- | --- | --- |{} --- |",
        " --- |".repeat(levels)
    ));
    let level_row = |r: &mut Report, name: String, g: &Hodlr| {
        let cells: Vec<String> = p
            .level_errors(g)
            .iter()
            .map(|e| format!("{e:.1e}"))
            .collect();
        r.line(&format!("| {name} | {} |", cells.join(" | ")));
    };
    level_row(r, "– | G at rank 20 | –".into(), &exact);
    for (l, route, rho, g) in &best {
        level_row(r, format!("{l} | {} | {rho:.0e}", route.name()), g);
    }
    r.line("\nDirections the labels excite on a block's columns (singular values of the inputs");
    r.line("there above 1e-2 / 1e-4 of the largest, the mean over the level):\n");
    r.line(&format!("| n_ℓ | {} | leaves |", heads.join(" | ")));
    r.line(&format!("| --- |{} --- |", " --- |".repeat(levels)));
    for set in &labels {
        let counts = excited(&p, &set.f);
        let cells: Vec<String> = counts
            .iter()
            .map(|(a, b)| format!("{a:.0} / {b:.0}"))
            .collect();
        r.line(&format!("| {} | {} |", set.f.ncols(), cells.join(" | ")));
    }

    let most = LABELS[LABELS.len() - 1];
    // The levels with a block of more columns than labels are the first `cut`.
    let cut = (0..levels).filter(|&l| p.block_columns(l) > most).count();
    r.line(&format!(
        "\n### {n}.5 What the undetermined levels cost (n_ℓ = {most}; levels 0–{} undetermined)\n",
        cut - 1
    ));
    r.line(&format!(
        "| route | levels 0–{} | other levels | {} |",
        cut - 1,
        Score::HEADER
    ));
    r.line(&format!("| --- | --- | --- | {} |", Score::RULE));
    let set = &labels[LABELS.len() - 1];
    for (_, route, _, g) in best.iter().filter(|b| b.0 == most) {
        for (coarse, fine, h) in [
            ("fitted", "fitted", g.clone()),
            ("exact", "fitted", splice(&exact, g, cut)),
            ("fitted", "exact", splice(g, &exact, cut)),
        ] {
            let cells = Score::new(&p, &h, set, &held_out).cells();
            r.line(&format!(
                "| {} | {coarse} | {fine} | {cells} |",
                route.name()
            ));
        }
    }

    if n != 65 {
        return;
    }
    r.line(&format!(
        "\n### {n}.6 Rank (n_ℓ = {most}, each route's ρ of 65.3)\n"
    ));
    r.line(&format!("| route | rank | {} |", Score::HEADER));
    r.line(&format!("| --- | --- | {} |", Score::RULE));
    for (_, route, rho, _) in best.iter().filter(|b| b.0 == most) {
        for k in RANKS {
            let (g, _) = route.fit(&p, set, *rho, k, SWEEPS);
            let cells = Score::new(&p, &g, set, &held_out).cells();
            r.line(&format!("| {} | {k} | {cells} |", route.name()));
        }
    }

    r.line(&format!(
        "\n### {n}.7 The same in the Euclidean norm (w = 1)\n"
    ));
    let p = Problem::new(n, k, Array1::ones(n).view(), LEAF);
    let (labels, held_out) = load(&p);
    references(r, &p, &labels, &p.exact_hodlr(RANK));
    r.line("");
    main_table(r, &p, &labels, &held_out);
}

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("usage: fit_study -- <out.md> [<n> ...]");
    let mut ns: Vec<usize> = args
        .map(|a| {
            a.parse()
                .unwrap_or_else(|_| panic!("n must be a number, got {a}"))
        })
        .collect();
    if ns.is_empty() {
        ns = vec![65, 129];
    }
    let mut r = Report(String::new());
    r.line(&format!("Written by `fit_study` at {}.", git_commit()));
    for n in ns {
        let start = Instant::now();
        study(&mut r, n);
        r.line(&format!(
            "\nn = {n} took {:.0} s.",
            start.elapsed().as_secs_f64()
        ));
        std::fs::write(&out, &r.0).unwrap_or_else(|e| panic!("{out}: {e}"));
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
            let sv = basis(dense.dot(&l).view()).1;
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
        let labels = Pairs { u: p.g.dot(&f), f };
        let dense = unstructured(&p, &labels);
        assert_close(dense.dot(&labels.f).view(), labels.u.view(), 1e-10);
        let q = basis(labels.f.view()).0;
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
        assert_close(exact.to_dense().view(), reference.to_dense().view(), 1e-6);
        assert!(p.kappa(dense(&exact)) > 1.0);

        let full = p.exact_hodlr(usize::MAX / 4);
        assert!(p.level_errors(&full).iter().all(|&e| e < 1e-12));
        let errors = p.level_errors(&splice(&exact, &full, 1));
        assert!(errors[0] > 1e-9 && errors[1..].iter().all(|&e| e < 1e-12));
    }

    #[test]
    fn excited_counts_the_inputs_rank_on_each_cluster() {
        let p = problem();
        // 5 independent pairs on the root's children, of 21 points or more
        let f = gaussian(p.len(), 5);
        assert_eq!(excited(&p, &f)[0].1, 5.0);
        // multiples of one input excite one direction everywhere
        let one = f.slice(s![.., ..1]).dot(&Array2::ones((1, 5)));
        assert!(excited(&p, &one).iter().all(|&c| c == (1.0, 1.0)));
    }
}
