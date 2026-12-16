//! CK0.4 (docs/preconditioning/tasks/CK0.4.md): C4, a Nyström preconditioner of the whole
//! B-sample matrix, against its columns ℓ as B grows, and whether ℓ ≤ [`ALLOWED`] serves.

use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2, s};
use ndarray_npy::read_npy;

use super::linalg::{nystrom_factor, sine_diagonal};
use super::measure::{Kernels, Store, mean_of};
use super::rule::{
    ALLOWED, COLUMNS, COST_BAR, Case, FULL_BATCH, KAPPA_BAR, Point, REFRESH, STEP_CAP, verdict,
};
use super::system::{Arithmetic, Basis, System, cg, kappa, white};
use super::tables::{count, per_lambda, sci, summary, table};
use super::{B, BATCHES, CG_TOL, LAMBDAS, SEED, shifts};

/// The column draws, seeds [`SEED`]`..`, for ℓ ≤ [`ALLOWED`]; one above.
const DRAWS: u64 = 3;
/// The CG cap.
const CAP: usize = 1000;
/// Seed of the white right-hand side.
const WHITE_SEED: u64 = 100;

/// What is measured: no preconditioner, C1, or C4 from one draw of ℓ columns.
enum Candidate {
    None,
    C1,
    C4 { l: usize, draw: u64 },
}

impl Candidate {
    fn all() -> Vec<Self> {
        let draws = |l: usize| 0..if l <= ALLOWED { DRAWS } else { 1 };
        let c4 = COLUMNS
            .iter()
            .flat_map(|&l| draws(l).map(move |draw| Self::C4 { l, draw }));
        [Self::None, Self::C1].into_iter().chain(c4).collect()
    }

    fn key(&self) -> String {
        match self {
            Self::None => "none 0".into(),
            Self::C1 => "c1 0".into(),
            Self::C4 { l, draw } => format!("c4-{l} {draw}"),
        }
    }

    /// From the matrix `k` of the samples on the s × s grid.
    fn basis(&self, k: &Array2<f64>, s: usize) -> Basis {
        let m = s * s;
        match *self {
            Self::None => Basis::none(m),
            Self::C1 => {
                let own = k
                    .exact_chunks((m, m))
                    .into_iter()
                    .step_by(k.nrows() / m + 1);
                Basis::per_sample(sine_diagonal(mean_of(own).view(), s))
            }
            Self::C4 { l, draw } => {
                Basis::low_rank(nystrom_factor(k.view(), l, SEED + draw).view())
            }
        }
    }
}

/// The [`Store`]'s first line.
fn settings() -> String {
    format!(
        "# CK0.4 batches={BATCHES:?} lambdas={LAMBDAS:?} columns={COLUMNS:?} draws={DRAWS} \
         allowed={ALLOWED} cg_tol={CG_TOL} cg_cap={CAP} seed={SEED} white={WHITE_SEED}\n"
    )
}

/// The [`Store`]'s keys, `l` the index of λ and `arm` a [`Candidate::key`] or its part before the
/// draw. κ, and CG on the residual, on white noise and on K times it:
fn own_key(b: usize, l: usize, arm: &str) -> String {
    format!("{b} {l} {arm}")
}

/// The count on the residual without rounding, [`Arithmetic::Reorthogonalised`].
fn exact_key(b: usize, l: usize, arm: &str) -> String {
    format!("exact {b} {l} {arm}")
}

/// The best c'/c of a half-decade scan of P's shift, and its count on the residual.
fn scan_key(b: usize, l: usize, arm: &str) -> String {
    format!("scan {b} {l} {arm}")
}

/// κ at the smallest B with CK0.3's shift 100λ.
fn check_key(l: usize, arm: &str) -> String {
    format!("check {l} {arm}")
}

/// Every measurement at batch `b` not yet in the store.
fn measure(kernels: &Kernels, store: &mut Store, b: usize) {
    let candidates = Candidate::all();
    let scanned = ["c1 0".to_owned(), format!("c4-{ALLOWED} 0")];
    let checked =
        |arm: &str| b == BATCHES[0] && (arm == "none 0" || scanned.iter().any(|s| s == arm));
    let lambdas = 0..LAMBDAS.len();
    let finished = lambdas.clone().all(|l| {
        candidates.iter().all(|candidate| {
            let arm = candidate.key();
            store.has(&own_key(b, l, &arm))
                && store.has(&exact_key(b, l, &arm))
                && (!scanned.contains(&arm) || store.has(&scan_key(b, l, &arm)))
                && (!checked(&arm) || store.has(&check_key(l, &arm)))
        })
    });
    if finished {
        return;
    }
    let k = kernels.batch_matrix(b);
    let path = kernels.dir.join("residual.npy");
    let residuals: Array2<f32> =
        read_npy(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let residual = Array1::from_iter(residuals.slice(s![..b, ..]).iter().map(|&r| f64::from(r)));
    let bases: Vec<(String, Basis)> = candidates
        .iter()
        .map(|candidate| (candidate.key(), candidate.basis(&k, kernels.s)))
        .collect();
    let mut system = System::new(k);
    let noise = white(residual.len(), WHITE_SEED);
    let smooth = system.apply(noise.view());
    for l in lambdas {
        let c = b as f64 * LAMBDAS[l];
        system.shift(c);
        for (arm, basis) in &bases {
            store.measure(&own_key(b, l, arm), || {
                let on = |rhs| cg(&system, basis, c, rhs, CAP, Arithmetic::Plain) as f64;
                [
                    kappa(&system, basis, c),
                    on(&residual),
                    on(&noise),
                    on(&smooth),
                ]
            });
            store.measure(&exact_key(b, l, arm), || {
                [cg(
                    &system,
                    basis,
                    c,
                    &residual,
                    CAP,
                    Arithmetic::Reorthogonalised,
                ) as f64]
            });
        }
        for (arm, basis) in bases.iter().filter(|x| scanned.contains(&x.0)) {
            let own: [f64; 4] = store.get(&own_key(b, l, arm));
            store.measure(&scan_key(b, l, arm), || {
                let top = basis.w.iter().copied().fold(0.0, f64::max);
                let mut best = (1.0, own[1] as usize);
                for half_decades in 1.. {
                    let factor = 10f64.powf(f64::from(half_decades) / 2.0);
                    if factor * c > top {
                        break;
                    }
                    // Given up once it is no better than the best so far.
                    let n = cg(
                        &system,
                        basis,
                        factor * c,
                        &residual,
                        best.1,
                        Arithmetic::Plain,
                    );
                    if n < best.1 {
                        best = (factor, n);
                    }
                }
                [best.0, best.1 as f64]
            });
        }
        if b == BATCHES[0] {
            let c = shifts()[l];
            system.shift(c);
            for (arm, basis) in bases.iter().filter(|x| checked(&x.0)) {
                store.measure(&check_key(l, arm), || [kappa(&system, basis, c)]);
            }
        }
    }
}

/// Measures every B of [`BATCHES`] on each directory, the smaller first, and writes the tables.
pub fn nystrom(out: &Path, dirs: &[PathBuf]) {
    let mut measured: Vec<(Kernels, Store)> = dirs
        .iter()
        .map(|d| (Kernels::open(d), Store::open(d, &settings())))
        .collect();
    for b in BATCHES {
        for (kernels, store) in &mut measured {
            measure(kernels, store, b);
        }
    }
    let cases = |arithmetic: Arithmetic| -> Vec<Vec<Case>> {
        let at = |l| {
            measured
                .iter()
                .map(move |(_, store)| case(store, l, arithmetic))
        };
        (0..LAMBDAS.len()).map(|l| at(l).collect()).collect()
    };
    let (plain, exact) = (
        cases(Arithmetic::Plain),
        cases(Arithmetic::Reorthogonalised),
    );
    let mut md = format!(
        "**By the plan's rule, C4 with ℓ ≤ {ALLOWED}: {}.**\n\nThe same rule on the counts without \
         rounding, a diagnostic added after the plan: {}.\n",
        verdict(&plain),
        verdict(&exact)
    );
    md += &judged_table("The rule", &measured, &plain);
    md += &judged_table("The rule on counts without rounding", &measured, &exact);
    md += &exact_table(&measured);
    for (kernels, store) in &measured {
        md += &arms_table(kernels, store);
    }
    md += &scan_table(&measured);
    md += &check_table(&measured);
    std::fs::write(out, md).expect("write the tables");
    println!("wrote {}", out.display());
}

/// The case of λ's index `l`, with the CG counts of `arithmetic`.
fn case(store: &Store, l: usize, arithmetic: Arithmetic) -> Case {
    let worst = |arm: &str| -> Vec<Point> {
        let at = |&b: &usize| {
            let own: Vec<[f64; 4]> = store.all(&own_key(b, l, arm));
            let counts: Vec<f64> = match arithmetic {
                Arithmetic::Plain => own.iter().map(|d| d[1]).collect(),
                Arithmetic::Reorthogonalised => exact_counts(store, b, l, arm),
            };
            let kappas = own.iter().map(|d| d[0]);
            // `f64::max` would pass over a NaN.
            assert!(
                kappas
                    .clone()
                    .chain(counts.iter().copied())
                    .all(f64::is_finite)
            );
            Point {
                kappa: kappas.fold(0.0, f64::max),
                cg: counts.into_iter().fold(0.0, f64::max),
            }
        };
        BATCHES.iter().map(at).collect()
    };
    Case {
        none: worst("none"),
        c1: worst("c1"),
        c4: COLUMNS.iter().map(|n| worst(&format!("c4-{n}"))).collect(),
    }
}

/// The draws' counts without rounding.
fn exact_counts(store: &Store, b: usize, l: usize, arm: &str) -> Vec<f64> {
    let counts: Vec<[f64; 1]> = store.all(&exact_key(b, l, arm));
    counts.into_iter().flatten().collect()
}

/// The arms in the tables: (label, key without the draw).
fn labelled() -> Vec<(String, String)> {
    let c4 = COLUMNS.map(|l| (format!("C4, ℓ = {l}"), format!("c4-{l}")));
    [("none".into(), "none".into()), ("C1".into(), "c1".into())]
        .into_iter()
        .chain(c4)
        .collect()
}

/// The cells of `value(l)` over λ's index, joined by `between`.
fn over_lambdas(value: impl Fn(usize) -> String, between: &str) -> String {
    let cells: Vec<String> = (0..LAMBDAS.len()).map(value).collect();
    cells.join(between)
}

fn exact_table(measured: &[(Kernels, Store)]) -> String {
    let mut rows = Vec::new();
    for (kernels, store) in measured {
        for (label, arm) in labelled() {
            for b in BATCHES {
                let cells =
                    over_lambdas(|l| summary(exact_counts(store, b, l, &arm), count), " | ");
                rows.push(format!("`{}` | {label} | {b} | {cells}", kernels.run));
            }
        }
    }
    let text = "CG iterations on the residual with every residual reorthogonalised against all \
                before it, the count of exact arithmetic; otherwise as the tables below.";
    let columns = format!("run | preconditioner | B | {}", per_lambda("CG"));
    table("CG without rounding", text, &columns, rows)
}

fn judged_table(title: &str, measured: &[(Kernels, Store)], cases: &[Vec<Case>]) -> String {
    let mut rows = Vec::new();
    for (runs, lambda) in cases.iter().zip(LAMBDAS) {
        for (case, (kernels, _)) in runs.iter().zip(measured) {
            let head = format!("{lambda:e} | `{}`", kernels.run);
            for (i, l) in COLUMNS.iter().enumerate() {
                let j = case.judge(i);
                let outcome = if case.needs_none() {
                    "needs no preconditioner".to_owned()
                } else if j.failed.is_empty() {
                    "serves".to_owned()
                } else {
                    let failed: Vec<String> = j.failed.iter().map(usize::to_string).collect();
                    format!("fails {}", failed.join(", "))
                };
                rows.push(format!(
                    "{head} | {l} | {} | {:.2} | {} | {:.2} | {outcome}",
                    sci(j.kappa_ratio),
                    j.cost_ratio,
                    count(j.full_cg),
                    j.full_cost_ratio
                ));
            }
        }
    }
    let text = format!(
        "The plan's conditions, C4 by its worst draw: 1, κ(C4)/κ(C1) ≤ {KAPPA_BAR} at every B; \
         2, t(C4)/t(rival) ≤ {COST_BAR} at every B, t the CG iterations on the residual plus the \
         construction's products over {REFRESH} steps; 3, both N(C4) ≤ {STEP_CAP} and 2's ratio \
         when extrapolated to B = {FULL_BATCH}. Only ℓ ≤ {ALLOWED} counts for the verdict."
    );
    let columns = "λ | run | ℓ | largest κ(C4)/κ(C1) | largest t(C4)/t(rival) | N(C4) at B = 100 | \
                   t(C4)/t(rival) at B = 100 | outcome";
    table(title, &text, columns, rows)
}

fn arms_table(kernels: &Kernels, store: &Store) -> String {
    let mut rows = Vec::new();
    for (label, arm) in labelled() {
        for b in BATCHES {
            let cells = |what: usize, show: fn(f64) -> String, between: &str| {
                let draws = |l| store.all::<[f64; 4]>(&own_key(b, l, &arm));
                over_lambdas(|l| summary(draws(l).iter().map(|d| d[what]), show), between)
            };
            rows.push(format!(
                "{label} | {b} | {} | {} | {} | {}",
                cells(0, sci, " | "),
                cells(1, count, " | "),
                cells(2, count, " / "),
                cells(3, count, " / ")
            ));
        }
    }
    let text = format!(
        "P's shift is the system's, c = Bλ. CG to ‖b − (K + cI)y‖ ≤ {CG_TOL}‖b‖, {CAP} the cap; on \
         white noise and on K times it, the counts at the three λ. C4: the geometric mean and \
         the range over {DRAWS} column draws, one draw above ℓ = {ALLOWED}."
    );
    let columns = format!(
        "preconditioner | B | {} | {} | CG, white | CG, smooth",
        per_lambda("κ"),
        per_lambda("CG, residual")
    );
    let title = format!("κ and CG as B grows: `{}`", kernels.run);
    table(&title, &text, &columns, rows)
}

fn scan_table(measured: &[(Kernels, Store)]) -> String {
    let mut rows = Vec::new();
    for (kernels, store) in measured {
        for (label, arm) in [("C1", "c1".to_owned()), ("C4", format!("c4-{ALLOWED}"))] {
            for b in BATCHES {
                let cells = |l| {
                    let own: [f64; 4] = store.get(&own_key(b, l, &format!("{arm} 0")));
                    let [factor, best]: [f64; 2] = store.get(&scan_key(b, l, &format!("{arm} 0")));
                    format!("{} → {} at {factor:.0e}", count(own[1]), count(best))
                };
                let cells = over_lambdas(cells, " | ");
                rows.push(format!("`{}` | {label} | {b} | {cells}", kernels.run));
            }
        }
    }
    let text = format!(
        "CG iterations on the residual with P's shift c → with the best c' of a half-decade scan \
         from c to the largest eigenvalue of P's approximation, chosen in hindsight, at c'/c. \
         C4 at ℓ = {ALLOWED}, the first draw."
    );
    let columns = format!("run | preconditioner | B | {}", per_lambda("CG"));
    table("The scan of P's shift", &text, &columns, rows)
}

fn check_table(measured: &[(Kernels, Store)]) -> String {
    let mut rows = Vec::new();
    for (kernels, store) in measured {
        for (label, arm) in [
            ("none", "none".to_owned()),
            ("C1", "c1".into()),
            ("C4", format!("c4-{ALLOWED}")),
        ] {
            let kappa = |l| store.get::<[f64; 1]>(&check_key(l, &format!("{arm} 0")))[0];
            let cells = over_lambdas(|l| sci(kappa(l)), " | ");
            rows.push(format!("`{}` | {label} | {cells}", kernels.run));
        }
    }
    let text = format!(
        "κ at B = {} with CK0.3's shift {B}λ and, for C4, its {ALLOWED} columns, by this \
         task's code path.",
        BATCHES[0]
    );
    let columns = format!("run | preconditioner | {}", per_lambda("κ"));
    table("Check against CK0.3", &text, &columns, rows)
}
