//! CK0.4 (docs/preconditioning/tasks/CK0.4.md): C4, a Nyström preconditioner of the whole
//! B-sample matrix, against its columns ℓ as B grows, and whether ℓ ≤ [`ALLOWED`] serves.

use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2, s};
use ndarray_npy::read_npy;

use super::linalg::{nystrom_factor, sine_diagonal};
use super::measure::{Kernels, Store};
use super::system::{Basis, System, cg, kappa, white};
use super::tables::{count, per_lambda, sci, summary, table};
use super::{B, BATCHES, CG_TOL, LAMBDAS, SEED, shifts};

/// C4's columns ℓ.
const COLUMNS: [usize; 5] = [50, 100, 200, 400, 800];
/// The verdict's largest ℓ.
const ALLOWED: usize = 200;
/// The column draws, seeds [`SEED`]`..`, for ℓ ≤ [`ALLOWED`]; one above.
const DRAWS: u64 = 3;
/// The CG cap.
const CAP: usize = 1000;
/// T, the steps between two constructions (D4's default).
const REFRESH: f64 = 10.0;
/// C1's construction in batch products, the fewest probes of proposal §5.1.
const C1_PRODUCTS: f64 = 10.0;
/// Plain CG within this many iterations needs no preconditioner.
const FEW: f64 = 20.0;
/// The largest κ(C4)/κ(C1) and t(C4)/t(rival) that serve.
const KAPPA_BAR: f64 = 0.1;
const COST_BAR: f64 = 0.5;
/// The batch the counts are extrapolated to, and the most CG iterations C4 may need there
/// (D5's cap).
const FULL_BATCH: f64 = B;
const STEP_CAP: f64 = 150.0;
/// Seed of the white right-hand side.
const WHITE_SEED: u64 = 100;

/// The batch products of C4's construction: a VJP on one sample and a J v on all B per column.
fn c4_products(l: usize, b: usize) -> f64 {
    (1.0 + 1.0 / b as f64) * l as f64 / 2.0
}

/// An arm at one B, or C4's worst draw: κ and the CG iterations on the residual.
#[derive(Clone, Copy, Debug)]
struct Point {
    kappa: f64,
    cg: f64,
}

/// One (run, λ) as B grows over [`BATCHES`].
struct Case {
    none: Vec<Point>,
    c1: Vec<Point>,
    /// Per ℓ of [`COLUMNS`].
    c4: Vec<Vec<Point>>,
}

/// C4 at one ℓ against the plan's three conditions.
#[derive(Debug, PartialEq)]
struct Judged {
    /// The largest κ(C4)/κ(C1) over B.
    kappa_ratio: f64,
    /// The largest t(C4)/t(rival) over B.
    cost_ratio: f64,
    /// N(C4) extrapolated to [`FULL_BATCH`], and t(C4)/t(rival) there.
    full_cg: f64,
    full_cost_ratio: f64,
    /// The numbers of the conditions that fail.
    failed: Vec<usize>,
}

/// a Bᵠ, the least-squares fit in logarithms to `n` over [`BATCHES`], at [`FULL_BATCH`].
fn extrapolate(n: impl Iterator<Item = f64>) -> f64 {
    let points: Vec<(f64, f64)> = BATCHES
        .iter()
        .zip(n)
        .map(|(&b, n)| ((b as f64).ln(), n.ln()))
        .collect();
    let m = points.len() as f64;
    let (x, y) = points
        .iter()
        .fold((0.0, 0.0), |s, p| (s.0 + p.0 / m, s.1 + p.1 / m));
    let slope = points.iter().map(|p| (p.0 - x) * (p.1 - y)).sum::<f64>()
        / points.iter().map(|p| (p.0 - x).powi(2)).sum::<f64>();
    (y + slope * (FULL_BATCH.ln() - x)).exp()
}

impl Case {
    fn needs_none(&self) -> bool {
        self.none.last().expect("≥ 1 batch").cg <= FEW
    }

    fn judge(&self, column: usize) -> Judged {
        let (l, c4) = (COLUMNS[column], &self.c4[column]);
        let rival = |none: f64, c1: f64| none.min(c1 + C1_PRODUCTS / REFRESH);
        let ratio = |i: usize, b: usize| {
            (c4[i].cg + c4_products(l, b) / REFRESH) / rival(self.none[i].cg, self.c1[i].cg)
        };
        let over_b = |f: &dyn Fn(usize, usize) -> f64| {
            let each = BATCHES.iter().enumerate().map(|(i, &b)| f(i, b));
            each.fold(0.0, f64::max)
        };
        let kappa_ratio = over_b(&|i, _| c4[i].kappa / self.c1[i].kappa);
        let cost_ratio = over_b(&ratio);
        let full = |arm: &[Point]| extrapolate(arm.iter().map(|p| p.cg));
        let full_cg = full(c4);
        let full_cost_ratio = (full_cg + c4_products(l, FULL_BATCH as usize) / REFRESH)
            / rival(full(&self.none), full(&self.c1));
        let capped = c4.iter().any(|p| p.cg >= CAP as f64);
        let conditions = [
            kappa_ratio <= KAPPA_BAR,
            cost_ratio <= COST_BAR && !capped,
            full_cg <= STEP_CAP && full_cost_ratio <= COST_BAR,
        ];
        Judged {
            kappa_ratio,
            cost_ratio,
            full_cg,
            full_cost_ratio,
            failed: (1..=3).filter(|i| !conditions[i - 1]).collect(),
        }
    }

    /// The smallest ℓ that serves at every B, of all of [`COLUMNS`].
    fn serving(&self) -> Option<usize> {
        (0..COLUMNS.len())
            .find(|&i| self.judge(i).failed.is_empty())
            .map(|i| COLUMNS[i])
    }

    fn served(&self) -> bool {
        self.serving().is_some_and(|l| l <= ALLOWED)
    }
}

/// The plan's verdict on `cases[λ][run]`.
fn verdict(cases: &[Vec<Case>]) -> String {
    // Per λ: whether it has cases that need a preconditioner, and whether all are served.
    let per_lambda: Vec<(bool, bool)> = cases
        .iter()
        .map(|runs| {
            let needing: Vec<&Case> = runs.iter().filter(|c| !c.needs_none()).collect();
            (!needing.is_empty(), needing.iter().all(|c| c.served()))
        })
        .collect();
    let named = |served: bool| {
        let at = per_lambda.iter().zip(LAMBDAS);
        let at = at.filter(|(p, _)| p.0 && p.1 == served);
        let at: Vec<String> = at.map(|(_, l)| format!("{l:e}")).collect();
        at.join(", ")
    };
    match (named(true), named(false)) {
        (yes, _) if yes.is_empty() => "does not serve".into(),
        (_, no) if no.is_empty() => "serves".into(),
        (yes, no) => format!("serves in part: at λ = {yes}, not at λ = {no}"),
    }
}

/// The arms measured: (key, label), then what they are built from.
enum Arm {
    None,
    C1,
    C4 { l: usize, draw: u64 },
}

impl Arm {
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
                let b = k.nrows() / m;
                let mut mean = Array2::<f64>::zeros((m, m));
                for i in 0..b {
                    let r = i * m..(i + 1) * m;
                    mean += &k.slice(s![r.clone(), r]);
                }
                Basis::per_sample(sine_diagonal((mean / b as f64).view(), s))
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

/// The matrix [Kᵢⱼ] of the first `b` samples.
fn batch_matrix(kernels: &Kernels, b: usize) -> Array2<f64> {
    let m = kernels.s * kernels.s;
    let mut k = Array2::zeros((b * m, b * m));
    let range = |i: usize| i * m..(i + 1) * m;
    for j in 0..b {
        for i in 0..=j {
            let block = kernels.block(i, j);
            k.slice_mut(s![range(i), range(j)]).assign(&block);
            k.slice_mut(s![range(j), range(i)]).assign(&block.t());
        }
    }
    k
}

/// Every measurement at batch `b` not yet in the store, keyed by B, λ's index and the arm:
/// - "B l arm": κ, and CG on the residual, on white noise and on K times it;
/// - "scan B l arm": the best c'/c of a half-decade scan up to λ₁, its CG count on the residual;
/// - "check l arm" (at B = 4): κ with CK0.3's shift 100λ.
fn measure(kernels: &Kernels, store: &mut Store, b: usize) {
    let arms = Arm::all();
    let scanned = ["c1 0".to_owned(), format!("c4-{ALLOWED} 0")];
    let checked = ["none 0".to_owned(), scanned[0].clone(), scanned[1].clone()];
    let lambdas = 0..LAMBDAS.len();
    let keys = lambdas.clone().flat_map(|l| {
        let own = arms.iter().map(move |arm| format!("{b} {l} {}", arm.key()));
        own.chain(scanned.iter().map(move |arm| format!("scan {b} {l} {arm}")))
            .chain(
                checked
                    .iter()
                    .filter(|_| b == BATCHES[0])
                    .map(move |arm| format!("check {l} {arm}")),
            )
            .collect::<Vec<_>>()
    });
    if keys.into_iter().all(|key| store.has(&key)) {
        return;
    }
    let k = batch_matrix(kernels, b);
    let path = kernels.dir.join("residual.npy");
    let residuals: Array2<f32> =
        read_npy(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let residual = Array1::from_iter(residuals.slice(s![..b, ..]).iter().map(|&r| f64::from(r)));
    let bases: Vec<(String, Basis)> = arms
        .iter()
        .map(|arm| (arm.key(), arm.basis(&k, kernels.s)))
        .collect();
    let mut system = System::new(k);
    let noise = white(residual.len(), WHITE_SEED);
    let smooth = system.apply(noise.view());
    for l in lambdas {
        let c = b as f64 * LAMBDAS[l];
        system.shift(c);
        for (arm, basis) in &bases {
            store.measure(&format!("{b} {l} {arm}"), || {
                let on = |rhs: &Array1<f64>| cg(&system, basis, c, rhs, CG_TOL, CAP) as f64;
                [
                    kappa(&system, basis, c),
                    on(&residual),
                    on(&noise),
                    on(&smooth),
                ]
            });
        }
        for (arm, basis) in bases.iter().filter(|x| scanned.contains(&x.0)) {
            store.measure(&format!("scan {b} {l} {arm}"), || {
                let top = basis.w.iter().copied().fold(0.0, f64::max);
                let mut best = (1.0, cg(&system, basis, c, &residual, CG_TOL, CAP));
                for half_decades in 1.. {
                    let factor = 10f64.powf(f64::from(half_decades) / 2.0);
                    if factor * c > top {
                        break;
                    }
                    // Given up once it is no better than the best so far.
                    let n = cg(&system, basis, factor * c, &residual, CG_TOL, best.1);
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
            for (arm, basis) in bases.iter().filter(|x| checked.contains(&x.0)) {
                store.measure(&format!("check {l} {arm}"), || [kappa(&system, basis, c)]);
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
    let cases: Vec<Vec<Case>> = (0..LAMBDAS.len())
        .map(|l| measured.iter().map(|(_, store)| case(store, l)).collect())
        .collect();
    let mut md = format!(
        "**By the plan's rule, C4 with ℓ ≤ {ALLOWED}: {}.**\n",
        verdict(&cases)
    );
    md += &judged_table(&measured, &cases);
    for (kernels, store) in &measured {
        md += &arms_table(kernels, store);
    }
    md += &scan_table(&measured);
    md += &check_table(&measured);
    std::fs::write(out, md).expect("write the tables");
    println!("wrote {}", out.display());
}

fn case(store: &Store, l: usize) -> Case {
    let worst = |arm: &str| -> Vec<Point> {
        let at = |b: &usize| {
            let draws: Vec<[f64; 4]> = store.all(&format!("{b} {l} {arm}"));
            Point {
                kappa: draws.iter().map(|d| d[0]).fold(0.0, f64::max),
                cg: draws.iter().map(|d| d[1]).fold(0.0, f64::max),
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

fn judged_table(measured: &[(Kernels, Store)], cases: &[Vec<Case>]) -> String {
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
    table("The rule", &text, columns, rows)
}

fn arms_table(kernels: &Kernels, store: &Store) -> String {
    let arms = [
        ("none".to_owned(), "none".to_owned()),
        ("C1".into(), "c1".into()),
    ]
    .into_iter()
    .chain(COLUMNS.map(|l| (format!("C4, ℓ = {l}"), format!("c4-{l}"))));
    let mut rows = Vec::new();
    for (label, arm) in arms {
        for b in BATCHES {
            let cells = |what: usize, show: fn(f64) -> String| -> String {
                let at = (0..LAMBDAS.len()).map(|l| {
                    let draws: Vec<[f64; 4]> = store.all(&format!("{b} {l} {arm}"));
                    summary(draws.iter().map(|d| d[what]), show)
                });
                at.collect::<Vec<_>>().join(" | ")
            };
            // The right-hand sides other than the residual share a cell per λ.
            let other = |what: usize| cells(what, count).replace(" | ", " / ");
            rows.push(format!(
                "{label} | {b} | {} | {} | {} | {}",
                cells(0, sci),
                cells(1, count),
                other(2),
                other(3)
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
                let cells = (0..LAMBDAS.len()).map(|l| {
                    let own: [f64; 4] = store.get(&format!("{b} {l} {arm} 0"));
                    let [factor, best]: [f64; 2] = store.get(&format!("scan {b} {l} {arm} 0"));
                    format!("{} → {} at {factor:.0e}", count(own[1]), count(best))
                });
                let cells: Vec<String> = cells.collect();
                rows.push(format!(
                    "`{}` | {label} | {b} | {}",
                    kernels.run,
                    cells.join(" | ")
                ));
            }
        }
    }
    let text = format!(
        "CG iterations on the residual with P's shift c → with the best c' of a half-decade scan \
         from c to λ₁, chosen in hindsight, at c'/c. C4 at ℓ = {ALLOWED}, the first draw."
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
            let cells = (0..LAMBDAS.len()).map(|l| {
                let [kappa]: [f64; 1] = store.get(&format!("check {l} {arm} 0"));
                sci(kappa)
            });
            let cells: Vec<String> = cells.collect();
            rows.push(format!(
                "`{}` | {label} | {}",
                kernels.run,
                cells.join(" | ")
            ));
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

#[cfg(test)]
mod tests {
    use super::*;

    fn points(kappa: f64, cg: [f64; 3]) -> Vec<Point> {
        cg.map(|cg| Point { kappa, cg }).into()
    }

    /// Plain CG and C1 with the counts given, C4 with `c4` at every ℓ and κ 1e4 below C1's.
    fn made_up(none: [f64; 3], c1: [f64; 3], c4: [f64; 3]) -> Case {
        Case {
            none: points(1e8, none),
            c1: points(1e6, c1),
            c4: COLUMNS.map(|_| points(1e2, c4)).into(),
        }
    }

    #[test]
    fn a_power_law_is_extrapolated_exactly() {
        let n = BATCHES.map(|b| 3.0 * (b as f64).powf(0.7));
        assert!((extrapolate(n.into_iter()) / (3.0 * 100f64.powf(0.7)) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn each_condition_fails_alone() {
        let good = || made_up([200.0; 3], [300.0; 3], [20.0; 3]);
        // t = 20 + (1 + 1/4) 50/2 / 10 at ℓ = 50 and B = 4, against 200.
        let judged = good().judge(0);
        assert_eq!(judged.failed, [0; 0]);
        assert!((judged.cost_ratio - 23.125 / 200.0).abs() < 1e-12);
        assert_eq!(good().serving(), Some(50));

        let mut case = good();
        case.c4[2][1].kappa = 2e5;
        assert_eq!(case.judge(2).failed, [1]);
        // One B at which C4 costs more than half of the rival's t, the fit still below it.
        let mut case = good();
        case.c4[2] = points(1e2, [95.0, 20.0, 20.0]);
        assert_eq!(case.judge(2).failed, [2]);
        // Growing as B: 20 at B = 16 is 125 at 100, under the cap but not under half of 200.
        assert_eq!(
            made_up([200.0; 3], [300.0; 3], [5.0, 10.0, 20.0])
                .judge(0)
                .failed,
            [3]
        );
        // Over the cap of a step, whatever the rival.
        assert_eq!(
            made_up([900.0; 3], [900.0; 3], [160.0; 3]).judge(0).failed,
            [3]
        );
        // C1 is the rival where it is the cheaper.
        assert_eq!(
            made_up([200.0; 3], [29.0; 3], [20.0; 3]).judge(0).failed,
            [2, 3]
        );
    }

    #[test]
    fn the_verdict_names_what_is_served() {
        let good = || made_up([200.0; 3], [300.0; 3], [20.0; 3]);
        let bad = || made_up([200.0; 3], [300.0; 3], [190.0; 3]);
        let easy = || made_up([10.0, 15.0, 20.0], [30.0; 3], [2.0; 3]);
        assert!(easy().needs_none());
        assert_eq!(
            verdict(&[vec![easy()], vec![good()], vec![good(), easy()]]),
            "serves"
        );
        assert_eq!(
            verdict(&[vec![easy()], vec![good(), bad()], vec![bad()]]),
            "does not serve"
        );
        assert_eq!(
            verdict(&[vec![easy()], vec![good()], vec![good(), bad()]]),
            "serves in part: at λ = 1e-5, not at λ = 1e-8"
        );
        assert_eq!(
            verdict(&[vec![easy()], vec![easy()], vec![easy()]]),
            "does not serve"
        );
        // Served by 400 columns only.
        let mut case = bad();
        case.c4[3] = points(1e2, [20.0; 3]);
        assert_eq!((case.serving(), case.served()), (Some(400), false));
    }
}
