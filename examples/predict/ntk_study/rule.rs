//! What "serves" means, for C4 (docs/preconditioning/tasks/CK0.4.md) and for C5 and C6 (CK0.5.md),
//! each fixed there before any measurement.

use super::{B, BATCHES, LAMBDAS};

/// C4's columns ℓ.
pub const COLUMNS: [usize; 5] = [50, 100, 200, 400, 800];
/// The verdict's largest ℓ.
pub const ALLOWED: usize = 200;
/// T, the steps between two constructions (D4's default).
pub const REFRESH: f64 = 10.0;
/// C1's construction in batch products, the fewest probes of proposal §5.1.
pub const C1_PRODUCTS: f64 = 10.0;
/// Plain CG within this many iterations needs no preconditioner.
const FEW: f64 = 20.0;
/// The largest κ(arm)/κ(rival) and t(arm)/t(rival) that serve.
pub const KAPPA_BAR: f64 = 0.1;
pub const COST_BAR: f64 = 0.5;
/// The batch the counts are extrapolated to, and the most CG iterations an arm may need there
/// (D5's cap).
pub const FULL_BATCH: f64 = B;
pub const STEP_CAP: f64 = 150.0;

/// The batch products of C4's construction: a VJP on one sample and a J v on all B per column.
pub fn c4_products(l: usize, b: usize) -> f64 {
    (1.0 + 1.0 / b as f64) * l as f64 / 2.0
}

/// An arm's worst draw at one B: κ and the CG iterations on the residual.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub kappa: f64,
    pub cg: f64,
}

impl Point {
    /// The largest κ and the largest count of an arm's draws.
    ///
    /// # Panics
    /// If one is not finite: `f64::max` would pass over a NaN.
    pub fn worst(draws: impl Iterator<Item = (f64, f64)>) -> Self {
        draws.fold(
            Self {
                kappa: 0.0,
                cg: 0.0,
            },
            |worst, (kappa, cg)| {
                assert!(kappa.is_finite() && cg.is_finite());
                Self {
                    kappa: worst.kappa.max(kappa),
                    cg: worst.cg.max(cg),
                }
            },
        )
    }
}

/// One (run, λ) as B grows over [`BATCHES`].
pub struct Case {
    pub none: Vec<Point>,
    pub c1: Vec<Point>,
    /// Per ℓ of [`COLUMNS`].
    pub c4: Vec<Vec<Point>>,
}

/// An arm against the rule's three conditions.
#[derive(Debug, PartialEq)]
pub struct Judged {
    /// The largest κ(arm)/κ(rival) over B; CK0.4's rival for κ is C1.
    pub kappa_ratio: f64,
    /// The largest t(arm)/t(rival) over B.
    pub cost_ratio: f64,
    /// N(arm) extrapolated to [`FULL_BATCH`], and t(arm)/t(rival) there; none if a B is missing.
    pub full: Option<(f64, f64)>,
    /// The numbers of the conditions that fail.
    pub failed: Vec<usize>,
}

impl Judged {
    /// From (κ(arm)/κ(rival), t(arm)/t(rival)) at each B.
    fn new(ratios: impl Iterator<Item = (f64, f64)>, full: Option<(f64, f64)>) -> Self {
        let (kappa_ratio, cost_ratio) =
            ratios.fold((0.0, 0.0), |m, r| (f64::max(m.0, r.0), f64::max(m.1, r.1)));
        let conditions = [
            kappa_ratio <= KAPPA_BAR,
            cost_ratio <= COST_BAR,
            full.is_none_or(|(cg, cost)| cg <= STEP_CAP && cost <= COST_BAR),
        ];
        Self {
            kappa_ratio,
            cost_ratio,
            full,
            failed: (1..=3).filter(|i| !conditions[i - 1]).collect(),
        }
    }

    /// Passes at every B, and at [`FULL_BATCH`].
    pub fn serves(&self) -> bool {
        self.full.is_some() && self.failed.is_empty()
    }

    /// "serves", or the conditions that fail.
    pub fn outcome(&self) -> String {
        if self.serves() {
            return "serves".into();
        }
        if self.failed.is_empty() {
            return "passes where measured".into();
        }
        let failed: Vec<String> = self.failed.iter().map(usize::to_string).collect();
        format!("fails {}", failed.join(", "))
    }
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

/// Whether plain CG alone will do, by its counts over [`BATCHES`].
pub fn needs_none(none: &[Point]) -> bool {
    none.last().expect("≥ 1 batch").cg <= FEW
}

/// An arm over the first of [`BATCHES`], with its construction's batch products.
pub struct Contender {
    pub points: Vec<Point>,
    /// At each of [`BATCHES`].
    pub products: [f64; BATCHES.len()],
    /// At [`FULL_BATCH`].
    pub full_products: f64,
}

impl Contender {
    /// `products(b)` those of the construction at b samples.
    pub fn new(points: Vec<Point>, products: impl Fn(usize) -> f64) -> Self {
        Self {
            points,
            products: BATCHES.map(&products),
            full_products: products(FULL_BATCH as usize),
        }
    }

    /// t at the i-th batch.
    pub fn cost(&self, i: usize) -> f64 {
        self.points[i].cg + self.products[i] / REFRESH
    }

    /// N and t at [`FULL_BATCH`], if every batch was measured.
    fn full(&self) -> Option<(f64, f64)> {
        (self.points.len() == BATCHES.len()).then(|| {
            let n = extrapolate(self.points.iter().map(|p| p.cg));
            (n, n + self.full_products / REFRESH)
        })
    }

    /// The gate's rule (D10; docs/preconditioning/tasks/CK0.5.md): at each measured B against
    /// the [`cheapest`] of `rivals`, which cover every B.
    pub fn judge(&self, rivals: &[Self]) -> Judged {
        self.judge_with(rivals, |i| rivals[cheapest(rivals, i)].points[i].kappa)
    }

    /// The same rule with the rival's κ at the i-th batch given.
    fn judge_with(&self, rivals: &[Self], kappa: impl Fn(usize) -> f64) -> Judged {
        let ratios = self.points.iter().enumerate().map(|(i, p)| {
            let cost = rivals[cheapest(rivals, i)].cost(i);
            (p.kappa / kappa(i), self.cost(i) / cost)
        });
        let full = self.full().map(|(n, t)| {
            let rivals = rivals
                .iter()
                .map(|r| r.full().expect("a rival at every B").1);
            (n, t / rivals.fold(f64::INFINITY, f64::min))
        });
        Judged::new(ratios, full)
    }
}

/// The index of the arm of least t at the i-th batch.
pub fn cheapest(arms: &[Contender], i: usize) -> usize {
    let t = |a: &usize| arms[*a].cost(i);
    (0..arms.len())
        .min_by(|a, b| t(a).total_cmp(&t(b)))
        .expect("≥ 1 arm")
}

impl Case {
    pub fn needs_none(&self) -> bool {
        needs_none(&self.none)
    }

    /// C4 at `COLUMNS[column]` against the cheaper of none and C1 by t, and C1 by κ.
    pub fn judge(&self, column: usize) -> Judged {
        let l = COLUMNS[column];
        let rivals = [
            Contender::new(self.none.clone(), |_| 0.0),
            Contender::new(self.c1.clone(), |_| C1_PRODUCTS),
        ];
        Contender::new(self.c4[column].clone(), |b| c4_products(l, b))
            .judge_with(&rivals, |i| self.c1[i].kappa)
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
pub fn verdict(cases: &[Vec<Case>]) -> String {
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

    /// D10's rule: the rival is the cheapest at each B, for κ too, and a missing B leaves
    /// condition 3 open.
    #[test]
    fn the_gate_is_judged_against_the_cheapest_rival() {
        let arm = |kappa, cg: &[f64], products| Contender {
            points: cg.iter().map(|&cg| Point { kappa, cg }).collect(),
            products: [products; 3],
            full_products: 2.0 * products,
        };
        let rivals = [
            arm(1e8, &[100.0, 300.0, 300.0], 0.0),
            arm(1e4, &[190.0; 3], 100.0),
        ];
        assert_eq!([0, 1, 2].map(|i| cheapest(&rivals, i)), [0, 1, 1]);
        let judged = arm(1e2, &[20.0; 3], 200.0).judge(&rivals);
        assert_eq!((judged.kappa_ratio, judged.cost_ratio), (1e-2, 0.4));
        let (n, ratio) = judged.full.unwrap();
        // 20 + 400/10 against 190 + 200/10.
        assert!((n - 20.0).abs() < 1e-9 && (ratio - 60.0 / 210.0).abs() < 1e-9);
        assert!(judged.serves());
        assert_eq!(arm(2e3, &[20.0; 3], 200.0).judge(&rivals).failed, [1]);
        assert_eq!(arm(1e2, &[31.0; 3], 200.0).judge(&rivals).failed, [2]);
        let grows = arm(1e2, &[5.0, 20.0, 70.0], 0.0).judge(&rivals);
        assert_eq!(grows.failed, [3]);
        let partial = arm(1e2, &[20.0], 200.0).judge(&rivals);
        assert!(partial.failed.is_empty() && !partial.serves());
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
