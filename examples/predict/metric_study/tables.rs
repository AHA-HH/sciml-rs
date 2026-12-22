//! The stored measurements, the verdicts by the rules of `docs/fitted-residual/tasks/CF0.3.md`,
//! and the tables.

use std::fmt::Write as _;
use std::path::Path;

use super::data::{id, matrices};
use super::solve::STEPS;
use super::{ALPHAS, CG_CAP, JUDGED_TAU, LAMBDAS, OWN, TAUS, V1_OWN, V1_WHITE, WHITE};

/// The runs: the end of the directory's name, the label, and whether the verdicts count it.
const RUNS: [(&str, &str, bool); 4] = [
    ("_1794397601", "Adam", true),
    ("_gn_1794402852", "GN200-D", true),
    ("_gn_1794396230", "GN-D, N = 100", true),
    ("_1797933559", "Adam, one epoch", false),
];
/// The arms with an α that the verdicts compare, and the ones the full tables add.
const JUDGED_ARMS: [&str; 5] = ["Mex", "Mspan", "Mpod", "Mfit", "Mprobe"];
const ARMS: [&str; 7] = [
    "Mex",
    "Mex, shifted",
    "Mpod",
    "Mspan",
    "Mspan, c = 1",
    "Mfit",
    "Mprobe",
];

/// One arm on one matrix at one λ.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// The samples of the matrix, as "0123".
    pub matrix: String,
    pub arm: String,
    pub alpha: f64,
    pub tau: f64,
    pub lambda: f64,
    /// Of M^½(K + cI)M^½.
    pub kappa: f64,
    /// CG iterations, at the places [`super::SYSTEMS`] names; NaN where not computed.
    pub counts: [f64; 4],
    /// ‖e + JΔθ‖ of the metric loss's converged step; NaN where not computed.
    pub step: f64,
    /// ‖e‖ after [`STEPS`] steps of gradient descent.
    pub descent: [f64; STEPS.len()],
}

impl Row {
    pub fn line(&self) -> String {
        let mut line = format!("{}\t{}", self.matrix, self.arm);
        let numbers = [self.alpha, self.tau, self.lambda, self.kappa];
        let numbers = numbers.iter().chain(&self.counts).chain([&self.step]);
        for x in numbers.chain(&self.descent) {
            write!(line, "\t{x:e}").expect("a string");
        }
        line + "\n"
    }

    /// # Panics
    /// If `line` is not one of [`Self::line`]'s.
    fn parse(line: &str) -> Self {
        let mut fields = line.split('\t');
        let mut text = || fields.next().expect("a field").to_owned();
        let (matrix, arm) = (text(), text());
        let x: Vec<f64> = fields.map(|x| x.parse().expect("a number")).collect();
        assert_eq!(x.len(), 9 + STEPS.len(), "a row of another length");
        Self {
            matrix,
            arm,
            alpha: x[0],
            tau: x[1],
            lambda: x[2],
            kappa: x[3],
            counts: x[4..8].try_into().expect("4 counts"),
            step: x[8],
            descent: x[9..].try_into().expect("the steps"),
        }
    }
}

pub fn read_rows(path: &Path) -> Vec<Row> {
    let text = std::fs::read_to_string(path);
    let text = text.unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    text.lines().map(Row::parse).collect()
}

/// One run at one grid.
struct Group {
    label: &'static str,
    judged: bool,
    s: usize,
    rows: Vec<Row>,
    facts: Vec<(String, f64)>,
}

impl Group {
    fn read(path: &str) -> Self {
        let name = Path::new(path)
            .file_name()
            .expect("a file")
            .to_string_lossy();
        let (run, s) = name
            .trim_end_matches(".tsv")
            .rsplit_once("_s")
            .expect("<run>_s<s>.tsv");
        let known = RUNS.iter().find(|r| run.ends_with(r.0));
        let &(_, label, judged) = known.unwrap_or_else(|| panic!("{run}: not a run of the study"));
        let s = s.parse().expect("the grid");
        let rows = read_rows(Path::new(path));
        for matrix in matrices(s).iter().map(|m| id(m)) {
            assert!(
                rows.iter().any(|r| r.matrix == matrix),
                "{path}: no matrix {matrix}"
            );
        }
        let facts = Path::new(path).with_extension("facts.tsv");
        let facts =
            std::fs::read_to_string(&facts).unwrap_or_else(|e| panic!("{}: {e}", facts.display()));
        let facts = facts.lines().map(|line| {
            let (name, value) = line.split_once('\t').expect("name, tab, value");
            (name.to_owned(), value.parse().expect("a number"))
        });
        Self {
            label,
            judged,
            s,
            rows,
            facts: facts.collect(),
        }
    }
}

/// The rows of an arm, one per matrix. `alpha` and `tau` are ignored where the arm has none.
///
/// # Panics
/// If there is none.
fn select<'a>(rows: &'a [Row], arm: &str, alpha: f64, tau: f64, lambda: f64) -> Vec<&'a Row> {
    let same = |x: f64, y: f64| x.is_nan() || x == y;
    let found: Vec<&Row> = rows
        .iter()
        .filter(|r| r.arm == arm && r.lambda == lambda && same(r.tau, tau) && same(r.alpha, alpha))
        .collect();
    assert!(
        !found.is_empty(),
        "no {arm} at α = {alpha}, τ = {tau}, λ = {lambda}"
    );
    found
}

/// The α with the least sum of `score` over the matrices (the smallest such α), and its rows.
fn best<'a>(
    rows: &'a [Row],
    arm: &str,
    tau: f64,
    lambda: f64,
    score: impl Fn(&Row) -> f64,
) -> (f64, Vec<&'a Row>) {
    let of = ALPHAS.map(|alpha| (alpha, select(rows, arm, alpha, tau, lambda)));
    let sum = |rows: &[&Row]| rows.iter().map(|r| score(r)).sum::<f64>();
    let least = of
        .into_iter()
        .min_by(|a, b| sum(&a.1).total_cmp(&sum(&b.1)));
    least.expect("≥ 1 α")
}

/// Whether `holds` for every pair of rows on the same matrix.
fn all(a: &[&Row], b: &[&Row], holds: impl Fn(&Row, &Row) -> bool) -> bool {
    assert_eq!(a.len(), b.len(), "matrices missing");
    a.iter().zip(b).all(|(a, b)| {
        assert_eq!(a.matrix, b.matrix);
        holds(a, b)
    })
}

/// The place of `arm` in [`JUDGED_ARMS`].
fn judged_index(arm: &str) -> usize {
    let i = JUDGED_ARMS.iter().position(|a| *a == arm);
    i.expect("a judged arm")
}

/// One α per arm of [`JUDGED_ARMS`], for every run, grid and λ.
struct Powers([f64; JUDGED_ARMS.len()]);

impl Powers {
    fn of(&self, arm: &str) -> f64 {
        self.0[judged_index(arm)]
    }

    /// The α of least mean of `cost` over the judged runs and grids, the smaller α on a tie.
    fn least(groups: &[Group], cost: impl Fn(&Group, &str, f64) -> f64) -> Self {
        Self(JUDGED_ARMS.map(|arm| {
            let total = |alpha| -> f64 {
                let judged = groups.iter().filter(|g| g.judged);
                judged.map(|g| cost(g, arm, alpha)).sum()
            };
            let least = ALPHAS
                .into_iter()
                .min_by(|&a, &b| total(a).total_cmp(&total(b)));
            least.expect("≥ 1 α")
        }))
    }

    /// The judged α of HM1: least geometric mean of the white count over M0's, each judged run,
    /// grid and λ with the same weight.
    fn hm1(groups: &[Group]) -> Self {
        Self::least(groups, |g, arm, alpha| {
            let ratio =
                |&lambda: &f64| over_none(&g.rows, arm, alpha, lambda, |r| r.counts[WHITE]).ln();
            LAMBDAS[1..].iter().map(ratio).sum()
        })
    }

    /// The judged α of HM2: least geometric mean of the last error over M0's.
    fn hm2(groups: &[Group]) -> Self {
        Self::least(groups, |g, arm, alpha| {
            over_none(&g.rows, arm, alpha, LAMBDAS[0], |r| {
                r.descent[STEPS.len() - 1]
            })
            .ln()
        })
    }
}

/// HM1 on one run, grid and λ, with the counts `which` of [`Row::counts`].
struct Case<'a> {
    none: Vec<&'a Row>,
    c1: Vec<&'a Row>,
    /// Per [`JUDGED_ARMS`], its α and rows.
    arms: Vec<(f64, Vec<&'a Row>)>,
    which: usize,
}

impl<'a> Case<'a> {
    /// Each arm at its α of `powers`, or at its best here, that of fewest white iterations.
    fn new(rows: &'a [Row], lambda: f64, which: usize, powers: Option<&Powers>) -> Self {
        let arm = |arm| match powers.map(|powers| powers.of(arm)) {
            Some(alpha) => (alpha, select(rows, arm, alpha, JUDGED_TAU, lambda)),
            None => best(rows, arm, JUDGED_TAU, lambda, |r| r.counts[WHITE]),
        };
        Self {
            none: select(rows, "M0", 0.0, JUDGED_TAU, lambda),
            c1: select(rows, "C1", 0.0, JUDGED_TAU, lambda),
            arms: JUDGED_ARMS.map(arm).into(),
            which,
        }
    }

    fn arm(&self, name: &str) -> &[&'a Row] {
        &self.arms[judged_index(name)].1
    }

    /// Whether `name`'s count is at most `factor` times `other`'s.
    fn within(&self, name: &str, factor: f64, other: &[&Row]) -> bool {
        let n = |r: &Row| r.counts[self.which];
        all(self.arm(name), other, |x, y| n(x) <= factor * n(y))
    }

    /// (a) with `name` in Mex's place: at most half of M0's iterations and fewer than C1's.
    fn halves(&self, name: &str) -> bool {
        let n = |r: &Row| r.counts[self.which];
        self.within(name, 0.5, &self.none) && all(self.arm(name), &self.c1, |x, c1| n(x) < n(c1))
    }

    /// (b): within twice Mex's count, and at most half of Mspan's and of Mpod's.
    fn beats_the_bars(&self, name: &str) -> bool {
        self.within(name, 2.0, self.arm("Mex"))
            && self.within(name, 0.5, self.arm("Mspan"))
            && self.within(name, 0.5, self.arm("Mpod"))
    }

    /// (c): the metric loss's step leaves no larger an error than M0's.
    fn steps_as_far(&self, name: &str) -> bool {
        all(self.arm(name), &self.none, |x, none| x.step <= none.step)
    }

    /// A bar arm as good as the maps: within twice the count of both, and converged, since a
    /// capped count is only a lower bound.
    fn as_good(&self, name: &str) -> bool {
        let converged = |r: &&Row| r.counts[self.which] < CG_CAP as f64;
        let mut maps = ["Mfit", "Mprobe"].iter();
        self.arm(name).iter().all(converged)
            && maps.all(|map| self.within(name, 2.0, self.arm(map)))
    }
}

/// A condition of HM1 or of the gate.
struct Condition {
    name: &'static str,
    /// Judged at s = 64 only, as (b) is.
    fine_only: bool,
    holds: fn(&Case) -> bool,
}

const fn condition(name: &'static str, fine_only: bool, holds: fn(&Case) -> bool) -> Condition {
    Condition {
        name,
        fine_only,
        holds,
    }
}

const CONDITIONS: [Condition; 12] = [
    condition("(a) Mex", false, |c| c.halves("Mex")),
    condition("(a) Mspan", false, |c| c.halves("Mspan")),
    condition("(a) Mpod", false, |c| c.halves("Mpod")),
    condition("(b) Mfit", true, |c| c.beats_the_bars("Mfit")),
    condition("(b) Mprobe", true, |c| c.beats_the_bars("Mprobe")),
    condition("(c) Mex", false, |c| c.steps_as_far("Mex")),
    condition("(c) Mspan", false, |c| c.steps_as_far("Mspan")),
    condition("(c) Mpod", false, |c| c.steps_as_far("Mpod")),
    condition("(c) Mfit", true, |c| c.steps_as_far("Mfit")),
    condition("(c) Mprobe", true, |c| c.steps_as_far("Mprobe")),
    condition("Mspan as good", true, |c| c.as_good("Mspan")),
    condition("Mpod as good", true, |c| c.as_good("Mpod")),
];

impl Condition {
    fn judges(&self, judged_run: bool, s: usize) -> bool {
        judged_run && (s == 64 || !self.fine_only)
    }
}

/// HM2 for one arm at `alpha` or its best: its rows, and whether they have at most half of M0's
/// error after the last of [`STEPS`].
fn descends<'a>(rows: &'a [Row], arm: &str, alpha: Option<f64>) -> (f64, Vec<&'a Row>, bool) {
    let last = |r: &Row| r.descent[STEPS.len() - 1];
    let lambda = LAMBDAS[0]; // descent has no damping
    let none = select(rows, "M0", 0.0, JUDGED_TAU, lambda);
    let (alpha, found) = match alpha {
        Some(alpha) => (alpha, select(rows, arm, alpha, JUDGED_TAU, lambda)),
        None => best(rows, arm, JUDGED_TAU, lambda, last),
    };
    let holds = all(&found, &none, |x, none| last(x) <= last(none) / 2.0);
    (alpha, found, holds)
}

fn mark(holds: bool) -> &'static str {
    if holds { "yes" } else { "no" }
}

/// A count, "≥" where CG stopped at its cap.
fn count(n: f64) -> String {
    let least = if n >= CG_CAP as f64 { "≥ " } else { "" };
    format!("{least}{n:.0}")
}

/// The values over the matrices, "a / b / c".
fn each(rows: &[&Row], value: impl Fn(&Row) -> String) -> String {
    rows.iter()
        .map(|r| value(r))
        .collect::<Vec<_>>()
        .join(" / ")
}

/// The geometric mean over the matrices.
fn geometric_mean(rows: &[&Row], value: impl Fn(&Row) -> f64) -> f64 {
    (rows.iter().map(|r| value(r).ln()).sum::<f64>() / rows.len() as f64).exp()
}

/// The geometric mean of `value` over M0's, at the judged τ.
fn over_none(rows: &[Row], arm: &str, alpha: f64, lambda: f64, value: impl Fn(&Row) -> f64) -> f64 {
    let mean = |arm, alpha| geometric_mean(&select(rows, arm, alpha, JUDGED_TAU, lambda), &value);
    mean(arm, alpha) / mean("M0", 0.0)
}

fn table(out: &mut String, head: &[String], body: &[Vec<String>]) {
    let line = |cells: &[String]| format!("| {} |\n", cells.join(" | "));
    out.push_str(&line(head));
    out.push_str(&line(&vec!["---".to_owned(); head.len()]));
    for row in body {
        out.push_str(&line(row));
    }
    out.push('\n');
}

fn heads(names: &[&str]) -> Vec<String> {
    names.iter().map(|&n| n.to_owned()).collect()
}

/// The counts of HM1 and its conditions in every case, on the white or the runs' own right-hand
/// side (`which`), at `powers` or each case's best α. In brackets what is not `judged`.
fn hm1(out: &mut String, groups: &[Group], which: usize, powers: Option<&Powers>, judged: bool) {
    let mut head = heads(&["run", "s", "λ", "M0", "C1"]);
    head.extend(JUDGED_ARMS.map(|arm| format!("{arm} (α)")));
    let mut verdicts = heads(&["run", "s", "λ"]);
    verdicts.extend(CONDITIONS.iter().map(|c| c.name.to_owned()));
    let (mut counts, mut conditions) = (Vec::new(), Vec::new());
    for g in groups {
        for lambda in LAMBDAS {
            let case = Case::new(&g.rows, lambda, which, powers);
            let start = [g.label.to_owned(), g.s.to_string(), format!("{lambda:e}")];
            let shown = |rows: &[&Row]| each(rows, |r| count(r.counts[which]));
            let mut row = start.to_vec();
            row.extend([shown(&case.none), shown(&case.c1)]);
            row.extend(
                case.arms
                    .iter()
                    .map(|(a, rows)| format!("{} ({a})", shown(rows))),
            );
            counts.push(row);
            if lambda == LAMBDAS[0] {
                continue;
            }
            let mut row = start.to_vec();
            row.extend(CONDITIONS.iter().map(|c| {
                let holds = mark((c.holds)(&case));
                if judged && c.judges(g.judged, g.s) {
                    holds.to_owned()
                } else {
                    format!("({holds})")
                }
            }));
            conditions.push(row);
        }
    }
    table(out, &head, &counts);
    table(out, &verdicts, &conditions);
}

/// Of the judged runs, grids and λ, those in which each condition holds: judged, with one α per
/// arm; and beside it with each case's best α and with every arm at the same α.
fn verdicts(out: &mut String, groups: &[Group], for_hm1: &Powers, for_hm2: &Powers) {
    let mut head = heads(&["α"]);
    head.extend(CONDITIONS.iter().map(|c| c.name.to_owned()));
    head.extend(["Mex", "Mfit"].map(|arm| format!("HM2 {arm}")));
    let mut body = Vec::new();
    let mut row = |name: String, for_hm1: Option<&Powers>, for_hm2: Option<&Powers>| {
        let tally = |cases: Vec<bool>| {
            let holding = cases.iter().filter(|&&holds| holds).count();
            format!("{holding}/{}", cases.len())
        };
        let mut row = vec![name];
        row.extend(CONDITIONS.iter().map(|c| {
            let judged = groups.iter().filter(|g| c.judges(g.judged, g.s));
            let cases = judged.flat_map(|g| {
                let case = |&lambda| Case::new(&g.rows, lambda, WHITE, for_hm1);
                LAMBDAS[1..]
                    .iter()
                    .map(move |lambda| (c.holds)(&case(lambda)))
            });
            tally(cases.collect())
        }));
        row.extend(["Mex", "Mfit"].map(|arm| {
            let judged = groups.iter().filter(|g| g.judged);
            let holds = |g: &Group| descends(&g.rows, arm, for_hm2.map(|p| p.of(arm))).2;
            tally(judged.map(holds).collect())
        }));
        body.push(row);
    };
    row(
        "**one per arm (judged)**".into(),
        Some(for_hm1),
        Some(for_hm2),
    );
    row("each case's best".into(), None, None);
    for alpha in ALPHAS {
        let same = Powers([alpha; JUDGED_ARMS.len()]);
        row(format!("{alpha} for all"), Some(&same), Some(&same));
    }
    table(out, &head, &body);
    let mut chosen = heads(&["the one α"]);
    chosen.extend(JUDGED_ARMS.map(str::to_owned));
    let line = |name: &str, powers: &Powers| {
        let alphas = powers.0.iter().map(f64::to_string);
        std::iter::once(name.to_owned()).chain(alphas).collect()
    };
    table(out, &chosen, &[line("HM1", for_hm1), line("HM2", for_hm2)]);
}

/// HM2 at `powers`, or at the best α of each run and grid.
fn hm2(out: &mut String, groups: &[Group], powers: Option<&Powers>) {
    let mut head = heads(&["run", "s", "M0"]);
    head.extend(JUDGED_ARMS.map(|arm| format!("{arm} (α), half of M0's?")));
    let last = STEPS.len() - 1;
    let body: Vec<Vec<String>> = groups
        .iter()
        .map(|g| {
            let none = select(&g.rows, "M0", 0.0, JUDGED_TAU, LAMBDAS[0]);
            let error = |rows: &[&Row]| each(rows, |r| format!("{:.2e}", r.descent[last]));
            let mut row = vec![g.label.to_owned(), g.s.to_string(), error(&none)];
            row.extend(JUDGED_ARMS.map(|arm| {
                let (alpha, rows, holds) = descends(&g.rows, arm, powers.map(|p| p.of(arm)));
                format!("{} ({alpha}), {}", error(&rows), mark(holds))
            }));
            row
        })
        .collect();
    table(out, &head, &body);
}

/// The white counts at the best α against τ.
fn sweep(out: &mut String, groups: &[Group]) {
    let arms = ["Mpod", "Mspan", "Mspan, c = 1", "Mfit", "Mprobe"];
    let mut head = heads(&["run", "s", "λ", "τ"]);
    head.extend(arms.map(|arm| format!("{arm} (α)")));
    let mut body = Vec::new();
    for g in groups {
        for lambda in &LAMBDAS[1..] {
            for tau in TAUS {
                let mut row = vec![g.label.to_owned(), g.s.to_string()];
                row.extend([format!("{lambda:e}"), format!("{tau:e}")]);
                row.extend(arms.map(|arm| {
                    let (alpha, rows) = best(&g.rows, arm, tau, *lambda, |r| r.counts[WHITE]);
                    format!("{} ({alpha})", each(&rows, |r| count(r.counts[WHITE])))
                }));
                body.push(row);
            }
        }
    }
    table(out, &head, &body);
}

/// Every arm and α at the judged τ on one run and grid, geometric means over its matrices.
fn full(out: &mut String, g: &Group) {
    let mut head = heads(&["arm", "α"]);
    for lambda in &LAMBDAS[1..] {
        let names = ["κ", "white", "own", "V1 white", "V1 own", "V1 step / M0's"];
        head.extend(names.map(|name| format!("{name}, {lambda:e}")));
    }
    head.extend(STEPS.map(|t| format!("descent / M0's, {t}")));
    let mut arms = vec![("M0", 0.0), ("C1", f64::NAN)];
    arms.extend(
        ARMS.iter()
            .flat_map(|arm| ALPHAS.map(|alpha| (*arm, alpha))),
    );
    let body = arms.into_iter().map(|(arm, alpha)| {
        let shown = if alpha.is_nan() {
            "–".into()
        } else {
            alpha.to_string()
        };
        let mut row = vec![arm.to_owned(), shown];
        for &lambda in &LAMBDAS[1..] {
            let rows = select(&g.rows, arm, alpha, JUDGED_TAU, lambda);
            row.push(format!("{:.1e}", geometric_mean(&rows, |r| r.kappa)));
            row.extend([WHITE, OWN, V1_WHITE, V1_OWN].map(|i| {
                let capped = rows.iter().any(|r| r.counts[i] >= CG_CAP as f64);
                let least = if capped { "≥ " } else { "" };
                format!("{least}{:.0}", geometric_mean(&rows, |r| r.counts[i]))
            }));
            let ratio = over_none(&g.rows, arm, alpha, lambda, |r| r.step);
            row.push(format!("{ratio:.2}"));
        }
        // Descent is the same at every λ.
        let lambda = LAMBDAS[LAMBDAS.len() - 1];
        row.extend(std::array::from_fn::<_, { STEPS.len() }, _>(|i| {
            let ratio = over_none(&g.rows, arm, alpha, lambda, |r| r.descent[i]);
            format!("{ratio:.2}")
        }));
        row
    });
    table(out, &head, &body.collect::<Vec<_>>());
}

/// The judged runs and grids that `groups` lacks.
///
/// # Panics
/// If a run and grid is there twice.
fn missing(groups: &[(&str, usize)]) -> Vec<String> {
    for (i, group) in groups.iter().enumerate() {
        assert!(!groups[..i].contains(group), "{group:?}: given twice");
    }
    let judged = RUNS.iter().filter(|r| r.2).map(|r| r.1);
    let wanted = judged.flat_map(|run| [(run, 32), (run, 64)]);
    let missing = wanted.filter(|group| !groups.contains(group));
    missing.map(|(run, s)| format!("{run}, s = {s}")).collect()
}

/// The Markdown tables of the measured `files`.
pub fn write(path: &Path, files: &[&str]) {
    let groups: Vec<Group> = files.iter().map(|f| Group::read(f)).collect();
    let mut out = String::new();
    let section = |out: &mut String, title: &str| {
        writeln!(out, "### {title}\n").expect("a string");
    };
    let given: Vec<(&str, usize)> = groups.iter().map(|g| (g.label, g.s)).collect();
    let missing = missing(&given);
    if !missing.is_empty() {
        let banner = format!(
            "**No verdict: missing {}.** Below, \"judged\" is on the files given only.",
            missing.join("; ")
        );
        writeln!(out, "{banner}\n").expect("a string");
    }
    section(&mut out, "The maps and the kernels");
    let mut head = heads(&[""]);
    head.extend(groups.iter().map(|g| format!("{}, s = {}", g.label, g.s)));
    let body = groups[0].facts.iter().map(|(name, _)| {
        let mut row = vec![name.clone()];
        row.extend(groups.iter().map(|g| {
            let value = g.facts.iter().find(|f| f.0 == *name);
            value.map_or("–".into(), |f| format!("{:.3e}", f.1))
        }));
        row
    });
    table(&mut out, &head, &body.collect::<Vec<_>>());
    let (for_hm1, for_hm2) = (Powers::hm1(&groups), Powers::hm2(&groups));
    section(&mut out, "The verdicts: judged cases that hold, of all");
    verdicts(&mut out, &groups, &for_hm1, &for_hm2);
    section(
        &mut out,
        "HM1 (judged): white CG iterations at one α per arm",
    );
    hm1(&mut out, &groups, WHITE, Some(&for_hm1), true);
    section(
        &mut out,
        "HM1, not judged: white CG iterations at each case's best α",
    );
    hm1(&mut out, &groups, WHITE, None, false);
    section(
        &mut out,
        "HM1, not judged: CG iterations on the runs' own errors, at the α chosen on the white ones",
    );
    hm1(&mut out, &groups, OWN, Some(&for_hm1), false);
    let steps = "the L² error after 1,000 steps of gradient descent";
    section(&mut out, &format!("HM2 (judged): {steps}, one α per arm"));
    hm2(&mut out, &groups, Some(&for_hm2));
    section(
        &mut out,
        &format!("HM2, not judged: {steps}, each run and grid's best α"),
    );
    hm2(&mut out, &groups, None);
    section(
        &mut out,
        "The labels' tolerance τ: white iterations at the best α",
    );
    sweep(&mut out, &groups);
    for g in &groups {
        section(&mut out, &format!("Every arm: {}, s = {}", g.label, g.s));
        full(&mut out, g);
    }
    std::fs::write(path, out).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(matrix: &str, arm: &str, alpha: f64, tau: f64, count: f64, step: f64) -> Row {
        Row {
            matrix: matrix.into(),
            arm: arm.into(),
            alpha,
            tau,
            lambda: LAMBDAS[0],
            kappa: 10.0,
            counts: [count, 1.0, 1.0, 1.0],
            step,
            descent: [3.0, 2.0, count / 100.0],
        }
    }

    /// Two matrices: M0 needs 100, C1 60, each arm `count(arm, α)`.
    fn made_up(count: impl Fn(&str, f64) -> f64) -> Vec<Row> {
        let mut rows = Vec::new();
        for matrix in ["01", "02"] {
            rows.push(row(matrix, "M0", 0.0, f64::NAN, 100.0, 1.0));
            rows.push(row(matrix, "C1", f64::NAN, f64::NAN, 60.0, 1.0));
            for arm in JUDGED_ARMS {
                let tau = if arm == "Mex" { f64::NAN } else { JUDGED_TAU };
                rows.extend(ALPHAS.map(|a| row(matrix, arm, a, tau, count(arm, a), 0.5)));
            }
        }
        rows
    }

    fn case(rows: &[Row]) -> Case<'_> {
        Case::new(rows, LAMBDAS[0], WHITE, None)
    }

    #[test]
    fn rows_round_trip() {
        let row = row("01", "Mspan, c = 1", 1.5, 1e-2, 7.0, 0.25);
        assert_eq!(Row::parse(row.line().trim_end()), row);
    }

    /// Mex 40 at α = 2 and more elsewhere; Mfit 70, Mprobe 20, the bars 80 and 90.
    fn typical() -> Vec<Row> {
        made_up(|arm, alpha| match (arm, alpha) {
            ("Mex", 2.0) => 40.0,
            ("Mex", _) => 55.0,
            ("Mfit", _) => 70.0,
            ("Mprobe", _) => 20.0,
            ("Mspan", _) => 80.0,
            _ => 90.0,
        })
    }

    fn holds(rows: &[Row], name: &str) -> bool {
        let condition = CONDITIONS.iter().find(|c| c.name == name);
        (condition.expect("a condition").holds)(&case(rows))
    }

    /// [`typical`] with one arm changed on the second matrix.
    fn spoiled(arm: &str, change: impl Fn(&mut Row)) -> Vec<Row> {
        let mut rows = typical();
        let of = rows.iter_mut().filter(|r| r.matrix == "02" && r.arm == arm);
        of.for_each(change);
        rows
    }

    #[test]
    fn the_conditions_follow_the_plan() {
        let rows = typical();
        assert_eq!(case(&rows).arms[0].0, 2.0);
        let held: Vec<&str> = CONDITIONS
            .iter()
            .filter(|c| (c.holds)(&case(&rows)))
            .map(|c| c.name)
            .collect();
        let steps = ["(c) Mex", "(c) Mspan", "(c) Mpod", "(c) Mfit", "(c) Mprobe"];
        assert_eq!(held, [&["(a) Mex", "(b) Mprobe"][..], &steps].concat());

        // One matrix is enough to fail each condition, and the bounds themselves pass.
        let set = |n: f64| move |r: &mut Row| r.counts[WHITE] = n;
        for (arm, n, name, expected) in [
            ("Mex", 50.0, "(a) Mex", true),
            ("Mex", 51.0, "(a) Mex", false),
            ("C1", 40.0, "(a) Mex", false),
            ("Mpod", 40.0, "(b) Mprobe", true),
            ("Mpod", 39.0, "(b) Mprobe", false),
            ("Mspan", 39.0, "(b) Mprobe", false),
            ("Mex", 10.0, "(b) Mprobe", true),
            ("Mex", 9.0, "(b) Mprobe", false),
        ] {
            assert_eq!(
                holds(&spoiled(arm, set(n)), name),
                expected,
                "{arm} {n}: {name}"
            );
        }
        assert!(!holds(&spoiled("Mex", |r| r.step = 1.1), "(c) Mex"));
        assert!(!holds(&spoiled("Mex", |r| r.step = f64::NAN), "(c) Mex"));

        // As good as the maps: within twice the better of the two, and converged.
        let near = |bar: f64, fit: f64, probe: f64| {
            let rows = made_up(move |arm, _| match arm {
                "Mspan" => bar,
                "Mfit" => fit,
                _ => probe,
            });
            holds(&rows, "Mspan as good")
        };
        assert!(near(60.0, 30.0, 40.0) && near(60.0, 40.0, 30.0));
        assert!(!near(61.0, 30.0, 40.0) && !near(61.0, 40.0, 30.0));
        assert!(!near(CG_CAP as f64, 3000.0, 3000.0));
    }

    #[test]
    fn descent_is_judged_at_the_last_step_and_ties_go_to_the_least_power() {
        let rows = typical();
        assert_eq!(
            best(&rows, "Mfit", JUDGED_TAU, LAMBDAS[0], |r| r.counts[WHITE]).0,
            ALPHAS[0]
        );
        let (alpha, _, halved) = descends(&rows, "Mex", None);
        assert!(alpha == 2.0 && halved);
        assert!(!descends(&rows, "Mex", Some(1.0)).2);
        assert!(!descends(&rows, "Mfit", None).2);
    }

    #[test]
    fn what_is_judged_and_how_counts_print() {
        let fine: Vec<&str> = CONDITIONS
            .iter()
            .filter(|c| c.judges(true, 64) && !c.judges(true, 32))
            .map(|c| c.name)
            .collect();
        let expected = "(b) Mfit|(b) Mprobe|(c) Mfit|(c) Mprobe|Mspan as good|Mpod as good";
        assert_eq!(fine.join("|"), expected);
        assert!(CONDITIONS.iter().all(|c| !c.judges(false, 64)));
        assert_eq!([count(12.0), count(CG_CAP as f64)], ["12", "≥ 5000"]);
    }

    #[test]
    fn a_verdict_needs_every_judged_run_at_both_grids() {
        let all = ["Adam", "GN200-D", "GN-D, N = 100"].map(|run| [(run, 32), (run, 64)]);
        let all = all.concat();
        assert!(missing(&all).is_empty());
        assert_eq!(missing(&all[1..]), ["Adam, s = 32"]);
    }

    /// One α per arm over all judged cases: a relative mean with the same weight for every case,
    /// whatever its counts and its number of matrices; the unjudged run and the reported λ do not
    /// count; ties go down.
    #[test]
    fn the_one_power_is_the_least_relative_mean() {
        // Mex has 100 `scale`, but `least` at one α for the counts and one for the descent.
        let group = |judged, matrices: usize, scale: f64, least: f64, at: [f64; 2]| {
            let value = |alpha, at| scale * if alpha == at { least } else { 100.0 };
            let mut rows = made_up(|_, _| 70.0);
            rows.retain(|r| ["01", "02"][..matrices].contains(&r.matrix.as_str()));
            for r in rows.iter_mut().filter(|r| r.arm == "Mex") {
                r.counts[WHITE] = value(r.alpha, at[0]);
                r.descent[STEPS.len() - 1] = value(r.alpha, at[1]);
            }
            let at = |lambda| {
                let mut rows = rows.clone();
                for r in &mut rows {
                    r.lambda = lambda;
                    // A trap at the reported λ: α = 3 by far the best.
                    if lambda == LAMBDAS[0] && r.alpha == 3.0 {
                        r.counts[WHITE] *= 1e-6;
                    }
                }
                rows
            };
            Group {
                label: "made up",
                judged,
                s: 64,
                rows: LAMBDAS.map(at).concat(),
                facts: Vec::new(),
            }
        };
        // The first wins by 4 against 2.5; by absolute size or by matrix the second would.
        let groups = [
            group(true, 1, 1.0, 25.0, [1.0, 2.0]),
            group(true, 2, 40.0, 40.0, [2.0, 1.5]),
            group(false, 2, 1.0, 1e-9, [0.5, 0.5]),
        ];
        let one = Powers::hm1(&groups);
        assert_eq!((one.of("Mex"), one.of("Mfit")), (1.0, ALPHAS[0]));
        assert_eq!(Powers::hm2(&groups).of("Mex"), 2.0);
        let case = Case::new(&groups[1].rows, LAMBDAS[1], WHITE, Some(&one));
        assert_eq!(case.arms[0].0, 1.0);
        assert_eq!(case.arm("Mex")[0].counts[WHITE], 4000.0);
    }
}
