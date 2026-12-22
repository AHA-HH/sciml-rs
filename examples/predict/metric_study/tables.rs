//! The stored measurements, the verdicts by the rules of `docs/fitted-residual/tasks/CF0.3.md`,
//! and the tables.

use std::fmt::Write as _;
use std::path::Path;

use super::solve::STEPS;
use super::{ALPHAS, JUDGED_TAU, LAMBDAS, TAUS};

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
    /// CG iterations: as a preconditioner on the white right-hand side and on the run's error,
    /// then in the loss on both; NaN where not computed.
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
        let facts = path.replace(".tsv", ".facts.tsv");
        let facts = std::fs::read_to_string(&facts).unwrap_or_else(|e| panic!("{facts}: {e}"));
        let facts = facts.lines().map(|line| {
            let (name, value) = line.split_once('\t').expect("name, tab, value");
            (name.to_owned(), value.parse().expect("a number"))
        });
        Self {
            label,
            judged,
            s: s.parse().expect("the grid"),
            rows: read_rows(Path::new(path)),
            facts: facts.collect(),
        }
    }
}

/// The rows of an arm, one per matrix. `alpha` and `tau` are ignored where the arm has none.
fn select<'a>(rows: &'a [Row], arm: &str, alpha: f64, tau: f64, lambda: f64) -> Vec<&'a Row> {
    let same = |x: f64, y: f64| x.is_nan() || x == y;
    rows.iter()
        .filter(|r| r.arm == arm && r.lambda == lambda && same(r.tau, tau))
        .filter(|r| arm == "M0" || same(r.alpha, alpha))
        .collect()
}

/// The α with the least sum of `score` over the matrices, and its rows.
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
    assert!(!a.is_empty() && a.len() == b.len(), "matrices missing");
    a.iter().zip(b).all(|(a, b)| {
        assert_eq!(a.matrix, b.matrix);
        holds(a, b)
    })
}

/// HM1 on one run, grid and λ, with the counts `which` of [`Row::counts`].
struct Case<'a> {
    none: Vec<&'a Row>,
    c1: Vec<&'a Row>,
    /// Per [`JUDGED_ARMS`], its best α.
    arms: Vec<(f64, Vec<&'a Row>)>,
    which: usize,
}

impl<'a> Case<'a> {
    fn new(rows: &'a [Row], tau: f64, lambda: f64, which: usize) -> Self {
        Self {
            none: select(rows, "M0", 0.0, tau, lambda),
            c1: select(rows, "C1", 0.0, tau, lambda),
            arms: JUDGED_ARMS
                .map(|arm| best(rows, arm, tau, lambda, |r| r.counts[which]))
                .into(),
            which,
        }
    }

    fn arm(&self, name: &str) -> &[&'a Row] {
        let i = JUDGED_ARMS.iter().position(|a| *a == name);
        &self.arms[i.expect("a judged arm")].1
    }

    /// (a) with `rows` in Mex's place: at most half of M0's iterations and fewer than C1's.
    fn halves(&self, rows: &[&Row]) -> bool {
        let n = |r: &Row| r.counts[self.which];
        all(rows, &self.none, |x, none| n(x) <= n(none) / 2.0)
            && all(rows, &self.c1, |x, c1| n(x) < n(c1))
    }

    /// (b): within twice Mex's count, and at most half of Mspan's and of Mpod's.
    fn beats_the_bars(&self, name: &str) -> bool {
        let n = |r: &Row| r.counts[self.which];
        let within = |other: &str, factor: f64| {
            all(self.arm(name), self.arm(other), |x, y| {
                n(x) <= factor * n(y)
            })
        };
        within("Mex", 2.0) && within("Mspan", 0.5) && within("Mpod", 0.5)
    }

    /// (c): the metric loss's step leaves no larger an error than M0's.
    fn steps_as_far(&self, name: &str) -> bool {
        all(self.arm(name), &self.none, |x, none| x.step <= none.step)
    }
}

/// HM2 for one arm at its best α: at most half of M0's error after the last of [`STEPS`].
fn descends(rows: &[Row], arm: &str) -> (f64, bool) {
    let last = |r: &Row| r.descent[STEPS.len() - 1];
    let lambda = LAMBDAS[0]; // descent has no damping
    let none = select(rows, "M0", 0.0, JUDGED_TAU, lambda);
    let (alpha, found) = best(rows, arm, JUDGED_TAU, lambda, last);
    (
        alpha,
        all(&found, &none, |x, none| last(x) <= last(none) / 2.0),
    )
}

fn mark(holds: bool) -> &'static str {
    if holds { "yes" } else { "no" }
}

/// The values over the matrices, "a / b / c".
fn each(rows: &[&Row], value: impl Fn(&Row) -> String) -> String {
    rows.iter()
        .map(|r| value(r))
        .collect::<Vec<_>>()
        .join(" / ")
}

fn mean(rows: &[&Row], value: impl Fn(&Row) -> f64) -> f64 {
    (rows.iter().map(|r| value(r).ln()).sum::<f64>() / rows.len() as f64).exp()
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

/// The counts and the conditions of HM1, per run, grid and λ, on the white (`which` = 0) or the
/// runs' own right-hand side (1), and how often each condition holds.
fn hm1(out: &mut String, groups: &[Group], which: usize) {
    let mut head = heads(&["run", "s", "λ", "M0", "C1"]);
    head.extend(JUDGED_ARMS.map(|arm| format!("{arm} (α)")));
    let mut verdicts = heads(&["run", "s", "λ"]);
    verdicts.extend(["Mex", "Mspan", "Mpod"].map(|a| format!("(a) {a}")));
    verdicts.extend(["Mfit", "Mprobe"].map(|a| format!("(b) {a}")));
    verdicts.extend(JUDGED_ARMS.map(|a| format!("(c) {a}")));
    let (mut counts, mut conditions) = (Vec::new(), Vec::new());
    let mut held = vec![0; verdicts.len() - 3];
    let mut cases = 0;
    for g in groups {
        for (l, lambda) in LAMBDAS.into_iter().enumerate() {
            let case = Case::new(&g.rows, JUDGED_TAU, lambda, which);
            let start = [g.label.to_owned(), g.s.to_string(), format!("{lambda:e}")];
            let count = |rows: &[&Row]| each(rows, |r| r.counts[which].to_string());
            let mut row = start.to_vec();
            row.extend([count(&case.none), count(&case.c1)]);
            row.extend(
                case.arms
                    .iter()
                    .map(|(a, rows)| format!("{} ({a})", count(rows))),
            );
            counts.push(row);
            if l == 0 {
                continue;
            }
            let mut flags = Vec::new();
            flags.extend(["Mex", "Mspan", "Mpod"].map(|a| case.halves(case.arm(a))));
            // (b) is stated at s = 64 only.
            let b = |arm| {
                if g.s == 64 {
                    Some(case.beats_the_bars(arm))
                } else {
                    None
                }
            };
            let mut flags: Vec<Option<bool>> = flags.into_iter().map(Some).collect();
            flags.extend(["Mfit", "Mprobe"].map(b));
            flags.extend(JUDGED_ARMS.map(|a| Some(case.steps_as_far(a))));
            if g.judged {
                cases += 1;
                for (held, flag) in held.iter_mut().zip(&flags) {
                    *held += usize::from(*flag == Some(true));
                }
            }
            let mut row = start.to_vec();
            row.extend(flags.iter().map(|f| f.map_or("–", mark).to_owned()));
            conditions.push(row);
        }
    }
    let mut total = heads(&["**judged runs, holding**", "", ""]);
    total.extend(held.iter().map(usize::to_string));
    conditions.push(total);
    table(out, &head, &counts);
    let judged_64 = cases / 2;
    writeln!(
        out,
        "The conditions; {cases} judged cases, {judged_64} for (b).\n"
    )
    .expect("a string");
    table(out, &verdicts, &conditions);
}

/// In how many judged cases (a) holds for each arm at one α for all.
fn one_alpha(out: &mut String, groups: &[Group]) {
    let mut head = heads(&["arm"]);
    head.extend(ALPHAS.map(|a| format!("α = {a}")));
    let names = ["Mex", "Mex, shifted", "Mspan", "Mpod", "Mfit", "Mprobe"];
    let body = names.map(|arm| {
        let mut row = heads(&[arm]);
        row.extend(ALPHAS.map(|alpha| {
            let judged = groups.iter().filter(|g| g.judged);
            let cases = judged.flat_map(|g| LAMBDAS[1..].iter().map(move |&l| (g, l)));
            let holding = cases.filter(|(g, lambda)| {
                let case = Case::new(&g.rows, JUDGED_TAU, *lambda, 0);
                case.halves(&select(&g.rows, arm, alpha, JUDGED_TAU, *lambda))
            });
            holding.count().to_string()
        }));
        row
    });
    table(out, &head, &body);
}

fn hm2(out: &mut String, groups: &[Group]) {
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
                let (alpha, holds) = descends(&g.rows, arm);
                let rows = select(&g.rows, arm, alpha, JUDGED_TAU, LAMBDAS[0]);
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
                    let (alpha, rows) = best(&g.rows, arm, tau, *lambda, |r| r.counts[0]);
                    format!("{} ({alpha})", each(&rows, |r| r.counts[0].to_string()))
                }));
                body.push(row);
            }
        }
    }
    table(out, &head, &body);
}

/// Every arm and α at the judged τ on one run and grid, means over its matrices.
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
            let none = select(&g.rows, "M0", 0.0, JUDGED_TAU, lambda);
            row.push(format!("{:.1e}", mean(&rows, |r| r.kappa)));
            row.extend([0, 1, 2, 3].map(|i| format!("{:.0}", mean(&rows, |r| r.counts[i]))));
            let ratio = mean(&rows, |r| r.step) / mean(&none, |r| r.step);
            row.push(format!("{ratio:.2}"));
        }
        // C1's metric depends on λ; its descent is the last's.
        let lambda = LAMBDAS[LAMBDAS.len() - 1];
        let rows = select(&g.rows, arm, alpha, JUDGED_TAU, lambda);
        let none = select(&g.rows, "M0", 0.0, JUDGED_TAU, lambda);
        row.extend(std::array::from_fn::<_, { STEPS.len() }, _>(|i| {
            let ratio = mean(&rows, |r| r.descent[i]) / mean(&none, |r| r.descent[i]);
            format!("{ratio:.2}")
        }));
        row
    });
    table(out, &head, &body.collect::<Vec<_>>());
}

/// The Markdown tables of the measured `files`.
pub fn write(path: &Path, files: &[&str]) {
    let groups: Vec<Group> = files.iter().map(|f| Group::read(f)).collect();
    let mut out = String::new();
    let section = |out: &mut String, title: &str| {
        writeln!(out, "### {title}\n").expect("a string");
    };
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
    section(
        &mut out,
        "HM1: CG iterations, white right-hand side (judged)",
    );
    hm1(&mut out, &groups, 0);
    section(
        &mut out,
        "(a) at one α for every case, white: the judged cases that hold",
    );
    one_alpha(&mut out, &groups);
    section(&mut out, "HM1: CG iterations, the runs' own errors");
    hm1(&mut out, &groups, 1);
    section(
        &mut out,
        "HM2: the L² error after 1,000 steps of gradient descent",
    );
    hm2(&mut out, &groups);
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
        Case::new(rows, JUDGED_TAU, LAMBDAS[0], 0)
    }

    #[test]
    fn rows_round_trip() {
        let row = row("01", "Mspan, c = 1", 1.5, 1e-2, 7.0, 0.25);
        assert_eq!(Row::parse(row.line().trim_end()), row);
    }

    #[test]
    fn the_conditions_follow_the_plan() {
        // Mex 40 at α = 2 and more elsewhere; Mfit 70, Mprobe 20, the bars 80 and 90.
        let counts = |arm: &str, alpha: f64| match (arm, alpha) {
            ("Mex", 2.0) => 40.0,
            ("Mex", _) => 55.0,
            ("Mfit", _) => 70.0,
            ("Mprobe", _) => 20.0,
            ("Mspan", _) => 80.0,
            _ => 90.0,
        };
        let rows = made_up(counts);
        let found = case(&rows);
        assert_eq!(found.arms[0].0, 2.0);
        assert!(found.halves(found.arm("Mex")) && !found.halves(found.arm("Mspan")));
        assert!(found.beats_the_bars("Mprobe") && !found.beats_the_bars("Mfit"));
        assert!(found.steps_as_far("Mex"));
        assert_eq!(descends(&rows, "Mex"), (2.0, true));
        assert_eq!(descends(&rows, "Mfit").1, false);

        // One matrix is enough to fail each condition.
        let spoil = |arm: &str, change: &dyn Fn(&mut Row)| {
            let mut rows = rows.clone();
            let mut of = rows.iter_mut().filter(|r| r.matrix == "02" && r.arm == arm);
            of.by_ref().for_each(change);
            rows
        };
        let more = spoil("Mex", &|r| r.counts[0] = 51.0);
        assert!(!case(&more).halves(case(&more).arm("Mex")));
        let fast_c1 = spoil("C1", &|r| r.counts[0] = 40.0);
        assert!(!case(&fast_c1).halves(case(&fast_c1).arm("Mex")));
        let good_pod = spoil("Mpod", &|r| r.counts[0] = 39.0);
        assert!(!case(&good_pod).beats_the_bars("Mprobe"));
        let short_step = spoil("Mex", &|r| r.step = 1.1);
        assert!(!case(&short_step).steps_as_far("Mex"));
    }
}
