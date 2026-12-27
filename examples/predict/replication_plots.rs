//! The plateau table and PETScML's four-axis plots (replication CP0.3) for run directories
//! from both code bases: ours (`metrics.csv`, `gn_steps.csv`, `costs.json`) and the layout
//! `tools/petscml/` writes (`steps.csv` beside them), read by [`RunDir::curve`].
//!
//! Run with:
//! cargo run --release --example replication_plots -- <out.md> [<label>=]runs/<run_dir> ...
//!
//! Writes to `<out.md>` a Markdown table, one row per run: the plateau (D5: steps and
//! seconds from the first point whose test metric is at most 1.1, the zero predictor's
//! level, to the first below 0.5), best and final test metric, epochs, steps, oracle calls
//! (PETScML's rule), passes, training time and peak memory. Draws three figures beside it
//! with gnuplot (skipped with a warning if it is missing). Two have four log–log panels each,
//! against epochs, optimiser steps, oracle calls and wall clock: the best-so-far test metric,
//! as PETScML draw it (`<stem>_test.png`), and the training loss, eq. 6, for the runs that
//! record it (`<stem>_loss.png`). The third (replication CP5.10), `<stem>_time.png`, has both
//! against wall clock in hours on a linear axis, each run's plateau marked by its start and
//! end (one closed in 0 steps is not); one hue per solver, our runs solid and PETScML's dashed. Across the two code bases
//! wall clock is each code's time to a result, not a controlled comparison of the methods. A
//! run's label is the directory name unless given.
//!
//! A run's initial point (replication CP0.4: the shared layout's `train_cfg.json`
//! `initial`, our `initial.json`), where it has one, is its curve's first point, at step 0:
//! the plateau and the table's best count it, the table's epochs do not, and the log–log
//! plots leave it out (log axes have no 0; the author, 2026-12-04); the runtime figure draws
//! it at hour 0.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use gnuplot::{
    AlignLeft, AlignTop, Axes2D, AxesCommon, Caption, Color, Dash, DashType, Figure, Graph,
    LineStyle, LineWidth, MarginLeft, MarginRight, Placement, PointSize, PointSymbol, Solid,
};
#[cfg(test)]
use sciml_rs::neural_operators::runs::InitialPoint;
use sciml_rs::neural_operators::runs::{CurvePoint, RunCurve, RunDir};
use sciml_rs::neural_operators::training::config::OptimizerConfig;

/// D5: the plateau starts at the first point with test metric at most this (the zero
/// predictor scores 1).
const ENTER: f64 = 1.1;
/// D5: the plateau ends at the first point with test metric below this.
const LEAVE: f64 = 0.5;

/// D5's plateau statistic of one run.
#[derive(Debug, PartialEq)]
enum Plateau {
    /// The test metric never comes down to [`ENTER`].
    None,
    /// It never falls below [`LEAVE`]: a lower bound, to the run's last point.
    Open { steps: usize, seconds: f64 },
    /// From the first point at or below [`ENTER`] to the first below [`LEAVE`].
    Closed { steps: usize, seconds: f64 },
}

/// D5's plateau in `points`: the indices of its first and last point, and whether the last
/// is below [`LEAVE`] (else the run's last point). `None` if the run never enters it.
fn plateau_span(points: &[CurvePoint]) -> Option<(usize, usize, bool)> {
    let start = points.iter().position(|p| p.test_metric <= ENTER)?;
    let left = points[start..].iter().position(|p| p.test_metric < LEAVE);
    let end = left.map_or(points.len() - 1, |n| start + n);
    Some((start, end, left.is_some()))
}

fn plateau(points: &[CurvePoint]) -> Plateau {
    let Some((start, end, closed)) = plateau_span(points) else {
        return Plateau::None;
    };
    let steps = points[end].steps - points[start].steps;
    let seconds = points[end].time_s - points[start].time_s;
    if closed {
        Plateau::Closed { steps, seconds }
    } else {
        Plateau::Open { steps, seconds }
    }
}

/// The table's two plateau cells: steps and seconds.
fn plateau_cells(p: &Plateau) -> (String, String) {
    match p {
        Plateau::None => ("none".into(), "none".into()),
        Plateau::Open { steps, seconds } => (format!("≥ {steps}"), format!("≥ {seconds:.1}")),
        Plateau::Closed { steps, seconds } => (steps.to_string(), format!("{seconds:.1}")),
    }
}

/// `[<label>=]<dir>`: a label before the first `=` if it has no path separator.
fn parse_run(arg: &str) -> (String, PathBuf) {
    match arg.split_once('=') {
        Some((label, dir)) if !label.contains('/') => (label.to_string(), dir.into()),
        _ => {
            let dir = PathBuf::from(arg.trim_end_matches('/'));
            let label = dir
                .file_name()
                .map_or(arg.into(), |n| n.to_string_lossy().into());
            (label, dir)
        }
    }
}

fn table(runs: &[(String, RunCurve)]) -> String {
    let mut s = String::from(
        "| run | plateau steps | plateau s | best test | final test | epochs | steps | \
         oracle calls | passes (fwd / bwd) | time (s) | peak memory |\n\
         | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for (label, c) in runs {
        let (ps, pt) = plateau_cells(&plateau(&c.points));
        let best = c
            .points
            .iter()
            .map(|p| p.test_metric)
            .fold(f64::INFINITY, f64::min);
        let last = c.points.last();
        let passes = c.passes.map_or("–".into(), |(f, b)| format!("{f} / {b}"));
        let time = c.training_time_s.or(last.map(|p| p.time_s));
        writeln!(
            s,
            "| {label} | {ps} | {pt} | {best:.3e} | {:.3e} | {} | {} | {:.0} | {passes} | {} | {} |",
            last.map_or(f64::NAN, |p| p.test_metric),
            last.map_or(0, |p| p.epochs),
            last.map_or(0, |p| p.steps),
            last.map_or(0.0, |p| p.oracle_calls),
            time.map_or("–".into(), |t| format!("{t:.1}")),
            c.peak_gpu_memory.as_deref().unwrap_or("–"),
        )
        .unwrap();
    }
    s
}

/// An x axis: a point's coordinate.
type Axis = fn(&CurvePoint) -> f64;

/// The four x axes: epochs completed, steps, oracle calls, wall clock.
const AXES: [(&str, Axis); 4] = [
    ("epochs", |p| p.epochs as f64),
    ("optimiser steps", |p| p.steps as f64),
    ("oracle calls", |p| p.oracle_calls),
    ("wall clock (s)", |p| p.time_s),
];

/// A run's line: `y` against `x`, the points where `y` is `None` dropped.
fn series(
    points: &[CurvePoint],
    x: Axis,
    y: impl Fn(&[CurvePoint]) -> Vec<Option<f64>>,
) -> (Vec<f64>, Vec<f64>) {
    points
        .iter()
        .zip(y(points))
        .filter_map(|(p, v)| v.map(|v| (x(p), v)))
        .unzip()
}

/// A run's label as gnuplot's enhanced text, which reads `_` as a subscript.
fn caption(label: &str) -> String {
    label.replace('_', r"\_")
}

/// One figure, four log–log panels, a line per run of `y` (points where it is `None`
/// dropped), from the run's first epoch: the initial point is left out.
fn figure(
    path: &Path,
    title: &str,
    runs: &[(String, RunCurve)],
    y: impl Fn(&[CurvePoint]) -> Vec<Option<f64>>,
) -> Result<(), gnuplot::GnuplotInitError> {
    let mut fig = Figure::new();
    fig.set_multiplot_layout(2, 2).set_title(title);
    for (x_label, x) in AXES {
        let axes = fig
            .axes2d()
            .set_x_label(x_label, &[])
            .set_y_label(title, &[])
            .set_x_log(Some(10.0))
            .set_y_log(Some(10.0));
        for (label, c) in runs {
            let epochs = &c.points[c.points.iter().take_while(|p| p.epochs == 0).count()..];
            let (xs, ys) = series(epochs, x, &y);
            if !xs.is_empty() {
                axes.lines(&xs, &ys, &[Caption(&caption(label)), LineWidth(1.5)]);
            }
        }
    }
    fig.save_to_png(path, 1400, 1000)
}

fn best_so_far(points: &[CurvePoint]) -> Vec<Option<f64>> {
    points
        .iter()
        .scan(f64::INFINITY, |best, p| {
            *best = best.min(p.test_metric);
            Some(Some(*best))
        })
        .collect()
}

fn losses(points: &[CurvePoint]) -> Vec<Option<f64>> {
    points.iter().map(|p| p.loss).collect()
}

fn hours(p: &CurvePoint) -> f64 {
    p.time_s / 3600.0
}

/// A run's plateau on the runtime figure, unless it closed in 0 steps: (hours, best test
/// metric so far) at its two ends.
#[derive(Debug, PartialEq)]
struct Marks {
    start: (f64, f64),
    end: (f64, f64),
    /// Whether the plateau was left at `end`; else `end` is the run's last point.
    closed: bool,
}

fn plateau_marks(points: &[CurvePoint]) -> Option<Marks> {
    let (start, end, closed) = plateau_span(points)?;
    if closed && start == end {
        return None;
    }
    let at = |i: usize| {
        let best = points[..=i].iter().map(|p| p.test_metric);
        (hours(&points[i]), best.fold(f64::INFINITY, f64::min))
    };
    Some(Marks {
        start: at(start),
        end: at(end),
        closed,
    })
}

/// The solver in a `tools/petscml/` run directory's name, `<pde>_petscml_<solver>_…`.
fn petscml_solver(dir_name: &str) -> Option<&str> {
    dir_name.split_once("_petscml_")?.1.split('_').next()
}

/// A run's solver, by PETScML's names (`ref` for the Adam family, `gn` for our
/// Gauss–Newton, a hybrid's included), and whether the run is PETScML's.
fn solver(run: &RunDir) -> (String, bool) {
    let name = run.path().file_name().unwrap_or_default().to_string_lossy();
    if let Some(s) = petscml_solver(&name) {
        return (s.into(), true);
    }
    let ours = match run.training_config().map(|c| c.optimizer) {
        Ok(None | Some(OptimizerConfig::Adam | OptimizerConfig::AdamW)) => "ref",
        Ok(Some(OptimizerConfig::GaussNewton(_))) => "gn",
        Ok(Some(
            OptimizerConfig::Lbfgs(_)
            | OptimizerConfig::Soap(_)
            | OptimizerConfig::NeuralopAdamW(_),
        )) => "other",
        Err(e) => {
            eprintln!("{name}: solver unknown, drawn grey: {e}");
            "other"
        }
    };
    (ours.into(), false)
}

/// The colour of the `k`-th of a solver's `n` runs: the solver's hue, darker with `k`.
fn shade(solver: &str, k: usize, n: usize) -> (u8, u8, u8) {
    let hue: [u8; 3] = match solver {
        "ref" => [0x25, 0x7d, 0xe0],
        "gn" => [0xf4, 0x72, 0x30],
        "tr-gn" => [0x00, 0xb8, 0x94],
        "ls-gn" => [0xf2, 0xa6, 0x00],
        "l-bfgs" => [0xee, 0x7f, 0xac],
        "ls-h" => [0x00, 0x8a, 0x17],
        "tr-h" => [0x6a, 0x4c, 0xe2],
        _ => [0x80; 3],
    };
    let light = 1.0 - 0.5 * k as f64 / (n.max(2) - 1) as f64;
    let [r, g, b] = hue.map(|c| (f64::from(c) * light).round() as u8);
    (r, g, b)
}

/// A run's line on the runtime figure.
struct Style {
    colour: (u8, u8, u8),
    dash: DashType,
}

/// Each run's style from its [`solver`]: the solver's hue in shades, PETScML's dashed.
fn styles(solvers: &[(String, bool)]) -> Vec<Style> {
    let count = |runs: &[(String, bool)], name: &str| runs.iter().filter(|r| r.0 == name).count();
    let style = |(i, (name, petscml)): (usize, &(String, bool))| Style {
        colour: shade(name, count(&solvers[..i], name), count(solvers, name)),
        dash: if *petscml { Dash } else { Solid },
    };
    solvers.iter().enumerate().map(style).collect()
}

/// A panel of the runtime figure: `y` (log) against hours (linear), a line per run from its
/// initial point, the legend to the right.
fn time_panel<'a>(
    fig: &'a mut Figure,
    y_label: &str,
    runs: &[(String, RunCurve)],
    styles: &[Style],
    y: impl Fn(&[CurvePoint]) -> Vec<Option<f64>>,
) -> &'a mut Axes2D {
    let legend = [Placement(AlignLeft, AlignTop)];
    let axes = fig
        .axes2d()
        .set_x_label("wall clock (h)", &[])
        .set_y_label(y_label, &[])
        .set_y_log(Some(10.0))
        .set_margins(&[MarginLeft(0.08), MarginRight(0.78)])
        .set_legend(Graph(1.02), Graph(1.0), &legend, &[]);
    for ((label, c), style) in runs.iter().zip(styles) {
        let (xs, ys) = series(&c.points, hours, &y);
        if !xs.is_empty() {
            let line = [
                // `@` is markup too; the older figures keep theirs, their files frozen
                Caption(&*caption(label).replace('@', r"\@")),
                Color(style.colour.into()),
                LineStyle(style.dash),
                LineWidth(1.5),
            ];
            axes.lines(&xs, &ys, &line);
        }
    }
    axes
}

/// The runtime figure: the best-so-far test metric with each run's plateau marked, and below
/// it the training loss if any run records it.
fn time_figure(
    path: &Path,
    runs: &[(String, RunCurve)],
    styles: &[Style],
    with_loss: bool,
) -> Result<(), gnuplot::GnuplotInitError> {
    let rows = 1 + u32::from(with_loss);
    let mut fig = Figure::new();
    fig.set_multiplot_layout(rows as usize, 1);
    let axes = time_panel(&mut fig, "best test metric", runs, styles, best_so_far);
    axes.set_title(
        "plateau: ○ start, ● end, △ not left by the run's last point; \
         solid ours, dashed PETScML's",
        &[],
    );
    for ((_, c), style) in runs.iter().zip(styles) {
        let Some(m) = plateau_marks(&c.points) else {
            continue;
        };
        let end = if m.closed { 'O' } else { 't' };
        for ((x, y), symbol) in [(m.start, 'o'), (m.end, end)] {
            let colour = Color(style.colour.into());
            axes.points([x], [y], &[colour, PointSymbol(symbol), PointSize(1.5)]);
        }
    }
    if with_loss {
        time_panel(&mut fig, "training loss (eq. 6)", runs, styles, losses);
    }
    fig.save_to_png(path, 1400, 500 * rows)
}

fn main() {
    let usage = "usage: replication_plots <out.md> [<label>=]<run_dir> ...";
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().expect(usage));
    let (runs, solvers): (Vec<_>, Vec<_>) = args
        .map(|a| {
            let (label, dir) = parse_run(&a);
            let (curve, solver) = RunDir::open(&dir)
                .map_err(Into::into)
                .and_then(|r| r.curve().map(|c| (c, solver(&r))))
                .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            ((label, curve), solver)
        })
        .unzip();
    assert!(!runs.is_empty(), "{usage}");

    std::fs::write(&out, table(&runs)).expect("write the table");
    println!("{} runs, table written to {}", runs.len(), out.display());

    let stem = out.with_extension("");
    let png = |suffix: &str| PathBuf::from(format!("{}_{suffix}.png", stem.display()));
    let with_loss: Vec<_> = runs
        .iter()
        .filter(|(_, c)| c.points.iter().any(|p| p.loss.is_some()))
        .cloned()
        .collect();
    let drawn = figure(&png("test"), "best test metric", &runs, best_so_far)
        .and_then(|()| {
            if with_loss.is_empty() {
                return Ok(());
            }
            figure(&png("loss"), "training loss (eq. 6)", &with_loss, losses)
        })
        .and_then(|()| {
            time_figure(
                &png("time"),
                &runs,
                &styles(&solvers),
                !with_loss.is_empty(),
            )
        });
    match drawn {
        Ok(()) => println!("plots written beside {}", out.display()),
        Err(e) => eprintln!("plots skipped: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A curve with one step and one second per epoch.
    fn curve(test: &[f64]) -> Vec<CurvePoint> {
        test.iter()
            .enumerate()
            .map(|(i, &t)| CurvePoint {
                epochs: i + 1,
                steps: i + 1,
                oracle_calls: 2.0 * (i + 1) as f64,
                time_s: (i + 1) as f64,
                loss: None,
                test_metric: t,
            })
            .collect()
    }

    #[test]
    fn never_reaching_the_zero_level_is_none() {
        assert_eq!(plateau(&curve(&[2.5, 1.8, 1.2, 1.11])), Plateau::None);
    }

    #[test]
    fn never_falling_below_half_is_open_to_the_last_epoch() {
        let p = plateau(&curve(&[2.5, 1.0, 0.99, 0.7, 0.5]));
        assert_eq!(
            p,
            Plateau::Open {
                steps: 3,
                seconds: 3.0
            }
        );
    }

    #[test]
    fn starting_below_half_is_no_plateau() {
        let p = plateau(&curve(&[0.08, 0.03]));
        assert_eq!(
            p,
            Plateau::Closed {
                steps: 0,
                seconds: 0.0
            }
        );
    }

    // CO1.3's G0, seed 42: 0.996, 0.988, 0.953, 0.453 → three steps (proposal §2.4)
    #[test]
    fn a_stall_at_the_zero_level_is_counted_in_steps_and_seconds() {
        let p = plateau(&curve(&[2.5, 0.996, 0.988, 0.953, 0.453, 0.28]));
        assert_eq!(
            p,
            Plateau::Closed {
                steps: 3,
                seconds: 3.0
            }
        );
    }

    /// `curve(test)` after an initial point at 0 steps and seconds.
    fn with_initial(initial: f64, test: &[f64]) -> Vec<CurvePoint> {
        let start = InitialPoint::new(initial).into();
        std::iter::once(start).chain(curve(test)).collect()
    }

    // starting at the zero level, the plateau counts from step 0 (replication CP0.4)
    #[test]
    fn a_run_starting_at_the_zero_level_plateaus_from_step_0() {
        let p = plateau(&with_initial(1.03, &[0.99, 0.98, 0.45]));
        assert_eq!(
            p,
            Plateau::Closed {
                steps: 3,
                seconds: 3.0
            }
        );
    }

    // the table's epochs leave the initial point out; plateau and best count it
    #[test]
    fn the_initial_point_is_no_epoch_in_the_table() {
        let row = |points| {
            let c = RunCurve {
                points,
                training_time_s: None,
                peak_gpu_memory: None,
                passes: None,
            };
            table(&[("r".into(), c)])
                .lines()
                .nth(2)
                .unwrap()
                .to_string()
        };
        assert_eq!(
            row(curve(&[0.99, 0.98, 0.45])),
            "| r | 2 | 2.0 | 4.500e-1 | 4.500e-1 | 3 | 3 | 6 | – | 3.0 | – |"
        );
        assert_eq!(
            row(with_initial(1.03, &[0.99, 0.98, 0.45])),
            "| r | 3 | 3.0 | 4.500e-1 | 4.500e-1 | 3 | 3 | 6 | – | 3.0 | – |"
        );
    }

    /// `with_initial(initial, test)` on a clock of half an hour per epoch.
    fn half_hours(initial: f64, test: &[f64]) -> Vec<CurvePoint> {
        let mut points = with_initial(initial, test);
        points.iter_mut().for_each(|p| p.time_s *= 1800.0);
        points
    }

    // the runtime figure's marks (replication CP5.10): hours, on the best-so-far curve
    #[test]
    fn the_plateau_is_marked_in_hours_at_its_start_and_end() {
        // from the initial point at hour 0; the end is the first point below 0.5
        assert_eq!(
            plateau_marks(&half_hours(1.03, &[0.99, 0.98, 0.45, 0.2])),
            Some(Marks {
                start: (0.0, 1.03),
                end: (1.5, 0.45),
                closed: true
            })
        );
        // entered after an epoch; never left, so marked at the last point, whose metric is
        // above the curve's best
        assert_eq!(
            plateau_marks(&half_hours(2.5, &[1.0, 0.7, 0.9])),
            Some(Marks {
                start: (0.5, 1.0),
                end: (1.5, 0.7),
                closed: false
            })
        );
        assert_eq!(plateau_marks(&half_hours(2.5, &[1.8, 1.2])), None);
        // below 0.5 at once: a plateau of 0 steps, not marked
        assert_eq!(plateau_marks(&half_hours(2.5, &[0.3, 0.2])), None);
    }

    #[test]
    fn a_petscml_directory_names_its_solver() {
        let name = petscml_solver;
        let tr = "navier_stokes_petscml_tr-gn_snes_tr_delta0-10_chunk20_seed42_1";
        assert_eq!(name(tr), Some("tr-gn"));
        assert_eq!(name("burgers_petscml_l-bfgs_he_seed42_1"), Some("l-bfgs"));
        assert_eq!(name("burgers_fno_gn_1"), None);
    }

    // one hue per solver, the first run's its own; later runs of the solver darker
    #[test]
    fn a_solvers_runs_share_a_hue_in_darker_shades() {
        assert_eq!(shade("ref", 0, 3), (0x25, 0x7d, 0xe0));
        assert_eq!(shade("ref", 2, 3), (19, 63, 112));
        assert_eq!(shade("ref", 0, 1), (0x25, 0x7d, 0xe0));
        assert_eq!(shade("unknown", 0, 1), (0x80, 0x80, 0x80));
    }

    #[test]
    fn a_label_is_split_off_only_before_a_path() {
        assert_eq!(parse_run("G0=runs/a"), ("G0".into(), "runs/a".into()));
        assert_eq!(parse_run("runs/b/"), ("b".into(), "runs/b".into()));
        assert_eq!(parse_run("runs/x=y"), ("x=y".into(), "runs/x=y".into()));
    }
}
