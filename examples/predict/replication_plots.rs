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
//! (PETScML's rule), passes, training time and peak memory. Draws two figures beside it
//! with gnuplot (skipped with a warning if it is missing), four log–log panels each, against
//! epochs, optimiser steps, oracle calls and wall clock: the best-so-far test metric, as
//! PETScML draw it (`<stem>_test.png`), and the training loss, eq. 6, for the runs that
//! record it (`<stem>_loss.png`). A run's label is the directory name unless given.
//!
//! A run's initial point (replication CP0.4: the shared layout's `train_cfg.json`
//! `initial`, our `initial.json`), where it has one, is its curve's first point, at step 0:
//! the plateau and the table's best count it, the table's epochs do not, and the plots
//! leave it out (log axes have no 0; the author, 2026-12-04).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use gnuplot::{AxesCommon, Caption, Figure, LineWidth};
#[cfg(test)]
use sciml_rs::neural_operators::runs::InitialPoint;
use sciml_rs::neural_operators::runs::{CurvePoint, RunCurve, RunDir};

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

fn plateau(points: &[CurvePoint]) -> Plateau {
    let Some(i) = points.iter().position(|p| p.test_metric <= ENTER) else {
        return Plateau::None;
    };
    let start = &points[i];
    let span = |p: &CurvePoint| (p.steps - start.steps, p.time_s - start.time_s);
    match points[i..].iter().find(|p| p.test_metric < LEAVE) {
        Some(p) => {
            let (steps, seconds) = span(p);
            Plateau::Closed { steps, seconds }
        }
        None => {
            let (steps, seconds) = span(points.last().unwrap_or(start));
            Plateau::Open { steps, seconds }
        }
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
            let (xs, ys): (Vec<f64>, Vec<f64>) = epochs
                .iter()
                .zip(y(epochs))
                .filter_map(|(p, v)| v.map(|v| (x(p), v)))
                .unzip();
            if !xs.is_empty() {
                // gnuplot's enhanced text reads `_` as a subscript
                let caption = label.replace('_', r"\_");
                axes.lines(&xs, &ys, &[Caption(&caption), LineWidth(1.5)]);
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

fn main() {
    let usage = "usage: replication_plots <out.md> [<label>=]<run_dir> ...";
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().expect(usage));
    let runs: Vec<(String, RunCurve)> = args
        .map(|a| {
            let (label, dir) = parse_run(&a);
            let curve = RunDir::open(&dir)
                .map_err(Into::into)
                .and_then(|r| r.curve())
                .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            (label, curve)
        })
        .collect();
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
    let drawn = figure(&png("test"), "best test metric", &runs, best_so_far).and_then(|()| {
        if with_loss.is_empty() {
            return Ok(());
        }
        figure(&png("loss"), "training loss (eq. 6)", &with_loss, |ps| {
            ps.iter().map(|p| p.loss).collect()
        })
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
        assert_eq!(shade("ref", 2, 3), (15, 50, 90));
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
