//! `gn_steps.csv`: one row per Gauss–Newton step (Phase 10 T3), with a header row: the
//! epoch, every [`GnStep`] field in its declared order (the Ritz pair as two columns,
//! `ritz_min` and `ritz_max`), then the step's wall time. A `None` is an empty field.

use super::{GN_STEPS_CSV, RunDir};
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::Path;
use std::str::FromStr;

use super::csv;
use crate::neural_operators::optim::gauss_newton::{CgStop, GnStep};

/// One row of `gn_steps.csv`: a step's diagnostics and where and how long it ran.
#[derive(Clone, Debug, PartialEq)]
pub struct GnStepRecord {
    /// The zero-based epoch the step belongs to.
    pub epoch: usize,
    /// What the step did; `step.step` counts steps from the run's start.
    pub step: GnStep,
    /// Wall-clock seconds of the step (the optimiser's step only, not the metrics forward).
    pub wall_time_s: f64,
}

/// The passes `gn_steps.csv` records, summed over its rows
/// ([`RunDir::gn_passes`](super::RunDir::gn_passes)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GnPasses {
    /// Forward passes of the optimiser's steps (each finite-difference J v as two).
    pub forward: usize,
    /// Backward passes of the optimiser's steps.
    pub backward: usize,
    /// Steps, one per row.
    pub steps: usize,
}

const HEADER: &str = "epoch,step,phi_before,phi_after,grad_norm,step_norm,\
predicted_reduction,actual_reduction,rho,lambda,lambda_next,accepted,accepted_iteration,\
cg_iterations,cg_rel_residual,cg_stop,ritz_min,ritz_max,adjoint_error,forward_passes,\
backward_passes,wall_time_s";

fn opt<T: ToString>(x: Option<T>) -> String {
    x.map_or(String::new(), |x| x.to_string())
}

/// Appends one row, creating the file with its header if it is missing or empty.
pub(super) fn append_gn_step_row(path: impl AsRef<Path>, r: &GnStepRecord) -> io::Result<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    if file.metadata()?.len() == 0 {
        writeln!(file, "{HEADER}")?;
    }
    let s = &r.step;
    let fields = [
        r.epoch.to_string(),
        s.step.to_string(),
        s.phi_before.to_string(),
        s.phi_after.to_string(),
        s.grad_norm.to_string(),
        s.step_norm.to_string(),
        s.predicted_reduction.to_string(),
        s.actual_reduction.to_string(),
        s.rho.to_string(),
        s.lambda.to_string(),
        s.lambda_next.to_string(),
        s.accepted.to_string(),
        opt(s.accepted_iteration),
        s.cg_iterations.to_string(),
        s.cg_rel_residual.to_string(),
        format!("{:?}", s.cg_stop),
        opt(s.ritz.map(|(lo, _)| lo)),
        opt(s.ritz.map(|(_, hi)| hi)),
        opt(s.adjoint_error),
        s.forward_passes.to_string(),
        s.backward_passes.to_string(),
        r.wall_time_s.to_string(),
    ];
    writeln!(file, "{}", fields.join(","))
}

/// The rows' summed `forward_passes` and `backward_passes`, and the row count.
///
/// # Errors
/// I/O errors, and [`io::ErrorKind::InvalidData`] naming the line for a header without
/// those columns or a field that is empty or does not parse.
pub(super) fn sum_passes(path: impl AsRef<Path>) -> io::Result<GnPasses> {
    let rows = csv::read_required_columns(path, ["forward_passes", "backward_passes"])?;
    Ok(GnPasses {
        forward: rows.iter().map(|[f, _]| f).sum(),
        backward: rows.iter().map(|[_, b]| b).sum(),
        steps: rows.len(),
    })
}

/// What [`RunDir::curve`](super::RunDir::curve) reads of a `gn_steps.csv` row (replication
/// CP2.6): the typed inverse of [`append_gn_step_row`] for those columns.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct GnStepRow {
    pub epoch: usize,
    pub step: u64,
    pub forward_passes: usize,
    pub backward_passes: usize,
    /// The step ran the adjoint check (its `adjoint_error` is recorded).
    pub adjoint_checked: bool,
    pub cg_iterations: usize,
    pub cg_stop: CgStop,
    pub phi_after: f64,
}

/// Field `x` of column `name` in data row `row`, parsed.
fn field<T: FromStr>(x: &str, row: usize, name: &str) -> io::Result<T> {
    x.parse().map_err(|_| csv::unparsed(row, name))
}

/// The rows of `gn_steps.csv`, in file order.
///
/// # Errors
/// I/O errors, and [`io::ErrorKind::InvalidData`] naming the line for a header without one
/// of the columns, a field that does not parse, an empty field other than `adjoint_error`,
/// or a `cg_stop` that is not a [`CgStop`] as the writer prints it.
pub(super) fn read_rows(path: impl AsRef<Path>) -> io::Result<Vec<GnStepRow>> {
    let path = path.as_ref();
    let names = [
        "epoch",
        "step",
        "forward_passes",
        "backward_passes",
        "cg_iterations",
        "phi_after",
    ];
    let rows = csv::read_required_columns::<String, 6>(path, names)?;
    let others = csv::read_columns::<String, 2>(path, ["adjoint_error", "cg_stop"])?;
    rows.into_iter()
        .zip(others)
        .enumerate()
        .map(|(i, (row, [adjoint, stop]))| {
            let [epoch, step, forward, backward, iterations, phi_after] = row;
            let step: u64 = field(&step, i, names[1])?;
            if let Some(a) = &adjoint {
                field::<f64>(a, i, "adjoint_error")?;
            }
            // `CgStop`'s names as the writer prints them (`{:?}`)
            let cg_stop = match stop.as_deref() {
                Some("Converged") => CgStop::Converged,
                Some("Progress") => CgStop::Progress,
                Some("MaxIters") => CgStop::MaxIters,
                Some("NegativeCurvature") => CgStop::NegativeCurvature,
                Some("ZeroRhs") => CgStop::ZeroRhs,
                other => {
                    return Err(csv::invalid_data(format!(
                        "step {step}: cg_stop {other:?} is not a CgStop"
                    )));
                }
            };
            Ok(GnStepRow {
                epoch: field(&epoch, i, names[0])?,
                step,
                forward_passes: field(&forward, i, names[2])?,
                backward_passes: field(&backward, i, names[3])?,
                adjoint_checked: adjoint.is_some(),
                cg_iterations: field(&iterations, i, names[4])?,
                cg_stop,
                phi_after: field(&phi_after, i, names[5])?,
            })
        })
        .collect()
}

impl RunDir {
    /// Appends one Gauss–Newton step's row to `gn_steps.csv`, writing the header first if
    /// the file is new: the file's only writer.
    ///
    /// # Errors
    /// If the file can't be opened or written.
    pub fn append_gn_step(&self, record: &GnStepRecord) -> io::Result<()> {
        append_gn_step_row(self.path.join(GN_STEPS_CSV), record)
    }

    /// Drops the rows of `gn_steps.csv` for epochs `next_epoch` and later, as
    /// [`truncate_metrics`](Self::truncate_metrics) does for `metrics.csv`; nothing to do
    /// for a run without the file (an Adam run).
    ///
    /// # Errors
    /// As [`truncate_metrics`](Self::truncate_metrics).
    pub fn truncate_gn_steps(&self, next_epoch: usize) -> io::Result<()> {
        self.truncate_steps(GN_STEPS_CSV, next_epoch)
    }

    /// The forward and backward passes summed over `gn_steps.csv`, and its row count (the
    /// steps); `None` for a run without the file (an Adam run).
    ///
    /// # Errors
    /// If the file can't be read, lacks the pass columns or has a field that doesn't
    /// parse ([`io::ErrorKind::InvalidData`]).
    pub fn gn_passes(&self) -> io::Result<Option<GnPasses>> {
        self.step_passes(GN_STEPS_CSV)
    }

    /// Drops the rows of the step file `name` for epochs `next_epoch` and later; nothing to
    /// do without the file.
    pub(super) fn truncate_steps(&self, name: &str, next_epoch: usize) -> io::Result<()> {
        let path = self.path.join(name);
        if !path.exists() {
            return Ok(());
        }
        // its first column is the epoch, as in metrics.csv
        csv::truncate_metrics_csv(path, next_epoch)
    }

    /// The passes summed over the step file `name`, `None` without the file.
    pub(super) fn step_passes(&self, name: &str) -> io::Result<Option<GnPasses>> {
        let path = self.path.join(name);
        if !path.exists() {
            return Ok(None);
        }
        sum_passes(path).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(epoch: usize, step: u64, ritz: Option<(f64, f64)>) -> GnStepRecord {
        GnStepRecord {
            epoch,
            step: GnStep {
                step,
                phi_before: 1.5,
                phi_after: 1.25,
                grad_norm: 2.0,
                step_norm: 0.5,
                predicted_reduction: -0.3,
                actual_reduction: -0.25,
                rho: 0.8333,
                lambda: 1.0,
                lambda_next: 1.0,
                accepted: true,
                accepted_iteration: Some(3),
                cg_iterations: 4,
                cg_rel_residual: 1e-3,
                cg_stop: CgStop::MaxIters,
                ritz,
                adjoint_error: None,
                forward_passes: 12,
                backward_passes: 5,
            },
            wall_time_s: 0.75,
        }
    }

    /// A resumed run drops the rows of the epochs after its checkpoint; an Adam run has no
    /// file, which is no error.
    #[test]
    fn truncate_gn_steps_keeps_the_earlier_epochs() {
        use crate::neural_operators::runs::RunDir;
        let root =
            std::env::temp_dir().join(format!("sciml_rs_gn_steps_truncate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let run = RunDir::create(&root, "gn").unwrap();
        run.truncate_gn_steps(2).unwrap();
        assert!(run.gn_passes().unwrap().is_none());
        for (i, epoch) in [0, 0, 1, 2].into_iter().enumerate() {
            run.append_gn_step(&record(epoch, i as u64, None)).unwrap();
        }
        run.truncate_gn_steps(2).unwrap();
        assert_eq!(run.gn_passes().unwrap().unwrap().steps, 3);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rows_follow_the_header_and_passes_sum() {
        let path =
            std::env::temp_dir().join(format!("sciml_rs_gn_steps_{}.csv", std::process::id()));
        std::fs::remove_file(&path).ok();
        append_gn_step_row(&path, &record(0, 0, Some((0.5, 4.0)))).unwrap();
        append_gn_step_row(&path, &record(1, 1, None)).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], HEADER);
        assert_eq!(
            lines[1],
            "0,0,1.5,1.25,2,0.5,-0.3,-0.25,0.8333,1,1,true,3,4,0.001,MaxIters,0.5,4,,12,5,0.75"
        );
        let n = HEADER.split(',').count();
        assert!(lines[1..].iter().all(|l| l.split(',').count() == n));
        let expected = GnPasses {
            forward: 24,
            backward: 10,
            steps: 2,
        };
        assert_eq!(sum_passes(&path).unwrap(), expected);

        // replication CP2.6: the typed rows read back what the writer wrote
        let rows = read_rows(&path).unwrap();
        let expected = |epoch, step| GnStepRow {
            epoch,
            step,
            forward_passes: 12,
            backward_passes: 5,
            adjoint_checked: false,
            cg_iterations: 4,
            cg_stop: CgStop::MaxIters,
            phi_after: 1.25,
        };
        assert_eq!(rows, vec![expected(0, 0), expected(1, 1)]);

        std::fs::write(&path, format!("{HEADER}\n0,0,x\n")).unwrap();
        let err = sum_passes(&path).unwrap_err();
        std::fs::remove_file(&path).ok();
        assert_eq!(err.to_string(), "line 2: could not parse forward_passes");
    }
}
