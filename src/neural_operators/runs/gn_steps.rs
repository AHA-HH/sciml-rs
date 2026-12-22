//! `gn_steps.csv`: one row per Gauss–Newton step (Phase 10 T3), with a header row: the
//! epoch, every [`GnStep`] field in its declared order (the Ritz pair as two columns,
//! `ritz_min` and `ritz_max`), then the step's wall time. A `None` is an empty field. A file
//! of output-space steps (preconditioning CK1.2b) has five more columns before the wall time,
//! which stays last: `solve` (`dual`), `rhs_jvp`, `precond_age`, `precond_rebuilt` and
//! `construction_products`; a primal file has none of them.

use super::{GN_STEPS_CSV, RunDir, StepFilePasses};
use std::fs::OpenOptions;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::str::FromStr;

use super::csv;
use crate::neural_operators::optim::gauss_newton::{GnStep, OutputStep, StepPasses};

/// One row of `gn_steps.csv`: a step's diagnostics and where and how long it ran.
#[derive(Clone, Debug, PartialEq)]
pub struct GnStepRecord {
    /// The zero-based epoch the step belongs to.
    pub epoch: usize,
    /// What the step did; `step.step` counts steps from the run's start.
    pub step: GnStep,
    /// Wall-clock seconds of the step (the optimiser's step only, not the metrics forward).
    pub wall_time_s: f64,
    /// What an output-space step records beyond a primal one (preconditioning CK1.2b); `None`
    /// for a primal step, whose row has no dual columns.
    pub dual: Option<DualStepRecord>,
}

/// What an output-space ([`Solve::Dual`]) step records beyond a primal one (preconditioning
/// CK1.2b): what [`dual_oracle_calls`] needs, and the output preconditioner's age and builds.
///
/// [`Solve::Dual`]: crate::neural_operators::optim::gauss_newton::Solve::Dual
/// [`dual_oracle_calls`]: crate::neural_operators::optim::gauss_newton::dual_oracle_calls
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualStepRecord {
    /// The step took Jθ for its right-hand side (μ > 0).
    pub rhs_jvp: bool,
    /// [`GaussNewton::output_step`]: the preconditioner's age, whether the step built it, and
    /// the build's kernel products; `None` without an output preconditioner (C0d).
    ///
    /// [`GaussNewton::output_step`]: crate::neural_operators::optim::gauss_newton::GaussNewton::output_step
    pub output: Option<OutputStep>,
}

const HEADER: &str = "epoch,step,phi_before,phi_after,grad_norm,step_norm,\
predicted_reduction,actual_reduction,rho,lambda,lambda_next,accepted,accepted_iteration,\
cg_iterations,cg_rel_residual,cg_stop,ritz_min,ritz_max,adjoint_error,forward_passes,\
backward_passes,wall_time_s";
/// The columns an output-space step's row adds before [`HEADER`]'s last, the wall time.
const DUAL_HEADER: &str = ",solve,rhs_jvp,precond_age,precond_rebuilt,construction_products";

/// The header of a file whose first row is `dual` or not.
fn header(dual: bool) -> String {
    match dual {
        false => HEADER.to_string(),
        true => {
            let base = HEADER
                .strip_suffix(",wall_time_s")
                .expect("the wall time is last");
            format!("{base}{DUAL_HEADER},wall_time_s")
        }
    }
}

fn opt<T: ToString>(x: Option<T>) -> String {
    x.map_or(String::new(), |x| x.to_string())
}

/// Appends one row, creating the file with its header if it is missing or empty: the dual
/// columns too when this first row is an output-space step's (a run's steps share their solve).
pub(super) fn append_gn_step_row(path: impl AsRef<Path>, r: &GnStepRecord) -> io::Result<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    if file.metadata()?.len() == 0 {
        writeln!(file, "{}", header(r.dual.is_some()))?;
    }
    let s = &r.step;
    let mut fields = vec![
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
    ];
    if let Some(d) = &r.dual {
        let o = d.output;
        fields.extend([
            "dual".to_string(),
            d.rhs_jvp.to_string(),
            opt(o.map(|o| o.age)),
            opt(o.map(|o| o.rebuilt)),
            opt(o.map(|o| o.construction_products)),
        ]);
    }
    fields.push(r.wall_time_s.to_string());
    writeln!(file, "{}", fields.join(","))
}

/// What [`dual_oracle_calls`](crate::neural_operators::optim::gauss_newton::dual_oracle_calls)
/// reads of an output-space step's row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DualColumns {
    /// [`DualStepRecord::rhs_jvp`].
    pub rhs_jvp: bool,
    /// The build's kernel products; `None` for an empty field (no output preconditioner).
    pub construction_products: Option<usize>,
}

/// Whether the header of the CSV at `path` names `column`.
fn has_column(path: &Path, column: &str) -> io::Result<bool> {
    let mut header = String::new();
    BufReader::new(std::fs::File::open(path)?).read_line(&mut header)?;
    Ok(header.trim_end().split(',').any(|c| c == column))
}

/// The dual columns of each row of the `gn_steps.csv` at `path`, in file order; `None` for a
/// primal file (no `solve` column).
fn read_dual_columns(path: &Path) -> io::Result<Option<Vec<DualColumns>>> {
    if !has_column(path, "solve")? {
        return Ok(None);
    }
    let rows = csv::read_columns::<String, 3>(path, ["solve", "rhs_jvp", "construction_products"])?;
    rows.into_iter()
        .enumerate()
        .map(|(i, [solve, rhs_jvp, construction])| {
            if solve.as_deref() != Some("dual") {
                return Err(csv::unparsed(i, "solve"));
            }
            Ok(DualColumns {
                rhs_jvp: rhs_jvp
                    .and_then(|x| x.parse().ok())
                    .ok_or_else(|| csv::unparsed(i, "rhs_jvp"))?,
                construction_products: construction
                    .map(|x| x.parse())
                    .transpose()
                    .map_err(|_| csv::unparsed(i, "construction_products"))?,
            })
        })
        .collect::<io::Result<_>>()
        .map(Some)
}

/// What [`RunDir::curve`](super::RunDir::curve) reads of a `gn_steps.csv` row (replication
/// CP2.6): the typed inverse of [`append_gn_step_row`] for those columns.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct GnStepRow {
    /// The zero-based epoch.
    pub epoch: usize,
    /// [`GnStep::step`].
    pub step: u64,
    /// The passes and what CG did.
    pub passes: StepPasses,
    /// [`GnStep::phi_after`].
    pub phi_after: f64,
    /// The dual columns of an output-space step's row; `None` in a primal file.
    pub dual: Option<DualColumns>,
}

/// The rows of `gn_steps.csv`, in file order.
///
/// # Errors
/// I/O errors, and [`io::ErrorKind::InvalidData`] naming the line for a header without one
/// of the columns, a field that does not parse, an empty field other than `adjoint_error`,
/// a `cg_stop` that is not a [`CgStop`] as the writer prints it, or in a dual file a `solve`
/// other than `dual` or an `rhs_jvp` or `construction_products` that does not parse.
///
/// [`CgStop`]: crate::neural_operators::optim::gauss_newton::CgStop
pub(super) fn read_rows(path: impl AsRef<Path>) -> io::Result<Vec<GnStepRow>> {
    let path = path.as_ref();
    let mut dual = read_dual_columns(path)?.map(Vec::into_iter);
    let names = [
        "epoch",
        "step",
        "forward_passes",
        "backward_passes",
        "adjoint_error",
        "cg_iterations",
        "cg_stop",
        "phi_after",
    ];
    let rows = csv::read_columns::<String, 8>(path, names)?;
    rows.into_iter()
        .enumerate()
        .map(|(i, row)| {
            // field `x` of column `name`, required and parsed
            fn req<T: FromStr>(x: Option<String>, i: usize, name: &str) -> io::Result<T> {
                x.and_then(|x| x.parse().ok())
                    .ok_or_else(|| csv::unparsed(i, name))
            }
            let [
                epoch,
                step,
                forward,
                backward,
                adjoint,
                iterations,
                stop,
                phi_after,
            ] = row;
            let step: u64 = req(step, i, "step")?;
            // only its presence counts, but a garbled value is still refused, as before CP2.6
            if let Some(a) = adjoint.as_deref() {
                a.parse::<f64>()
                    .map_err(|_| csv::unparsed(i, "adjoint_error"))?;
            }
            Ok(GnStepRow {
                epoch: req(epoch, i, "epoch")?,
                step,
                passes: StepPasses {
                    forward_passes: req(forward, i, "forward_passes")?,
                    backward_passes: req(backward, i, "backward_passes")?,
                    cg_iterations: req(iterations, i, "cg_iterations")?,
                    // `CgStop`'s names as the writer prints them (`{:?}`)
                    cg_stop: req(stop, i, "cg_stop")?,
                    adjoint_checked: adjoint.is_some(),
                },
                phi_after: req(phi_after, i, "phi_after")?,
                dual: dual.as_mut().and_then(Iterator::next),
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
    pub fn gn_passes(&self) -> io::Result<Option<StepFilePasses>> {
        self.step_passes(GN_STEPS_CSV)
    }

    /// The output preconditioner's construction products summed over `gn_steps.csv`
    /// (preconditioning CK1.2b), for `costs.json`; `None` for a run without the file, without
    /// the dual columns (a primal or Adam run) or without an output preconditioner (C0d).
    ///
    /// # Errors
    /// If the file can't be read or a dual column doesn't parse
    /// ([`io::ErrorKind::InvalidData`]).
    pub fn gn_construction_products(&self) -> io::Result<Option<usize>> {
        let path = self.path.join(GN_STEPS_CSV);
        if !path.exists() {
            return Ok(None);
        }
        Ok(read_dual_columns(&path)?.and_then(|rows| {
            let built = rows.iter().filter_map(|d| d.construction_products);
            built.reduce(|a, b| a + b)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::super::csv::sum_passes;
    use super::*;
    use crate::neural_operators::optim::gauss_newton::CgStop;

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
            dual: None,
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
        let expected = StepFilePasses {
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
            passes: StepPasses::from(&record(epoch, step, None).step),
            phi_after: 1.25,
            dual: None,
        };
        assert_eq!(rows, vec![expected(0, 0), expected(1, 1)]);

        std::fs::write(&path, format!("{HEADER}\n0,0,x\n")).unwrap();
        let err = sum_passes(&path).unwrap_err();
        std::fs::remove_file(&path).ok();
        assert_eq!(err.to_string(), "line 2: could not parse forward_passes");
    }

    /// Preconditioning CK1.2b: a dual file has the primal columns, the five dual ones, then the
    /// wall time;
    /// they read back, and the construction products sum; a run without an output
    /// preconditioner, and a primal run, have no sum.
    #[test]
    fn a_dual_file_has_its_columns_and_reads_them_back() {
        use crate::neural_operators::runs::RunDir;
        let root =
            std::env::temp_dir().join(format!("sciml_rs_gn_steps_dual_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let run = RunDir::create(&root, "dual").unwrap();
        let dual = |rhs_jvp, output| GnStepRecord {
            dual: Some(DualStepRecord { rhs_jvp, output }),
            ..record(0, 0, None)
        };
        let built = OutputStep {
            age: 0,
            rebuilt: true,
            construction_products: 5,
        };
        let reused = OutputStep {
            age: 1,
            rebuilt: false,
            construction_products: 0,
        };
        for r in [
            dual(true, Some(built)),
            dual(true, Some(reused)),
            dual(false, None),
        ] {
            run.append_gn_step(&r).unwrap();
        }
        let path = run.path().join(GN_STEPS_CSV);
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], header(true));
        assert!(lines[0].ends_with(",construction_products,wall_time_s"));
        let primal = "0,0,1.5,1.25,2,0.5,-0.3,-0.25,0.8333,1,1,true,3,4,0.001,MaxIters,,,,12,5";
        assert_eq!(lines[1], format!("{primal},dual,true,0,true,5,0.75"));
        assert_eq!(lines[3], format!("{primal},dual,false,,,,0.75"));
        let read: Vec<_> = read_rows(&path).unwrap().iter().map(|r| r.dual).collect();
        let columns = |rhs_jvp, construction_products| {
            Some(DualColumns {
                rhs_jvp,
                construction_products,
            })
        };
        let read_back = [
            columns(true, Some(5)),
            columns(true, Some(0)),
            columns(false, None),
        ];
        assert_eq!(read, read_back);
        assert_eq!(run.gn_construction_products().unwrap(), Some(5));

        // C0d: dual columns, no preconditioner, no sum
        let c0d = RunDir::create(&root, "c0d").unwrap();
        c0d.append_gn_step(&dual(true, None)).unwrap();
        assert_eq!(c0d.gn_construction_products().unwrap(), None);

        let primal_run = RunDir::create(&root, "primal").unwrap();
        assert_eq!(primal_run.gn_construction_products().unwrap(), None);
        primal_run.append_gn_step(&record(0, 0, None)).unwrap();
        assert_eq!(primal_run.gn_construction_products().unwrap(), None);
        let _ = std::fs::remove_dir_all(&root);
    }
}
