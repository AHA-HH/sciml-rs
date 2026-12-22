//! A run's training curve on PETScML's four axes (replication CP0.3): epochs, optimiser
//! steps, oracle calls and wall clock, read from either code base's run directory
//! ([`RunDir::curve`](super::RunDir::curve)); the two layouts are in [`RunCurve`]'s docs.

// Burn's `#[derive(Config)]` writes `field: field` in the `new` it generates.
#![allow(clippy::redundant_field_names)]

use std::collections::BTreeMap;
use std::error::Error;
use std::io;
use std::path::Path;

use burn::config::Config;

use super::{
    COSTS, GN_STEPS_CSV, INITIAL_JSON, LBFGS_STEPS_CSV, METRICS_CSV, RunDir, STEPS_CSV, TRAIN_CFG,
    csv::read_columns, gn_steps,
};
use crate::neural_operators::optim::gauss_newton::{ObjectiveEvaluations, dual_oracle_calls};

/// A run's state at the end of one epoch, or before its first step (the initial point,
/// replication CP0.4); the counts and the time are cumulative.
#[derive(Clone, Debug, PartialEq)]
pub struct CurvePoint {
    /// Epochs completed: the zero-based epoch + 1, or 0 at the initial point (0 steps,
    /// oracle calls and seconds too).
    pub epochs: usize,
    /// Optimiser steps since the run's start.
    pub steps: usize,
    /// Oracle calls since the run's start, by PETScML's rule ([`RunCurve`]'s docs).
    pub oracle_calls: f64,
    /// Wall-clock seconds since the run's start (training and evaluation).
    pub time_s: f64,
    /// The training loss, PETScML's eq. 6, where the run records it.
    pub loss: Option<f64>,
    /// The test metric, mean relative L² (eq. 7).
    pub test_metric: f64,
}

/// A run's state at its initial parameters, before the first step (replication CP0.4): the
/// shared layout's `train_cfg.json` `initial` (other keys there ignored), and our runs'
/// `initial.json` ([`RunDir::save_initial`]).
#[derive(Config, Debug, PartialEq)]
pub struct InitialPoint {
    /// The training loss, PETScML's eq. 6; `None` in our runs (our loss is the MSE).
    pub train_loss: Option<f64>,
    /// The test metric, mean relative L² (eq. 7).
    pub test_metric: f64,
    /// Seconds the evaluation took, which `costs.json`'s `training_time_s` leaves out (the
    /// author, 2026-12-04); `None` in the shared layout.
    pub eval_time_s: Option<f64>,
}

impl From<InitialPoint> for CurvePoint {
    fn from(p: InitialPoint) -> Self {
        CurvePoint {
            epochs: 0,
            steps: 0,
            oracle_calls: 0.0,
            time_s: 0.0,
            loss: p.train_loss,
            test_metric: p.test_metric,
        }
    }
}

/// PETScML's oracle weights (Python's `ORACLE_WEIGHTS`): an objective evaluation 1, a
/// gradient or a Gauss–Newton product 2.
const ORACLE_WEIGHTS: OracleWeights = OracleWeights {
    objective: 1.0,
    gradient: 2.0,
};

/// [`ORACLE_WEIGHTS`]' fields, by
/// [`StepOracleCalls`](crate::neural_operators::optim::gauss_newton::StepOracleCalls)' kinds.
struct OracleWeights {
    objective: f64,
    gradient: f64,
}

/// The keys of a shared layout's `train_cfg.json` this reader uses.
#[derive(Config, Debug)]
struct SharedTrainConfig {
    initial: Option<InitialPoint>,
}

/// A run's curve and costs, from either layout.
///
/// The first point is the initial one (0 epochs) where the run records it: the shared
/// layout's `train_cfg.json` `initial`, our `initial.json`; runs without it start at their
/// first epoch.
///
/// **The shared layout** (`docs/replication/roadmap.md`), a run with `steps.csv`, as
/// `tools/petscml/` writes it:
/// - `metrics.csv`: `epoch,train_loss,train_metric,test_metric,epoch_time_s`, one row per
///   epoch (a full-batch solver's step is an epoch); the loss is PETScML's eq. 6 (empty if
///   not recorded), the metrics eq. 7;
/// - `steps.csv`: one row per optimiser step, read by column name: `epoch` and
///   `oracle_calls` (the step's, by PETScML's rule) are needed, any other column is ignored;
///   the steps of the epoch after the last `metrics.csv` row (a run stopped mid-epoch) are
///   dropped;
/// - `costs.json`: `training_time_s`, `peak_gpu_memory` (`"<n> MiB"`), `forward_passes`,
///   `backward_passes` (each optional), other keys ignored.
///
/// **Our runs**: `metrics.csv`, `gn_steps.csv` for Gauss–Newton epochs, `costs.json`. Oracle
/// calls by PETScML's whole rule (objective 1, gradient 2, Gauss–Newton product 2, × B/N;
/// replication CP2.4a): an Adam epoch 2 (a gradient on every sample once); a Gauss–Newton
/// step (2 g + s) × B/N, with B/N = 1 / the epoch's steps, g its gradient-like calls (its
/// backward passes, less the adjoint check's one) and s its objective evaluations (the ρ
/// check and backtracking trials). `gn_steps.csv` has no column for s;
/// [`ObjectiveEvaluations`] recovers both counts from the steps' passes, beside the step
/// that counts them (CP2.6, CP4.6); this reader applies only the weights.
/// **`cg_stop`** is a column of both `gn_steps.csv` and the shared `steps.csv`, with two
/// vocabularies: [`CgStop`](crate::neural_operators::optim::gauss_newton::CgStop)'s names in
/// ours, PETSc's `KSP.ConvergedReason` names (or the raw integer) or `cauchy` in the
/// shared layout's. This reader ignores the shared column, and refuses a `gn_steps.csv`
/// value that is not a `CgStop`.
/// The loss is 2 Φ after the epoch's last Gauss–Newton step (eq. 6 when μ = 0; Φ includes
/// ½μ‖θ‖² otherwise); Adam epochs have none, since our `metrics.csv` holds the MSE.
/// Adam epochs share `costs.json`'s `optimisation_steps` left after the Gauss–Newton steps
/// evenly. L-BFGS runs are refused: their oracle count is not defined yet.
#[derive(Clone, Debug, PartialEq)]
pub struct RunCurve {
    /// The initial point, if recorded, then one point per epoch, in order.
    pub points: Vec<CurvePoint>,
    /// `costs.json`'s training time, if recorded.
    pub training_time_s: Option<f64>,
    /// `costs.json`'s peak device memory as written (`"<n> MiB"`), if recorded.
    pub peak_gpu_memory: Option<String>,
    /// `costs.json`'s forward and backward passes, if both are recorded.
    pub passes: Option<(usize, usize)>,
}

/// The keys of a shared layout's `costs.json` this reader uses.
#[derive(Config, Debug)]
struct SharedCosts {
    training_time_s: Option<f64>,
    peak_gpu_memory: Option<String>,
    forward_passes: Option<usize>,
    backward_passes: Option<usize>,
}

fn invalid(what: String) -> Box<dyn Error> {
    super::csv::invalid_data(what).into()
}

/// `result`, its error naming the file `path`.
fn in_file<T>(result: io::Result<T>, path: &Path) -> Result<T, Box<dyn Error>> {
    result.map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())).into())
}

/// `value` or an error naming the column and file.
fn required(value: Option<f64>, name: &str, path: &Path) -> Result<f64, Box<dyn Error>> {
    value.ok_or_else(|| invalid(format!("{}: empty {name}", path.display())))
}

/// An epoch field: a non-negative whole number.
fn epoch_of(value: Option<f64>, path: &Path) -> Result<usize, Box<dyn Error>> {
    let e = required(value, "epoch", path)?;
    if e < 0.0 || e.fract() != 0.0 {
        return Err(invalid(format!(
            "{}: epoch {e} is not a whole number",
            path.display()
        )));
    }
    Ok(e as usize)
}

impl RunDir {
    /// The run's curve on the four axes and its costs, from the shared layout if the run
    /// has `steps.csv`, else from our files (the layouts in [`RunCurve`]'s docs).
    ///
    /// # Errors
    /// A missing or malformed file (`initial.json` and, for the shared layout,
    /// `train_cfg.json` only if present); an empty required field or an epoch that is not a
    /// whole number; a shared run whose `steps.csv` and `metrics.csv` epochs differ, other
    /// than by a trailing incomplete epoch; an L-BFGS run; one of our runs with Adam epochs
    /// but no `optimisation_steps` in `costs.json`, or an epoch without `epoch_time_s`.
    pub fn curve(&self) -> Result<RunCurve, Box<dyn Error>> {
        let (mut curve, initial) = if self.path.join(STEPS_CSV).exists() {
            let cfg: Option<SharedTrainConfig> = self.optional_config(TRAIN_CFG)?;
            (self.shared_curve()?, cfg.and_then(|c| c.initial))
        } else {
            (self.our_curve()?, self.initial()?)
        };
        if let Some(p) = initial {
            curve.points.insert(0, p.into());
        }
        Ok(curve)
    }

    /// The run's `initial.json` ([`RunDir::save_initial`]), or `None` if it has none.
    ///
    /// # Errors
    /// If `initial.json` exists but can't be read or parsed.
    pub fn initial(&self) -> Result<Option<InitialPoint>, Box<dyn Error>> {
        self.optional_config(INITIAL_JSON)
    }

    /// Writes `initial.json`, the run's state before its first step (replication CP0.4),
    /// replacing it if present.
    ///
    /// # Errors
    /// If the file can't be written.
    pub fn save_initial(&self, initial: &InitialPoint) -> io::Result<()> {
        initial.save(self.path.join(INITIAL_JSON))
    }

    fn shared_curve(&self) -> Result<RunCurve, Box<dyn Error>> {
        let steps_path = self.path.join(STEPS_CSV);
        // per epoch: (steps, oracle calls)
        let mut per_epoch: BTreeMap<usize, (usize, f64)> = BTreeMap::new();
        let rows = read_columns(&steps_path, ["epoch", "oracle_calls"]);
        for [epoch, calls] in in_file(rows, &steps_path)? {
            let e = per_epoch.entry(epoch_of(epoch, &steps_path)?).or_default();
            e.0 += 1;
            e.1 += required(calls, "oracle_calls", &steps_path)?;
        }
        let path = self.path.join(METRICS_CSV);
        let cols = ["epoch", "train_loss", "test_metric", "epoch_time_s"];
        let (mut steps, mut oracle_calls, mut time_s) = (0, 0.0, 0.0);
        let mut points = Vec::new();
        for [epoch, loss, test, time] in in_file(read_columns(&path, cols), &path)? {
            let epoch = epoch_of(epoch, &path)?;
            // every epoch has at least one step, and every step an epoch in metrics.csv
            let (s, o) = per_epoch.remove(&epoch).ok_or_else(|| {
                invalid(format!(
                    "{}: epoch {epoch} has no steps",
                    steps_path.display()
                ))
            })?;
            steps += s;
            oracle_calls += o;
            time_s += required(time, "epoch_time_s", &path)?;
            points.push(CurvePoint {
                epochs: epoch + 1,
                steps,
                oracle_calls,
                time_s,
                loss,
                test_metric: required(test, "test_metric", &path)?,
            });
        }
        // a run stopped mid-epoch: the epoch after the last row has steps but no row yet
        let next = points.last().map_or(0, |p| p.epochs);
        if per_epoch.last_key_value().is_some_and(|(&e, _)| e == next) {
            per_epoch.pop_last();
        }
        if let Some(epoch) = per_epoch.keys().next() {
            return Err(invalid(format!(
                "{}: epoch {epoch} is not in metrics.csv",
                steps_path.display()
            )));
        }
        let costs: Option<SharedCosts> = self.optional_config(COSTS)?;
        Ok(RunCurve {
            points,
            training_time_s: costs.as_ref().and_then(|c| c.training_time_s),
            peak_gpu_memory: costs.as_ref().and_then(|c| c.peak_gpu_memory.clone()),
            passes: costs.and_then(|c| c.forward_passes.zip(c.backward_passes)),
        })
    }

    fn our_curve(&self) -> Result<RunCurve, Box<dyn Error>> {
        if self.path.join(LBFGS_STEPS_CSV).exists() {
            return Err(invalid(format!(
                "{}: L-BFGS runs are not supported (their oracle count is not defined)",
                self.path.display()
            )));
        }
        let metrics = self.metrics()?;
        let costs = self.costs()?;
        // per epoch: its Gauss–Newton steps, (whole-batch oracle calls, 2 Φ after)
        let mut gn: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
        let gn_path = self.path.join(GN_STEPS_CSV);
        if gn_path.exists() {
            let mut evaluations = ObjectiveEvaluations::default();
            for row in in_file(gn_steps::read_rows(&gn_path), &gn_path)? {
                // an output-space step's passes follow their own rule (preconditioning CK1.2b)
                let calls = match row.dual {
                    Some(d) => dual_oracle_calls(
                        row.passes,
                        d.rhs_jvp,
                        d.construction_products.unwrap_or(0),
                    ),
                    None => evaluations.next(row.step, row.passes),
                };
                let c = calls.ok_or_else(|| {
                    invalid(format!(
                        "{}: step {}: passes below the rule's",
                        gn_path.display(),
                        row.step
                    ))
                })?;
                let calls = ORACLE_WEIGHTS.gradient * c.gradient as f64
                    + ORACLE_WEIGHTS.objective * c.objective as f64;
                gn.entry(row.epoch)
                    .or_default()
                    .push((calls, 2.0 * row.phi_after));
            }
        }
        let gn_steps: usize = gn.values().map(Vec::len).sum();
        let adam_epochs = metrics
            .iter()
            .filter(|m| !gn.contains_key(&m.epoch))
            .count();
        let adam_steps = if adam_epochs == 0 {
            0
        } else {
            let total = costs
                .as_ref()
                .and_then(|c| c.optimisation_steps)
                .ok_or_else(|| {
                    invalid(format!(
                        "{}: no optimisation_steps in costs.json",
                        self.path.display()
                    ))
                })?;
            total.checked_sub(gn_steps).ok_or_else(|| {
                invalid(format!(
                    "{}: optimisation_steps {total} below the {gn_steps} Gauss–Newton steps",
                    self.path.display()
                ))
            })?
        };

        let (mut gn_done, mut adam_done, mut oracle_calls, mut time_s) = (0, 0, 0.0, 0.0);
        let mut points = Vec::with_capacity(metrics.len());
        for m in &metrics {
            let loss = match gn.get(&m.epoch) {
                Some(rows) => {
                    let fraction = 1.0 / rows.len() as f64;
                    oracle_calls += rows.iter().map(|(o, _)| o * fraction).sum::<f64>();
                    gn_done += rows.len();
                    rows.last().map(|&(_, loss)| loss)
                }
                None => {
                    adam_done += 1;
                    oracle_calls += ORACLE_WEIGHTS.gradient;
                    None
                }
            };
            time_s += m.epoch_time_s.ok_or_else(|| {
                invalid(format!(
                    "{}: epoch {} has no epoch_time_s",
                    self.path.display(),
                    m.epoch
                ))
            })?;
            points.push(CurvePoint {
                epochs: m.epoch + 1,
                steps: gn_done + adam_done * adam_steps / adam_epochs.max(1),
                oracle_calls,
                time_s,
                loss,
                test_metric: f64::from(m.test_l2),
            });
        }
        Ok(RunCurve {
            points,
            training_time_s: costs.as_ref().map(|c| c.training_time_s),
            peak_gpu_memory: costs.as_ref().map(|c| c.peak_gpu_memory.clone()),
            passes: costs.and_then(|c| c.forward_passes.zip(c.backward_passes)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_operators::optim::gauss_newton::{CgStop, GnStep};
    use crate::neural_operators::runs::{EpochMetrics, GnStepRecord};

    fn fixture(name: &str) -> RunCurve {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/replication")
            .join(name);
        RunDir::open(dir).unwrap().curve().unwrap()
    }

    fn point(
        epoch: usize,
        steps: usize,
        oracle_calls: f64,
        time_s: f64,
        loss: Option<f64>,
        test_metric: f64,
    ) -> CurvePoint {
        CurvePoint {
            epochs: epoch + 1,
            steps,
            oracle_calls,
            time_s,
            loss,
            test_metric,
        }
    }

    // two steps in epoch 0 (oracle 4 + 6), one in epoch 1 (3.5); times summed
    #[test]
    fn reads_the_shared_layout() {
        let c = fixture("shared");
        assert_eq!(
            c.points,
            vec![
                point(0, 2, 10.0, 2.0, Some(0.5), 1.05),
                point(1, 3, 13.5, 3.5, Some(0.25), 0.45),
            ]
        );
        assert_eq!(c.training_time_s, Some(3.5));
        assert_eq!(c.peak_gpu_memory.as_deref(), Some("120 MiB"));
        assert_eq!(c.passes, Some((30, 12)));
    }

    // the shared fixture with `train_cfg.json`'s `initial` first, at 0 steps, calls and time
    #[test]
    fn reads_the_shared_initial_point() {
        let c = fixture("shared_initial");
        assert_eq!(c.points[0], initial(Some(1.06), 1.03));
        assert_eq!(c.points[1..], fixture("shared").points[..]);
    }

    // `initial.json` before our epochs, without a loss (ours is not eq. 6)
    #[test]
    fn reads_our_initial_point() {
        let c = fixture("ours_gn_initial");
        assert_eq!(c.points[0], initial(None, 1.02));
        assert_eq!(c.points[1..], fixture("ours_gn").points[..]);
    }

    #[test]
    fn runs_without_the_file_have_no_initial_point() {
        for name in ["shared", "ours_gn", "ours_adam"] {
            assert!(fixture(name).points.iter().all(|p| p.epochs > 0));
        }
    }

    fn initial(loss: Option<f64>, test_metric: f64) -> CurvePoint {
        CurvePoint {
            epochs: 0,
            steps: 0,
            oracle_calls: 0.0,
            time_s: 0.0,
            loss,
            test_metric,
        }
    }

    #[test]
    fn save_initial_round_trips() {
        let dir = std::env::temp_dir().join(format!("sciml_rs_initial_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let run = RunDir::open(&dir).unwrap();
        run.save_initial(&InitialPoint::new(0.75)).unwrap();
        let read = InitialPoint::load(dir.join(INITIAL_JSON));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(CurvePoint::from(read.unwrap()), initial(None, 0.75));
    }

    // gradients and products 2 × (backward − adjoint), objective evaluations s = forward −
    // backward − 2 (cg_iterations + warm start + adjoint): step 0 2 · 10 + (20 − 11 − 8) =
    // 21, step 1 (warm) 2 · 7 + (17 − 7 − 8) = 16, so epoch 0 (B/N = 1/2) 18.5; step 2
    // 2 · 5 + (14 − 5 − 8) = 11
    #[test]
    fn reads_our_gauss_newton_run() {
        let c = fixture("ours_gn");
        let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
        let expected = [
            point(0, 2, 18.5, 10.0, Some(0.9), 0.99),
            point(1, 3, 29.5, 12.0, Some(0.4), 0.4),
        ];
        assert_eq!(c.points.len(), 2);
        for (p, e) in c.points.iter().zip(&expected) {
            assert_eq!((p.epochs, p.steps), (e.epochs, e.steps));
            assert!(close(p.oracle_calls, e.oracle_calls) && close(p.time_s, e.time_s));
            assert!(close(p.loss.unwrap(), e.loss.unwrap()));
            assert!(close(p.test_metric, e.test_metric));
        }
        assert_eq!(c.passes, Some((51, 23)));
        assert_eq!(c.peak_gpu_memory.as_deref(), Some("300 MiB"));
    }

    /// A scratch run of ours, one epoch per Gauss–Newton step, written by the run's own
    /// writers; `edit` may then change `gn_steps.csv`'s text before it is read.
    fn read_ours_with_gn_steps(
        tag: &str,
        steps: &[GnStep],
        edit: impl FnOnce(String) -> String,
    ) -> Result<RunCurve, String> {
        let dir = std::env::temp_dir().join(format!("sciml_rs_ours_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let run = RunDir::open(&dir).unwrap();
        for (epoch, step) in steps.iter().enumerate() {
            let record = GnStepRecord {
                epoch,
                step: step.clone(),
                wall_time_s: 1.0,
                dual: None,
            };
            run.append_gn_step(&record).unwrap();
            run.append_metrics(&EpochMetrics {
                epoch,
                train_mse: 0.1,
                train_l2: 0.5,
                test_l2: 0.5,
                current_lr: 0.1,
                epoch_time_s: Some(1.0),
            })
            .unwrap();
        }
        let path = dir.join(GN_STEPS_CSV);
        std::fs::write(&path, edit(std::fs::read_to_string(&path).unwrap())).unwrap();
        let curve = run.curve();
        let _ = std::fs::remove_dir_all(&dir);
        curve.map_err(|e| e.to_string())
    }

    /// A Gauss–Newton step with what the count reads; the rest fixed.
    fn gn_step(
        step: u64,
        accepted_iteration: Option<usize>,
        cg: (usize, CgStop),
        adjoint: bool,
        passes: (usize, usize),
    ) -> GnStep {
        GnStep {
            step,
            phi_before: 0.5,
            phi_after: 0.4,
            grad_norm: 1.0,
            step_norm: 1.0,
            predicted_reduction: -0.1,
            actual_reduction: -0.1,
            rho: 1.0,
            lambda: 1.0,
            lambda_next: 1.0,
            accepted: accepted_iteration.is_some(),
            accepted_iteration,
            cg_iterations: cg.0,
            cg_rel_residual: 0.1,
            cg_stop: cg.1,
            ritz: Some((0.1, 2.0)),
            adjoint_error: adjoint.then_some(1e-3),
            forward_passes: passes.0,
            backward_passes: passes.1,
        }
    }

    // replication CP2.4a: objective evaluations s = forward − backward − 2 k − 2 a, k the
    // CG products (iterations, the warm start's r₀ after step 0, a negative-curvature stop's
    // last product), checked against the iterates `select` evaluates (kept at ⌈1.3ʲ⌉ and the
    // last, from the last back to the accepted one)
    #[test]
    fn objective_evaluations_are_recovered_from_the_passes() {
        use CgStop::{Converged, NegativeCurvature};
        let steps = [
            // step 0, no warm start: 2 products, the last iterate accepted, s = 1;
            // passes (1 + 3 · 2 + 1, 1 + 2); oracle calls 2 · 3 + 1
            gn_step(0, Some(2), (2, Converged), false, (8, 3)),
            // warm start, negative curvature after 2 iterations (4 products), rejected: both
            // kept iterates (1, 2) evaluated, s = 2; passes (1 + 12 + 2, 1 + 4); 2 · 5 + 2
            gn_step(1, None, (2, NegativeCurvature), false, (15, 5)),
            // warm start, 1 iteration (2 products), 4 Hutchinson probes, the adjoint check:
            // passes (1 + 6 + 1 + 4 + 3, 1 + 2 + 4 + 1); 2 · (8 − 1) + 1
            gn_step(2, Some(1), (1, Converged), true, (15, 8)),
        ];
        let c = read_ours_with_gn_steps("evals", &steps, |text| text).unwrap();
        let oracle: Vec<f64> = c.points.iter().map(|p| p.oracle_calls).collect();
        assert_eq!(oracle, [7.0, 19.0, 34.0]);

        // a ZeroRhs step (the gradient only, no iterate) keeps the earlier warm start: the
        // next step's 1 iteration is 2 products, passes (1 + 6 + 1, 1 + 2), 2 · 3 + 1
        let zero = [
            steps[0].clone(),
            gn_step(1, None, (0, CgStop::ZeroRhs), false, (1, 1)),
            gn_step(2, Some(1), (1, Converged), false, (8, 3)),
        ];
        let c = read_ours_with_gn_steps("zero", &zero, |text| text).unwrap();
        let oracle: Vec<f64> = c.points.iter().map(|p| p.oracle_calls).collect();
        assert_eq!(oracle, [7.0, 9.0, 16.0]);

        // a step 0 after other rows (a fresh optimiser) has no warm start
        let restart = [steps[0].clone(), steps[0].clone()];
        let c = read_ours_with_gn_steps("restart", &restart, |text| text).unwrap();
        assert_eq!(c.points[1].oracle_calls, 14.0);

        // fewer forward passes than the products need: a row the rule cannot explain
        let bad = [gn_step(0, Some(2), (2, Converged), false, (6, 3))];
        let err = read_ours_with_gn_steps("bad", &bad, |text| text).unwrap_err();
        assert!(err.ends_with("step 0: passes below the rule's"), "{err}");

        // a cg_stop the writer never prints, or none
        for (tag, to) in [("unknown", "Bogus"), ("empty", "")] {
            let err = read_ours_with_gn_steps(tag, &steps[..1], |t| t.replace("Converged", to))
                .unwrap_err();
            assert!(err.ends_with("line 2: could not parse cg_stop"), "{err}");
        }
    }

    // preconditioning CK1.2b: an output-space step's oracle calls by the dual rule. Jθ, 2 CG
    // products, a build of 5, the last iterate taken: passes (1 + 2 + 6 + 15 + 2 + 2,
    // 1 + 2 + 5 + 1), so 1 Φ and 9 gradient-like calls, 2 · 9 + 1; the primal rule would
    // read 15 Φ evaluations from the same passes
    #[test]
    fn a_dual_steps_oracle_calls_follow_the_dual_rule() {
        let step = gn_step(0, Some(2), (2, CgStop::Converged), false, (28, 9));
        // the five dual columns before the wall time, as the writer puts them
        let dual = |text: String| {
            let insert = |l: &str, cols: &str| {
                let (rest, wall) = l.rsplit_once(',').unwrap();
                format!("{rest},{cols},{wall}")
            };
            let mut lines = text.lines();
            let header = insert(
                lines.next().unwrap(),
                "solve,rhs_jvp,precond_age,precond_rebuilt,construction_products",
            );
            let rows: Vec<String> = lines.map(|l| insert(l, "dual,true,0,true,5")).collect();
            format!("{header}\n{}\n", rows.join("\n"))
        };
        let c = read_ours_with_gn_steps("dual", std::slice::from_ref(&step), dual).unwrap();
        assert_eq!(c.points[0].oracle_calls, 19.0);
        let primal = read_ours_with_gn_steps("primal", &[step], |t| t).unwrap();
        assert_eq!(primal.points[0].oracle_calls, 33.0);
    }

    // 7 steps over 3 epochs: ⌊7k/3⌋ = 2, 4, 7; 2 oracle calls an epoch; no loss
    #[test]
    fn reads_our_adam_run() {
        let c = fixture("ours_adam");
        let steps: Vec<usize> = c.points.iter().map(|p| p.steps).collect();
        let oracle: Vec<f64> = c.points.iter().map(|p| p.oracle_calls).collect();
        let time: Vec<f64> = c.points.iter().map(|p| p.time_s).collect();
        assert_eq!(steps, [2, 4, 7]);
        assert_eq!(oracle, [2.0, 4.0, 6.0]);
        assert_eq!(time, [90.0, 92.5, 95.0]);
        assert!(c.points.iter().all(|p| p.loss.is_none()));
        assert_eq!(c.training_time_s, Some(95.0));
    }

    #[test]
    fn a_missing_column_is_named() {
        let dir = std::env::temp_dir().join(format!("sciml_rs_curve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(STEPS_CSV), "epoch,step\n0,0\n").unwrap();
        let err = RunDir::open(&dir).unwrap().curve().unwrap_err();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            err.to_string().ends_with("line 1: no oracle_calls column"),
            "{err}"
        );
    }

    /// The shared fixture with `steps.csv` replaced, read in a scratch directory.
    fn read_shared_with_steps(tag: &str, steps: &str) -> Result<RunCurve, String> {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/replication/shared");
        let dir = std::env::temp_dir().join(format!("sciml_rs_curve_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in [METRICS_CSV, COSTS] {
            std::fs::copy(src.join(f), dir.join(f)).unwrap();
        }
        std::fs::write(dir.join(STEPS_CSV), steps).unwrap();
        let curve = RunDir::open(&dir).unwrap().curve();
        let _ = std::fs::remove_dir_all(&dir);
        curve.map_err(|e| e.to_string())
    }

    /// The error of [`read_shared_with_steps`].
    fn shared_with_steps(tag: &str, steps: &str) -> String {
        read_shared_with_steps(tag, steps).unwrap_err()
    }

    // replication CP1.5 (P0 gate, finding 1): the layout as `burgers_fno.py`'s writer makes
    // it (regenerated and compared byte for byte by `test_writer_fixture_is_current`): the
    // initial point, epochs 0 and 1 of 3 steps at 0.28 oracle calls each, and epoch 2's one
    // step, written before its metrics.csv row, dropped
    #[test]
    fn reads_the_writers_fixture() {
        let c = fixture("writer");
        let expected = [
            initial(Some(1.5), 1.75),
            point(0, 3, 0.84, 6.0, Some(1.0), 1.2),
            point(1, 6, 1.68, 13.0, Some(0.5), 0.6),
        ];
        assert_eq!(c.points.len(), expected.len());
        for (p, e) in c.points.iter().zip(&expected) {
            assert_eq!((p.epochs, p.steps, p.loss), (e.epochs, e.steps, e.loss));
            assert!((p.oracle_calls - e.oracle_calls).abs() < 1e-12, "{p:?}");
            assert_eq!((p.time_s, p.test_metric), (e.time_s, e.test_metric));
        }
        assert_eq!(c.training_time_s, Some(13.0));
        assert_eq!(c.peak_gpu_memory, None);
        assert_eq!(c.passes, Some((78, 36)));
    }

    // replication CP1.5 (P0 gate, finding 5): a run stopped mid-epoch reads to its last
    // complete epoch
    #[test]
    fn a_trailing_incomplete_epoch_is_dropped() {
        let steps = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/replication/shared/steps.csv"),
        )
        .unwrap();
        // a step of `epoch`, every other field 1
        let row = |epoch: &str| {
            let header = steps.lines().next().unwrap();
            let fields: Vec<&str> = header
                .split(',')
                .map(|c| if c == "epoch" { epoch } else { "1" })
                .collect();
            format!("{steps}{}\n", fields.join(","))
        };
        let c = read_shared_with_steps("trailing", &row("2")).unwrap();
        assert_eq!(c, fixture("shared"));
        // only the epoch right after the last row: a later one is still an error
        let gap = shared_with_steps("gap", &row("3"));
        assert!(gap.ends_with("epoch 3 is not in metrics.csv"), "{gap}");
    }

    // a CP0.2 writer bug must not pass silently
    #[test]
    fn epochs_must_match_between_metrics_and_steps() {
        let missing = shared_with_steps("missing", "epoch,oracle_calls\n0,1\n");
        assert!(missing.ends_with("epoch 1 has no steps"), "{missing}");
        let extra = shared_with_steps("extra", "epoch,oracle_calls\n0,1\n1,1\n2,1\n3,1\n");
        assert!(extra.ends_with("epoch 2 is not in metrics.csv"), "{extra}");
        let frac = shared_with_steps("frac", "epoch,oracle_calls\n0.5,1\n");
        assert!(frac.ends_with("epoch 0.5 is not a whole number"), "{frac}");
    }
}
