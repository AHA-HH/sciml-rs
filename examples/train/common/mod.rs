//! What `train_burgers`, `train_darcy` and `train_poisson` share (optimisers CO1.2, from
//! CO1.1's code-quality review, F5), and `train_poisson3d` since 3D CL4.3 and
//! `train_navier_stokes` since replication CP4.3: the training configuration from the
//! example's literals and the environment, and since optimisers CO1.7 a run's whole
//! lifecycle: [`create_run`] names and creates a new run, [`session`] opens it or reopens
//! one to resume, and [`train_and_save`] trains it and writes its weights and `costs.json`.
//! Each includes it as `mod common;`; it is not an example of its own.
//!
//! Environment variables (unset, the example's literals):
//! - `OPTIMIZER`: `adam` (the default, Adam with coupled weight decay and the cosine),
//!   `adamw` (AdamW with the learning rate halved every `epochs / 5` epochs: every 100 at
//!   500, D11), `gauss-newton`, `hybrid` (Gauss–Newton after Adam epochs, Phase 10 T5), or
//!   `lbfgs` (L-BFGS on the full batch, optimisers CO2.1), `soap` (SOAP on Adam's path,
//!   the cosine, optimisers CO3.3), or `neuralop-adamw` (2.0.0's AdamW at its defaults on
//!   Adam's path, the cosine, library CM1.8a); each example takes those its [`Literals`]
//!   allow ([`Arm`]). A new run's name carries the arm's tag (optimisers CO1.7): none for
//!   Adam, `_adamw`, `_gn`, `_hybrid`, `_lbfgs`, `_soap`, `_nadamw`.
//! - `EPOCHS`: the epochs (`TrainingConfig::epochs`; saved, so `--resume` keeps them). Adam's,
//!   SOAP's and 2.0.0's AdamW's cosine spans them (Adam at a longer budget is Adam given more
//!   epochs, optimisers CO0.1), AdamW halves its rate every `EPOCHS / 5`, and they cap
//!   Gauss–Newton and L-BFGS, which `TIME_BUDGET_S` stops; not with `hybrid`, whose Adam
//!   epochs are a literal chosen against the `EPOCHS` literal.
//! - `WEIGHT_DECAY`: Adam's, AdamW's, SOAP's and 2.0.0's AdamW's (decoupled) weight decay. Under
//!   SOAP and 2.0.0's AdamW it is the optimiser config's, and `train_cfg.json`'s
//!   `weight_decay` is 0 (library CM1.9b4); Gauss–Newton and L-BFGS ignore it and record 0
//!   there too (optimisers CO1.8), a hybrid run's Adam epochs use it.
//! - `LEARNING_RATE`: the initial learning rate of Adam, AdamW, SOAP and 2.0.0's AdamW (and
//!   of a hybrid run's Adam epochs; Gauss–Newton and L-BFGS ignore it).
//! - `SOAP_FREQUENCY` (steps between basis refreshes): SOAP's setting.
//! - `TIME_BUDGET_S`: with AdamW, Gauss–Newton, L-BFGS or SOAP, stop after the first epoch that
//!   ends at or over that many seconds of training (`TrainingConfig::time_budget_s`).
//! - `CHECKPOINT_EVERY`: epochs between checkpoints (default 25; the last epoch always).
//! - `LBFGS_HISTORY`, `LBFGS_MAX_ITER`, `LBFGS_MAX_EVAL` (closure evaluations per step,
//!   line search included) and `LBFGS_WEIGHT_DECAY` (μ): L-BFGS's settings.
//! - `GN_BATCH_SIZE`, `GN_CG_MAX_ITERS`, `GN_WEIGHT_DECAY` (μ), and `GN_PRECONDITIONER`
//!   (`none` or `hutchinson`): Gauss–Newton's settings. `GN_CHUNK` (replication CP4.4a)
//!   splits each Gauss–Newton step's batch into chunks of that many samples, one chunk's
//!   graph held at a time: the same step in less memory (unset, the batch is taken whole).
//!   `GN_LAMBDA_FIXED` (replication CP5.3, D17's GN-fixed) fixes the damping at that λ (λ₀,
//!   λ_min and λ_max all λ; ρ still logged, a rejected step still keeps θ).
//! - `SAVE_EPOCHS` (replication CP5.3, D18; e.g. `1,10`): the weights after each of those
//!   epochs trained, to the run's `model_weights_epoch<k>.bpk`.
//! - `INIT_WEIGHTS` (replication CP5.3, D18): a weights file (`model_weights.bpk` or a
//!   `SAVE_EPOCHS` file) a new run starts from in place of its seed's draw; the seed still
//!   sets the shuffle and Gauss–Newton's probes, the run name gains `_init`, `--resume`
//!   ignores it.
//! - The output-space solve (preconditioning CK1.2b): `GN_SOLVE` (`primal`, the default, or
//!   `dual`); with `dual`, `GN_OUTPUT_PRECONDITIONER` (`none`, the default, `c1`, the sine
//!   diagonal for an example with a 2D grid or, since CK1.5a, the Fourier diagonal (C1f) for
//!   a periodic one (Burgers), or `c4`, Nyström of the whole batch, which needs
//!   the full batch), `GN_PRECOND_PROBES` (C1's probes, 20) and `GN_PRECOND_COLUMNS` (C4's ℓ,
//!   200), and `GN_PRECOND_REFRESH` (`rule`, D4a's, the default, or a fixed T in steps). The
//!   Hutchinson diagonal preconditions the primal solve only: with `dual` the literal's default
//!   is off, and `GN_PRECONDITIONER=hutchinson` is refused. The run name gains `_dual_c0d`,
//!   `_dual_c1`, `_dual_c1f` or `_dual_c4`.
//! - Incremental training (2.0.0's schedules, library CM1.7f; on Adam's path, one device;
//!   the run name gains `_incr`): `INCREMENTAL` (`loss-gap` or `grad`, at 2.0.0's defaults)
//!   grows Fourier layer 0's modes from `INCREMENTAL_N_MODES` to `INCREMENTAL_MAX_N_MODES`
//!   (2.0.0's `n_modes` and `max_n_modes`, the same on every axis; both required; in 2D and
//!   above an odd count below the maximum is rejected, so at most one step, to an odd one), and
//!   replaces the FNO's modes and `max_modes`; `INCREMENTAL_RATES` (e.g. `4,2,1`)
//!   subsamples the training batches, stepping every `INCREMENTAL_EPOCH_GAP` epochs (10).
//! - Mixed precision (2.0.0's `Trainer(mixed_precision=True)`, library CM1.7h; on the plain
//!   optimiser path, one device; the run name gains `_mixed`): `MIXED_PRECISION=1` runs
//!   each training forward in f16 on the f32 master weights, `LOSS_SCALE` (e.g. `1024`) its
//!   static loss scale (none by default; f16 loses small spectral gradients without one).
//!
//! Since optimisers CO1.9 in two parts: [`config`] (the literals, [`Arm`] and the training
//! configuration) and [`run`] (the run's lifecycle and `costs.json`).

mod config;
mod run;

pub use config::*;
pub use run::*;

use std::fmt::Display;
use std::str::FromStr;

/// The environment variable `name` parsed as `T`, or `None` when it is unset.
///
/// # Panics
/// If it is set and does not parse.
pub fn env_var<T: FromStr>(name: &str) -> Option<T>
where
    T::Err: Display,
{
    let v = std::env::var(name).ok()?;
    Some(
        v.parse()
            .unwrap_or_else(|e| panic!("{name} has an invalid value {v:?}: {e}")),
    )
}
