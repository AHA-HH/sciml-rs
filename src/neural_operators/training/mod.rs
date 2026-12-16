//! Training
//!
//! - `config`: optimizer and schedule settings ([`config::TrainingConfig`]).
//! - `step`: the loss step shared by training, evaluation and the `Learner`, and
//!   [`step::evaluate`].
//! - `trainer`: the components, one epoch, the loop with its per-epoch observer, and
//!   [`trainer::train`].
//! - `data_parallel`: one run on several devices (Phase 9 T2), the epoch
//!   [`trainer::training_loop`] runs when the components have replicas.
//! - `gn`: Gauss–Newton training (Phase 10 T3), [`gn::GridResidual`] and
//!   [`gn::train_epoch_gn`], the epoch [`trainer::training_loop`] runs when the config
//!   asks for Gauss–Newton.
//! - `lbfgs`: L-BFGS training (optimisers CO2.1), [`lbfgs::train_epoch_lbfgs`], the epoch
//!   [`trainer::training_loop`] runs when the config asks for L-BFGS.
//! - `incremental`: 2.0.0's incremental mode and resolution schedules (library CM1.7c),
//!   [`incremental::IncrementalModes`] and [`incremental::IncrementalResolution`].
//! - `mixed_precision`: the f16 training forward on f32 master weights (library CM1.7h),
//!   [`mixed_precision::MixedPrecisionConfig`].
//! - `learner`: the Burn `Learner` step impls.
//!
//! The per-epoch metrics type is [`crate::neural_operators::runs::EpochMetrics`].

pub mod config;
pub mod data_parallel;
#[cfg(test)]
pub(crate) mod fixtures;
pub mod gn;
pub mod incremental;
pub mod lbfgs;
pub mod learner;
pub mod mixed_precision;
pub mod step;
pub mod trainer;
