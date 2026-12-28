//! Optimizer and schedule settings for a training run.

use burn::{config::Config, optim::LBFGSConfig};

use crate::neural_operators::{
    optim::{
        adamw::NeuralopAdamWConfig,
        gauss_newton::{GaussNewtonConfig, Solve},
        soap::SoapConfig,
    },
    training::incremental::{IncrementalAlgorithm, IncrementalModes},
    training::mixed_precision::MixedPrecisionConfig,
};

/// Mixed precision's rule, both a path rule ([`TrainingConfig::validate`]) and a device one
/// ([`TrainingConfig::one_device_only`]).
const MIXED_PATH: &str =
    "mixed precision trains on the plain optimiser path, on one device (library CM1.7h)";

/// Which optimiser trains the model (Phase 10 T3). Adam and AdamW take
/// [`TrainingConfig::weight_decay`]; every other variant carries its own decay, and the
/// examples record 0 in `weight_decay` for it (SOAP and 2.0.0's AdamW since CO3.3 and CM1.7a,
/// Gauss–Newton and L-BFGS since optimisers CO1.8; a hybrid run keeps its Adam epochs' decay).
#[derive(Config, Debug)]
pub enum OptimizerConfig {
    /// Adam with coupled weight decay and the run's schedule (the cosine unless
    /// [`TrainingConfig::lr_schedule`] says otherwise), from [`TrainingConfig`]'s
    /// learning-rate and weight-decay fields: the baseline.
    Adam,
    /// Damped Gauss–Newton ([`GaussNewton`](crate::neural_operators::optim::gauss_newton::GaussNewton)),
    /// one step per batch; [`TrainingConfig`]'s learning-rate fields are unused, and the
    /// weight decay is the config's own μ.
    GaussNewton(GaussNewtonConfig),
    /// Adam with decoupled weight decay (Burn's `AdamWConfig`, ε 1e-8, the decay scaled by
    /// the learning rate), from [`TrainingConfig`]'s learning-rate and weight-decay fields:
    /// PETScML's reference solver (optimisers CO1.1, D11).
    AdamW,
    /// Burn's L-BFGS on Gauss–Newton's objective Φ, one `step` per epoch on the full batch
    /// (optimisers CO2.1; D3, D4): [`TrainingConfig::batch_size`] must cover the training
    /// set, and [`TrainingConfig`]'s learning-rate and weight-decay fields are unused.
    Lbfgs(LbfgsArm),
    /// SOAP ([`Soap`](crate::neural_operators::optim::soap::Soap)) in place of Adam, on
    /// Adam's path: [`TrainingConfig`]'s learning rate, schedule and batch size drive it;
    /// its weight decay is the [`SoapConfig`]'s own (decoupled), and
    /// [`TrainingConfig::weight_decay`] is unused (optimisers CO3.3).
    Soap(SoapConfig),
    /// `neuraloperator` 2.0.0's AdamW
    /// ([`NeuralopAdamW`](crate::neural_operators::optim::adamw::NeuralopAdamW)) in place of
    /// Adam, on Adam's path: [`TrainingConfig`]'s learning rate, schedule and batch size
    /// drive it; its weight decay is the config's own (decoupled), and
    /// [`TrainingConfig::weight_decay`] is unused (library CM1.7a).
    NeuralopAdamW(NeuralopAdamWConfig),
}

/// The L-BFGS arm (optimisers CO2.1): Burn's settings and the objective's.
#[derive(Config, Debug)]
pub struct LbfgsArm {
    /// Burn's L-BFGS settings: history, inner iterations, tolerances, line search.
    pub lbfgs: LBFGSConfig,
    /// The learning rate `LBFGS::step` takes: the step a line search starts from, or the
    /// fixed step without one (D5: 1).
    #[config(default = 1.0)]
    pub learning_rate: f64,
    /// μ in the closure's Φ + ½μ‖θ‖² (D3, D13: 0 or 1e-4); 0 adds nothing.
    #[config(default = 0.0)]
    pub weight_decay: f64,
}

/// A learning-rate schedule other than the default cosine (optimisers CO1.1).
#[derive(Config, Debug)]
pub enum LrSchedule {
    /// [`TrainingConfig::learning_rate`] halved every `every_epochs` epochs (Burn's
    /// `StepLrSchedulerConfig`, stepped once per batch): PETScML's reference (D11).
    Step {
        /// Epochs between two halvings; at least 1, or building the run's components panics.
        every_epochs: usize,
    },
}

/// The objective the Adam path back-propagates (optimisers CO1.1), as
/// its crate-private `objective` computes it (CO1.8). The reported train and test L² are the
/// unsquared relative L² either way.
#[derive(Config, Debug, PartialEq)]
pub enum TrainLoss {
    /// The relative L² summed over the batch (CONVENTIONS §11; Li et al.): the default.
    RelL2,
    /// The mean over the batch of the squared relative L², PETScML's eq. 6 (D10).
    SquaredRelL2,
}

/// Incremental training (library CM1.7f): 2.0.0's `IncrementalFNOTrainer` mode schedule
/// and `IncrementalDataProcessor` resolution schedule
/// ([`incremental`](crate::neural_operators::training::incremental)), either or both.
#[derive(Config, Debug)]
pub struct IncrementalConfig {
    /// Fourier layer 0's modes grown after each epoch; `None` keeps the model's.
    pub modes: Option<IncrementalModesConfig>,
    /// The training batches subsampled; `None` trains at the data's resolution.
    pub resolution: Option<IncrementalResolutionConfig>,
}

/// The mode schedule, in 2.0.0's terms (`IncrementalFNOTrainer` and its FNO's arguments).
#[derive(Config, Debug)]
pub struct IncrementalModesConfig {
    /// The criterion and its settings.
    pub algorithm: IncrementalAlgorithm,
    /// 2.0.0's `n_modes`, one per spatial axis, before its setter halves the last axis.
    pub n_modes: Vec<usize>,
    /// 2.0.0's `max_n_modes`, one per spatial axis.
    pub max_n_modes: Vec<usize>,
}

impl IncrementalModesConfig {
    /// The schedule at its start. Its [`modes`](IncrementalModes::modes) and
    /// [`max_modes`](IncrementalModes::max_modes) are the FNO's
    /// [`FNOConfig::modes`](crate::neural_operators::models::fno::FNOConfig::modes) and
    /// [`FNOConfig::max_modes`](crate::neural_operators::models::fno::FNOConfig::max_modes).
    ///
    /// # Panics
    /// As [`IncrementalModes::new`].
    pub fn schedule(&self) -> IncrementalModes {
        IncrementalModes::new(self.algorithm.clone(), &self.n_modes, &self.max_n_modes)
    }
}

/// The resolution schedule: every spatial axis of the training batches subsampled (2.0.0's
/// default `dataset_indices`), the rate stepping through `subsampling_rates` every
/// `epoch_gap` epochs. Evaluation stays at the data's resolution, as 2.0.0's.
#[derive(Config, Debug)]
pub struct IncrementalResolutionConfig {
    /// 2.0.0's `subsampling_rates`, e.g. `[4, 2, 1]`; each at least 1.
    pub subsampling_rates: Vec<usize>,
    /// 2.0.0's `epoch_gap`; at least 1.
    #[config(default = 10)]
    pub epoch_gap: usize,
}

/// Optimizer, schedule and batching settings, saved with every run
/// ([`RunDir::save_configs`](crate::neural_operators::runs::RunDir::save_configs)).
#[derive(Config, Debug)]
pub struct TrainingConfig {
    /// Number of training epochs.
    #[config(default = 100)]
    pub epochs: usize,
    /// Training batch size; the last batch of an epoch may be partial.
    #[config(default = 20)]
    pub batch_size: usize,
    /// Evaluation batch size; it does not change the test loss, which is a per-sample mean.
    #[config(default = 20)]
    pub test_batch_size: usize,
    /// Initial learning rate: the cosine's peak, or the step schedule's starting rate.
    #[config(default = 1e-3)]
    pub learning_rate: f64,
    /// Adam's and AdamW's weight decay, and a hybrid run's Adam epochs'; the other arms carry
    /// their own ([`OptimizerConfig`]). f32 to match
    /// `WeightDecayConfig::penalty`, unlike the f64 types above.
    #[config(default = 1e-4)]
    pub weight_decay: f32,
    /// Final learning rate of the cosine schedule; unused under [`LrSchedule::Step`].
    #[config(default = 1e-7)]
    pub min_lr: f64,
    /// Seeds the device RNG (weight initialisation) and the training loader's shuffle.
    #[config(default = 42)]
    pub seed: u64,
    /// The optimiser; `None` (the default) means [`OptimizerConfig::Adam`]. An `Option`
    /// so that saved configs without this field (before Phase 10 T3) still load.
    pub optimizer: Option<OptimizerConfig>,
    /// A wall-clock budget in seconds (Phase 10 T4, G4's equal wall-clock): training stops
    /// after the first epoch that ends with the run's training time (earlier sessions'
    /// included) at or over it, so it overshoots by at most one epoch; `epochs` stays the
    /// cap. `None` (the default, and every config before Phase 10 T4) trains all `epochs`.
    /// Adam's cosine schedule still spans `epochs`, so a budget cuts it short.
    pub time_budget_s: Option<f64>,
    /// With Gauss–Newton, the first `adam_epochs` epochs train with Adam instead, its cosine
    /// schedule spanning those epochs' steps, and Gauss–Newton trains the rest: the Hybrid
    /// arm (Phase 10 T5). `None` (the default, and every config before Phase 10 T5) trains
    /// every epoch with the run's optimiser.
    pub adam_epochs: Option<usize>,
    /// The Adam path's learning-rate schedule; `None` (the default, and every config before
    /// optimisers CO1.1) is the cosine from `learning_rate` to `min_lr` over
    /// [`schedule_steps`](Self::schedule_steps). Unused by Gauss–Newton's and L-BFGS's
    /// epochs, and cleared for a run without Adam epochs by
    /// [`without_unused_adam_settings`](Self::without_unused_adam_settings).
    pub lr_schedule: Option<LrSchedule>,
    /// The Adam path's training objective; `None` (the default, and every config before
    /// optimisers CO1.1) is [`TrainLoss::RelL2`]. Gauss–Newton's and L-BFGS's Φ are unchanged
    /// by it, and it is cleared for a run without Adam epochs by
    /// [`without_unused_adam_settings`](Self::without_unused_adam_settings).
    pub loss: Option<TrainLoss>,
    /// Incremental training (library CM1.7f); `None` (the default, and every config before
    /// it) trains the model as built at the data's resolution.
    pub incremental: Option<IncrementalConfig>,
    /// Mixed-precision training (library CM1.7h): the training forward in f16 on f32
    /// master weights, the loss and the optimiser in f32, on the plain optimiser path and
    /// one device. `None` (the default, and every config before it) trains in f32.
    pub mixed_precision: Option<MixedPrecisionConfig>,
}

impl TrainingConfig {
    /// Optimisation steps a run of all `epochs` takes on `n_train` samples: `epochs` ×
    /// ⌈`n_train` / `batch_size`⌉, since an epoch's last batch may be partial. The trainer's cosine
    /// schedule spans exactly these steps, but in a hybrid run ([`schedule_steps`](Self::schedule_steps)).
    pub fn total_steps(&self, n_train: usize) -> usize {
        self.epochs * self.steps_per_epoch(n_train)
    }

    /// Steps of one epoch on `n_train` samples: ⌈`n_train` / `batch_size`⌉, the last batch
    /// possibly partial.
    pub fn steps_per_epoch(&self, n_train: usize) -> usize {
        n_train.div_ceil(self.batch_size)
    }

    /// Steps the Adam cosine schedule spans on `n_train` samples: [`total_steps`](Self::total_steps),
    /// or a hybrid run's `adam_epochs` × ⌈`n_train` / `batch_size`⌉.
    pub fn schedule_steps(&self, n_train: usize) -> usize {
        self.adam_epochs.unwrap_or(self.epochs) * self.steps_per_epoch(n_train)
    }

    /// Whether epoch `epoch` (from 0) of a Gauss–Newton run trains with Adam: a hybrid run's
    /// first [`adam_epochs`](Self::adam_epochs).
    pub fn adam_epoch(&self, epoch: usize) -> bool {
        self.adam_epochs.is_some_and(|a| epoch < a)
    }

    /// Whether `trained_s` seconds of training have spent [`time_budget_s`](Self::time_budget_s);
    /// always `false` without a budget.
    pub fn budget_spent(&self, trained_s: f64) -> bool {
        self.time_budget_s.is_some_and(|b| trained_s >= b)
    }

    /// The rules a config must meet before any training (CM1.9b1, the M1 gate's F2), checked
    /// by [`build_components`](crate::neural_operators::training::trainer::build_components)
    /// and the training loop:
    /// - `adam_epochs` (the Hybrid arm) needs Gauss–Newton and `0 < adam_epochs < epochs`:
    ///   the run trains both optimisers, and 0 would leave the cosine with no steps;
    /// - incremental training and mixed precision run on the plain optimiser path, not with
    ///   Gauss–Newton or L-BFGS;
    /// - an incremental mode schedule never sets an odd count below `max_n_modes` on a
    ///   non-last axis ([`IncrementalModes::check_representable`], CM1.9b3);
    /// - a step schedule's `every_epochs` is at least 1;
    /// - a mixed-precision `loss_scale` is positive and finite;
    /// - Gauss–Newton's output-space settings follow [`GaussNewtonConfig::validate`]
    ///   (preconditioning CK1.2b).
    ///
    /// The weight decay's owner and the time budget's arm are the examples' rules, not these
    /// (the author's answers, 2026-12-10): a budget under Adam cuts its cosine short.
    ///
    /// # Errors
    /// The first rule broken, as a message.
    pub fn validate(&self) -> Result<(), String> {
        let ensure = |ok: bool, message: &str| ok.then_some(()).ok_or(message.to_string());
        let plain_path = self.gauss_newton().is_none() && self.lbfgs().is_none();
        // the output-space settings' rules (preconditioning CK1.2b), before any data loads
        if let Some(gn) = self.gauss_newton() {
            gn.validate()?;
        }
        ensure(
            self.adam_epochs
                .is_none_or(|a| self.gauss_newton().is_some() && 0 < a && a < self.epochs),
            "adam_epochs needs Gauss-Newton and 0 < adam_epochs < epochs",
        )?;
        ensure(
            self.incremental.is_none() || plain_path,
            "incremental training runs on the plain optimiser path, not Gauss-Newton or L-BFGS",
        )?;
        if let Some(modes) = self.incremental.as_ref().and_then(|i| i.modes.as_ref()) {
            modes.schedule().check_representable()?;
        }
        ensure(self.mixed_precision.is_none() || plain_path, MIXED_PATH)?;
        ensure(
            !matches!(self.lr_schedule, Some(LrSchedule::Step { every_epochs: 0 })),
            "every_epochs must be at least 1",
        )?;
        match self.mixed_precision.as_ref().and_then(|m| m.loss_scale) {
            Some(s) if !(s.is_finite() && s > 0.0) => Err(format!(
                "loss_scale must be a positive finite number, got {s}"
            )),
            _ => Ok(()),
        }
    }

    /// Why this config trains on one device only, or `None` if it may train data-parallel:
    /// the Hybrid arm, Gauss–Newton's output-space solve, L-BFGS, SOAP, the squared loss,
    /// incremental training and mixed precision each run on one device (plain Gauss–Newton
    /// trains across devices since optimisers CO6.2a).
    pub fn one_device_only(&self) -> Option<&'static str> {
        [
            (
                self.adam_epochs.is_some(),
                "the Hybrid arm trains on one device: switching from Adam to Gauss-Newton across \
                 devices is out of scope (optimisers CO6.2a)",
            ),
            (
                self.gauss_newton()
                    .is_some_and(|gn| gn.solve == Some(Solve::Dual)),
                "the output-space solve trains on one device: it is not sharded (optimisers CO6.5)",
            ),
            (
                self.lbfgs().is_some(),
                "L-BFGS trains on one device: data-parallel L-BFGS is out of scope",
            ),
            (
                self.soap().is_some(),
                "SOAP trains on one device: data-parallel SOAP is out of scope",
            ),
            (
                matches!(self.loss, Some(TrainLoss::SquaredRelL2)),
                "the squared loss trains on one device (optimisers CO1.1)",
            ),
            (
                self.incremental.is_some(),
                "incremental training runs on one device (library CM1.7f)",
            ),
            (self.mixed_precision.is_some(), MIXED_PATH),
        ]
        .into_iter()
        .find_map(|(only, why)| only.then_some(why))
    }

    /// The Gauss–Newton settings if this run trains with Gauss–Newton, else `None` (Adam).
    pub fn gauss_newton(&self) -> Option<&GaussNewtonConfig> {
        match &self.optimizer {
            Some(OptimizerConfig::GaussNewton(gn)) => Some(gn),
            Some(
                OptimizerConfig::Adam
                | OptimizerConfig::AdamW
                | OptimizerConfig::Lbfgs(_)
                | OptimizerConfig::Soap(_)
                | OptimizerConfig::NeuralopAdamW(_),
            )
            | None => None,
        }
    }

    /// The L-BFGS arm if this run trains with L-BFGS, else `None`.
    pub fn lbfgs(&self) -> Option<&LbfgsArm> {
        match &self.optimizer {
            Some(OptimizerConfig::Lbfgs(arm)) => Some(arm),
            Some(
                OptimizerConfig::Adam
                | OptimizerConfig::AdamW
                | OptimizerConfig::GaussNewton(_)
                | OptimizerConfig::Soap(_)
                | OptimizerConfig::NeuralopAdamW(_),
            )
            | None => None,
        }
    }

    /// The SOAP settings if this run trains with SOAP, else `None`.
    pub fn soap(&self) -> Option<&SoapConfig> {
        match &self.optimizer {
            Some(OptimizerConfig::Soap(soap)) => Some(soap),
            Some(
                OptimizerConfig::Adam
                | OptimizerConfig::AdamW
                | OptimizerConfig::GaussNewton(_)
                | OptimizerConfig::Lbfgs(_)
                | OptimizerConfig::NeuralopAdamW(_),
            )
            | None => None,
        }
    }

    /// This config with [`loss`](Self::loss) and [`lr_schedule`](Self::lr_schedule) cleared
    /// when no epoch of the run takes the Adam path, so a saved config records no setting its
    /// run ignored (optimisers CO1.8): Gauss–Newton without
    /// [`adam_epochs`](Self::adam_epochs), and L-BFGS. A hybrid run keeps both, which its Adam
    /// epochs use; every other arm is on the Adam path.
    pub fn without_unused_adam_settings(self) -> Self {
        let adam_path =
            (self.gauss_newton().is_none() || self.adam_epochs.is_some()) && self.lbfgs().is_none();
        if adam_path {
            self
        } else {
            Self {
                loss: None,
                lr_schedule: None,
                ..self
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_steps_counts_the_partial_last_batch() {
        let cfg = TrainingConfig::new().with_epochs(500).with_batch_size(20);
        assert_eq!(cfg.total_steps(25), 1000);
        assert_eq!(cfg.total_steps(1000), 25_000);
        assert_eq!(cfg.total_steps(20), 500);
        assert_eq!(cfg.schedule_steps(1000), 25_000);
        let hybrid = cfg.with_adam_epochs(Some(250));
        assert_eq!(hybrid.schedule_steps(1000), 12_500);
        assert_eq!(hybrid.total_steps(1000), 25_000);
        assert!(hybrid.adam_epoch(249) && !hybrid.adam_epoch(250));
        assert!(!TrainingConfig::new().adam_epoch(0));
    }

    /// A `train_cfg.json` as runs wrote it before Phase 10 T3 loads as Adam; a
    /// Gauss–Newton config round-trips.
    #[test]
    fn old_config_loads_as_adam_and_gauss_newton_round_trips() {
        let old = r#"{"epochs": 500, "batch_size": 20, "test_batch_size": 20,
            "learning_rate": 0.001, "weight_decay": 0.0001, "min_lr": 1e-5, "seed": 42}"#;
        let cfg = TrainingConfig::load_binary(old.as_bytes()).unwrap();
        assert!(cfg.optimizer.is_none() && cfg.gauss_newton().is_none());
        assert_eq!(cfg.epochs, 500);

        let gn = GaussNewtonConfig::new().with_cg_max_iters(7);
        let cfg = TrainingConfig::new().with_optimizer(Some(OptimizerConfig::GaussNewton(gn)));
        let back: TrainingConfig =
            TrainingConfig::load_binary(burn::config::config_to_json(&cfg).as_bytes()).unwrap();
        assert_eq!(back.gauss_newton().map(|g| g.cg_max_iters), Some(7));
        let adam = TrainingConfig::new().with_optimizer(Some(OptimizerConfig::Adam));
        assert!(adam.gauss_newton().is_none());
    }

    /// Optimisers CO1.1: an old config has the cosine, the summed loss and no AdamW; the
    /// new fields round-trip.
    #[test]
    fn co1_1_fields_default_to_today_and_round_trip() {
        let old = r#"{"epochs": 500, "batch_size": 20, "test_batch_size": 20,
            "learning_rate": 0.001, "weight_decay": 0.0001, "min_lr": 1e-5, "seed": 42}"#;
        let cfg = TrainingConfig::load_binary(old.as_bytes()).unwrap();
        assert!(cfg.lr_schedule.is_none() && cfg.loss.is_none());

        let cfg = TrainingConfig::new()
            .with_optimizer(Some(OptimizerConfig::AdamW))
            .with_lr_schedule(Some(LrSchedule::Step { every_epochs: 100 }))
            .with_loss(Some(TrainLoss::SquaredRelL2));
        let back: TrainingConfig =
            TrainingConfig::load_binary(burn::config::config_to_json(&cfg).as_bytes()).unwrap();
        assert!(matches!(back.optimizer, Some(OptimizerConfig::AdamW)));
        assert!(matches!(
            back.lr_schedule,
            Some(LrSchedule::Step { every_epochs: 100 })
        ));
        assert!(back.loss == Some(TrainLoss::SquaredRelL2) && back.gauss_newton().is_none());
    }

    /// Optimisers CO2.1: an L-BFGS arm round-trips, and is neither Gauss–Newton nor Adam.
    #[test]
    fn lbfgs_arm_round_trips() {
        use burn::optim::LineSearchFn;
        let arm = LbfgsArm::new(
            LBFGSConfig::new()
                .with_history_size(10)
                .with_line_search_fn(LineSearchFn::StrongWolfe),
        )
        .with_weight_decay(1e-4);
        let cfg = TrainingConfig::new().with_optimizer(Some(OptimizerConfig::Lbfgs(arm)));
        let back: TrainingConfig =
            TrainingConfig::load_binary(burn::config::config_to_json(&cfg).as_bytes()).unwrap();
        let arm = back.lbfgs().expect("an L-BFGS arm");
        assert_eq!(arm.lbfgs.history_size, 10);
        assert_eq!(arm.lbfgs.line_search_fn, LineSearchFn::StrongWolfe);
        assert_eq!((arm.learning_rate, arm.weight_decay), (1.0, 1e-4));
        assert!(back.gauss_newton().is_none() && TrainingConfig::new().lbfgs().is_none());
    }

    /// Library CM1.7a: 2.0.0's AdamW round-trips with its settings, and is no other arm.
    #[test]
    fn neuralop_adamw_round_trips() {
        let adamw = NeuralopAdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_correct_bias(false);
        let cfg = TrainingConfig::new().with_optimizer(Some(OptimizerConfig::NeuralopAdamW(adamw)));
        let back: TrainingConfig =
            TrainingConfig::load_binary(burn::config::config_to_json(&cfg).as_bytes()).unwrap();
        let Some(OptimizerConfig::NeuralopAdamW(a)) = back.optimizer.as_ref() else {
            panic!("not 2.0.0's AdamW: {:?}", back.optimizer);
        };
        assert_eq!(
            (a.weight_decay, a.correct_bias, a.epsilon),
            (1e-4, false, 1e-6)
        );
        assert!(back.gauss_newton().is_none() && back.lbfgs().is_none() && back.soap().is_none());
    }

    /// CM1.9b3: `validate` rejects an incremental mode schedule that reaches an odd count
    /// below `max_n_modes` on a non-last axis, and accepts one that does not.
    #[test]
    fn validate_rejects_unrepresentable_incremental_modes() {
        let with = |n: Vec<usize>, max: Vec<usize>| {
            TrainingConfig::new().with_incremental(Some(IncrementalConfig::new().with_modes(Some(
                IncrementalModesConfig::new(IncrementalAlgorithm::loss_gap(), n, max),
            ))))
        };
        let err = with(vec![2, 2], vec![4, 4]).validate().unwrap_err();
        assert!(err.contains("odd count 3 below max_n_modes 4"), "{err}");
        assert_eq!(with(vec![2, 2], vec![3, 4]).validate(), Ok(()));
    }

    /// Library CM1.7f: an old config has no incremental training; the option round-trips.
    #[test]
    fn incremental_defaults_to_none_and_round_trips() {
        let old = r#"{"epochs": 500, "batch_size": 20, "test_batch_size": 20,
            "learning_rate": 0.001, "weight_decay": 0.0001, "min_lr": 1e-5, "seed": 42}"#;
        assert!(
            TrainingConfig::load_binary(old.as_bytes())
                .unwrap()
                .incremental
                .is_none()
        );
        let cfg = TrainingConfig::new().with_incremental(Some(
            IncrementalConfig::new()
                .with_modes(Some(IncrementalModesConfig::new(
                    IncrementalAlgorithm::grad(),
                    vec![4, 4],
                    vec![8, 8],
                )))
                .with_resolution(Some(IncrementalResolutionConfig::new(vec![4, 2, 1]))),
        ));
        let back: TrainingConfig =
            TrainingConfig::load_binary(burn::config::config_to_json(&cfg).as_bytes()).unwrap();
        let inc = back.incremental.expect("the option");
        let modes = inc.modes.expect("a mode schedule");
        assert_eq!(modes.algorithm, IncrementalAlgorithm::grad());
        assert_eq!((modes.n_modes, modes.max_n_modes), (vec![4, 4], vec![8, 8]));
        let res = inc.resolution.expect("a resolution schedule");
        assert_eq!((res.subsampling_rates, res.epoch_gap), (vec![4, 2, 1], 10));
    }

    /// Library CM1.7h: an old config trains in f32; the option round-trips.
    #[test]
    fn mixed_precision_defaults_to_none_and_round_trips() {
        let old = r#"{"epochs": 500, "batch_size": 20, "test_batch_size": 20,
            "learning_rate": 0.001, "weight_decay": 0.0001, "min_lr": 1e-5, "seed": 42}"#;
        let cfg = TrainingConfig::load_binary(old.as_bytes()).unwrap();
        assert!(cfg.mixed_precision.is_none());
        let cfg = cfg.with_mixed_precision(Some(
            MixedPrecisionConfig::new().with_loss_scale(Some(1024.0)),
        ));
        let back: TrainingConfig =
            TrainingConfig::load_binary(burn::config::config_to_json(&cfg).as_bytes()).unwrap();
        let mixed = back.mixed_precision.expect("the option");
        assert_eq!(mixed.loss_scale, Some(1024.0));
    }

    /// Optimisers CO3.3: a SOAP arm round-trips, and is no other arm.
    #[test]
    fn soap_arm_round_trips() {
        let soap = SoapConfig::new()
            .with_precondition_frequency(50)
            .with_weight_decay(0.0);
        let cfg = TrainingConfig::new().with_optimizer(Some(OptimizerConfig::Soap(soap)));
        let back: TrainingConfig =
            TrainingConfig::load_binary(burn::config::config_to_json(&cfg).as_bytes()).unwrap();
        let soap = back.soap().expect("a SOAP arm");
        assert_eq!((soap.precondition_frequency, soap.weight_decay), (50, 0.0));
        assert!(back.gauss_newton().is_none() && back.lbfgs().is_none());
        assert!(TrainingConfig::new().soap().is_none());
    }

    /// CM1.9b1 (F2): every arm's default config is valid; each rule names itself.
    /// Preconditioning CK1.2b: Gauss–Newton's output-space rules reach `validate`, so an
    /// example refuses such a config before it loads its data.
    #[test]
    fn validate_names_gauss_newtons_output_space_rules() {
        use crate::neural_operators::optim::gauss_newton::{Preconditioner, Refresh, Solve};
        let gn = |g: GaussNewtonConfig| {
            TrainingConfig::new().with_optimizer(Some(OptimizerConfig::GaussNewton(g)))
        };
        let dual = GaussNewtonConfig::new().with_solve(Some(Solve::Dual));
        assert!(gn(dual.clone()).validate().is_ok());
        let hutchinson = dual
            .clone()
            .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 4 });
        assert_eq!(
            gn(hutchinson).validate().unwrap_err(),
            "the Hutchinson diagonal preconditions the primal solve only"
        );
        let refresh = dual.with_output_refresh(Some(Refresh::Every { steps: 3 }));
        assert_eq!(
            gn(refresh).validate().unwrap_err(),
            "an output refresh needs an output preconditioner"
        );
    }

    #[test]
    fn validate_accepts_every_arm_and_names_each_rule() {
        let gn = || Some(OptimizerConfig::GaussNewton(GaussNewtonConfig::new()));
        let lbfgs = || Some(OptimizerConfig::Lbfgs(LbfgsArm::new(LBFGSConfig::new())));
        let arms = [
            None,
            Some(OptimizerConfig::Adam),
            Some(OptimizerConfig::AdamW),
            gn(),
            lbfgs(),
            Some(OptimizerConfig::Soap(SoapConfig::new())),
            Some(OptimizerConfig::NeuralopAdamW(NeuralopAdamWConfig::new())),
        ];
        for arm in arms {
            assert_eq!(TrainingConfig::new().with_optimizer(arm).validate(), Ok(()));
        }
        let base = || TrainingConfig::new().with_epochs(10);
        let hybrid = base().with_optimizer(gn()).with_adam_epochs(Some(5));
        assert_eq!(hybrid.validate(), Ok(()));
        let incremental = IncrementalConfig::new()
            .with_resolution(Some(IncrementalResolutionConfig::new(vec![2, 1])));
        let rejected = [
            (
                base().with_adam_epochs(Some(5)),
                "adam_epochs needs Gauss-Newton",
            ),
            (
                base().with_optimizer(gn()).with_adam_epochs(Some(10)),
                "0 < adam_epochs < epochs",
            ),
            (
                base().with_optimizer(gn()).with_adam_epochs(Some(0)),
                "0 < adam_epochs < epochs",
            ),
            (
                base()
                    .with_optimizer(lbfgs())
                    .with_incremental(Some(incremental.clone())),
                "not Gauss-Newton or L-BFGS",
            ),
            (
                base()
                    .with_optimizer(gn())
                    .with_mixed_precision(Some(MixedPrecisionConfig::new())),
                "mixed precision trains on the plain optimiser path",
            ),
            (
                base().with_lr_schedule(Some(LrSchedule::Step { every_epochs: 0 })),
                "every_epochs must be at least 1",
            ),
        ];
        for (cfg, message) in rejected {
            let err = cfg.validate().expect_err(message);
            assert!(err.contains(message), "{err:?} does not say {message:?}");
        }
        for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mixed = MixedPrecisionConfig::new().with_loss_scale(Some(scale));
            let err = base()
                .with_mixed_precision(Some(mixed))
                .validate()
                .expect_err("a bad loss scale");
            assert!(
                err.contains("loss_scale must be a positive finite number"),
                "{err}"
            );
        }
        let fine = MixedPrecisionConfig::new().with_loss_scale(Some(1024.0));
        assert_eq!(base().with_mixed_precision(Some(fine)).validate(), Ok(()));
        // the examples' policy, not the library's (the author's answers Q5, Q6)
        let soap = base()
            .with_optimizer(Some(OptimizerConfig::Soap(SoapConfig::new())))
            .with_weight_decay(1e-4);
        assert_eq!(soap.validate(), Ok(()));
        assert_eq!(base().with_time_budget_s(Some(0.0)).validate(), Ok(()));
    }

    /// CM1.9b1 (F2): the options that train on one device, each by its own message.
    #[test]
    fn one_device_only_names_the_option() {
        assert_eq!(TrainingConfig::new().one_device_only(), None);
        for arm in [Some(OptimizerConfig::AdamW), Some(OptimizerConfig::Adam)] {
            assert_eq!(
                TrainingConfig::new().with_optimizer(arm).one_device_only(),
                None
            );
        }
        // plain Gauss-Newton trains across devices since optimisers CO6.2a
        let gn = |cfg: GaussNewtonConfig| {
            TrainingConfig::new().with_optimizer(Some(OptimizerConfig::GaussNewton(cfg)))
        };
        assert_eq!(gn(GaussNewtonConfig::new()).one_device_only(), None);
        let cases = [
            (
                gn(GaussNewtonConfig::new())
                    .with_epochs(2)
                    .with_adam_epochs(Some(1)),
                "the Hybrid arm trains on one device",
            ),
            (
                gn(GaussNewtonConfig::new().with_solve(Some(Solve::Dual))),
                "the output-space solve trains on one device",
            ),
            (
                TrainingConfig::new().with_optimizer(Some(OptimizerConfig::Lbfgs(LbfgsArm::new(
                    LBFGSConfig::new(),
                )))),
                "L-BFGS trains on one device",
            ),
            (
                TrainingConfig::new()
                    .with_optimizer(Some(OptimizerConfig::Soap(SoapConfig::new()))),
                "SOAP trains on one device",
            ),
            (
                TrainingConfig::new().with_loss(Some(TrainLoss::SquaredRelL2)),
                "the squared loss trains on one device",
            ),
            (
                TrainingConfig::new().with_incremental(Some(IncrementalConfig::new())),
                "incremental training runs on one device",
            ),
            (
                TrainingConfig::new().with_mixed_precision(Some(MixedPrecisionConfig::new())),
                "mixed precision trains on the plain optimiser path, on one device",
            ),
        ];
        for (cfg, message) in cases {
            let reason = cfg.one_device_only().expect(message);
            assert!(
                reason.contains(message),
                "{reason:?} does not say {message:?}"
            );
        }
    }

    /// Optimisers CO1.8 (F5): `loss` and `lr_schedule` cleared when no epoch takes the Adam
    /// path, kept otherwise (a hybrid run's Adam epochs use both).
    #[test]
    fn without_unused_adam_settings_clears_only_off_the_adam_path() {
        let gn = || Some(OptimizerConfig::GaussNewton(GaussNewtonConfig::new()));
        let cfg = |arm| {
            TrainingConfig::new()
                .with_epochs(10)
                .with_optimizer(arm)
                .with_loss(Some(TrainLoss::SquaredRelL2))
                .with_lr_schedule(Some(LrSchedule::Step { every_epochs: 2 }))
        };
        let kept = |c: &TrainingConfig| c.loss.is_some() && c.lr_schedule.is_some();
        for arm in [
            gn(),
            Some(OptimizerConfig::Lbfgs(LbfgsArm::new(LBFGSConfig::new()))),
        ] {
            let c = cfg(arm).without_unused_adam_settings();
            assert!(c.loss.is_none() && c.lr_schedule.is_none(), "{c:?}");
        }
        for arm in [
            None,
            Some(OptimizerConfig::Adam),
            Some(OptimizerConfig::AdamW),
            Some(OptimizerConfig::Soap(SoapConfig::new())),
            Some(OptimizerConfig::NeuralopAdamW(NeuralopAdamWConfig::new())),
        ] {
            assert!(kept(&cfg(arm).without_unused_adam_settings()));
        }
        let hybrid = cfg(gn()).with_adam_epochs(Some(5));
        assert!(kept(&hybrid.without_unused_adam_settings()));
    }
}
