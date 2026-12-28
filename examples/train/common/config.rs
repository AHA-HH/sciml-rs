//! The training configuration from an example's literals and the environment (optimisers
//! CO1.2; split from `common.rs` in CO1.9): [`Literals`], [`Arm`], [`training_config`],
//! [`incremental`].

use super::env_var;
use sciml_rs::neural_operators::{
    models::fno::FNOConfig,
    optim::gauss_newton::{
        GaussNewtonConfig, OutputPreconditionerConfig, Preconditioner, Refresh, Solve,
    },
    optim::{adamw::NeuralopAdamWConfig, soap::SoapConfig},
    training::{
        config::{
            IncrementalConfig, IncrementalModesConfig, IncrementalResolutionConfig, LbfgsArm,
            LrSchedule, OptimizerConfig, TrainingConfig,
        },
        incremental::IncrementalAlgorithm,
        mixed_precision::MixedPrecisionConfig,
    },
};

/// An example's Gauss–Newton literals, before `GN_*` overrides them.
pub struct GnLiterals {
    /// Samples per step (`GN_BATCH_SIZE`); gradient, curvature and ρ on one batch (G3).
    pub batch_size: usize,
    /// The most CG iterations per step (`GN_CG_MAX_ITERS`).
    pub cg_max_iters: usize,
    /// The damping λ of the first step.
    pub lambda_init: f64,
    /// Weight decay μ as a Tikhonov term (`GN_WEIGHT_DECAY`).
    pub weight_decay: f64,
    /// Whether CG is preconditioned with the Hutchinson diagonal (`GN_PRECONDITIONER`
    /// overrides: `hutchinson` or `none`).
    pub hutchinson: bool,
    /// Probes per Hutchinson estimate.
    pub hutchinson_probes: usize,
    /// The adjoint check, every this many steps (`gn_steps.csv`'s `adjoint_error`).
    pub adjoint_check_every: usize,
    /// A hybrid run's Adam epochs before Gauss–Newton (`OPTIMIZER=hybrid`, Phase 10 T5);
    /// `None` for an example that takes no `hybrid`.
    pub hybrid_adam_epochs: Option<usize>,
    /// The side s of the learning grid, s × s, for C1's sine basis
    /// (`GN_OUTPUT_PRECONDITIONER=c1`, preconditioning CK1.2b); `None` for an example whose
    /// output is not one 2D grid.
    pub grid_side: Option<usize>,
    /// The s periodic points of a 1D output, for C1f's real Fourier basis in `c1`'s place
    /// (preconditioning CK1.5a, D21); `None` for an example whose output is not periodic 1D.
    /// An example with neither takes no `c1`; one with both is refused.
    pub periodic_points: Option<usize>,
}

/// C1's Hutchinson probes per build unless `GN_PRECOND_PROBES` says otherwise (the
/// proposal's 10–30 batch products, §5.1).
const C1_PROBES: usize = 20;
/// C4's columns ℓ per build unless `GN_PRECOND_COLUMNS` says otherwise (D3a: ℓ ≤ 200).
const C4_COLUMNS: usize = 200;

/// An example's L-BFGS literals, before `LBFGS_*` overrides them (optimisers CO1.9, from
/// CO2.5's item 6).
pub struct LbfgsLiterals {
    /// The arm: Burn's L-BFGS settings and μ.
    pub arm: LbfgsArm,
    /// The batch size, the training set's (D4).
    pub batch_size: usize,
}

/// An example's training literals, before the environment overrides them.
pub struct Literals {
    /// Epochs (`EPOCHS`), at least 1; under AdamW, a multiple of 5.
    pub epochs: usize,
    /// Adam's and AdamW's batch size.
    pub batch_size: usize,
    /// Adam's, AdamW's, SOAP's and 2.0.0's AdamW's initial learning rate (`LEARNING_RATE`).
    pub learning_rate: f64,
    /// Adam's, AdamW's and SOAP's weight decay (`WEIGHT_DECAY`).
    pub weight_decay: f32,
    /// The cosine's final learning rate.
    pub min_lr: f64,
    /// The arms without literals of their own ([`Arm::Adam`], [`Arm::AdamW`],
    /// [`Arm::NeuralopAdamW`]) that the example takes; the others are taken when their
    /// literals below are there, and listing one here panics ([`training_config`]).
    pub plain_arms: &'static [Arm],
    /// Gauss–Newton's literals (`OPTIMIZER=gauss-newton`, and `hybrid` with their
    /// `hybrid_adam_epochs`); `None` for an example that takes neither.
    pub gn: Option<GnLiterals>,
    /// The L-BFGS literals (`OPTIMIZER=lbfgs`, optimisers CO2.1); `None` for an example that
    /// takes no `lbfgs`.
    pub lbfgs: Option<LbfgsLiterals>,
    /// The SOAP arm (`OPTIMIZER=soap`, optimisers CO3.3), its weight decay replaced by
    /// `WEIGHT_DECAY`'s; `None` for an example that takes no `soap`.
    pub soap: Option<SoapConfig>,
}

/// The optimiser a run trains with, named by `OPTIMIZER` for a new run and recovered from
/// a saved config by [`Arm::of`] (optimisers CO1.7): the one place an example tells the
/// optimisers apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// Adam with coupled weight decay and the cosine (`adam`, the default).
    Adam,
    /// AdamW with the learning rate halved every `epochs / 5` epochs (`adamw`, D11).
    AdamW,
    /// Gauss–Newton (`gauss-newton`, Phase 10 T3).
    GaussNewton,
    /// Gauss–Newton after Adam epochs (`hybrid`, Phase 10 T5).
    Hybrid,
    /// L-BFGS on the full batch (`lbfgs`, optimisers CO2.1).
    Lbfgs,
    /// SOAP on Adam's path (`soap`, optimisers CO3.3).
    Soap,
    /// 2.0.0's AdamW on Adam's path (`neuralop-adamw`, library CM1.8a).
    NeuralopAdamW,
}

impl Arm {
    /// Every arm, in the order `OPTIMIZER`'s error message lists them.
    const ALL: [Self; 7] = [
        Self::Adam,
        Self::AdamW,
        Self::GaussNewton,
        Self::Hybrid,
        Self::Lbfgs,
        Self::Soap,
        Self::NeuralopAdamW,
    ];

    /// Its `OPTIMIZER` value.
    fn name(self) -> &'static str {
        match self {
            Self::Adam => "adam",
            Self::AdamW => "adamw",
            Self::GaussNewton => "gauss-newton",
            Self::Hybrid => "hybrid",
            Self::Lbfgs => "lbfgs",
            Self::Soap => "soap",
            Self::NeuralopAdamW => "neuralop-adamw",
        }
    }

    /// Its tag in a new run's name; none for Adam, so default runs keep their names.
    pub(super) fn tag(self) -> &'static str {
        match self {
            Self::Adam => "",
            Self::AdamW => "_adamw",
            Self::GaussNewton => "_gn",
            Self::Hybrid => "_hybrid",
            Self::Lbfgs => "_lbfgs",
            Self::Soap => "_soap",
            Self::NeuralopAdamW => "_nadamw",
        }
    }

    /// The arm `cfg` trains with.
    pub(super) fn of(cfg: &TrainingConfig) -> Self {
        match (&cfg.optimizer, cfg.adam_epochs) {
            (None | Some(OptimizerConfig::Adam), _) => Self::Adam,
            (Some(OptimizerConfig::AdamW), _) => Self::AdamW,
            (Some(OptimizerConfig::GaussNewton(_)), None) => Self::GaussNewton,
            (Some(OptimizerConfig::GaussNewton(_)), Some(_)) => Self::Hybrid,
            (Some(OptimizerConfig::Lbfgs(_)), _) => Self::Lbfgs,
            (Some(OptimizerConfig::Soap(_)), _) => Self::Soap,
            (Some(OptimizerConfig::NeuralopAdamW(_)), _) => Self::NeuralopAdamW,
        }
    }

    /// Whether `TIME_BUDGET_S` may stop it: Adam's cosine spans the epochs, so a budget
    /// would cut it short; SOAP runs at Adam's equal time (D6), its cosine cut short if it is
    /// slower. AdamW's step schedule is set by `EPOCHS` alone, so a budget stops it without
    /// reshaping it (replication CP4.4b: the 500-epoch schedule stopped at D5's 24 h).
    fn takes_budget(self) -> bool {
        matches!(
            self,
            Self::AdamW | Self::GaussNewton | Self::Hybrid | Self::Lbfgs | Self::Soap
        )
    }

    /// Whether an example with `lit` takes it: a plain arm when `lit` lists it, any other
    /// when its literals are there.
    fn allowed(self, lit: &Literals) -> bool {
        match self {
            Self::Adam | Self::AdamW | Self::NeuralopAdamW => lit.plain_arms.contains(&self),
            Self::GaussNewton => lit.gn.is_some(),
            Self::Hybrid => lit
                .gn
                .as_ref()
                .is_some_and(|g| g.hybrid_adam_epochs.is_some()),
            Self::Lbfgs => lit.lbfgs.is_some(),
            Self::Soap => lit.soap.is_some(),
        }
    }
}

/// The training configuration `OPTIMIZER` (unset is `adam`), one of the arms `lit` allows
/// ([`Arm`]), asks for, from `lit` and the environment (see the module docs), with seed
/// `seed` (the weights, the shuffle and Gauss–Newton's probes). `hybrid` is Gauss–Newton
/// after the Gauss–Newton literals' `hybrid_adam_epochs` Adam epochs, at Adam's batch size.
///
/// # Panics
/// For `lit.plain_arms` listing an arm with literals of its own, an `OPTIMIZER` that
/// `lit` does not allow, a negative or non-finite `WEIGHT_DECAY` or
/// `GN_WEIGHT_DECAY`, a `LEARNING_RATE` not positive and finite, a `TIME_BUDGET_S` without
/// AdamW, Gauss–Newton, L-BFGS or SOAP or not positive and finite, a
/// batch size, `GN_CG_MAX_ITERS` or `GN_CHUNK` of 0, a `GN_PRECONDITIONER` but `none` and `hutchinson`,
/// epochs (`EPOCHS` or `lit.epochs`) of 0, AdamW with epochs not a multiple of 5, `hybrid`
/// with `EPOCHS` set or with a `GN_BATCH_SIZE` other than `lit.batch_size`, an `LBFGS_*` of
/// 0 or a negative or non-finite `LBFGS_WEIGHT_DECAY`, or a `SOAP_FREQUENCY` of 0. The
/// config as a whole is checked by [`create_run`](super::create_run).
pub fn training_config(seed: u64, lit: &Literals) -> TrainingConfig {
    assert!(
        lit.plain_arms
            .iter()
            .all(|a| matches!(a, Arm::Adam | Arm::AdamW | Arm::NeuralopAdamW)),
        "Literals::plain_arms lists only Adam, AdamW and NeuralopAdamW, got {:?}",
        lit.plain_arms
    );
    let name = std::env::var("OPTIMIZER").unwrap_or_else(|_| "adam".to_string());
    let allowed: Vec<Arm> = Arm::ALL.into_iter().filter(|a| a.allowed(lit)).collect();
    let arm = allowed
        .iter()
        .copied()
        .find(|a| a.name() == name)
        .unwrap_or_else(|| {
            let names: Vec<_> = allowed.iter().map(|a| a.name()).collect();
            panic!(
                "OPTIMIZER must be one of {}, got {name:?}",
                names.join(", ")
            )
        });
    let epochs_var = env_var("EPOCHS");
    let epochs = epochs_var.unwrap_or(lit.epochs);
    assert!(epochs > 0, "EPOCHS must be positive");
    let weight_decay = env_var("WEIGHT_DECAY").unwrap_or(lit.weight_decay);
    assert!(
        weight_decay.is_finite() && weight_decay >= 0.0,
        "WEIGHT_DECAY must be a finite number ≥ 0, got {weight_decay}"
    );
    // allowed only with its literals (Arm::allowed)
    let gn_lit = || lit.gn.as_ref().expect("Gauss-Newton's literals");
    let lbfgs_lit = || lit.lbfgs.as_ref().expect("L-BFGS's literals");
    // SOAP's, 2.0.0's AdamW's, Gauss–Newton's and L-BFGS's decay is their optimiser config's:
    // the field records 0 (the author's answers CO3.3 Q5, 2026-12-10, and CO1.8 Q1, 2026-12-11);
    // a hybrid run's Adam epochs use it
    let (optimizer, lr_schedule, adam_epochs, weight_decay) = match arm {
        Arm::Adam => (None, None, None, weight_decay),
        Arm::AdamW => {
            assert!(
                epochs.is_multiple_of(5),
                "OPTIMIZER=adamw halves the rate every epochs / 5: epochs must be a multiple \
                 of 5, got {epochs}"
            );
            let every_epochs = epochs / 5;
            (
                Some(OptimizerConfig::AdamW),
                Some(LrSchedule::Step { every_epochs }),
                None,
                weight_decay,
            )
        }
        Arm::GaussNewton => (
            Some(OptimizerConfig::GaussNewton(gauss_newton(seed, gn_lit()))),
            None,
            None,
            0.0,
        ),
        Arm::Hybrid => {
            assert!(
                epochs_var.is_none(),
                "EPOCHS is not for OPTIMIZER=hybrid: its Adam epochs are fixed against the literal"
            );
            (
                Some(OptimizerConfig::GaussNewton(gauss_newton(seed, gn_lit()))),
                None,
                gn_lit().hybrid_adam_epochs,
                weight_decay,
            )
        }
        Arm::Lbfgs => (
            Some(OptimizerConfig::Lbfgs(lbfgs(lbfgs_lit()))),
            None,
            None,
            0.0,
        ),
        Arm::Soap => (
            Some(OptimizerConfig::Soap(soap(
                lit.soap.as_ref().expect("SOAP's literals"),
                weight_decay,
            ))),
            None,
            None,
            0.0,
        ),
        Arm::NeuralopAdamW => (
            Some(OptimizerConfig::NeuralopAdamW(
                NeuralopAdamWConfig::new().with_weight_decay(f64::from(weight_decay)),
            )),
            None,
            None,
            0.0,
        ),
    };

    let time_budget_s = env_var::<f64>("TIME_BUDGET_S");
    assert!(
        arm.takes_budget() || time_budget_s.is_none(),
        "TIME_BUDGET_S is for OPTIMIZER=adamw, gauss-newton, lbfgs and soap runs"
    );
    // NaN would never stop the run
    assert!(
        time_budget_s.is_none_or(|b| b.is_finite() && b > 0.0),
        "TIME_BUDGET_S must be a positive number of seconds, got {time_budget_s:?}"
    );
    let batch_size = match arm {
        Arm::GaussNewton | Arm::Hybrid => env_var("GN_BATCH_SIZE").unwrap_or(gn_lit().batch_size),
        Arm::Lbfgs => lbfgs_lit().batch_size,
        Arm::Adam | Arm::AdamW | Arm::Soap | Arm::NeuralopAdamW => lit.batch_size,
    };
    assert!(batch_size > 0, "GN_BATCH_SIZE must be positive");
    // the Adam half must match the Adam reruns' steps for hybrid_adam_epochs to be half
    // their time
    assert!(
        arm != Arm::Hybrid || batch_size == lit.batch_size,
        "OPTIMIZER=hybrid trains at the batch size {}, got GN_BATCH_SIZE = {batch_size}",
        lit.batch_size
    );
    let learning_rate = env_var("LEARNING_RATE").unwrap_or(lit.learning_rate);
    assert!(
        learning_rate.is_finite() && learning_rate > 0.0,
        "LEARNING_RATE must be a positive number, got {learning_rate}"
    );
    TrainingConfig::new()
        .with_epochs(epochs)
        .with_time_budget_s(time_budget_s)
        .with_batch_size(batch_size)
        .with_learning_rate(learning_rate)
        .with_weight_decay(weight_decay)
        .with_min_lr(lit.min_lr)
        .with_seed(seed)
        .with_optimizer(optimizer)
        .with_lr_schedule(lr_schedule)
        .with_adam_epochs(adam_epochs)
        .with_mixed_precision(mixed_precision())
}

/// The mixed-precision training `MIXED_PRECISION=1` asks for, with `LOSS_SCALE` its static
/// loss scale (library CM1.7h); `None` without it.
///
/// # Panics
/// For a `LOSS_SCALE` without `MIXED_PRECISION=1` (its value is
/// [`TrainingConfig::validate`]'s rule, checked by [`create_run`](super::create_run)).
fn mixed_precision() -> Option<MixedPrecisionConfig> {
    let loss_scale = env_var::<f64>("LOSS_SCALE");
    let mixed = env_var::<u8>("MIXED_PRECISION") == Some(1);
    assert!(
        mixed || loss_scale.is_none(),
        "LOSS_SCALE needs MIXED_PRECISION=1"
    );
    mixed.then(|| MixedPrecisionConfig::new().with_loss_scale(loss_scale))
}

/// The L-BFGS arm of `lit` with the `LBFGS_*` variables.
fn lbfgs(lit: &LbfgsLiterals) -> LbfgsArm {
    let arm = lit.arm.clone();
    let history_size = env_var("LBFGS_HISTORY").unwrap_or(arm.lbfgs.history_size);
    let max_iter = env_var("LBFGS_MAX_ITER").unwrap_or(arm.lbfgs.max_iter);
    // unset and without a literal, Burn's ⌊1.25 max_iter⌋
    let max_eval = env_var("LBFGS_MAX_EVAL").or(arm.lbfgs.max_eval);
    assert!(
        history_size > 0 && max_iter > 0 && max_eval != Some(0),
        "LBFGS_HISTORY, LBFGS_MAX_ITER and LBFGS_MAX_EVAL must be positive"
    );
    let weight_decay = env_var("LBFGS_WEIGHT_DECAY").unwrap_or(arm.weight_decay);
    assert!(
        weight_decay.is_finite() && weight_decay >= 0.0,
        "LBFGS_WEIGHT_DECAY must be a finite number ≥ 0, got {weight_decay}"
    );
    LbfgsArm {
        lbfgs: arm
            .lbfgs
            .with_history_size(history_size)
            .with_max_iter(max_iter)
            .with_max_eval(max_eval),
        weight_decay,
        ..arm
    }
}

/// The SOAP arm `soap` with the `SOAP_*` variables and decoupled weight decay
/// `weight_decay` (`WEIGHT_DECAY`, D13).
fn soap(soap: &SoapConfig, weight_decay: f32) -> SoapConfig {
    let soap = soap.clone();
    let frequency = env_var("SOAP_FREQUENCY").unwrap_or(soap.precondition_frequency);
    assert!(frequency > 0, "SOAP_FREQUENCY must be positive");
    soap.with_precondition_frequency(frequency)
        .with_weight_decay(weight_decay)
}

/// The output-space solve and its preconditioner from `GN_SOLVE`, `GN_OUTPUT_PRECONDITIONER`,
/// `GN_PRECOND_REFRESH`, `GN_PRECOND_PROBES` and `GN_PRECOND_COLUMNS` (preconditioning
/// CK1.2b): unset, today's primal solve.
///
/// # Panics
/// For values other than those the module docs list, `c1` without the example's
/// `grid_side` or `periodic_points`, or a count of 0.
fn output_space(
    lit: &GnLiterals,
) -> (
    Option<Solve>,
    Option<OutputPreconditionerConfig>,
    Option<Refresh>,
) {
    let solve = match std::env::var("GN_SOLVE").as_deref() {
        Err(_) | Ok("primal") => None,
        Ok("dual") => Some(Solve::Dual),
        Ok(other) => panic!("GN_SOLVE must be primal or dual, got {other:?}"),
    };
    let count = |name: &str, default: usize| {
        let n = env_var(name).unwrap_or(default);
        assert!(n > 0, "{name} must be positive");
        n
    };
    let preconditioner = match std::env::var("GN_OUTPUT_PRECONDITIONER").as_deref() {
        Err(_) | Ok("none") => None,
        Ok("c1") => {
            let probes = count("GN_PRECOND_PROBES", C1_PROBES);
            Some(match (lit.grid_side, lit.periodic_points) {
                (Some(side), None) => OutputPreconditionerConfig::SineDiagonal { side, probes },
                (None, Some(points)) => {
                    OutputPreconditionerConfig::FourierDiagonal { points, probes }
                }
                (None, None) => panic!(
                    "GN_OUTPUT_PRECONDITIONER=c1 needs a 2D or periodic 1D grid, which this example lacks"
                ),
                (Some(_), Some(_)) => {
                    panic!("an example's grid is either 2D (grid_side) or periodic 1D, not both")
                }
            })
        }
        Ok("c4") => Some(OutputPreconditionerConfig::Nystrom {
            columns: count("GN_PRECOND_COLUMNS", C4_COLUMNS),
        }),
        Ok(other) => panic!("GN_OUTPUT_PRECONDITIONER must be none, c1 or c4, got {other:?}"),
    };
    let refresh = match std::env::var("GN_PRECOND_REFRESH").as_deref() {
        Err(_) | Ok("rule") => None,
        Ok(t) => Some(Refresh::Every {
            steps: t.parse().ok().filter(|&t| t > 0).unwrap_or_else(|| {
                panic!("GN_PRECOND_REFRESH must be rule or a positive T, got {t:?}")
            }),
        }),
    };
    // their combination is `GaussNewtonConfig::validate`'s, checked by `create_run`
    (solve, preconditioner, refresh)
}

/// Gauss–Newton from `lit` and the `GN_*` variables, its probes seeded with `seed`.
fn gauss_newton(seed: u64, lit: &GnLiterals) -> GaussNewtonConfig {
    let (solve, output_preconditioner, output_refresh) = output_space(lit);
    let preconditioner = match std::env::var("GN_PRECONDITIONER").as_deref() {
        // the Hutchinson diagonal preconditions the primal solve only
        Err(_) => lit.hutchinson && solve != Some(Solve::Dual),
        Ok("none") => false,
        Ok("hutchinson") => true,
        Ok(other) => panic!("GN_PRECONDITIONER must be none or hutchinson, got {other:?}"),
    };
    let preconditioner = if preconditioner {
        Preconditioner::HutchinsonDiagonal {
            probes: lit.hutchinson_probes,
        }
    } else {
        Preconditioner::None
    };
    let cg_max_iters = env_var("GN_CG_MAX_ITERS").unwrap_or(lit.cg_max_iters);
    assert!(cg_max_iters > 0, "GN_CG_MAX_ITERS must be positive");
    let weight_decay = env_var("GN_WEIGHT_DECAY").unwrap_or(lit.weight_decay);
    assert!(
        weight_decay.is_finite() && weight_decay >= 0.0,
        "GN_WEIGHT_DECAY must be a finite number ≥ 0, got {weight_decay}"
    );
    let chunk_size = env_var::<usize>("GN_CHUNK");
    assert!(chunk_size != Some(0), "GN_CHUNK must be positive");
    let cfg = GaussNewtonConfig::new()
        .with_solve(solve)
        .with_output_preconditioner(output_preconditioner)
        .with_output_refresh(output_refresh)
        .with_chunk_size(chunk_size)
        .with_cg_max_iters(cg_max_iters)
        .with_lambda_init(lit.lambda_init)
        .with_weight_decay(weight_decay)
        .with_preconditioner(preconditioner)
        .with_adjoint_check_every(lit.adjoint_check_every)
        .with_seed(seed);
    fixed_lambda(cfg, env_var("GN_LAMBDA_FIXED"))
}

/// `cfg` with its damping fixed at `lambda` (`GN_LAMBDA_FIXED`, replication CP5.3, D17): λ₀,
/// λ_min and λ_max all λ, so `GaussNewton` clamps every raise and lowering back to λ, while ρ
/// is still computed and logged; a rejected step keeps θ, as at any λ. `None` leaves `cfg`.
///
/// # Panics
/// If `lambda` is not finite and positive.
fn fixed_lambda(cfg: GaussNewtonConfig, lambda: Option<f64>) -> GaussNewtonConfig {
    let Some(lambda) = lambda else {
        return cfg;
    };
    assert!(
        lambda.is_finite() && lambda > 0.0,
        "GN_LAMBDA_FIXED must be a finite number > 0, got {lambda}"
    );
    cfg.with_lambda_init(lambda)
        .with_lambda_min(lambda)
        .with_lambda_max(lambda)
}

/// `train_cfg` and `model_cfg` with the incremental training the `INCREMENTAL*` variables
/// ask for (see the module docs); both unchanged when none is set. A mode schedule sets the
/// FNO's `modes` and `max_modes` from its start.
///
/// # Panics
/// For an `INCREMENTAL` other than `loss-gap` and `grad`, or without both mode counts; for
/// mode counts or `INCREMENTAL_RATES` entries that do not parse; as
/// `IncrementalModes::new`. The schedule's fit with `train_cfg` is checked by
/// [`create_run`](super::create_run).
pub fn incremental(train_cfg: TrainingConfig, model_cfg: FNOConfig) -> (TrainingConfig, FNOConfig) {
    let algorithm = std::env::var("INCREMENTAL").ok().map(|a| match a.as_str() {
        "loss-gap" => IncrementalAlgorithm::loss_gap(),
        "grad" => IncrementalAlgorithm::grad(),
        other => panic!("INCREMENTAL must be loss-gap or grad, got {other:?}"),
    });
    let modes = algorithm.map(|algorithm| {
        let d = model_cfg.modes.len();
        let count = |name: &str| {
            vec![env_var::<usize>(name).unwrap_or_else(|| panic!("INCREMENTAL needs {name}")); d]
        };
        IncrementalModesConfig::new(
            algorithm,
            count("INCREMENTAL_N_MODES"),
            count("INCREMENTAL_MAX_N_MODES"),
        )
    });
    let resolution = std::env::var("INCREMENTAL_RATES").ok().map(|rates| {
        let rates = rates
            .split(',')
            .map(|r| {
                r.trim()
                    .parse()
                    .unwrap_or_else(|e| panic!("INCREMENTAL_RATES has {r:?}: {e}"))
            })
            .collect();
        let gap = env_var("INCREMENTAL_EPOCH_GAP");
        let cfg = IncrementalResolutionConfig::new(rates);
        match gap {
            Some(gap) => cfg.with_epoch_gap(gap),
            None => cfg,
        }
    });
    if modes.is_none() && resolution.is_none() {
        return (train_cfg, model_cfg);
    }
    let mut model_cfg = model_cfg;
    if let Some(m) = &modes {
        let schedule = m.schedule();
        model_cfg.modes = schedule.modes();
        model_cfg.max_modes = Some(schedule.max_modes());
    }
    let incremental = IncrementalConfig::new()
        .with_modes(modes)
        .with_resolution(resolution);
    (train_cfg.with_incremental(Some(incremental)), model_cfg)
}

/// The run-name tags of the training options: `_incr` for incremental training, then
/// `_mixed` for mixed precision (library CM1.7h), then `_dual_<arm>` for Gauss–Newton's
/// output-space solve (`c0d` unpreconditioned, `c1`, `c4`, `c1f`; preconditioning CK1.2b,
/// CK1.5a); empty
/// without them.
pub(super) fn option_tags(train_cfg: &TrainingConfig) -> String {
    let incr = if train_cfg.incremental.is_some() {
        "_incr"
    } else {
        ""
    };
    let mixed = if train_cfg.mixed_precision.is_some() {
        "_mixed"
    } else {
        ""
    };
    let dual = match train_cfg.gauss_newton() {
        Some(gn) if gn.solve == Some(Solve::Dual) => match gn.output_preconditioner {
            None => "_dual_c0d",
            Some(OutputPreconditionerConfig::SineDiagonal { .. }) => "_dual_c1",
            Some(OutputPreconditionerConfig::Nystrom { .. }) => "_dual_c4",
            Some(OutputPreconditionerConfig::FourierDiagonal { .. }) => "_dual_c1f",
        },
        _ => "",
    };
    format!("{incr}{mixed}{dual}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use sciml_rs::neural_operators::optim::gauss_newton::GaussNewton;

    /// `GN_LAMBDA_FIXED` pins λ₀, λ_min and λ_max and nothing else; unset, the config is
    /// today's; `GaussNewton` takes it and starts at λ.
    #[test]
    fn fixed_lambda_pins_the_damping() {
        let base = GaussNewtonConfig::new()
            .with_lambda_init(1.0)
            .with_weight_decay(1e-4)
            .with_seed(7);
        assert_eq!(
            fixed_lambda(base.clone(), None).to_string(),
            base.to_string()
        );

        let fixed = fixed_lambda(base.clone(), Some(1e-8));
        assert_eq!(
            (fixed.lambda_init, fixed.lambda_min, fixed.lambda_max),
            (1e-8, 1e-8, 1e-8)
        );
        let others = fixed
            .clone()
            .with_lambda_init(base.lambda_init)
            .with_lambda_min(base.lambda_min)
            .with_lambda_max(base.lambda_max);
        assert_eq!(others.to_string(), base.to_string());
        assert_eq!(GaussNewton::new(fixed).lambda(), 1e-8);
    }

    /// A λ that is not finite and positive is refused by name.
    #[test]
    fn fixed_lambda_refuses_a_bad_value() {
        for bad in [0.0, -1e-8, f64::NAN, f64::INFINITY] {
            let refused = std::panic::catch_unwind(|| {
                fixed_lambda(GaussNewtonConfig::new(), Some(bad));
            });
            assert!(refused.is_err(), "GN_LAMBDA_FIXED = {bad} accepted");
        }
    }
}
