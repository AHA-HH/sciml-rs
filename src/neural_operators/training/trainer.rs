//! The training loop, generic over the operator ([`GridOperator`], library CM0.3): the
//! components, one training epoch, the loop with its per-epoch observer, and [`train`],
//! the entry point every PDE trains through (`train::<FNO<R>, …>` for the FNO).

use burn::{
    data::dataloader::DataLoader,
    lr_scheduler::{cosine::CosineAnnealingLrSchedulerConfig, step::StepLrSchedulerConfig},
    optim::{
        AdamConfig, AdamWConfig, LBFGS, ModuleOptimizer,
        decay::WeightDecayConfig,
        lr_scheduler::module_lr_scheduler::{ModuleLearningRate, ModuleLrScheduler},
    },
    prelude::*,
};

use std::sync::Arc;
use std::time::Instant;

use crate::neural_operators::{
    data::{
        batcher::Batch,
        dataset::OperatorDataset,
        device_batcher::device_loader,
        host_float::HostFloat,
        transforms::normalizers::{FlatDecoder, UnitGaussianNormalizer},
    },
    models::operator::GridOperator,
    optim::gauss_newton::{GaussNewton, GaussNewtonConfig},
    runs::{
        CheckpointExtras, CheckpointState, EpochMetrics, InitialPoint, OperatorCheckpoint, RunDir,
        SecondOrderState, StepRow,
    },
    training::incremental::IncrementalState,
    training::{
        config::{LbfgsArm, LrSchedule, OptimizerConfig, TrainLoss, TrainingConfig},
        data_parallel::{Peers, Replica, train_epoch_parallel},
        gn::train_epoch_gn,
        lbfgs::train_epoch_lbfgs,
        mixed_precision::{self, MixedPrecisionConfig},
        step::evaluate,
    },
};

/// One training epoch's losses, averaged as `EpochMetrics` reports them.
pub struct EpochMeans {
    /// MSE averaged over the epoch's batches (each batch's MSE is already a mean).
    pub train_mse: f32,
    /// Relative L² averaged over the epoch's samples.
    pub train_l2: f32,
    /// Learning rate after the epoch's final step. For a Gauss–Newton run (Phase 10 T3), which has no learning rate, the damping λ the
    /// next step will use.
    pub last_lr: f64,
}

/// `sum + x`, starting from the first `x`.
pub(crate) fn accumulate(sum: Option<Tensor<1>>, x: Tensor<1>) -> Option<Tensor<1>> {
    Some(match sum {
        Some(sum) => sum + x,
        None => x,
    })
}

/// Runs one training pass and returns its [`EpochMeans`]: the MSE divided by the batch
/// count, the relative L² by `loader.num_items()`. Takes and returns the model - Burn's
/// optimizer consumes it on each step.
///
/// `decoder` (on the loader's autodiff device) decodes the model output before the loss;
/// targets are in physical units (CONVENTIONS §10). `None` trains in physical units.
///
/// # Panics
///
/// If the loader yields no batches or a failed one, or if the model has more than one
/// output channel ([`flatten_pair`](crate::neural_operators::training::step::flatten_pair)).
pub fn train_epoch<M: GridOperator<R>, const R: usize, const RM1: usize>(
    model: M,
    loader: &Arc<dyn DataLoader<Batch<R, RM1>>>,
    optim: &mut ModuleOptimizer,
    scheduler: &mut ModuleLrScheduler,
    decoder: Option<&FlatDecoder>,
) -> (M, EpochMeans) {
    let objective = BatchObjective {
        loss: &TrainLoss::RelL2,
        mixed_precision: None,
    };
    train_epoch_with_loss(model, loader, optim, scheduler, decoder, objective, &|b| b)
}

/// What [`train_epoch_with_loss`] back-propagates, and in which precision.
struct BatchObjective<'a> {
    /// The loss back-propagated ([`TrainLoss::objective`], optimisers CO1.8).
    loss: &'a TrainLoss,
    /// Each forward in f16 on the f32 master weights (library CM1.7h); `None` in f32.
    mixed_precision: Option<&'a MixedPrecisionConfig>,
}

/// [`train_epoch`] with `objective`'s loss and precision
/// ([`mixed_precision::forward_loss`], [`mixed_precision::gradients`]); the means it
/// reports are the same either way. Each batch goes through `prepare` first (an
/// incremental run's resolution, [`IncrementalState::prepare`], library CM1.7f).
fn train_epoch_with_loss<M: GridOperator<R>, const R: usize, const RM1: usize>(
    mut model: M,
    loader: &Arc<dyn DataLoader<Batch<R, RM1>>>,
    optim: &mut ModuleOptimizer,
    scheduler: &mut ModuleLrScheduler,
    decoder: Option<&FlatDecoder>,
    objective: BatchObjective<'_>,
    prepare: &dyn Fn(Batch<R, RM1>) -> Batch<R, RM1>,
) -> (M, EpochMeans) {
    let mut mse_sum_tensor = None;
    let mut l2_sum_tensor = None;
    let mut n_batches = 0_usize;

    let mut last_lr = ModuleLearningRate::from(0.0_f64);

    let mut iterator = loader.iter();

    loop {
        let Some(batch) = iterator.next() else {
            break;
        };

        let batch = prepare(batch.expect("dataset error during training"));

        let step = mixed_precision::forward_loss(&model, batch, decoder, objective.mixed_precision);

        let loss = objective.loss.objective(&step);

        let mse = (step.out.inner() - step.target.inner())
            .powf_scalar(2.0)
            .mean();

        let l2_metric = step.l2_sum.inner();

        mse_sum_tensor = accumulate(mse_sum_tensor, mse);
        l2_sum_tensor = accumulate(l2_sum_tensor, l2_metric);
        n_batches += 1;

        let grads = mixed_precision::gradients(loss, &model, objective.mixed_precision);

        last_lr = scheduler.step();

        model = optim.step(last_lr.clone(), model, grads);
    }

    let mse_sum = mse_sum_tensor
        .expect("training loader produced no batches")
        .into_scalar::<f32>();

    let l2_sum = l2_sum_tensor
        .expect("training loader produced no batches")
        .into_scalar::<f32>();

    (
        model,
        EpochMeans {
            train_mse: mse_sum / n_batches as f32,
            train_l2: l2_sum / loader.num_items() as f32,
            last_lr: last_lr.base(),
        },
    )
}

/// A second-order run's optimiser (optimisers CO2.5): a run trains with at most one, in
/// place of `optim` and `scheduler` (but for a hybrid run's Adam epochs).
pub enum SecondOrder {
    /// Gauss–Newton (Phase 10 T3), when `TrainingConfig::optimizer` asks for it.
    GaussNewton(GaussNewton),
    /// Burn's L-BFGS (boxed: its state is several times Gauss–Newton's) and its arm's
    /// settings (optimisers CO2.1).
    Lbfgs(Box<LBFGS>, LbfgsArm),
}

impl SecondOrder {
    /// The optimiser `train_cfg` asks for, at its start; `None` for a first-order run.
    fn of(train_cfg: &TrainingConfig) -> Option<Self> {
        match &train_cfg.optimizer {
            Some(OptimizerConfig::GaussNewton(gn)) => {
                Some(Self::GaussNewton(GaussNewton::new(gn.clone())))
            }
            Some(OptimizerConfig::Lbfgs(arm)) => {
                Some(Self::Lbfgs(Box::new(arm.lbfgs.init()), arm.clone()))
            }
            Some(
                OptimizerConfig::Adam
                | OptimizerConfig::AdamW
                | OptimizerConfig::Soap(_)
                | OptimizerConfig::NeuralopAdamW(_),
            )
            | None => None,
        }
    }

    /// Its state, for the checkpoint.
    fn state(&self) -> SecondOrderState {
        match self {
            Self::GaussNewton(gn) => SecondOrderState::GaussNewton(gn.state().clone()),
            Self::Lbfgs(lbfgs, _) => SecondOrderState::Lbfgs(lbfgs.to_record()),
        }
    }

    /// The optimiser's name, for messages, as [`SecondOrderState::name`].
    fn name(&self) -> &'static str {
        match self {
            Self::GaussNewton(_) => "Gauss-Newton",
            Self::Lbfgs(..) => "L-BFGS",
        }
    }
}

/// `run`'s optimiser with the state of its checkpoint, `saved`: both of one kind, or
/// neither.
///
/// # Panics
/// If only one is present, or they are of different kinds.
fn resume_second_order(
    run: Option<SecondOrder>,
    saved: Option<SecondOrderState>,
) -> Option<SecondOrder> {
    match (run, saved) {
        (None, None) => None,
        (Some(SecondOrder::GaussNewton(gn)), Some(SecondOrderState::GaussNewton(state))) => Some(
            SecondOrder::GaussNewton(GaussNewton::from_state(gn.config().clone(), state)),
        ),
        (Some(SecondOrder::Lbfgs(lbfgs, arm)), Some(SecondOrderState::Lbfgs(record))) => {
            Some(SecondOrder::Lbfgs(Box::new(lbfgs.load_record(record)), arm))
        }
        (run, saved) => panic!(
            "the run has {} state but its checkpoint has {}",
            run.as_ref().map_or("no second-order", SecondOrder::name),
            saved.as_ref().map_or("none", SecondOrderState::name),
        ),
    }
}

/// Everything [`training_loop`] needs, built by [`build_components`]; `M` is the model.
pub struct TrainingComponents<M, const R: usize, const RM1: usize> {
    /// The freshly initialised model, on the autodiff device.
    pub model: M,
    /// Adam with coupled weight decay, or AdamW, SOAP or 2.0.0's AdamW when
    /// `TrainingConfig::optimizer` asks for it.
    pub optim: ModuleOptimizer,
    /// Cosine annealing over [`TrainingConfig::schedule_steps`] steps, or the step schedule
    /// of [`TrainingConfig::lr_schedule`]; stepped once per batch.
    pub scheduler: ModuleLrScheduler,
    /// Shuffled training batches on the autodiff device.
    pub train_loader: Arc<dyn DataLoader<Batch<R, RM1>>>,
    /// Unshuffled test batches on the inner (non-autodiff) device.
    pub test_loader: Arc<dyn DataLoader<Batch<R, RM1>>>,
    /// The devices after the first of a data-parallel run, with their copies of the
    /// training split ([`replicas`](crate::neural_operators::training::data_parallel::replicas));
    /// empty, the default, for one device.
    pub replicas: Vec<Replica<R, RM1>>,
    /// The Gauss–Newton or L-BFGS optimiser when `TrainingConfig::optimizer` asks for one;
    /// `None` trains with `optim` and `scheduler`, which a second-order run leaves unused
    /// (but for a hybrid run's Adam epochs).
    pub second_order: Option<SecondOrder>,
    /// The incremental schedules `TrainingConfig::incremental` asks for, at their start
    /// (library CM1.7f); empty, the default, for today's training.
    pub incremental: IncrementalState,
    /// The config these were built from, accepted by [`TrainingConfig::validate`]: the
    /// loop trains by it (library CM1.9b4). Private, so it cannot drift from what was
    /// built.
    cfg: TrainingConfig,
}

/// Builds the model (`M::init` from `model_cfg`, after seeding `device` with
/// `train_cfg.seed`), optimizer, schedule and loaders.
///
/// Both splits are uploaded to `device` once and stay there for the whole
/// run (see [`device_loader`]), so they must fit in device memory.
///
/// The schedule length comes from the training set's size, and the metric divisors from
/// the loaders ([`train_epoch`], [`evaluate`]), so both match the data actually trained on.
///
/// With `train_cfg.incremental` (library CM1.7f) it also starts the schedules
/// ([`IncrementalState::start`]), the model's spectral layer 0 at the starting modes.
///
/// # Panics
///
/// If either dataset is empty, as `M::init`, or for a config [`TrainingConfig::validate`]
/// rejects; for L-BFGS, if the batch size does not cover the training set (D4: one full
/// batch per epoch), checked here, before [`train_components`] writes `initial.json` or
/// any epoch's row. For incremental training: a mode schedule on a model without spectral
/// layers (only the FNO has them), the gradient criterion on a separable layer 0, or as
/// [`IncrementalState::start`].
pub fn build_components<M: GridOperator<R>, const R: usize, const RM1: usize, T: HostFloat>(
    model_cfg: &M::Config,
    train_cfg: &TrainingConfig,
    train_data: OperatorDataset<T>,
    test_data: OperatorDataset<T>,
    device: &Device,
) -> TrainingComponents<M, R, RM1> {
    let (n_train, n_test) = (train_data.len(), test_data.len());
    assert!(
        n_train > 0 && n_test > 0,
        "training needs non-empty datasets, got {n_train} train / {n_test} test samples"
    );

    if let Err(e) = train_cfg.validate() {
        panic!("{e}");
    }
    // L-BFGS (D4) and C4, whose columns are one batch's (preconditioning CK1.2b, the author's
    // decision of 2026-12-21), train on the full batch, C4's in the same order every epoch
    let fixed_batch = train_cfg
        .gauss_newton()
        .is_some_and(GaussNewtonConfig::needs_fixed_batch);
    let full_batch = if train_cfg.lbfgs().is_some() {
        Some("L-BFGS trains on the full batch (D4)")
    } else if fixed_batch {
        Some("a C4 run trains on the full batch, its columns being one batch's")
    } else {
        None
    };
    if let Some(who) = full_batch {
        assert!(
            train_cfg.batch_size >= n_train,
            "{who}: the batch size must cover the training set, got {} for {n_train} samples",
            train_cfg.batch_size
        );
    }

    device.seed(train_cfg.seed);

    // Training tensors must live on the autodiff device.
    let train_device = device.clone();

    // Evaluation tensors must live on the plain inner backend,
    // because model.valid() returns an FNO on Metal rather than Autodiff<Metal>.
    let eval_device = device.clone().inner();

    let (model, incremental) = IncrementalState::start(
        train_cfg,
        M::init(model_cfg, device),
        &train_data.targets().shape()[1..],
    );

    let optim: ModuleOptimizer = match train_cfg.optimizer {
        // ε as Optax's and our Adam's (Burn's default is 1e-5); the decay is lr-scaled
        Some(OptimizerConfig::AdamW) => AdamWConfig::new()
            .with_epsilon(1e-8)
            .with_weight_decay(train_cfg.weight_decay)
            .init(),
        Some(OptimizerConfig::Soap(ref soap)) => soap.init(),
        Some(OptimizerConfig::NeuralopAdamW(ref adamw)) => adamw.init(),
        // a Gauss-Newton or L-BFGS run builds Adam too: a hybrid run's epochs, or unused
        Some(
            OptimizerConfig::Adam | OptimizerConfig::GaussNewton(_) | OptimizerConfig::Lbfgs(_),
        )
        | None => AdamConfig::new()
            .with_epsilon(1e-8)
            .with_weight_decay(Some(WeightDecayConfig::new(train_cfg.weight_decay)))
            .init(),
    };

    let scheduler = match train_cfg.lr_schedule {
        // stepped once per batch: halve after every `every_epochs` epochs' steps
        Some(LrSchedule::Step { every_epochs }) => StepLrSchedulerConfig::new(
            train_cfg.learning_rate,
            every_epochs * train_cfg.steps_per_epoch(n_train),
        )
        .with_gamma(0.5)
        .init()
        .expect("every_epochs must be at least 1"),
        None => CosineAnnealingLrSchedulerConfig::new(
            train_cfg.learning_rate,
            train_cfg.schedule_steps(n_train),
        )
        .with_min_lr(train_cfg.min_lr)
        .init()
        .expect("valid cosine scheduler config"),
    };

    // Each split is uploaded once and batched on the device (commit `40fcfd4`),
    // with the same order as a DataLoader over the host dataset. The host
    // copies are dropped on return.
    let train_loader = device_loader::<R, RM1, T>(
        &train_data,
        &train_device,
        train_cfg.batch_size,
        (!fixed_batch).then_some(train_cfg.seed),
    );

    let test_loader =
        device_loader::<R, RM1, T>(&test_data, &eval_device, train_cfg.test_batch_size, None);

    TrainingComponents {
        model,
        optim,
        scheduler,
        train_loader,
        test_loader,
        replicas: Vec::new(),
        second_order: SecondOrder::of(train_cfg),
        incremental,
        cfg: train_cfg.clone(),
    }
}

/// Per-epoch observer for [`training_loop`]: the epoch's metrics, including its wall time
/// (training and evaluation, `epoch_time_s`), and the model after the epoch.
///
/// A plain closure rather than a trait: call sites pass `&mut |m, model| ...`, and two
/// observers combine as two calls in one closure (see [`train_components`]). The model is
/// for checkpointing (Phase 5); nothing reads it yet. `M` is the model.
pub type EpochObserver<'a, M> = dyn FnMut(&EpochMetrics, &M) + 'a;

/// The default observer: prints the epoch's metrics, wall time included, to stdout, one
/// line per epoch.
pub fn print_epoch<M>(m: &EpochMetrics, _model: &M) {
    println!("{}", epoch_line(m));
}

fn epoch_line(m: &EpochMetrics) -> String {
    format!("{m:?}")
}

/// Runs epochs of [`train_epoch`] then [`evaluate`] up to `epochs` of the components'
/// config (the one [`build_components`] was given, written `train_cfg` below), calling
/// `on_epoch` after each, and returns the trained model and the metrics of the epochs it
/// ran. With `train_cfg.time_budget_s`, it stops early after the first epoch that ends
/// with the training time (this call's, plus the checkpoint's carried time) at or over the
/// budget, and checkpoints that epoch as the last.
///
/// `decoder`, on the training (autodiff) device, decodes the model output in both training
/// and evaluation ([`FlatDecoder::inner`] for the latter); `None` for data in physical units.
///
/// `checkpoints`, if given as `(run, k)`, writes the run's checkpoint
/// ([`RunDir::save_checkpoint`]) after every k-th epoch and after the last, once
/// `on_epoch` has seen the epoch; a failed write stops training (the atomic write leaves
/// the previous checkpoint intact, so the run resumes from there).
/// The loop saves the checkpoint itself rather than handing the optimiser and scheduler
/// to the observer: they are the loop's working state, and only the loop knows the epoch
/// count and the training time carried over from earlier sessions.
///
/// `resume` starts from a checkpoint ([`RunDir::checkpoint_of`]) instead of epoch 0: its
/// model replaces `components.model`, its records are loaded into the optimiser and
/// scheduler, and the training loader's shuffle is replayed for the epochs already done
/// (each `iter()` draws one epoch's order), so every epoch sees the order of an
/// uninterrupted run. `components` must be built from the same configs and data as the
/// checkpointed run. On flex the resumed run then matches the uninterrupted one bit for
/// bit.
///
/// With `components.second_order`, each epoch is that optimiser's instead: Gauss–Newton's
/// [`train_epoch_gn`] (Phase 10 T3) or L-BFGS's [`train_epoch_lbfgs`] (optimisers CO2.1,
/// one device), and the checkpoints carry its state, which `resume` must then hold. A
/// hybrid run's first `train_cfg.adam_epochs` epochs are [`train_epoch`] (Phase 10 T5), its
/// checkpoints carrying both optimisers' states.
///
/// With `components.replicas`, each epoch is data-parallel
/// ([`data_parallel`](crate::neural_operators::training::data_parallel)): the replicas
/// start as copies of the (possibly resumed) model and optimiser, their loaders replay the
/// same shuffle, and evaluation, the observer and checkpoints see the first replica.
///
/// `training_loop` drops the second-order step rows ([`StepRow`]: Gauss–Newton's and
/// L-BFGS's); [`train_components`] writes them to `gn_steps.csv` and `lbfgs_steps.csv`.
///
/// Prints nothing itself: pass [`print_epoch`] (or a closure calling it) for the console
/// line.
///
/// # Panics
///
/// As [`train_epoch`] and [`evaluate`]; if `k` is 0; if a checkpoint cannot be written;
/// for replicas with an option that trains on one device
/// ([`TrainingConfig::one_device_only`]), a mixed-precision model it cannot cast, or a
/// `resume` whose optimiser state does not match the components'. The config itself was
/// checked when the components were built ([`build_components`]).
pub fn training_loop<M: GridOperator<R>, const R: usize, const RM1: usize>(
    components: TrainingComponents<M, R, RM1>,
    decoder: Option<&FlatDecoder>,
    on_epoch: &mut EpochObserver<'_, M>,
    checkpoints: Option<(&RunDir, usize)>,
    resume: Option<OperatorCheckpoint<M>>,
) -> (M, Vec<EpochMetrics>) {
    run_loop(
        components,
        decoder,
        on_epoch,
        &mut |_| {},
        checkpoints,
        resume,
    )
}

/// [`training_loop`] with the step rows passed to `on_step` (optimisers CO2.5: one sink for
/// both second-order arms, `train_components`' writer).
fn run_loop<M: GridOperator<R>, const R: usize, const RM1: usize>(
    mut components: TrainingComponents<M, R, RM1>,
    decoder: Option<&FlatDecoder>,
    on_epoch: &mut EpochObserver<'_, M>,
    on_step: &mut dyn FnMut(StepRow<'_>),
    checkpoints: Option<(&RunDir, usize)>,
    resume: Option<OperatorCheckpoint<M>>,
) -> (M, Vec<EpochMetrics>) {
    // validated by build_components; the replicas are a public field, so checked here
    let train_cfg = &components.cfg;
    if let Some(why) = train_cfg
        .one_device_only()
        .filter(|_| !components.replicas.is_empty())
    {
        panic!("{why}");
    }
    if train_cfg.mixed_precision.is_some() {
        // rejects a model it cannot cast (batch norm's buffers) before the first epoch
        let _ = mixed_precision::half_forward_model(&components.model);
    }
    // evaluation tensors live on the inner device (model.valid())
    let eval_decoder = decoder.map(FlatDecoder::inner);
    let mut model = components.model;
    let mut metrics = Vec::with_capacity(train_cfg.epochs);
    let mut state = CheckpointState::default();
    if let Some(ck) = resume {
        model = components.incremental.resume(ck.incremental, ck.model);
        components.optim = components.optim.load_record(ck.optim);
        components.scheduler = components.scheduler.load_record(ck.scheduler);
        components.second_order = resume_second_order(components.second_order, ck.second_order);
        let loaders = std::iter::once(&components.train_loader)
            .chain(components.replicas.iter().map(|r| &r.train_loader));
        for loader in loaders {
            for _ in 0..ck.state.next_epoch {
                drop(loader.iter());
            }
        }
        state = ck.state;
    }
    // Adam's peers; Gauss-Newton takes the replicas themselves (optimisers CO6.2a)
    let mut peers = (!components.replicas.is_empty() && components.second_order.is_none())
        .then(|| Peers::new(&model, &components.optim, decoder, &components.replicas));
    let carried_time_s = state.training_time_s;
    let start = Instant::now();
    // a run resumed from the checkpoint its budget stopped it at has nothing left to train
    let first_epoch = if state.next_epoch > 0 && train_cfg.budget_spent(carried_time_s) {
        train_cfg.epochs
    } else {
        state.next_epoch
    };

    for epoch in first_epoch..train_cfg.epochs {
        let epoch_start = Instant::now();

        let (m, means) = match (components.second_order.as_mut(), peers.as_mut()) {
            (Some(SecondOrder::Lbfgs(lbfgs, arm)), None) => train_epoch_lbfgs(
                model,
                &components.train_loader,
                lbfgs,
                arm,
                decoder,
                epoch,
                &mut |r| on_step(StepRow::Lbfgs(r)),
            ),
            (Some(SecondOrder::GaussNewton(gn)), None) if !train_cfg.adam_epoch(epoch) => {
                train_epoch_gn(
                    model,
                    &components.train_loader,
                    gn,
                    decoder,
                    &components.replicas,
                    epoch,
                    &mut |r| on_step(StepRow::GaussNewton(r)),
                )
            }
            // the first-order path, a hybrid run's Adam epochs included
            (None | Some(SecondOrder::GaussNewton(_)), None) => {
                let decoder = components.incremental.begin_epoch(epoch, decoder);
                let incremental = &components.incremental;
                train_epoch_with_loss(
                    model,
                    &components.train_loader,
                    &mut components.optim,
                    &mut components.scheduler,
                    decoder.as_ref(),
                    BatchObjective {
                        loss: train_cfg.loss.as_ref().unwrap_or(&TrainLoss::RelL2),
                        mixed_precision: train_cfg.mixed_precision.as_ref(),
                    },
                    &|b| incremental.prepare(b),
                )
            }
            (None, Some(peers)) => train_epoch_parallel(
                model,
                &components.train_loader,
                &mut components.optim,
                &mut components.scheduler,
                decoder,
                peers,
            ),
            (Some(_), Some(_)) => unreachable!("Adam's peers are built without a second-order arm"),
        };
        model = m;
        // 2.0.0's incremental_update(avg_loss), after the epoch and before its evaluation
        model = components
            .incremental
            .end_epoch(model, f64::from(means.train_l2));

        let test_l2 = evaluate(
            &model.valid(),
            &components.test_loader,
            eval_decoder.as_ref(),
        );

        let epoch_time = epoch_start.elapsed();

        let record = EpochMetrics {
            epoch,
            train_mse: means.train_mse,
            train_l2: means.train_l2,
            test_l2,
            current_lr: means.last_lr,
            epoch_time_s: Some(epoch_time.as_secs_f64()),
        };

        on_epoch(&record, &model);
        metrics.push(record);

        let next_epoch = epoch + 1;
        // one clock read: the stop decision and the checkpoint's time agree
        let trained_s = carried_time_s + start.elapsed().as_secs_f64();
        let last = next_epoch == train_cfg.epochs || train_cfg.budget_spent(trained_s);
        if let Some((run, every)) = checkpoints
            && (next_epoch % every == 0 || last)
        {
            state.next_epoch = next_epoch;
            state.training_time_s = trained_s;
            let extras = CheckpointExtras {
                second_order: components.second_order.as_ref().map(SecondOrder::state),
                incremental: Some(&components.incremental).filter(|i| !i.is_empty()),
            };
            let saved = run.save_checkpoint_with(
                &state,
                &model,
                &components.optim,
                &components.scheduler,
                extras,
            );
            if let Err(e) = saved {
                panic!("could not save the checkpoint after epoch {epoch}: {e}");
            }
        }
        if last {
            break;
        }
    }

    (model, metrics)
}

/// Trains an operator `M` on any dataset: builds the components ([`build_components`])
/// and runs [`training_loop`].
///
/// After each epoch it prints the console line ([`print_epoch`]) and appends the epoch's
/// row to `run`'s `metrics.csv` ([`RunDir::append_metrics`]), so the run directory must
/// exist before training. A failed append warns on stderr and training goes on; that row
/// is then missing from the file but not from the returned metrics. Prints the total
/// training time at the end.
///
/// `R` is the model rank (batch + spatial axes + channel) and `RM1 = R - 1` the target
/// rank: `<3, 2>` for 1D (Burgers), `<4, 3>` for 2D (Darcy, Poisson). Inputs are
/// `[n, ...spatial, 1]` and targets `[n, ...spatial]`.
///
/// Both target splits are in physical units (CONVENTIONS §10). `y_norm` is the target
/// normaliser, if any:
/// - `None`: the output is compared as is, for data trained in physical units (Burgers).
/// - `Some(y)`: the output is decoded with `y` before the loss, in training and evaluation.
///
/// # Panics
///
/// - From [`build_components`]: if either dataset is empty, or as `M::init`.
/// - At the first step, if the model has more than one output channel
///   ([`flatten_pair`](crate::neural_operators::training::step::flatten_pair)).
pub fn train<M: GridOperator<R>, const R: usize, const RM1: usize, T: HostFloat>(
    train_data: OperatorDataset<T>,
    test_data: OperatorDataset<T>,
    y_norm: Option<&UnitGaussianNormalizer>,
    model_cfg: &M::Config,
    train_cfg: &TrainingConfig,
    device: &Device,
    run: &RunDir,
) -> (M, Vec<EpochMetrics>) {
    let components =
        build_components::<M, R, RM1, T>(model_cfg, train_cfg, train_data, test_data, device);
    train_components(components, y_norm, device, run, None, None, None)
}

/// [`train`] after [`build_components`], with checkpoints and resume: prints
/// each epoch's line, appends its `metrics.csv` row to `run`, and runs [`training_loop`].
///
/// `checkpoint_every`, if `Some(k)`, writes `run`'s checkpoint after every k-th epoch and
/// after the last; `resume` continues from a checkpoint read with [`RunDir::checkpoint_of`]
/// (see [`training_loop`]). The caller truncates `metrics.csv` to the checkpoint first
/// ([`RunDir::truncate_metrics`], and [`RunDir::truncate_gn_steps`] or
/// [`RunDir::truncate_lbfgs_steps`] for a second-order run).
/// A fresh run (no `resume`) first writes `initial.json` ([`RunDir::save_initial`]): the
/// initial model's test metric, before the first step (replication CP0.4b), from the test
/// loader only (each `iter()` of the training loader draws an epoch's shuffle), with
/// the seconds it took, outside the printed total; a failed write warns. A second-order run
/// appends each step's row ([`StepRow`]) to its step file, `gn_steps.csv` or
/// `lbfgs_steps.csv` ([`RunDir::append_step`]); a failed append warns, as for
/// `metrics.csv`. `also`, if given, is called after each epoch's line and row (live MLflow
/// logging in `train_poisson`, Phase 8 T1). Returns the metrics of the epochs this call
/// ran.
///
/// # Panics
///
/// As [`training_loop`]; at the first step, if the model has more than one output channel.
pub fn train_components<M: GridOperator<R>, const R: usize, const RM1: usize>(
    components: TrainingComponents<M, R, RM1>,
    y_norm: Option<&UnitGaussianNormalizer>,
    device: &Device,
    run: &RunDir,
    checkpoint_every: Option<usize>,
    resume: Option<OperatorCheckpoint<M>>,
    mut also: Option<&mut EpochObserver<'_, M>>,
) -> (M, Vec<EpochMetrics>) {
    let mut on_epoch = |m: &EpochMetrics, model: &M| {
        print_epoch(m, model);
        if let Err(e) = run.append_metrics(m) {
            eprintln!(
                "warning: could not append epoch {} to metrics.csv ({e})",
                m.epoch
            );
        }
        if let Some(also) = also.as_mut() {
            also(m, model);
        }
    };
    let mut on_step = |row: StepRow<'_>| {
        if let Err(e) = run.append_step(row) {
            eprintln!("warning: could not append {} ({e})", row.describe());
        }
    };
    let decoder = y_norm.map(|y| FlatDecoder::new(y, device));
    if resume.is_none() {
        let eval_start = Instant::now();
        let eval_decoder = decoder.as_ref().map(FlatDecoder::inner);
        let test_metric = evaluate(
            &components.model.valid(),
            &components.test_loader,
            eval_decoder.as_ref(),
        );
        let initial = InitialPoint::new(f64::from(test_metric))
            .with_eval_time_s(Some(eval_start.elapsed().as_secs_f64()));
        if let Err(e) = run.save_initial(&initial) {
            eprintln!("warning: could not write initial.json ({e})");
        }
    }
    let start = Instant::now();
    let trained = run_loop(
        components,
        decoder.as_ref(),
        &mut on_epoch,
        &mut on_step,
        checkpoint_every.map(|k| (run, k)),
        resume,
    );
    println!("total training time: {:.2?}", start.elapsed());
    trained
}

#[cfg(test)]
mod tests;
