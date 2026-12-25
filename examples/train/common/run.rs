//! A run's lifecycle (optimisers CO1.7; split from `common.rs` in CO1.9): [`create_run`]
//! and [`reopen`] each open a [`Session`], [`session`] picks one, and [`train_and_save`]
//! trains it and writes its weights and `costs.json`.

use super::config::{Arm, option_tags};
use super::env_var;
use burn::{config::Config, module::Module, tensor::Device};
use sciml_rs::neural_operators::{
    data::{dataset::OperatorDataset, loaders::common::Normalizers},
    models::operator::{GridOperator, Operator},
    runs::{EpochMetrics, OperatorCheckpoint, RunCosts, RunDir, load_weights},
    training::{
        config::TrainingConfig,
        data_parallel::replicas,
        trainer::{EpochObserver, build_components, train_components},
    },
    utils::backend::{backend_features, git_commit},
};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// A new run in `runs/` of the repository, its configs saved there before training (so
/// `--resume` can read them, and `train_components` appends each epoch's row of
/// `metrics.csv` to it), as a [`Session`] with no checkpoint. Its name: `stem`, then
/// `_seed<n>` for a seed other than the default, the example's own `tags`, the [`Arm`]'s tag
/// and the options' (`_incr`, `_mixed`), and `_init` when `INIT_WEIGHTS` names the weights it
/// starts from ([`Session::init_weights`]); then `RunDir::create`'s stamp. The commit is read
/// first, before any data loads: the checkout may move during the run (CO0.4).
///
/// `train_cfg`, the final config, is checked by [`TrainingConfig::validate`] first, so a
/// rejected config leaves no directory (library CM1.9b4). A run with no Adam epochs is saved
/// without the Adam path's `loss` and `lr_schedule`, which it would ignore
/// ([`TrainingConfig::without_unused_adam_settings`], optimisers CO1.8).
///
/// `INIT_WEIGHTS` and `SAVE_EPOCHS` are read here too, so a bad value leaves no directory
/// either; a warm-started run records its source in `init_weights.json`.
///
/// # Panics
/// With `validate`'s message; as [`init_weights`] and [`save_epochs`]; if the directory or a
/// config cannot be written.
pub fn create_run<M: Operator, C: Config>(
    stem: &str,
    tags: &str,
    model_cfg: M::Config,
    train_cfg: TrainingConfig,
    data_cfg: C,
) -> Session<M, C> {
    let git_commit = git_commit();
    train_cfg.validate().unwrap_or_else(|e| panic!("{e}"));
    let init_weights = init_weights(env_var("INIT_WEIGHTS"));
    let save_epochs = save_epochs(
        env_var::<String>("SAVE_EPOCHS").as_deref(),
        train_cfg.epochs,
    );
    let train_cfg = train_cfg.without_unused_adam_settings();
    let seed_tag = if train_cfg.seed == TrainingConfig::new().seed {
        String::new()
    } else {
        format!("_seed{}", train_cfg.seed)
    };
    let name = format!(
        "{stem}{seed_tag}{tags}{}{}{}",
        Arm::of(&train_cfg).tag(),
        option_tags(&train_cfg),
        if init_weights.is_some() { "_init" } else { "" }
    );
    let run = RunDir::create(&Path::new(env!("CARGO_MANIFEST_DIR")).join("runs"), &name)
        .unwrap_or_else(|e| panic!("could not create the run directory: {e}"));
    run.save_configs(&model_cfg, &train_cfg, &data_cfg)
        .expect("could not save configs");
    if let Some(source) = &init_weights {
        run.save_init_weights(source)
            .expect("could not save init_weights.json");
    }
    Session {
        run,
        model_cfg,
        train_cfg,
        data_cfg,
        resume: None,
        init_weights,
        save_epochs,
        git_commit,
    }
}

/// `INIT_WEIGHTS` (`var`, replication CP5.3, D18): the weights file a new run starts from in
/// place of its seed's draw, as [`RunDir::save_epoch_weights`] or `save_weights` writes them
/// (read by `load_weights` in [`train_and_save`]; the run records it in `init_weights.json`);
/// `None` when unset.
///
/// # Panics
/// If it is set to a path that is not a file.
fn init_weights(var: Option<PathBuf>) -> Option<PathBuf> {
    let path = var?;
    assert!(
        path.is_file(),
        "INIT_WEIGHTS must name a weights file, got {}",
        path.display()
    );
    Some(path)
}

/// Epochs between checkpoints unless `CHECKPOINT_EVERY` says otherwise; the last epoch is
/// always checkpointed (Phase 9 P2).
const CHECKPOINT_EVERY: usize = 25;

/// `CHECKPOINT_EVERY`, or [`CHECKPOINT_EVERY`] (replication CP4.4b: a Gauss–Newton step on
/// Navier–Stokes' full batch takes hours, so its runs checkpoint every epoch).
///
/// # Panics
/// If it is set to 0.
fn checkpoint_every() -> usize {
    let every = env_var::<usize>("CHECKPOINT_EVERY").unwrap_or(CHECKPOINT_EVERY);
    assert!(every > 0, "CHECKPOINT_EVERY must be positive");
    every
}

/// The run a session trains: a new one, or one reopened to resume ([`session`]).
pub struct Session<M: Operator, C> {
    /// Its directory.
    pub run: RunDir,
    /// The model's config.
    pub model_cfg: M::Config,
    /// The training config.
    pub train_cfg: TrainingConfig,
    /// The data config.
    pub data_cfg: C,
    /// The checkpoint it resumes from; `None` for a new run.
    pub resume: Option<OperatorCheckpoint<M>>,
    /// The weights a new run starts from in place of its seed's draw (`INIT_WEIGHTS`,
    /// replication CP5.3); `None` for the draw, and for a resumed run, whose checkpoint holds
    /// its model.
    pub init_weights: Option<PathBuf>,
    /// The epochs after which the weights are saved (`SAVE_EPOCHS`, replication CP5.3;
    /// [`save_epochs`]); empty for none.
    pub save_epochs: Vec<usize>,
    /// The commit the session started from (`costs.json`'s `git_commit`).
    pub git_commit: String,
}

/// The run to train: with `--resume <dir>` as the first arguments, that run reopened from
/// its checkpoint on `device` ([`reopen`]); otherwise `new_run()`, a new run
/// ([`create_run`]).
///
/// # Panics
/// As [`resume_dir`] and [`reopen`].
pub fn session<M: Operator, C: Config>(
    device: &Device,
    new_run: impl FnOnce() -> Session<M, C>,
) -> Session<M, C> {
    match resume_dir() {
        Some(dir) => reopen(&dir, device),
        None => new_run(),
    }
}

/// The run directory given after `--resume` as the first argument, or `None` for a new
/// run when the first argument is anything else or absent.
///
/// # Panics
/// If `--resume` has no directory after it.
fn resume_dir() -> Option<String> {
    match std::env::args().nth(1).as_deref() {
        Some("--resume") => Some(
            std::env::args()
                .nth(2)
                .expect("--resume needs a run directory"),
        ),
        _ => None,
    }
}

/// Reopens the run at `dir` with its saved configs (data config `C`) and its checkpoint
/// of an `M` (on `device`), and truncates its `metrics.csv` (and its arm's step file,
/// `gn_steps.csv` or `lbfgs_steps.csv`) to the checkpoint's epoch. The checkpoint counts
/// this resume. The commit is read first, as in [`create_run`].
///
/// # Panics
/// If the run, a config or the checkpoint cannot be read, or the run has no checkpoint.
fn reopen<M: Operator, C: Config>(dir: &str, device: &Device) -> Session<M, C> {
    let git_commit = git_commit();
    let run = RunDir::open(dir).unwrap_or_else(|e| panic!("could not open the run: {e}"));
    let model_cfg = run.model_config().unwrap_or_else(|e| panic!("{e}"));
    let train_cfg = run.training_config().unwrap_or_else(|e| panic!("{e}"));
    let data_cfg: C = run.data_config().unwrap_or_else(|e| panic!("{e}"));
    let save_epochs = save_epochs(
        env_var::<String>("SAVE_EPOCHS").as_deref(),
        train_cfg.epochs,
    );
    let mut ck = run
        .checkpoint_of::<M>(device)
        .unwrap_or_else(|e| panic!("could not read the checkpoint: {e}"))
        .unwrap_or_else(|| panic!("{dir} has no checkpoint to resume from"));
    ck.state.resumes += 1;
    let next = ck.state.next_epoch;
    run.truncate_metrics(next)
        .unwrap_or_else(|e| panic!("could not truncate metrics.csv: {e}"));
    match Arm::of(&train_cfg) {
        Arm::GaussNewton | Arm::Hybrid => run
            .truncate_gn_steps(next)
            .unwrap_or_else(|e| panic!("could not truncate gn_steps.csv: {e}")),
        Arm::Lbfgs => run
            .truncate_lbfgs_steps(next)
            .unwrap_or_else(|e| panic!("could not truncate lbfgs_steps.csv: {e}")),
        Arm::Adam | Arm::AdamW | Arm::Soap | Arm::NeuralopAdamW => {}
    }
    println!(
        "device: {device:?}, resuming {dir} at epoch {next} of {} (resume {})",
        train_cfg.epochs, ck.state.resumes
    );
    Session {
        run,
        model_cfg,
        train_cfg,
        data_cfg,
        resume: Some(ck),
        init_weights: None,
        save_epochs,
        git_commit,
    }
}

/// What an example loaded for [`train_and_save`].
pub struct Data {
    /// The training split, as `device_loader` uploads it.
    pub train: OperatorDataset<f32>,
    /// The test split.
    pub test: OperatorDataset<f32>,
    /// The normalisers, whose `y` decodes predictions (`None`: physical units, Burgers).
    pub normalizers: Option<Normalizers>,
    /// Reading the splits and preparing them.
    pub load_time_s: f64,
    /// The generation times of the train and test splits, from their sidecars (Poisson).
    pub dataset_wall_time_s: Option<(f64, f64)>,
}

impl Data {
    /// The splits and normalisers `load` returns, timed.
    pub fn load(
        load: impl FnOnce() -> (
            OperatorDataset<f32>,
            OperatorDataset<f32>,
            Option<Normalizers>,
        ),
    ) -> Self {
        let start = Instant::now();
        let (train, test, normalizers) = load();
        Self {
            train,
            test,
            normalizers,
            load_time_s: start.elapsed().as_secs_f64(),
            dataset_wall_time_s: None,
        }
    }
}

/// Trains `session` on `data` on `device`, data-parallel with one replica on each of
/// `parallel` (`train_poisson`'s `TRAIN_DEVICES`; empty for one device), checkpointing
/// every [`checkpoint_every`] epochs, with `also` called after each epoch beside the
/// printout and `metrics.csv`; then writes the plot, the normalisers, the weights and
/// `costs.json` ([`passes`], [`initial_eval_time_s`]), prints "run written to" and the path,
/// and returns the run.
///
/// A new run with [`Session::init_weights`] starts from those weights in place of its seed's
/// draw (the seed still sets the shuffle and Gauss–Newton's probes), so its `initial.json` is
/// theirs; the weights are written after each of [`Session::save_epochs`]
/// ([`save_named_epoch`]; replication CP5.3).
///
/// The recorded training time includes building the model, optimiser and loaders, so it is
/// slightly above the "total training time" the trainer prints from its own clock; after a
/// resume it adds the earlier sessions' time up to the checkpoint.
///
/// # Panics
/// As `build_components`, `train_components` and [`passes`]; if the initial weights do not
/// load; or if a file cannot be written.
pub fn train_and_save<M: GridOperator<R>, const R: usize, const RM1: usize, C>(
    session: Session<M, C>,
    data: Data,
    device: &Device,
    parallel: &[Device],
    mut also: Option<&mut EpochObserver<'_, M>>,
) -> RunDir {
    let Session {
        run,
        model_cfg,
        train_cfg,
        resume,
        init_weights,
        save_epochs,
        git_commit,
        ..
    } = session;
    let Data {
        train,
        test,
        normalizers,
        load_time_s,
        dataset_wall_time_s,
    } = data;
    let n_train = train.len();
    // what device_loader uploads: inputs and targets as stored, the train split once per
    // device
    let bytes =
        |d: &OperatorDataset<f32>| (d.inputs().len() + d.targets().len()) * size_of::<f32>();
    let train_bytes = bytes(&train) * (1 + parallel.len());
    let test_bytes = bytes(&test);

    let (prior_time_s, resumes) = resume
        .as_ref()
        .map_or((0.0, 0), |ck| (ck.state.training_time_s, ck.state.resumes));
    let train_start = Instant::now();
    let replicas = replicas::<R, RM1, _>(&train, parallel, &train_cfg);
    let mut components =
        build_components::<M, R, RM1, _>(&model_cfg, &train_cfg, train, test, device);
    components.replicas = replicas;
    if let Some(path) = &init_weights {
        println!("starting from the weights in {}", path.display());
        components.model = load_weights(components.model, path)
            .unwrap_or_else(|e| panic!("could not load INIT_WEIGHTS: {e}"));
    }
    let observe: &mut EpochObserver<'_, M> = &mut |m: &EpochMetrics, model: &M| {
        save_named_epoch(&run, &save_epochs, m.epoch, model);
        if let Some(also) = also.as_mut() {
            also(m, model);
        }
    };
    let (model, _) = train_components(
        components,
        normalizers.as_ref().map(|n| &n.y),
        device,
        &run,
        Some(checkpoint_every()),
        resume,
        Some(observe),
    );
    let training_time_s = prior_time_s + train_start.elapsed().as_secs_f64();

    // every epoch's metrics, the earlier sessions' included
    let metrics = run.metrics().expect("could not read metrics.csv");
    let (steps, forward_passes, backward_passes) = passes(&run, &train_cfg, n_train, metrics.len());
    let costs = RunCosts {
        dataset_train_wall_time_s: dataset_wall_time_s.map(|(train, _)| train),
        dataset_test_wall_time_s: dataset_wall_time_s.map(|(_, test)| test),
        load_time_s,
        training_time_s: training_time_s - initial_eval_time_s(&run, resumes == 0),
        inference_time_s: None,
        host_to_device_bytes_train: train_bytes,
        host_to_device_bytes_test: test_bytes,
        // no backend reports it; never estimated (design §13.9)
        peak_gpu_memory: "unavailable".to_string(),
        backend_features: backend_features().into_iter().map(String::from).collect(),
        device: if parallel.is_empty() {
            format!("{device:?}")
        } else {
            let all: Vec<&Device> = std::iter::once(device).chain(parallel).collect();
            format!("{all:?}")
        },
        git_commit,
        num_params: model.num_params(),
        optimisation_steps: Some(steps),
        resumes: Some(resumes),
        forward_passes: Some(forward_passes),
        backward_passes: Some(backward_passes),
        construction_products: run
            .gn_construction_products()
            .expect("could not read gn_steps.csv"),
    };

    run.save_plot(&metrics);
    if let Some(normalizers) = &normalizers {
        run.save_normalizers(normalizers)
            .expect("could not save normalizers");
    }
    run.save_weights(&model)
        .unwrap_or_else(|e| panic!("could not save model weights: {e}"));
    run.save_costs(&costs).expect("could not save costs.json");
    println!("run written to {}", run.path().display());
    run
}

/// The epochs `SAVE_EPOCHS` (`var`, e.g. `1,10`) names (replication CP5.3, D18), each the
/// number of epochs trained, 1 to the run's `epochs`, so `k` is `metrics.csv`'s epoch k − 1;
/// empty when unset.
///
/// # Panics
/// If an entry is not a number, or is 0 or above `epochs` (it would never be saved).
fn save_epochs(var: Option<&str>, epochs: usize) -> Vec<usize> {
    let Some(var) = var else {
        return Vec::new();
    };
    var.split(',')
        .map(|k| {
            let k: usize = k
                .trim()
                .parse()
                .unwrap_or_else(|e| panic!("SAVE_EPOCHS has {k:?}: {e}"));
            assert!(
                (1..=epochs).contains(&k),
                "SAVE_EPOCHS counts epochs trained, 1 to {epochs}, got {k}"
            );
            k
        })
        .collect()
}

/// After the epoch `epoch` (zero-based, as `metrics.csv`'s), writes `model`'s weights to the
/// run if `named` ([`save_epochs`]) holds `epoch + 1`, and prints where once the file is
/// whole ([`RunDir::save_epoch_weights`]). A failed write warns and training goes on, as a
/// failed `metrics.csv` row does.
fn save_named_epoch(run: &RunDir, named: &[usize], epoch: usize, model: &impl Module) {
    let trained = epoch + 1;
    if !named.contains(&trained) {
        return;
    }
    match run.save_epoch_weights(trained, model) {
        Ok(path) => println!(
            "weights after epoch {trained} written to {}",
            path.display()
        ),
        Err(e) => eprintln!("warning: could not write the weights after epoch {trained} ({e})"),
    }
}

/// The optimisation steps and the forward and backward passes of a run trained on `n_train`
/// samples for `epochs` epochs (`metrics.csv`'s rows, every session's), for `costs.json`.
/// Adam, AdamW, 2.0.0's AdamW and SOAP: every step of the epochs run (a budget may stop AdamW and SOAP
/// before the last), one forward and one backward each (D7).
/// Gauss–Newton: the steps taken, from `gn_steps.csv`, every session's (a budget may stop it
/// before the last epoch), plus a hybrid run's Adam steps, from the epochs. L-BFGS: one step
/// per epoch, from `lbfgs_steps.csv`, its closure evaluations as passes (D7) plus one metrics
/// forward per step, as Gauss–Newton's.
///
/// # Panics
/// If a Gauss–Newton run's `gn_steps.csv` cannot be read, or it has none and no Adam
/// epochs; if an L-BFGS run's `lbfgs_steps.csv` is missing or cannot be read.
fn passes(
    run: &RunDir,
    train_cfg: &TrainingConfig,
    n_train: usize,
    epochs: usize,
) -> (usize, usize, usize) {
    match Arm::of(train_cfg) {
        Arm::Adam | Arm::AdamW | Arm::NeuralopAdamW | Arm::Soap => {
            let steps = epochs * train_cfg.steps_per_epoch(n_train);
            (steps, steps, steps)
        }
        Arm::Lbfgs => {
            let p = run
                .lbfgs_passes()
                .expect("could not read lbfgs_steps.csv")
                .expect("an L-BFGS run writes lbfgs_steps.csv");
            let (forward, backward) = p.with_metrics_forwards();
            (p.steps, forward, backward)
        }
        Arm::GaussNewton | Arm::Hybrid => {
            let adam_epochs = (0..epochs).filter(|&e| train_cfg.adam_epoch(e)).count();
            let adam = adam_epochs * train_cfg.steps_per_epoch(n_train);
            let p = run.gn_passes().expect("could not read gn_steps.csv");
            // a hybrid run stopped by its budget within the Adam epochs has no GN steps
            assert!(
                p.is_some() || adam > 0,
                "a Gauss-Newton run writes gn_steps.csv"
            );
            let (forward, backward) = p.as_ref().map_or((0, 0), |p| p.with_metrics_forwards());
            let gn_steps = p.map_or(0, |p| p.steps);
            (gn_steps + adam, forward + adam, backward + adam)
        }
    }
}

/// The time of a fresh run's pre-training evaluation, the `eval_time_s` of `initial.json`,
/// which `training_time_s` leaves out (replication CP0.4b; the author, 2026-12-04); 0 for a
/// resumed session (`fresh` false), which evaluates nothing before training and whose
/// checkpoint's time is the loop's. If that file cannot be read, a warning and 0: the
/// evaluation stays in (replication CP1.5).
fn initial_eval_time_s(run: &RunDir, fresh: bool) -> f64 {
    match fresh {
        // its write only warns, so its read does too: costs.json is still written
        true => run.initial().unwrap_or_else(|e| {
            eprintln!(
                "warning: could not read initial.json ({e}); training_time_s includes the initial evaluation"
            );
            None
        }),
        false => None,
    }
    .and_then(|p| p.eval_time_s)
    .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sciml_rs::neural_operators::models::fno::{FNO, FNOConfig};
    use std::panic::catch_unwind;

    /// A fresh, empty directory under the system temp dir, unique to `test` and this process.
    fn fresh_root(test: &str) -> std::path::PathBuf {
        let root =
            std::env::temp_dir().join(format!("sciml_rs_common_{test}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    /// `SAVE_EPOCHS` lists epochs trained, 1 to the run's epochs; unset, none.
    #[test]
    fn save_epochs_parses_a_bounded_list() {
        assert!(save_epochs(None, 5).is_empty());
        assert_eq!(save_epochs(Some("1, 5"), 5), [1, 5]);
        assert_eq!(save_epochs(Some("10,1"), 500), [10, 1]);
        for bad in ["0", "6", "x", "", "1,,2"] {
            assert!(
                catch_unwind(|| save_epochs(Some(bad), 5)).is_err(),
                "SAVE_EPOCHS = {bad:?} accepted"
            );
        }
    }

    /// The observer writes the weights after exactly the named epochs, numbered by the epochs
    /// trained (`metrics.csv`'s epoch + 1).
    #[test]
    fn save_named_epoch_writes_only_the_named_epochs() {
        let root = fresh_root("save_named_epoch");
        let run = RunDir::create(&root, "t").unwrap();
        let model: FNO<3> = FNOConfig::new(vec![2], 1, 1)
            .with_hidden_channels(2)
            .with_n_layers(1)
            .init::<3>(&Device::default());
        for epoch in 0..4 {
            save_named_epoch(&run, &[1, 3], epoch, &model);
        }
        let mut written: Vec<String> = std::fs::read_dir(run.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        written.sort();
        assert_eq!(
            written,
            ["model_weights_epoch1.bpk", "model_weights_epoch3.bpk"]
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// `INIT_WEIGHTS` names a file; unset, none; a path that is not a file panics before a
    /// run directory is made.
    #[test]
    fn init_weights_needs_a_file() {
        let root = fresh_root("init_weights");
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("w.bpk");
        std::fs::write(&file, b"").unwrap();
        assert_eq!(init_weights(None), None);
        assert_eq!(init_weights(Some(file.clone())), Some(file.clone()));
        for bad in [root.join("missing.bpk"), root.clone()] {
            assert!(catch_unwind(|| init_weights(Some(bad.clone()))).is_err());
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
