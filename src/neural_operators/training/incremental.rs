//! 2.0.0's incremental training schedules (library CM1.7c): the mode schedule of its
//! `IncrementalFNOTrainer` (`neuralop/training/incremental.py`) as [`IncrementalModes`],
//! and the resolution schedule of its `IncrementalDataProcessor`
//! (`neuralop/data/transforms/data_processors.py`) as [`IncrementalResolution`].
//!
//! Plain state machines, called once per epoch; `training_loop` runs them when
//! [`TrainingConfig::incremental`](crate::neural_operators::training::config::TrainingConfig::incremental)
//! asks (CM1.7f), and checkpoints them as an [`IncrementalState`]. Both reproduce 2.0.0 as
//! it is, including where it departs from the iFNO paper
//! (George et al., TMLR 2024):
//! - only Fourier layer 0's modes change (2.0.0 sets `fno_blocks.convs[0].n_modes`);
//! - the gradient criterion accumulates layer 0's **weight**, not its gradient;
//! - modes are kept in 2.0.0's stored form, the last axis as `k // 2 + 1`, and each update
//!   sets every axis from the first one's stored count, so in 1D the modes shrink.

use std::io;

use burn::{config::Config, prelude::*};
use ndarray::{ArrayD, Axis, IxDyn};

use crate::neural_operators::{
    data::{batcher::Batch, transforms::normalizers::FlatDecoder},
    models::{fno::SpectralLayers, operator::Operator},
    training::config::{IncrementalModesConfig, TrainingConfig},
    utils::bytes::{LeReader, invalid},
};

/// Why a mode schedule cannot run on a model: it has no spectral layers.
const NO_SPECTRAL_LAYERS: &str = "the incremental mode schedule needs a model with spectral layers";
const SEPARABLE: &str = "the gradient criterion needs a non-separable spectral layer 0";

/// Which of 2.0.0's two mode criteria runs (it asserts exactly one).
#[derive(Config, Debug, PartialEq)]
pub enum IncrementalAlgorithm {
    /// `incremental_loss_gap`: one more mode when the training loss changed by at most
    /// `eps` since the previous epoch.
    LossGap {
        /// `incremental_loss_eps`.
        eps: f64,
    },
    /// `incremental_grad`: every `max_iter + 1` epochs, one more mode when the explained
    /// variance of the per-output-channel strengths of layer 0's accumulated weight, with
    /// `modes − buffer` leading entries kept, is below `eps`.
    Grad {
        /// `incremental_grad_eps`.
        eps: f64,
        /// `incremental_buffer`.
        buffer: usize,
        /// `incremental_grad_max_iter`: the epochs accumulated before each decision.
        max_iter: usize,
    },
}

impl IncrementalAlgorithm {
    /// 2.0.0's defaults for the loss gap: ε 1e-3.
    pub fn loss_gap() -> Self {
        Self::LossGap { eps: 1e-3 }
    }

    /// 2.0.0's defaults for the gradient criterion: ε 1e-3, buffer 5, 10 epochs.
    pub fn grad() -> Self {
        Self::Grad {
            eps: 1e-3,
            buffer: 5,
            max_iter: 10,
        }
    }
}

/// An algorithm with its own state.
#[derive(Clone, Debug)]
enum Criterion {
    LossGap {
        eps: f64,
        previous: Option<f64>,
    },
    Grad {
        eps: f64,
        buffer: usize,
        max_iter: usize,
        /// 2.0.0's `grad_iter`, from 1.
        iter: usize,
        /// The summed weight: the corners' real parts, then their imaginary ones, in f32
        /// as 2.0.0's complex64.
        accumulated: Option<Vec<ArrayD<f32>>>,
    },
}

/// 2.0.0's incremental mode schedule of Fourier layer 0.
#[derive(Clone, Debug)]
pub struct IncrementalModes {
    /// 2.0.0's stored `n_modes`: the last axis as `k // 2 + 1`.
    n_modes: Vec<usize>,
    /// 2.0.0's `max_n_modes`, as given (the last axis not halved).
    max_n_modes: Vec<usize>,
    criterion: Criterion,
}

impl IncrementalModes {
    /// The schedule of an FNO built with 2.0.0's `n_modes` and `max_n_modes` (one entry per
    /// spatial axis; `n_modes` counted as 2.0.0's argument, before its setter halves the
    /// last axis).
    ///
    /// # Panics
    /// If the two have different or zero lengths.
    pub fn new(algorithm: IncrementalAlgorithm, n_modes: &[usize], max_n_modes: &[usize]) -> Self {
        assert!(
            !n_modes.is_empty() && n_modes.len() == max_n_modes.len(),
            "n_modes and max_n_modes need one entry per spatial axis"
        );
        let (last, leading) = n_modes.split_last().expect("checked non-empty");
        let criterion = match algorithm {
            IncrementalAlgorithm::LossGap { eps } => Criterion::LossGap {
                eps,
                previous: None,
            },
            IncrementalAlgorithm::Grad {
                eps,
                buffer,
                max_iter,
            } => Criterion::Grad {
                eps,
                buffer,
                max_iter,
                iter: 1,
                accumulated: None,
            },
        };
        Self {
            n_modes: stored(leading, *last),
            max_n_modes: max_n_modes.to_vec(),
            criterion,
        }
    }

    /// 2.0.0's stored `n_modes` of layer 0 (the last axis as `k // 2 + 1`).
    pub fn n_modes(&self) -> &[usize] {
        &self.n_modes
    }

    /// Layer 0's modes in the crate's count
    /// ([`FNOConfig::modes`](crate::neural_operators::models::fno::FNOConfig::modes)), for
    /// [`FNO::with_layer_modes`](crate::neural_operators::models::fno::FNO::with_layer_modes): `k − k/2` on a non-last axis (one corner of 2.0.0's
    /// centred block, CM1.2's D5), the stored count on the last.
    pub fn modes(&self) -> Vec<usize> {
        crate_count(&self.n_modes)
    }

    /// The stored modes in the crate's count, for
    /// [`FNOConfig::max_modes`](crate::neural_operators::models::fno::FNOConfig::max_modes).
    pub fn max_modes(&self) -> Vec<usize> {
        crate_count(&self.max_n_modes)
    }

    /// One epoch of 2.0.0's `incremental_update(loss)`, after the epoch's training, with
    /// its mean training `loss` and layer 0's `(re, im)` weight per corner (`[in, out,
    /// stored..]`, non-separable). Returns the explained-variance ratio when the gradient
    /// criterion decides.
    ///
    /// - Loss gap (`loss_gap`; the weights unused): one more mode on the first axis when
    ///   `|loss − previous| ≤ eps` and the first axis is below its maximum; then every axis
    ///   set from the first (the last halved), every epoch.
    /// - Gradient (`grad_explained`; the loss unused): the first `max_iter` calls of each
    ///   round add the weight to the accumulator (in f32), the next decides and starts a
    ///   new round. A decision takes the strengths `‖acc[:, j]‖_F`, `j < min(out, modes)`,
    ///   their explained variance keeping `modes − buffer` leading entries (Python's
    ///   negative slice below 0), and adds a mode when it is below `eps`. The strengths are
    ///   layout-free: each sums over the corners and stored modes, which partition 2.0.0's
    ///   centred weight (CM1.2's D5). With an odd stored count on a non-last axis the
    ///   corners hold one row more than 2.0.0's weight: 0 in a converted weight, but a
    ///   weight trained in the crate counts it, where 2.0.0 has no such row.
    ///   With nothing accumulated (`max_iter` 0) there are no strengths and the ratio is
    ///   NaN, as 2.0.0's zero strengths give.
    ///
    /// # Panics
    /// For the gradient criterion, when it accumulates: if `weights` is empty, a real and
    /// an imaginary part differ in shape, or the corner count or shapes change between
    /// calls.
    pub fn update<const R: usize>(
        &mut self,
        loss: f64,
        weights: &[(Tensor<R>, Tensor<R>)],
    ) -> Option<f64> {
        if !self.reads_weights() {
            return self.update_host(loss, &[]);
        }
        let host = |t: &Tensor<R>| {
            ArrayD::from_shape_vec(IxDyn(&t.dims()), t.to_data().iter::<f32>().collect())
                .expect("a tensor's values fill its shape")
        };
        let parts: Vec<ArrayD<f32>> = weights
            .iter()
            .map(|(re, _)| host(re))
            .chain(weights.iter().map(|(_, im)| host(im)))
            .collect();
        self.update_host(loss, &parts)
    }

    /// [`IncrementalModes::update`] with layer 0's weight on the host: the corners' real
    /// parts, then their imaginary ones, each `[in, out, stored..]` (as
    /// [`SpectralLayers::layer_spectral_weights`]
    /// gives them). The loss gap ignores `parts`.
    ///
    /// # Panics
    /// As [`IncrementalModes::update`].
    pub fn update_host(&mut self, loss: f64, parts: &[ArrayD<f32>]) -> Option<f64> {
        let first = self.n_modes[0];
        let below_max = first < self.max_n_modes[0];
        let (grow, ratio) = match &mut self.criterion {
            Criterion::LossGap { eps, previous } => {
                let gap = previous.is_some_and(|p| (loss - p).abs() <= *eps);
                *previous = Some(loss);
                (gap, None)
            }
            Criterion::Grad {
                eps,
                buffer,
                max_iter,
                iter,
                accumulated,
            } => {
                if *iter <= *max_iter {
                    *iter += 1;
                    accumulate(accumulated, parts);
                    return None;
                }
                let s = strengths(accumulated.take().as_deref(), first);
                let ratio = explained_variance(first as i64 - *buffer as i64, &s);
                *iter = 1;
                (ratio < *eps, Some(ratio))
            }
        };
        self.set_all(if grow && below_max { first + 1 } else { first });
        ratio
    }

    /// [`IncrementalModes::update_host`] on `model`'s spectral layer 0, through
    /// [`Operator::spectral_layers_mut`]: the model with layer 0's modes set to
    /// [`IncrementalModes::modes`]. Only the gradient criterion copies the weight to the host.
    ///
    /// # Panics
    /// For a model without spectral layers; for the gradient criterion on
    /// a separable layer (2.0.0's `weight[:, j]` then indexes a mode axis, which depends on
    /// the layout); as the hook, e.g. [`FNO::with_layer_modes`](crate::neural_operators::models::fno::FNO::with_layer_modes)
    /// when the halved last axis exceeds the stored count (2.0.0 then indexes past its
    /// weight).
    pub fn step<M: Operator>(&mut self, mut model: M, loss: f64) -> M {
        let weights = if self.reads_weights() {
            layer_0_weights(&mut model)
        } else {
            Vec::new()
        };
        self.update_host(loss, &weights);
        with_modes(model, &self.modes())
    }

    /// Whether [`update_host`](Self::update_host) reads the weight: the gradient criterion.
    fn reads_weights(&self) -> bool {
        matches!(self.criterion, Criterion::Grad { .. })
    }

    /// 2.0.0's `n_modes = (m,) * d` through its setter.
    fn set_all(&mut self, m: usize) {
        self.n_modes = stored(&vec![m; self.n_modes.len() - 1], m);
    }
}

/// Adds the weight's parts (the corners' real parts, then their imaginary ones) to `acc`.
fn accumulate(acc: &mut Option<Vec<ArrayD<f32>>>, parts: &[ArrayD<f32>]) {
    let (re, im) = parts.split_at(parts.len() / 2);
    assert!(
        !parts.is_empty()
            && parts.len().is_multiple_of(2)
            && re.iter().zip(im).all(|(r, i)| r.shape() == i.shape()),
        "the gradient criterion needs layer 0's corners, each part of one shape"
    );
    match acc {
        None => *acc = Some(parts.to_vec()),
        Some(sum) => {
            assert_eq!(sum.len(), parts.len(), "the corner count changed");
            for (s, p) in sum.iter_mut().zip(parts) {
                assert_eq!(s.shape(), p.shape(), "the spectral weight changed shape");
                *s += p;
            }
        }
    }
}

/// `‖acc[:, j]‖_F` for `j < min(out, m)`; none before any accumulation.
fn strengths(acc: Option<&[ArrayD<f32>]>, m: usize) -> Vec<f64> {
    let Some(parts) = acc else {
        return Vec::new();
    };
    let out = parts[0].shape()[1];
    (0..out.min(m))
        .map(|j| {
            parts
                .iter()
                .flat_map(|p| p.index_axis(Axis(1), j).into_iter().copied())
                .map(|v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect()
}

/// 2.0.0's setter: the leading axes as given, the last as `last // 2 + 1`.
fn stored(leading: &[usize], last: usize) -> Vec<usize> {
    let mut modes = leading.to_vec();
    modes.push(last / 2 + 1);
    modes
}

/// 2.0.0's counts in the crate's: `k − k/2` on a non-last axis, the last as is.
fn crate_count(modes: &[usize]) -> Vec<usize> {
    let d = modes.len();
    modes
        .iter()
        .enumerate()
        .map(|(i, &k)| if i + 1 < d { k - k / 2 } else { k })
        .collect()
}

/// 2.0.0's `compute_explained_variance(frequency_max, s)`: `1 − var(s − s_kept) / var(s)`,
/// `s_kept` zero from `frequency_max` on (Python's slice: from `len + frequency_max` when
/// negative), the variances unbiased (NaN for fewer than two entries).
fn explained_variance(frequency_max: i64, s: &[f64]) -> f64 {
    let n = s.len() as i64;
    let start = if frequency_max < 0 {
        (n + frequency_max).max(0)
    } else {
        frequency_max.min(n)
    } as usize;
    let dropped: Vec<f64> = s
        .iter()
        .enumerate()
        .map(|(i, &v)| if i >= start { v } else { 0.0 })
        .collect();
    1.0 - variance(&dropped) / variance(s)
}

fn variance(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
}

/// 2.0.0's `IncrementalDataProcessor` schedule: the training data subsampled by a rate
/// that steps through `subsampling_rates` every `epoch_gap` epochs.
#[derive(Clone, Debug)]
pub struct IncrementalResolution {
    rates: Vec<usize>,
    dataset_resolution: usize,
    axes: Vec<usize>,
    epoch_gap: usize,
    index: usize,
    logged_epoch: usize,
}

impl IncrementalResolution {
    /// 2.0.0's `IncrementalDataProcessor(subsampling_rates, dataset_resolution,
    /// dataset_indices, epoch_gap)` without normalisers (the crate normalises at load,
    /// CONVENTIONS §10). `axes` are the subsampled axes of both tensors: `[1, 2]` for the
    /// crate's channels-last 2D `x` `[n, h, w, c]` and `y` `[n, h, w]` (2.0.0's default
    /// `[2, 3]` is channels-first).
    ///
    /// # Panics
    /// If `subsampling_rates` is empty or has a 0, or `epoch_gap` is 0.
    pub fn new(
        subsampling_rates: &[usize],
        dataset_resolution: usize,
        axes: &[usize],
        epoch_gap: usize,
    ) -> Self {
        assert!(
            !subsampling_rates.is_empty() && !subsampling_rates.contains(&0),
            "subsampling rates must be positive"
        );
        assert!(epoch_gap > 0, "epoch_gap must be positive");
        Self {
            rates: subsampling_rates.to_vec(),
            dataset_resolution,
            axes: axes.to_vec(),
            epoch_gap,
            index: 0,
            logged_epoch: 0,
        }
    }

    /// 2.0.0's `epoch_wise_res_increase(epoch)`, called with each training batch: the next
    /// rate at the first call of an epoch that is a non-zero multiple of `epoch_gap`.
    pub fn step(&mut self, epoch: usize) {
        if epoch.is_multiple_of(self.epoch_gap) && epoch != 0 && self.logged_epoch != epoch {
            self.index += 1;
            self.logged_epoch = epoch;
        }
    }

    /// The current subsampling rate (2.0.0's `current_sub`); the last rate once the list
    /// is used up.
    pub fn rate(&self) -> usize {
        self.rates[self.index.min(self.rates.len() - 1)]
    }

    /// 2.0.0's `current_res`, `int(dataset_resolution / rate)`. It is not the subsampled
    /// extent when the rate does not divide the resolution (17 at rate 2: 8, the extent 9).
    pub fn resolution(&self) -> usize {
        self.dataset_resolution / self.rate()
    }

    /// 2.0.0's `regularize_input_res`: indices `0, rate, 2·rate, …` along each axis, from
    /// `x`'s extent there, in `x` and `y` alike.
    ///
    /// # Panics
    /// If an axis is not below the tensors' ranks, an index is past `y`'s extent, or the
    /// two are on different devices.
    pub fn regularize<const RX: usize, const RY: usize>(
        &self,
        mut x: Tensor<RX>,
        mut y: Tensor<RY>,
    ) -> (Tensor<RX>, Tensor<RY>) {
        for &axis in &self.axes {
            let keep =
                Tensor::<1, Int>::arange_step(0..x.dims()[axis] as i64, self.rate(), &x.device());
            y = y.select(axis, keep.clone());
            x = x.select(axis, keep);
        }
        (x, y)
    }

    /// 2.0.0's `preprocess` of one training batch at `epoch`: [`step`](Self::step), then
    /// [`regularize`](Self::regularize). Evaluation batches are not subsampled.
    ///
    /// # Panics
    /// As [`regularize`](Self::regularize).
    pub fn preprocess<const RX: usize, const RY: usize>(
        &mut self,
        x: Tensor<RX>,
        y: Tensor<RY>,
        epoch: usize,
    ) -> (Tensor<RX>, Tensor<RY>) {
        self.step(epoch);
        self.regularize(x, y)
    }
}

/// Both schedules of an incremental run, either optional: what
/// [`training_loop`](crate::neural_operators::training::trainer::training_loop) steps, and
/// what its checkpoints carry (CM1.7f).
///
/// The loop calls [`start`](Self::start) once, [`resume`](Self::resume) on a checkpoint,
/// and each epoch [`begin_epoch`](Self::begin_epoch), [`prepare`](Self::prepare) on every
/// training batch, and [`end_epoch`](Self::end_epoch); empty (the default) each is the
/// identity, today's training.
#[derive(Clone, Debug, Default)]
pub struct IncrementalState {
    /// The mode schedule of Fourier layer 0.
    pub modes: Option<IncrementalModes>,
    /// The resolution schedule of the training batches.
    pub resolution: Option<IncrementalResolution>,
    /// The training data's spatial extents, for the decoder's points; not checkpointed (the
    /// run's data give it again).
    spatial: Vec<usize>,
}

const MAGIC: &[u8; 8] = b"SCIMLIN1";

impl IncrementalState {
    /// The schedules `train_cfg.incremental` asks for, at their start, on training data of
    /// spatial extents `spatial`, and `model` with the mode schedule's starting modes on
    /// spectral layer 0. The resolution schedule subsamples every spatial axis, its
    /// `dataset_resolution` the first extent.
    ///
    /// # Panics
    /// Before any training: with Gauss–Newton or L-BFGS (2.0.0's schedules run on the plain
    /// optimiser path); for a mode schedule on a model without spectral layers, with the
    /// gradient criterion on a separable layer 0, or whose maximum modes exceed layer 0's
    /// stored ones; as [`IncrementalModes::new`] and [`IncrementalResolution::new`].
    pub fn start<M: Operator>(
        train_cfg: &TrainingConfig,
        mut model: M,
        spatial: &[usize],
    ) -> (M, Self) {
        let Some(cfg) = &train_cfg.incremental else {
            return (model, Self::default());
        };
        assert!(
            train_cfg.gauss_newton().is_none() && train_cfg.lbfgs().is_none(),
            "incremental training runs on the plain optimiser path, not Gauss-Newton or L-BFGS"
        );
        let modes = cfg.modes.as_ref().map(IncrementalModesConfig::schedule);
        let model = match &modes {
            None => model,
            Some(schedule) => {
                if schedule.reads_weights() {
                    layer_0_weights(&mut model);
                }
                // the maximum must fit the stored weight now, not when the modes reach it
                let _ = with_modes(model.clone(), &schedule.max_modes());
                with_modes(model, &schedule.modes())
            }
        };
        let resolution = cfg.resolution.as_ref().map(|r| {
            let axes: Vec<usize> = (1..=spatial.len()).collect();
            IncrementalResolution::new(&r.subsampling_rates, spatial[0], &axes, r.epoch_gap)
        });
        let state = Self {
            modes,
            resolution,
            spatial: spatial.to_vec(),
        };
        (model, state)
    }

    /// The checkpoint's schedules, `saved`, in place of these, and `model` (the
    /// checkpoint's) with their layer-0 modes, which the weights do not hold.
    ///
    /// # Panics
    /// If one of `self` and `saved` has schedules and the other not; as
    /// [`start`](Self::start)'s hooks.
    pub fn resume<M: Operator>(&mut self, saved: Option<IncrementalState>, model: M) -> M {
        match (self.is_empty(), saved) {
            (true, None) => model,
            (false, Some(saved)) => {
                self.modes = saved.modes;
                self.resolution = saved.resolution;
                match &self.modes {
                    Some(schedule) => with_modes(model, &schedule.modes()),
                    None => model,
                }
            }
            (false, None) => panic!("an incremental run's checkpoint has no incremental state"),
            (true, Some(_)) => panic!("the checkpoint has an incremental state the run does not"),
        }
    }

    /// Steps the resolution schedule into `epoch` (2.0.0 steps it with each batch, once per
    /// epoch) and returns the epoch's decoder: `decoder` at the points the batches keep.
    ///
    /// # Panics
    /// With a decoder below rate 1 on a state not built by [`start`](Self::start) (no grid).
    pub fn begin_epoch(
        &mut self,
        epoch: usize,
        decoder: Option<&FlatDecoder>,
    ) -> Option<FlatDecoder> {
        let Some(r) = self.resolution.as_mut() else {
            return decoder.cloned();
        };
        r.step(epoch);
        match decoder {
            Some(d) if r.rate() > 1 => {
                // a state not built by `start` has no grid to subsample the decoder on
                assert!(
                    !self.spatial.is_empty(),
                    "the resolution schedule needs `start`'s grid"
                );
                Some(d.select_points(&kept_points(&self.spatial, r.rate())))
            }

            _ => decoder.cloned(),
        }
    }

    /// One training batch at the epoch's resolution ([`IncrementalResolution::regularize`]);
    /// the batch itself at rate 1 or without the schedule.
    pub fn prepare<const R: usize, const RM1: usize>(&self, batch: Batch<R, RM1>) -> Batch<R, RM1> {
        match &self.resolution {
            Some(r) if r.rate() > 1 => {
                let (inputs, targets) = r.regularize(batch.inputs, batch.targets);
                Batch { inputs, targets }
            }
            _ => batch,
        }
    }

    /// 2.0.0's `incremental_update(avg_loss)` after an epoch whose mean training loss is
    /// `loss`: [`IncrementalModes::step`] on `model`, or `model` itself without the schedule.
    pub fn end_epoch<M: Operator>(&mut self, model: M, loss: f64) -> M {
        match self.modes.as_mut() {
            Some(schedule) => schedule.step(model, loss),
            None => model,
        }
    }

    /// Whether neither schedule runs: today's training.
    pub fn is_empty(&self) -> bool {
        self.modes.is_none() && self.resolution.is_none()
    }

    /// The state as bytes, little-endian: the magic `SCIMLIN1`, then each schedule behind a
    /// presence byte. The gradient criterion's accumulator is kept, so a run resumed inside
    /// a round decides as an uninterrupted one.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        let u64s = |out: &mut Vec<u8>, xs: &[usize]| {
            out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
            for &x in xs {
                out.extend_from_slice(&(x as u64).to_le_bytes());
            }
        };
        let flag = |out: &mut Vec<u8>, b: bool| out.push(u8::from(b));
        flag(&mut out, self.modes.is_some());
        if let Some(m) = &self.modes {
            u64s(&mut out, &m.n_modes);
            u64s(&mut out, &m.max_n_modes);
            match &m.criterion {
                Criterion::LossGap { eps, previous } => {
                    out.push(0);
                    out.extend_from_slice(&eps.to_le_bytes());
                    flag(&mut out, previous.is_some());
                    out.extend_from_slice(&previous.unwrap_or(0.0).to_le_bytes());
                }
                Criterion::Grad {
                    eps,
                    buffer,
                    max_iter,
                    iter,
                    accumulated,
                } => {
                    out.push(1);
                    out.extend_from_slice(&eps.to_le_bytes());
                    u64s(&mut out, &[*buffer, *max_iter, *iter]);
                    flag(&mut out, accumulated.is_some());
                    let parts = accumulated.as_deref().unwrap_or(&[]);
                    out.extend_from_slice(&(parts.len() as u64).to_le_bytes());
                    for p in parts {
                        u64s(&mut out, p.shape());
                        for v in p {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
        }
        flag(&mut out, self.resolution.is_some());
        if let Some(r) = &self.resolution {
            u64s(&mut out, &r.rates);
            u64s(&mut out, &r.axes);
            let scalars = [r.dataset_resolution, r.epoch_gap, r.index, r.logged_epoch];
            u64s(&mut out, &scalars);
        }
        out
    }

    /// Decodes [`to_bytes`](Self::to_bytes).
    ///
    /// # Errors
    /// [`io::ErrorKind::InvalidData`] for a wrong magic, an unknown tag, a truncated input,
    /// an array whose values do not fill its shape, or trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut r = LeReader::new(bytes, "incremental state");
        if r.take(8)? != MAGIC {
            return Err(invalid("not an incremental state"));
        }
        fn usizes(r: &mut LeReader<'_>) -> io::Result<Vec<usize>> {
            let n = r.u64()? as usize;
            // collected through Result: no allocation from a corrupt length
            (0..n).map(|_| Ok(r.u64()? as usize)).collect()
        }
        fn flag(r: &mut LeReader<'_>) -> io::Result<bool> {
            match r.u8()? {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(invalid("incremental state: a flag is neither 0 nor 1")),
            }
        }
        let modes = if flag(&mut r)? {
            let n_modes = usizes(&mut r)?;
            let max_n_modes = usizes(&mut r)?;
            let criterion = match r.u8()? {
                0 => {
                    let eps = r.f64()?;
                    let some = flag(&mut r)?;
                    let previous = r.f64()?;
                    Criterion::LossGap {
                        eps,
                        previous: some.then_some(previous),
                    }
                }
                1 => {
                    let eps = r.f64()?;
                    let [buffer, max_iter, iter] = usizes(&mut r)?[..] else {
                        return Err(invalid("incremental state: a bad gradient round"));
                    };
                    let some = flag(&mut r)?;
                    let n = r.u64()? as usize;
                    let mut parts = Vec::new();
                    for _ in 0..n {
                        let shape = usizes(&mut r)?;
                        let len = shape.iter().try_fold(4usize, |a, &d| a.checked_mul(d));
                        let raw =
                            r.take(len.ok_or_else(|| {
                                invalid("incremental state: an array overflows")
                            })?)?;
                        let values = raw
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes(*c))
                            .collect();
                        parts.push(
                            ArrayD::from_shape_vec(IxDyn(&shape), values)
                                .map_err(|e| invalid(format!("incremental state: {e}")))?,
                        );
                    }
                    Criterion::Grad {
                        eps,
                        buffer,
                        max_iter,
                        iter,
                        accumulated: some.then_some(parts),
                    }
                }
                _ => return Err(invalid("incremental state: an unknown criterion")),
            };
            Some(IncrementalModes {
                n_modes,
                max_n_modes,
                criterion,
            })
        } else {
            None
        };
        let resolution = if flag(&mut r)? {
            let rates = usizes(&mut r)?;
            let axes = usizes(&mut r)?;
            let [dataset_resolution, epoch_gap, index, logged_epoch] = usizes(&mut r)?[..] else {
                return Err(invalid("incremental state: a bad resolution schedule"));
            };
            Some(IncrementalResolution {
                rates,
                dataset_resolution,
                axes,
                epoch_gap,
                index,
                logged_epoch,
            })
        } else {
            None
        };
        r.finish()?;
        Ok(Self {
            modes,
            resolution,
            spatial: Vec::new(),
        })
    }
}

/// `model`'s spectral layers.
///
/// # Panics
/// If it has none.
fn spectral_layers<M: Operator>(model: &mut M) -> &mut dyn SpectralLayers {
    model.spectral_layers_mut().expect(NO_SPECTRAL_LAYERS)
}

/// `model`'s spectral layer 0 on the host ([`SpectralLayers::layer_spectral_weights`]).
///
/// # Panics
/// If it has no spectral layers, or layer 0 is separable.
fn layer_0_weights<M: Operator>(model: &mut M) -> Vec<ArrayD<f32>> {
    spectral_layers(model)
        .layer_spectral_weights(0)
        .expect(SEPARABLE)
}

/// `model` with spectral layer 0 keeping `modes`.
///
/// # Panics
/// If it has no spectral layers; as [`SpectralLayers::set_layer_modes`].
fn with_modes<M: Operator>(mut model: M, modes: &[usize]) -> M {
    spectral_layers(&mut model).set_layer_modes(0, modes);
    model
}

/// The row-major flat indices of the points [`IncrementalResolution::regularize`] keeps on a
/// grid of extents `spatial` at `rate` (every spatial axis subsampled): the points of a
/// pointwise normaliser that go with a subsampled batch.
fn kept_points(spatial: &[usize], rate: usize) -> Vec<i64> {
    spatial.iter().fold(vec![0_i64], |flat, &n| {
        flat.iter()
            .flat_map(|&f| (0..n).step_by(rate).map(move |i| f * n as i64 + i as i64))
            .collect()
    })
}

#[cfg(test)]
mod tests;
