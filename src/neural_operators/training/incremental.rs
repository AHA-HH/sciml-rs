//! 2.0.0's incremental training schedules (library CM1.7c): the mode schedule of its
//! `IncrementalFNOTrainer` (`neuralop/training/incremental.py`) as [`IncrementalModes`],
//! and the resolution schedule of its `IncrementalDataProcessor`
//! (`neuralop/data/transforms/data_processors.py`) as [`IncrementalResolution`].
//!
//! Plain state machines, called once per epoch; the trainer does not call them yet
//! (CM1.7f). Both reproduce 2.0.0 as it is, including where it departs from the iFNO paper
//! (George et al., TMLR 2024):
//! - only Fourier layer 0's modes change (2.0.0 sets `fno_blocks.convs[0].n_modes`);
//! - the gradient criterion accumulates layer 0's **weight**, not its gradient;
//! - modes are kept in 2.0.0's stored form, the last axis as `k // 2 + 1`, and each update
//!   sets every axis from the first one's stored count, so in 1D the modes shrink.

use burn::prelude::*;
use ndarray::{ArrayD, Axis, IxDyn};

use crate::neural_operators::models::fno::FNO;

/// Which of 2.0.0's two mode criteria runs (it asserts exactly one).
#[derive(Clone, Debug, PartialEq)]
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
    /// [`FNO::with_layer_modes`]: `k − k/2` on a non-last axis (one corner of 2.0.0's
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
                    accumulate(accumulated, weights);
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

    /// [`IncrementalModes::update`] on `model`'s layer 0: the model with layer 0's modes
    /// set to [`IncrementalModes::modes`].
    ///
    /// # Panics
    /// As [`FNO::with_layer_modes`], e.g. when the halved last axis exceeds the stored
    /// count (2.0.0 then indexes past its weight); for the gradient criterion on a
    /// separable layer (2.0.0's `weight[:, j]` then indexes a mode axis, which depends on
    /// the layout).
    pub fn step_fno<const R: usize>(&mut self, model: FNO<R>, loss: f64) -> FNO<R> {
        let conv = model.layer(0);
        assert!(
            !(matches!(self.criterion, Criterion::Grad { .. }) && conv.is_separable()),
            "the gradient criterion needs a non-separable spectral weight"
        );
        self.update(loss, &conv.corner_weights());
        model.with_layer_modes(0, &self.modes())
    }

    /// 2.0.0's `n_modes = (m,) * d` through its setter.
    fn set_all(&mut self, m: usize) {
        self.n_modes = stored(&vec![m; self.n_modes.len() - 1], m);
    }
}

/// Adds the weights, the real parts then the imaginary ones, to `acc`.
fn accumulate<const R: usize>(
    acc: &mut Option<Vec<ArrayD<f32>>>,
    weights: &[(Tensor<R>, Tensor<R>)],
) {
    assert!(
        !weights.is_empty() && weights.iter().all(|(re, im)| re.dims() == im.dims()),
        "the gradient criterion needs layer 0's corners, each part of one shape"
    );
    let host = |t: &Tensor<R>| {
        ArrayD::from_shape_vec(IxDyn(&t.dims()), t.to_data().iter::<f32>().collect())
            .expect("a tensor's values fill its shape")
    };
    let parts = weights
        .iter()
        .map(|(re, _)| host(re))
        .chain(weights.iter().map(|(_, im)| host(im)));
    match acc {
        None => *acc = Some(parts.collect()),
        Some(sum) => {
            assert_eq!(sum.len(), 2 * weights.len(), "the corner count changed");
            for (s, p) in sum.iter_mut().zip(parts) {
                assert_eq!(s.shape(), p.shape(), "the spectral weight changed shape");
                *s += &p;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_operators::models::fno::FNOConfig;

    fn cfg(max: Option<Vec<usize>>, modes: Vec<usize>) -> FNOConfig {
        FNOConfig::new(modes, 1, 1)
            .with_hidden_channels(3)
            .with_n_layers(2)
            .with_max_modes(max)
    }

    fn input(device: &Device) -> Tensor<4> {
        Tensor::<1, Int>::arange(0..2 * 12 * 10, device)
            .float()
            .mul_scalar(0.37)
            .sin()
            .reshape([2, 12, 10, 1])
    }

    #[test]
    fn with_layer_modes_equals_building_with_them() {
        let device = Device::default();
        let small: FNO<4> = cfg(Some(vec![4, 5]), vec![2, 3]).init(&device);
        // the same weights, built with every layer at the stored modes
        let full: FNO<4> = cfg(Some(vec![4, 5]), vec![4, 5])
            .init::<4>(&device)
            .load_record(small.clone().into_record());
        let lowered = full
            .with_layer_modes(0, &[2, 3])
            .with_layer_modes(1, &[2, 3]);
        let x = input(&device);
        assert_eq!(
            small.forward(x.clone()).into_data(),
            lowered.forward(x).into_data()
        );
    }

    #[test]
    fn step_fno_changes_layer_0_only() {
        let device = Device::default();
        let model: FNO<4> = cfg(Some(vec![4, 5]), vec![2, 3]).init(&device);
        // 2.0.0's n_modes (4, 4), max (8, 5): stored [4, 3], ours [2, 3]
        let mut schedule =
            IncrementalModes::new(IncrementalAlgorithm::loss_gap(), &[4, 4], &[8, 5]);
        assert_eq!(schedule.max_modes(), vec![4, 5]);
        let model = schedule.step_fno(model, 1.0);
        let model = schedule.step_fno(model, 1.0);
        // one more mode: 2.0.0's (5, 5), stored [5, 3], ours [3, 3]
        assert_eq!(schedule.n_modes(), &[5, 3]);
        let x = input(&device);
        let want = model
            .clone()
            .with_layer_modes(0, &[3, 3])
            .with_layer_modes(1, &[2, 3]);
        assert_eq!(
            model.forward(x.clone()).into_data(),
            want.forward(x.clone()).into_data()
        );
        let other = want.with_layer_modes(1, &[3, 3]);
        assert_ne!(
            model.forward(x.clone()).into_data(),
            other.forward(x).into_data()
        );
    }

    #[test]
    fn step_fno_decides_from_layer_0s_weight() {
        let model: FNO<4> = cfg(Some(vec![4, 5]), vec![2, 3]).init(&Device::default());
        let weights = model.layer(0).corner_weights();
        // [in, out, stored..], 2^(D-1) = 2 corners
        assert_eq!(weights.len(), 2);
        assert_eq!(weights[0].0.dims(), [3, 3, 4, 5]);
        let algorithm = IncrementalAlgorithm::Grad {
            eps: 2.0,
            buffer: 1,
            max_iter: 1,
        };
        let mut by_model = IncrementalModes::new(algorithm.clone(), &[4, 4], &[8, 5]);
        let mut by_hand = IncrementalModes::new(algorithm, &[4, 4], &[8, 5]);
        let model = by_model.step_fno(model, 0.0);
        let _ = by_model.step_fno(model, 0.0);
        assert_eq!(by_hand.update(0.0, &weights), None);
        let ratio = by_hand.update(0.0, &weights);
        assert!(ratio.is_some_and(f64::is_finite));
        assert_eq!(by_model.n_modes(), by_hand.n_modes());
        assert_eq!(by_model.n_modes(), &[5, 3]);
    }

    #[test]
    fn nothing_accumulated_gives_nan_and_no_mode() {
        let algorithm = IncrementalAlgorithm::Grad {
            eps: 1.0,
            buffer: 1,
            max_iter: 0,
        };
        let mut s = IncrementalModes::new(algorithm, &[4, 4], &[8, 8]);
        let ratio = s.update::<4>(0.0, &[]);
        assert!(ratio.is_some_and(f64::is_nan));
        assert_eq!(s.n_modes(), &[4, 3]);
    }

    #[test]
    #[should_panic(expected = "needs layer 0's corners")]
    fn gradient_criterion_without_weights_panics() {
        let mut s = IncrementalModes::new(IncrementalAlgorithm::grad(), &[4, 4], &[8, 8]);
        s.update::<4>(0.0, &[]);
    }

    #[test]
    fn explained_variance_takes_python_slices() {
        let s = [3.0, 1.0, 2.0, 0.5];
        // nothing kept: var(s) / var(s)
        assert_eq!(explained_variance(0, &s), 0.0);
        // everything kept
        assert_eq!(explained_variance(4, &s), 1.0);
        // -1 drops the last entry only, as 2 + ... from 3
        assert_eq!(explained_variance(-1, &s), explained_variance(3, &s));
        assert!(explained_variance(1, &[2.0]).is_nan());
    }

    #[test]
    fn resolution_steps_once_per_gap() {
        let mut r = IncrementalResolution::new(&[4, 2, 1], 16, &[1], 2);
        let mut rates = Vec::new();
        for epoch in 0..7 {
            r.step(epoch);
            r.step(epoch);
            rates.push((r.rate(), r.resolution()));
        }
        assert_eq!(
            rates,
            [(4, 4), (4, 4), (2, 8), (2, 8), (1, 16), (1, 16), (1, 16)]
        );
    }

    #[test]
    #[should_panic(expected = "epoch_gap must be positive")]
    fn zero_gap_panics() {
        IncrementalResolution::new(&[2, 1], 16, &[1], 0);
    }

    #[test]
    #[should_panic(expected = "non-separable")]
    fn separable_layer_panics_in_the_gradient_criterion() {
        let model: FNO<4> = cfg(None, vec![2, 3])
            .with_separable(Some(true))
            .init(&Device::default());
        let mut s = IncrementalModes::new(IncrementalAlgorithm::grad(), &[4, 4], &[4, 4]);
        let _ = s.step_fno(model, 0.0);
    }

    #[test]
    #[should_panic(expected = "no Fourier layer 2")]
    fn missing_layer_panics() {
        let model: FNO<4> = cfg(None, vec![2, 3]).init(&Device::default());
        let _ = model.with_layer_modes(2, &[2, 3]);
    }
}
