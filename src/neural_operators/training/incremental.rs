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
use burn::store::ModuleSnapshot;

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

/// 2.0.0's incremental mode schedule of Fourier layer 0.
#[derive(Clone, Debug)]
pub struct IncrementalModes {
    algorithm: IncrementalAlgorithm,
    /// 2.0.0's stored `n_modes`: the last axis as `k // 2 + 1`.
    n_modes: Vec<usize>,
    /// 2.0.0's `max_n_modes`, as given (the last axis not halved).
    max_n_modes: Vec<usize>,
    previous_loss: Option<f64>,
    /// 2.0.0's `grad_iter`, from 1.
    grad_iter: usize,
    /// The accumulated weight, the corners' real parts then their imaginary ones, in f32
    /// as 2.0.0's complex64; each of `shape`, `[in, out, stored..]`.
    accumulated: Vec<Vec<f32>>,
    shape: Vec<usize>,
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
        Self {
            algorithm,
            n_modes: stored(
                n_modes[..n_modes.len() - 1].to_vec(),
                n_modes[n_modes.len() - 1],
            ),
            max_n_modes: max_n_modes.to_vec(),
            previous_loss: None,
            grad_iter: 1,
            accumulated: Vec::new(),
            shape: Vec::new(),
        }
    }

    /// 2.0.0's stored `n_modes` of layer 0 (the last axis as `k // 2 + 1`).
    pub fn n_modes(&self) -> &[usize] {
        &self.n_modes
    }

    /// Layer 0's modes in the crate's count ([`FNOConfig::modes`]
    /// (crate::neural_operators::models::fno::FNOConfig::modes)), for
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

    /// 2.0.0's `loss_gap(loss)`, once per epoch with the epoch's training loss: one more
    /// mode on the first axis when `|loss − previous| ≤ eps` and the first axis is below
    /// its maximum; then every axis set from the first (the last halved).
    ///
    /// # Panics
    /// If the schedule is not [`IncrementalAlgorithm::LossGap`].
    pub fn loss_gap(&mut self, loss: f64) {
        let IncrementalAlgorithm::LossGap { eps } = self.algorithm else {
            panic!("the schedule is not the loss gap");
        };
        let mut m = self.n_modes[0];
        if let Some(previous) = self.previous_loss
            && (loss - previous).abs() <= eps
            && m < self.max_n_modes[0]
        {
            m += 1;
        }
        self.previous_loss = Some(loss);
        self.set_all(m);
    }

    /// 2.0.0's `grad_explained()`, once per epoch with layer 0's weight: per corner its
    /// real and imaginary parts, row-major `[in, out, stored..]` of `shape`. The first
    /// `max_iter` calls of each round add the weight to the accumulator (in f32, as 2.0.0's
    /// complex64), the next decides and starts a new round. A decision returns the
    /// explained-variance ratio of the strengths `‖acc[:, j]‖_F`, `j < min(out, modes)`,
    /// keeping `modes − buffer` leading entries (Python's negative slice below 0), and adds
    /// a mode when it is below `eps`.
    ///
    /// The strengths are layout-free: each is a sum over the corners and stored modes,
    /// which partition 2.0.0's centred weight (CM1.2's D5; the odd counts' extra row is 0
    /// in a converted weight).
    ///
    /// # Panics
    /// If the schedule is not [`IncrementalAlgorithm::Grad`], the parts do not have
    /// `shape`'s length, `shape` changes between calls, or the weight is separable (`[1,
    /// channels, ..]`; 2.0.0's `weight[:, j]` then indexes a mode axis, which depends on
    /// the layout).
    pub fn grad_explained(
        &mut self,
        shape: &[usize],
        re: &[Vec<f32>],
        im: &[Vec<f32>],
    ) -> Option<f64> {
        let IncrementalAlgorithm::Grad {
            eps,
            buffer,
            max_iter,
        } = self.algorithm
        else {
            panic!("the schedule is not the gradient criterion");
        };
        let len: usize = shape.iter().product();
        assert!(
            re.len() == im.len() && re.iter().chain(im).all(|p| p.len() == len),
            "every corner's parts must have the shape {shape:?}"
        );
        // shortcut: a separable weight is told by its leading 1, so a 1-wide FNO passes too
        assert!(
            shape[0] > 1 || shape[1] == 1,
            "the gradient criterion needs a non-separable spectral weight"
        );
        if self.grad_iter <= max_iter {
            self.grad_iter += 1;
            self.accumulate(shape, re.iter().chain(im));
            return None;
        }
        let m = self.n_modes[0];
        let ratio = explained_variance(m as i64 - buffer as i64, &self.strengths(m));
        self.grad_iter = 1;
        self.accumulated.clear();
        let grown = if ratio < eps && m < self.max_n_modes[0] {
            m + 1
        } else {
            m
        };
        self.set_all(grown);
        Some(ratio)
    }

    /// One epoch of the configured algorithm on `model`'s layer 0, after the epoch's
    /// training with its mean training `loss` (2.0.0's `incremental_update(avg_loss)`):
    /// the model with layer 0's modes set to [`IncrementalModes::modes`].
    ///
    /// # Panics
    /// As [`IncrementalModes::grad_explained`] and [`FNO::with_layer_modes`], e.g. when the
    /// halved last axis exceeds the stored count (2.0.0 then indexes past its weight).
    pub fn step_fno<const R: usize>(&mut self, model: FNO<R>, loss: f64) -> FNO<R> {
        match self.algorithm {
            IncrementalAlgorithm::LossGap { .. } => self.loss_gap(loss),
            IncrementalAlgorithm::Grad { .. } => {
                let (shape, re, im) = layer0_weight(&model);
                self.grad_explained(&shape, &re, &im);
            }
        }
        model.with_layer_modes(0, &self.modes())
    }

    /// 2.0.0's `n_modes = (m,) * d` through its setter.
    fn set_all(&mut self, m: usize) {
        let d = self.n_modes.len();
        self.n_modes = stored(vec![m; d - 1], m);
    }

    /// Adds the parts, the corners' real parts then their imaginary ones, to the
    /// accumulator.
    fn accumulate<'a>(&mut self, shape: &[usize], parts: impl Iterator<Item = &'a Vec<f32>>) {
        if self.accumulated.is_empty() {
            self.accumulated = parts.cloned().collect();
            self.shape = shape.to_vec();
            return;
        }
        assert_eq!(self.shape, shape, "the spectral weight changed shape");
        for (acc, part) in self.accumulated.iter_mut().zip(parts) {
            acc.iter_mut().zip(part).for_each(|(a, p)| *a += p);
        }
    }

    /// `‖acc[:, j]‖_F` for `j < min(out, m)`; all zero before any accumulation.
    fn strengths(&self, m: usize) -> Vec<f64> {
        let out = self.shape.get(1).copied().unwrap_or(0);
        let inner: usize = self.shape.iter().skip(2).product();
        let mut sq = vec![0.0_f64; out];
        for acc in &self.accumulated {
            for (k, &v) in acc.iter().enumerate() {
                sq[(k / inner) % out] += f64::from(v) * f64::from(v);
            }
        }
        sq.into_iter().take(m).map(f64::sqrt).collect()
    }
}

/// Layer 0's spectral weight on the host: its shape and, per corner in order, the real and
/// the imaginary parts (`conv.0.weights_{re,im}.<corner>`).
fn layer0_weight<const R: usize>(model: &FNO<R>) -> (Vec<usize>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut parts: Vec<(String, Vec<usize>, Vec<f32>)> = model
        .collect(None, None, false)
        .into_iter()
        .filter(|t| t.name.starts_with("conv.0.weights_"))
        .map(|t| {
            let bytes = t.to_bytes().expect("a parameter's bytes");
            let data = TensorData::from_bytes(bytes, t.shape.clone(), t.dtype);
            (
                t.name.clone(),
                t.shape.to_vec(),
                data.iter::<f32>().collect(),
            )
        })
        .collect();
    // fewer than ten corners (2^(D-1), D ≤ 4), so the names sort by corner
    parts.sort_by(|a, b| a.0.cmp(&b.0));
    let shape = parts[0].1.clone();
    let (im, re): (Vec<_>, Vec<_>) = parts.into_iter().partition(|p| p.0.contains("weights_im"));
    let values = |v: Vec<(String, Vec<usize>, Vec<f32>)>| v.into_iter().map(|p| p.2).collect();
    (shape, values(re), values(im))
}

/// 2.0.0's setter: the leading axes as given, the last as `last // 2 + 1`.
fn stored(mut leading: Vec<usize>, last: usize) -> Vec<usize> {
    leading.push(last / 2 + 1);
    leading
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
        (self.dataset_resolution as f64 / self.rate() as f64) as usize
    }

    /// 2.0.0's `regularize_input_res`: indices `0, rate, 2·rate, …` along each axis.
    ///
    /// # Panics
    /// If an axis is not below the tensors' ranks.
    pub fn regularize<const RX: usize, const RY: usize>(
        &self,
        mut x: Tensor<RX>,
        mut y: Tensor<RY>,
    ) -> (Tensor<RX>, Tensor<RY>) {
        let keep = |n: usize, device: &Device| {
            Tensor::<1, Int>::arange_step(0..n as i64, self.rate(), device)
        };
        for &axis in &self.axes {
            x = x.clone().select(axis, keep(x.dims()[axis], &x.device()));
            y = y.clone().select(axis, keep(y.dims()[axis], &y.device()));
        }
        (x, y)
    }

    /// 2.0.0's `preprocess` of one training batch at `epoch`: [`step`](Self::step), then
    /// [`regularize`](Self::regularize). Evaluation batches are not subsampled.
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
    fn layer0_weight_reads_every_corner_of_layer_0() {
        let model: FNO<4> = cfg(Some(vec![4, 5]), vec![2, 3]).init(&Device::default());
        let (shape, re, im) = layer0_weight(&model);
        // [in, out, stored..], 2^(D-1) = 2 corners
        assert_eq!(shape, [3, 3, 4, 5]);
        assert_eq!((re.len(), im.len()), (2, 2));
        assert!(re.iter().chain(&im).all(|p| p.len() == 3 * 3 * 4 * 5));
        assert!(re[0] != re[1] && re[0] != im[0]);
        // step_fno decides from them as grad_explained does
        let algorithm = IncrementalAlgorithm::Grad {
            eps: 2.0,
            buffer: 1,
            max_iter: 1,
        };
        let mut by_model = IncrementalModes::new(algorithm.clone(), &[4, 4], &[8, 5]);
        let mut by_hand = IncrementalModes::new(algorithm, &[4, 4], &[8, 5]);
        let model = by_model.step_fno(model, 0.0);
        let _ = by_model.step_fno(model, 0.0);
        by_hand.grad_explained(&shape, &re, &im);
        let ratio = by_hand.grad_explained(&shape, &re, &im);
        assert!(ratio.is_some_and(f64::is_finite));
        assert_eq!(by_model.n_modes(), by_hand.n_modes());
        assert_eq!(by_model.n_modes(), &[5, 3]);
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
    fn separable_weight_panics() {
        let w = vec![0.0; 12];
        let mut s = IncrementalModes::new(IncrementalAlgorithm::grad(), &[4, 4], &[4, 4]);
        s.grad_explained(&[1, 3, 2, 2], &[w.clone()], &[w]);
    }

    #[test]
    #[should_panic(expected = "no Fourier layer 2")]
    fn missing_layer_panics() {
        let model: FNO<4> = cfg(None, vec![2, 3]).init(&Device::default());
        let _ = model.with_layer_modes(2, &[2, 3]);
    }
}
