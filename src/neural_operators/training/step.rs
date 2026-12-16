//! The loss step shared by training, evaluation and the `Learner`: flatten the model output
//! and target, decode the output if a decoder is given, take the summed relative L²
//! (CONVENTIONS §11);
//! and [`evaluate`], the per-sample mean of that loss over a loader.

use burn::{data::dataloader::DataLoader, prelude::*};
use std::sync::Arc;

use crate::neural_operators::{
    data::{batcher::Batch, transforms::normalizers::FlatDecoder},
    losses::data_losses::{LpLoss, Reduction},
    models::operator::GridOperator,
    training::config::TrainLoss,
};

/// Collapse model output (rank `IR`, trailing channel axis) and target
/// (rank `RM1 = R - 1`) to the rank-2 pair `LpLoss` requires.
///
/// For `R = 3`: `[b, s, 1]` and `[b, s]` both become `[b, s]`.
///
/// `RM1` must be `R - 1`:
///
/// ```
/// use burn::{Tensor, tensor::Device};
/// use sciml_rs::neural_operators::training::step::flatten_pair;
///
/// let device = Device::default();
/// let out = Tensor::<3>::zeros([2, 4, 1], &device);
/// let target = Tensor::<2>::zeros([2, 4], &device);
/// let (o, t) = flatten_pair::<3, 2>(out, target);
/// assert_eq!((o.dims(), t.dims()), ([2, 4], [2, 4]));
/// ```
///
/// Any other pairing is rejected at compile time:
///
/// ```compile_fail,E0080
/// use burn::{Tensor, tensor::Device};
/// use sciml_rs::neural_operators::training::step::flatten_pair;
///
/// let device = Device::default();
/// let out = Tensor::<3>::zeros([2, 4, 1], &device);
/// let target = Tensor::<3>::zeros([2, 4, 1], &device);
/// let _ = flatten_pair::<3, 3>(out, target);
/// ```
///
/// # Panics
///
/// If the output has more than one channel: training supports scalar-output operators
/// only, although [`FNOConfig::init`](crate::neural_operators::models::fno::FNOConfig::init)
/// builds any `out_channels`.
pub fn flatten_pair<const R: usize, const RM1: usize>(
    out: Tensor<R>,
    target: Tensor<RM1>,
) -> (Tensor<2>, Tensor<2>) {
    const {
        assert!(
            RM1 + 1 == R,
            "target rank must be output rank minus one (no channel axis)"
        )
    };
    assert_eq!(
        out.dims()[R - 1],
        1,
        "flatten_pair requires out_channels == 1"
    );

    let dims = target.dims(); // [b, ...spatial]
    let b = dims[0];
    let n_points: usize = dims[1..].iter().product();
    (out.reshape([b, n_points]), target.reshape([b, n_points]))
}

/// One batch through [`forward_loss`]: the loss and the tensors it was computed from.
pub(crate) struct StepLoss {
    /// Relative L2 of each sample, `[b]`: the one definition both losses reduce
    /// ([`TrainLoss::objective`], optimisers CO1.8).
    pub rel: Tensor<1>,
    /// Relative L2 summed over the batch, `[1]`.
    pub l2_sum: Tensor<1>,
    /// Model output, decoded if a decoder was given, `[b, n_points]`.
    pub out: Tensor<2>,
    /// Target in physical units, `[b, n_points]`.
    pub target: Tensor<2>,
}

/// One forward pass and its loss: the step shared by
/// [`train_epoch`](crate::neural_operators::training::trainer::train_epoch), [`evaluate`]
/// and the Burgers `Learner` ([`learner`](crate::neural_operators::training::learner)), so
/// the loss is defined once.
///
/// Runs `model` on `batch.inputs` (`[b, ...spatial, data_channels]`), collapses output
/// and `batch.targets` (`[b, ...spatial]`) with [`flatten_pair`], decodes the output with
/// `decoder` if given (targets are physical, CONVENTIONS §10), then takes the loss
/// (`LpLoss::new(2, Reduction::Sum)`). The output is cast to the targets' dtype first, so a
/// half forward (mixed precision) has its loss in f32.
///
/// # Panics
///
/// If the output has more than one channel ([`flatten_pair`]).
pub(crate) fn forward_loss<const R: usize, const RM1: usize>(
    model: &impl GridOperator<R>,
    batch: Batch<R, RM1>,
    decoder: Option<&FlatDecoder>,
) -> StepLoss {
    let (out, target) = forward_flat(model, batch.inputs, batch.targets, decoder);
    let rel = LpLoss::new(2, Reduction::None).rel(out.clone(), target.clone());
    // what Reduction::Sum applies, so the summed loss is LpLoss(2, Sum)'s bit for bit
    let l2_sum = rel.clone().sum();
    StepLoss {
        rel,
        l2_sum,
        out,
        target,
    }
}

/// `model`'s output on `inputs` and `targets`, both `[b, n_points]`: the output cast to the
/// targets' dtype, the pair collapsed by [`flatten_pair`], and the output decoded with
/// `decoder` if given (targets are physical, CONVENTIONS §10). The one forward of the Adam
/// path's [`forward_loss`] and the Gauss–Newton residual.
///
/// # Panics
///
/// If the output has more than one channel ([`flatten_pair`]).
pub(crate) fn forward_flat<const R: usize, const RM1: usize>(
    model: &impl GridOperator<R>,
    inputs: Tensor<R>,
    targets: Tensor<RM1>,
    decoder: Option<&FlatDecoder>,
) -> (Tensor<2>, Tensor<2>) {
    // In the targets' dtype: an f16 forward (mixed precision, library CM1.7h) has its loss
    // in f32; on an f32 forward the cast is to its own dtype, a no-op.
    let out = model.forward(inputs).cast(targets.dtype());
    let (out, target) = flatten_pair::<R, RM1>(out, targets);
    let out = match decoder {
        Some(d) => d.decode(out),
        None => out,
    };
    (out, target)
}

/// The metrics [`train_epoch`](crate::neural_operators::training::trainer::train_epoch)
/// reports, for `batch` at `model`'s parameters, without autodiff: the measurement both
/// second-order epochs (Gauss–Newton's per batch, L-BFGS's per epoch) spend one forward on
/// (optimisers CO2.5), counted in a run's passes by
/// [`StepFilePasses::with_metrics_forwards`](crate::neural_operators::runs::StepFilePasses::with_metrics_forwards).
/// Returns the batch's summed relative L² and its mean squared error, each `[1]`.
///
/// `model` and `batch` are on the autodiff device; `decoder` is on the inner one
/// ([`FlatDecoder::inner`]).
///
/// # Panics
///
/// If the output has more than one channel ([`flatten_pair`]).
pub(crate) fn batch_metrics<const R: usize, const RM1: usize>(
    model: &impl GridOperator<R>,
    batch: &Batch<R, RM1>,
    decoder: Option<&FlatDecoder>,
) -> (Tensor<1>, Tensor<1>) {
    let plain = Batch {
        inputs: batch.inputs.clone().inner(),
        targets: batch.targets.clone().inner(),
    };
    let StepLoss {
        l2_sum,
        out,
        target,
        ..
    } = forward_loss(&model.valid(), plain, decoder);
    (l2_sum, (out - target).powf_scalar(2.0).mean())
}

/// Mean relative L² per sample of `model` over every batch of `loader`: the test loss
/// that training reports as `test_l2` (`LpLoss::new(2, Sum)` summed over the
/// batches, divided by the loader's sample count).
///
/// - `loader` yields [`Batch`]es with inputs `[B, *spatial, C]` and targets `[B, *spatial]`,
///   e.g. from `device_loader` on a plain (non-autodiff) device.
/// - `decoder` decodes the output with the target normaliser, on the loader's device;
///   `None` for data without one (Burgers).
///
/// # Panics
/// If `loader` yields no batches.
pub fn evaluate<const R: usize, const RM1: usize>(
    model: &impl GridOperator<R>,
    loader: &Arc<dyn DataLoader<Batch<R, RM1>>>,
    decoder: Option<&FlatDecoder>,
) -> f32 {
    let l2_sum = loader
        .iter()
        .map(|batch| {
            forward_loss(
                model,
                batch.expect("dataset error during evaluation"),
                decoder,
            )
            .l2_sum
        })
        .reduce(|sum, l2| sum + l2)
        .expect("evaluation loader produced no batches");
    l2_sum.into_scalar::<f32>() / loader.num_items() as f32
}

impl TrainLoss {
    /// The scalar the Adam path back-propagates for `step` (optimisers CO1.8): the summed
    /// relative L² for [`RelL2`](Self::RelL2), the batch mean of each sample's squared
    /// relative L² for [`SquaredRelL2`](Self::SquaredRelL2) (PETScML's eq. 6). Returns `[1]`.
    pub(crate) fn objective(&self, step: &StepLoss) -> Tensor<1> {
        match self {
            TrainLoss::RelL2 => step.l2_sum.clone(),
            TrainLoss::SquaredRelL2 => step.rel.clone().powf_scalar(2.0).mean(),
        }
    }
}

/// The batch mean of the squared relative L² of `out` against `target` (both
/// `[b, n_points]`): PETScML's eq. 6, recomputed from the tensors, the independent oracle of
/// [`TrainLoss::SquaredRelL2`]'s objective (optimisers CO1.1; test-only since CO1.8).
/// Returns `[1]`.
#[cfg(test)]
pub(crate) fn squared_rel_l2(out: Tensor<2>, target: Tensor<2>) -> Tensor<1> {
    LpLoss::new(2, Reduction::None)
        .rel(out, target)
        .powf_scalar(2.0)
        .mean()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_operators::{
        data::{
            dataset::OperatorDataset, device_batcher::device_loader,
            transforms::normalizers::UnitGaussianNormalizer,
        },
        models::fno::{FNO, FNOConfig},
        training::fixtures::{tiny_dataset, tiny_dataset_2d, tiny_model_cfg},
    };

    #[test]
    fn flatten_pair_collapses_to_rank_two() {
        let device = Device::default();
        let out = Tensor::<4>::zeros([2, 5, 6, 1], &device);
        let target = Tensor::<3>::zeros([2, 5, 6], &device);
        let (o, t) = flatten_pair::<4, 3>(out, target);
        assert_eq!(o.dims(), [2, 30]);
        assert_eq!(t.dims(), [2, 30]);
    }

    /// `forward_loss` against a hand-written oracle: forward, `flatten_pair`, the decoder,
    /// then `LpLoss::new(2, Sum).rel`, bit for bit. The decoder scales and shifts
    /// the prediction only, so a loss taken before decoding, a decoded target, or tensors
    /// returned without decoding fail.
    fn assert_forward_loss_matches_oracle<const R: usize, const RM1: usize>(
        model: &FNO<R>,
        data: &OperatorDataset<f64>,
        device: &Device,
    ) {
        let batch = device_loader::<R, RM1, _>(data, device, data.len(), None)
            .iter()
            .next()
            .expect("one batch")
            .expect("dataset error");

        let (o, t) =
            flatten_pair::<R, RM1>(model.forward(batch.inputs.clone()), batch.targets.clone());
        let decoder = FlatDecoder::new(&UnitGaussianNormalizer::fit(data.targets()), device);
        let o = decoder.decode(o);
        let expected = LpLoss::new(2, Reduction::Sum).rel(o.clone(), t.clone());
        let expected_rel = LpLoss::new(2, Reduction::None).rel(o.clone(), t.clone());

        let step = forward_loss(model, batch, Some(&decoder));

        assert_eq!(step.rel.clone().into_data(), expected_rel.into_data());

        assert_eq!(step.l2_sum.dims(), [1]);
        assert_eq!(
            step.l2_sum.into_scalar::<f32>().to_bits(),
            expected.into_scalar::<f32>().to_bits()
        );
        assert_eq!(step.out.into_data(), o.into_data());
        assert_eq!(step.target.into_data(), t.into_data());
    }

    #[test]
    fn forward_loss_is_flatten_pair_then_summed_relative_l2() {
        let device = Device::default();

        let model_1d = tiny_model_cfg().init::<3>(&device);
        assert_forward_loss_matches_oracle::<3, 2>(&model_1d, &tiny_dataset(3), &device);

        let model_2d = FNOConfig::new(vec![2, 2], 1, 1)
            .with_hidden_channels(4)
            .with_n_layers(1)
            .init::<4>(&device);
        assert_forward_loss_matches_oracle::<4, 3>(&model_2d, &tiny_dataset_2d(3), &device);
    }

    #[test]
    #[should_panic(expected = "out_channels == 1")]
    fn flatten_pair_rejects_multichannel_output() {
        let device = Device::default();
        let out = Tensor::<3>::zeros([2, 5, 2], &device);
        let target = Tensor::<2>::zeros([2, 5], &device);
        let _ = flatten_pair::<3, 2>(out, target);
    }

    // --- Phase 4s T13: evaluate is the per-sample mean of the summed loss ---

    #[test]
    fn evaluate_is_the_per_sample_mean_of_the_summed_loss() {
        let device = Device::default();
        let model: FNO<3> = tiny_model_cfg().init::<3>(&device);
        let n_test = 5;
        let data = tiny_dataset(n_test);
        // batches of 2 (the last holds one sample) against the whole split in one batch
        let batched = device_loader::<3, 2, _>(&data, &device, 2, None);
        let whole = device_loader::<3, 2, _>(&data, &device, n_test, None)
            .iter()
            .next()
            .expect("one batch")
            .expect("dataset error");
        let sum = forward_loss(&model, whole, None)
            .l2_sum
            .into_scalar::<f32>();
        let mean = evaluate(&model, &batched, None);
        assert!(
            (mean - sum / n_test as f32).abs() <= 1e-6 * mean.abs(),
            "{mean} != {sum} / {n_test}"
        );
    }

    /// Each loss's objective, bit for bit against its own path: the summed L² for
    /// `RelL2`, and for `SquaredRelL2` [`squared_rel_l2`] recomputed from the tensors
    /// (optimisers CO1.8: the shared per-sample `rel` changes no bit).
    #[test]
    fn train_loss_objective_is_each_loss_bit_for_bit() {
        let device = Device::default();
        let model: FNO<3> = tiny_model_cfg().init::<3>(&device);
        let data = tiny_dataset(3);
        let batch = device_loader::<3, 2, _>(&data, &device, 3, None)
            .iter()
            .next()
            .expect("one batch")
            .expect("dataset error");
        let step = forward_loss(&model, batch, None);
        let bits = |t: Tensor<1>| t.into_scalar::<f32>().to_bits();
        assert_eq!(
            bits(TrainLoss::RelL2.objective(&step)),
            bits(step.l2_sum.clone())
        );
        assert_eq!(
            bits(TrainLoss::SquaredRelL2.objective(&step)),
            bits(squared_rel_l2(step.out.clone(), step.target.clone()))
        );
    }

    /// Rows with relative errors 1/√2 and 1: the mean of the squares is 0.75.
    #[test]
    fn squared_rel_l2_is_the_mean_of_the_squared_errors() {
        let device = Device::default();
        let out = Tensor::<2>::from_data([[1.0, 0.0], [0.0, 0.0]], &device);
        let target = Tensor::<2>::from_data([[1.0, 1.0], [2.0, 0.0]], &device);
        let got = squared_rel_l2(out, target).into_scalar::<f32>();
        assert!((got - 0.75).abs() < 1e-6, "{got}");
    }
}
