//! Gauss–Newton training (Phase 10 T3; design §13.17), of the FNO and, since library
//! CM0.3, of any [`GridOperator`]: [`GridResidual`], the least-squares residual, and
//! [`train_epoch_gn`], one epoch of [`GaussNewton`] steps, the counterpart of
//! [`train_epoch`](crate::neural_operators::training::trainer::train_epoch).

use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Instant;

use burn::{data::dataloader::DataLoader, prelude::*};

use crate::neural_operators::{
    data::{batcher::Batch, transforms::normalizers::FlatDecoder},
    models::operator::GridOperator,
    optim::gauss_newton::{GaussNewton, GnStep, LeastSquares, Solve},
    runs::{DualStepRecord, GnStepRecord},
    training::{
        data_parallel::{Replica, shard},
        step::{batch_metrics, forward_flat},
        trainer::{EpochMeans, accumulate},
    },
};

/// The residual for Gauss–Newton of any [`GridOperator`] (the FNO's, Phase 10; any
/// operator's since library CM0.3), residual (A) of decision G1 (CONVENTIONS §11):
/// per sample rᵢ = (ûᵢ − uᵢ) / (‖uᵢ‖ √B) on the batch's B samples, so that ½‖r‖² =
/// (1/2B) Σᵢ eᵢ², eᵢ = ‖ûᵢ − uᵢ‖ / ‖uᵢ‖ the relative L² the baseline loss sums.
///
/// ûᵢ is the model output decoded with `decoder` (if given) and uᵢ the target in physical
/// units, both flattened as the training loss flattens them; the norms are Euclidean with equal
/// weights over the learning grid, as `LpLoss::new(2, _).rel`. `R` is the model rank and
/// `RM1` the target rank, as for [`Batch`].
pub struct GridResidual<'a, const R: usize, const RM1: usize> {
    decoder: Option<&'a FlatDecoder>,
    /// B, the step's samples, when the residual is taken over chunks of the step's batch;
    /// `None` takes each batch's own size.
    samples: Option<usize>,
    batch: PhantomData<Batch<R, RM1>>,
}

impl<'a, const R: usize, const RM1: usize> GridResidual<'a, R, RM1> {
    /// The residual with `decoder` decoding the model output with the target normaliser,
    /// on the batch's device; `None` for data in physical units.
    pub fn new(decoder: Option<&'a FlatDecoder>) -> Self {
        Self {
            decoder,
            samples: None,
            batch: PhantomData,
        }
    }

    /// The residual of a chunk of a step's batch of `samples` (replication CP4.4a): B in
    /// the weights is the step's, not the chunk's, so the chunks' residuals concatenated are
    /// the whole batch's.
    pub fn with_samples(&self, samples: usize) -> Self {
        Self {
            decoder: self.decoder,
            samples: Some(samples),
            batch: PhantomData,
        }
    }

    /// The per-sample weights wᵢ = 1 / (‖uᵢ‖ √B) of `target` (`[b, n_points]`), as
    /// `[b, 1]`, B the step's samples ([`with_samples`](Self::with_samples)) or else b: the
    /// one place a reweighted residual (G1's arm C) would change.
    fn weights(&self, target: Tensor<2>) -> Tensor<2> {
        let b = self.samples.unwrap_or(target.dims()[0]) as f64;
        target.powf_scalar(2.0).sum_dim(1).sqrt().recip() / b.sqrt()
    }
}

impl<M: GridOperator<R>, const R: usize, const RM1: usize> LeastSquares<M>
    for GridResidual<'_, R, RM1>
{
    type Batch = Batch<R, RM1>;

    /// The weighted residual, `[B · n_points]`, sample-major.
    ///
    /// # Panics
    /// If the model has more than one output channel
    /// ([`flatten_pair`](crate::neural_operators::training::step::flatten_pair)).
    fn residual(&self, model: &M, batch: &Batch<R, RM1>) -> Tensor<1> {
        let (out, target) = forward_flat(
            model,
            batch.inputs.clone(),
            batch.targets.clone(),
            self.decoder,
        );
        let [b, n] = out.dims();
        let w = self.weights(target.clone());
        ((out - target) * w).reshape([b * n])
    }
}

/// One epoch of Gauss–Newton: per batch of `loader`, one [`GaussNewton::step`] on
/// [`GridResidual`], its row passed to `on_step`. The batch's gradient, curvature and ρ
/// all come from that batch (G3), so a larger Gauss–Newton batch is the loader's batch
/// size (`TrainingConfig::batch_size`), with no second batching. With the config's
/// `chunk_size` below a batch's size (replication CP4.4a, D7), that batch is split into
/// chunks of it and the step is [`GaussNewton::step_chunked`]: the same step
/// with one chunk's graph held at a time; the metrics forward goes chunk by chunk too.
///
/// The returned [`EpochMeans`] are those [`train_epoch`](super::trainer::train_epoch)
/// reports, at each batch's incoming parameters: one extra forward per batch
/// (`step::batch_metrics`, without autodiff) measures the baseline loss, and `last_lr` is
/// the damping λ the next step will use (there is no learning rate). `epoch` labels the
/// rows.
///
/// With `replicas` (optimisers CO6.2a: Phase 9 T2's devices after the first, each with its
/// copy of the training split, the same shuffle), each step runs across the devices
/// ([`GaussNewton::step_sharded`]): every device draws the batch from its own loader, takes
/// its rows by [`shard`](super::data_parallel::shard) and splits them into chunks of
/// `chunk_size`, with a [`GridResidual`] of its own (the decoder moved to its device, B the
/// batch's). A batch with fewer samples than devices runs on the devices whose shard holds
/// any. The metrics forward stays on the first device.
///
/// `model` and `loader` are on the autodiff device, and `decoder` too.
///
/// # Panics
/// If the loader, or a replica's, yields no batches, a failed one or fewer than the first;
/// as [`GaussNewton::step`], or [`GaussNewton::step_sharded`] with replicas.
pub fn train_epoch_gn<M: GridOperator<R>, const R: usize, const RM1: usize>(
    mut model: M,
    loader: &Arc<dyn DataLoader<Batch<R, RM1>>>,
    gn: &mut GaussNewton,
    decoder: Option<&FlatDecoder>,
    replicas: &[Replica<R, RM1>],
    epoch: usize,
    on_step: &mut dyn FnMut(&GnStepRecord),
) -> (M, EpochMeans) {
    let residual = GridResidual::<R, RM1>::new(decoder);
    let metric_decoder = decoder.map(FlatDecoder::inner);
    let (mut mse_sum, mut l2_sum, mut n_batches) = (None, None, 0_usize);
    let peer_decoders: Vec<Option<FlatDecoder>> = replicas
        .iter()
        .map(|r| decoder.map(|d| d.to_device(&r.device)))
        .collect();
    let mut peer_batches: Vec<_> = replicas.iter().map(|r| r.train_loader.iter()).collect();

    for batch in loader.iter() {
        let batch = batch.expect("dataset error during training");
        let first = (!replicas.is_empty()).then(|| batch.clone());

        let n = batch.targets.dims()[0];
        let pieces = match gn.config().chunk_size {
            Some(size) if size < n => chunks(&batch, size),
            _ => vec![batch],
        };

        let (l2, mse) = match pieces.as_slice() {
            [whole] => batch_metrics(&model, whole, metric_decoder.as_ref()),
            _ => chunked_metrics(&model, &pieces, n, metric_decoder.as_ref()),
        };
        mse_sum = accumulate(mse_sum, mse);
        l2_sum = accumulate(l2_sum, l2);
        n_batches += 1;

        let start = Instant::now();
        let (next, step) = match first {
            Some(first) => {
                let batches = std::iter::once(first).chain(peer_batches.iter_mut().map(|it| {
                    it.next()
                        .expect("a replica's loader ended before the first device's")
                        .expect("dataset error during training")
                }));
                let decoders =
                    std::iter::once(decoder).chain(peer_decoders.iter().map(Option::as_ref));
                step_across(gn, model, batches, decoders, replicas)
            }
            None => match pieces.as_slice() {
                [whole] => gn.step(model, &residual, whole),
                _ => gn.step_chunked(model, &residual.with_samples(n), &pieces),
            },
        };
        model = next;
        let wall_time_s = start.elapsed().as_secs_f64();
        // an output-space step's extra columns (preconditioning CK1.2b)
        let dual = (gn.config().solve == Some(Solve::Dual)).then(|| DualStepRecord {
            rhs_jvp: gn.config().dual_rhs_jvp(),
            output: gn.output_step(),
        });
        on_step(&GnStepRecord {
            epoch,
            step,
            wall_time_s,
            dual,
        });
    }

    let total = |sum: Option<Tensor<1>>| {
        sum.expect("training loader produced no batches")
            .into_scalar::<f32>()
    };
    (
        model,
        EpochMeans {
            train_mse: total(mse_sum) / n_batches as f32,
            train_l2: total(l2_sum) / loader.num_items() as f32,
            last_lr: gn.lambda(),
        },
    )
}

/// One step of [`train_epoch_gn`] across the devices (optimisers CO6.2a): `batches` and
/// `decoders` per device, the first's then `replicas`' in order, all the same batch of n
/// samples; device d keeps the rows [`shard`] gives it, in chunks of `chunk_size`, with a
/// [`GridResidual`] weighted for the n; devices with an empty shard sit the step out.
fn step_across<'a, M: GridOperator<R>, const R: usize, const RM1: usize>(
    gn: &mut GaussNewton,
    model: M,
    batches: impl Iterator<Item = Batch<R, RM1>>,
    decoders: impl Iterator<Item = Option<&'a FlatDecoder>>,
    replicas: &[Replica<R, RM1>],
) -> (M, GnStep) {
    let count = replicas.len() + 1;
    let (mut problems, mut shards, mut devices) = (Vec::new(), Vec::new(), Vec::new());
    for (d, (batch, decoder)) in batches.zip(decoders).enumerate() {
        let n = batch.targets.dims()[0];
        let rows = shard(n, count, d);
        if rows.is_empty() {
            continue;
        }
        let own = Batch {
            inputs: batch.inputs.narrow(0, rows.start, rows.len()),
            targets: batch.targets.narrow(0, rows.start, rows.len()),
        };
        shards.push(match gn.config().chunk_size {
            Some(size) if size < rows.len() => chunks(&own, size),
            _ => vec![own],
        });
        problems.push(GridResidual::<R, RM1>::new(decoder).with_samples(n));
        if d > 0 {
            devices.push(replicas[d - 1].device.clone());
        }
    }
    gn.step_sharded(model, &problems, &shards, &devices)
}

/// `batch` split along the sample axis into chunks of `size` samples, in order, the last
/// shorter when `size` does not divide the batch (replication CP4.4a).
///
/// # Panics
/// If `size` is 0.
fn chunks<const R: usize, const RM1: usize>(
    batch: &Batch<R, RM1>,
    size: usize,
) -> Vec<Batch<R, RM1>> {
    assert!(size > 0, "chunks: size must be positive");
    let n = batch.targets.dims()[0];
    (0..n)
        .step_by(size)
        .map(|start| {
            let len = size.min(n - start);
            Batch {
                inputs: batch.inputs.clone().narrow(0, start, len),
                targets: batch.targets.clone().narrow(0, start, len),
            }
        })
        .collect()
}

/// [`batch_metrics`] of a batch of `n` samples given as `pieces`: the summed relative L²
/// of every chunk, and the MSE as the chunks' means weighted by their sizes.
fn chunked_metrics<M: GridOperator<R>, const R: usize, const RM1: usize>(
    model: &M,
    pieces: &[Batch<R, RM1>],
    n: usize,
    decoder: Option<&FlatDecoder>,
) -> (Tensor<1>, Tensor<1>) {
    let (mut l2, mut mse) = (None, None);
    for piece in pieces {
        let (l2_c, mse_c) = batch_metrics(model, piece, decoder);
        let weight = piece.targets.dims()[0] as f64 / n as f64;
        l2 = accumulate(l2, l2_c);
        mse = accumulate(mse, mse_c.mul_scalar(weight));
    }
    (
        l2.expect("at least one chunk"),
        mse.expect("at least one chunk"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_operators::{
        data::{
            dataset::OperatorDataset, device_batcher::device_loader,
            transforms::normalizers::UnitGaussianNormalizer,
        },
        losses::data_losses::{LpLoss, Reduction},
        models::fno::FNOConfig,
        optim::gauss_newton::{GaussNewtonConfig, Preconditioner, params},
        training::fixtures::{tiny_dataset, tiny_dataset_2d, tiny_model_cfg},
        training::step::flatten_pair,
    };

    /// ½‖r‖² over `data`'s one batch of 5 is (1/2B) Σᵢ eᵢ², eᵢ the per-sample relative L²
    /// of `LpLoss` with `Reduction::None` on the output decoded with `decoder`, to
    /// round-off; r has `n_points` entries per sample.
    fn assert_half_squared_residual_is_mean_squared_error<const R: usize, const RM1: usize>(
        model: &impl GridOperator<R>,
        data: &OperatorDataset<f64>,
        decoder: Option<&FlatDecoder>,
        n_points: usize,
    ) {
        let device = Device::default().autodiff();
        let batch = device_loader::<R, RM1, _>(data, &device, 5, None)
            .iter()
            .next()
            .expect("one batch")
            .expect("dataset error");

        let r = GridResidual::<R, RM1>::new(decoder).residual(model, &batch);
        assert_eq!(r.dims(), [5 * n_points]);
        let half: f64 = 0.5 * r.inner().powf_scalar(2.0).sum().into_scalar::<f64>();

        let (out, target) = flatten_pair::<R, RM1>(model.forward(batch.inputs), batch.targets);
        let out = match decoder {
            Some(d) => d.decode(out),
            None => out,
        };
        let e = LpLoss::new(2, Reduction::None).rel(out, target);
        let expected = e.inner().powf_scalar(2.0).sum().into_scalar::<f64>() / (2.0 * 5.0);
        assert!(
            (half - expected).abs() <= 1e-5 * expected,
            "{half} != {expected}"
        );
    }

    /// Replication CP4.4a: chunks of 2, 2 and 1 of a batch of 5, each weighted with the
    /// step's 5 samples, concatenated, are the whole batch's residual.
    #[test]
    fn chunked_residual_is_the_whole_batch_residual() {
        let device = Device::default().autodiff();
        let data = tiny_dataset_2d(5);
        let model = FNOConfig::new(vec![2, 2], 1, 1)
            .with_hidden_channels(4)
            .with_n_layers(1)
            .init::<4>(&device);
        let decoder = FlatDecoder::new(&UnitGaussianNormalizer::fit(data.targets()), &device);
        let batch = device_loader::<4, 3, _>(&data, &device, 5, None)
            .iter()
            .next()
            .expect("one batch")
            .expect("dataset error");
        let whole = GridResidual::<4, 3>::new(Some(&decoder)).residual(&model, &batch);
        let pieces = chunks(&batch, 2);
        assert_eq!(pieces.len(), 3);
        let residual = GridResidual::<4, 3>::new(Some(&decoder)).with_samples(5);
        let parts: Vec<Tensor<1>> = pieces
            .iter()
            .map(|c| residual.residual(&model, c))
            .collect();
        let (a, b) = (host(whole.inner()), host(Tensor::cat(parts, 0).inner()));
        assert_eq!(a.len(), b.len());
        let scale = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-6 * scale, "{x} vs {y}");
        }
    }

    /// Replication CP4.4a: an epoch of one batch of 5 in chunks of 2 is the unchunked
    /// epoch, up to f32 summation order: the parameters to 1e-5 of their largest, the step's
    /// record and the epoch's means to 1e-4 relative, ρ to 1e-3, the counts and λ equal.
    #[test]
    fn a_chunked_epoch_equals_the_unchunked_one() {
        let device = Device::default().autodiff();
        let data = tiny_dataset_2d(5);
        let model = FNOConfig::new(vec![2, 2], 1, 1)
            .with_hidden_channels(4)
            .with_n_layers(1)
            .init::<4>(&device);
        let decoder = FlatDecoder::new(&UnitGaussianNormalizer::fit(data.targets()), &device);
        let loader = device_loader::<4, 3, _>(&data, &device, 5, None);
        let run = |chunk_size: Option<usize>| {
            let mut gn = GaussNewton::new(
                GaussNewtonConfig::new()
                    .with_cg_max_iters(5)
                    .with_preconditioner(Preconditioner::HutchinsonDiagonal { probes: 3 })
                    .with_adjoint_check_every(1)
                    .with_chunk_size(chunk_size),
            );
            let mut records = Vec::new();
            let (m, means) = train_epoch_gn(
                model.clone(),
                &loader,
                &mut gn,
                Some(&decoder),
                &[],
                0,
                &mut |r| records.push(r.step.clone()),
            );
            (host(params(&m).to_flat()), means, records)
        };
        let (pa, ma, ra) = run(None);
        let (pb, mb, rb) = run(Some(2));
        let close = |x: f64, y: f64| (x - y).abs() <= 1e-4 * x.abs().max(y.abs()).max(1e-3);
        let scale = pa.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for (x, y) in pa.iter().zip(&pb) {
            assert!((x - y).abs() <= 1e-5 * scale, "{x} vs {y}");
        }
        assert!(close(ma.train_mse.into(), mb.train_mse.into()));
        assert!(close(ma.train_l2.into(), mb.train_l2.into()));
        assert_eq!(ma.last_lr, mb.last_lr);
        assert_eq!((ra.len(), rb.len()), (1, 1));
        let (a, b) = (&ra[0], &rb[0]);
        assert_eq!(
            (
                a.cg_iterations,
                a.cg_stop,
                a.accepted_iteration,
                a.forward_passes,
                a.backward_passes,
                a.accepted
            ),
            (
                b.cg_iterations,
                b.cg_stop,
                b.accepted_iteration,
                b.forward_passes,
                b.backward_passes,
                b.accepted
            )
        );
        for (x, y) in [
            (a.phi_before, b.phi_before),
            (a.phi_after, b.phi_after),
            (a.grad_norm, b.grad_norm),
        ] {
            assert!(close(x, y), "{x} vs {y}");
        }
        // a ratio of differences of nearly equal f32 Φ
        assert!((a.rho - b.rho).abs() <= 1e-3, "ρ {} vs {}", a.rho, b.rho);
        assert_eq!(a.lambda_next, b.lambda_next);
    }

    fn host(t: Tensor<1>) -> Vec<f64> {
        t.into_data().convert::<f64>().try_to_vec::<f64>().unwrap()
    }

    /// Optimisers CO1.2: the identity on a rank-3 (Burgers-shaped) batch, without a
    /// decoder, as Burgers trains in physical units.
    #[test]
    fn half_squared_residual_is_the_mean_squared_relative_error_rank_3() {
        let model = tiny_model_cfg().init::<3>(&Device::default().autodiff());
        assert_half_squared_residual_is_mean_squared_error::<3, 2>(
            &model,
            &tiny_dataset(5),
            None,
            8,
        );
    }

    /// The identity on a rank-4 (Darcy-shaped) batch, with a decoder.
    #[test]
    fn half_squared_residual_is_the_mean_squared_relative_error() {
        let device = Device::default().autodiff();
        let data = tiny_dataset_2d(5);
        let model = FNOConfig::new(vec![2, 2], 1, 1)
            .with_hidden_channels(4)
            .with_n_layers(1)
            .init::<4>(&device);
        let decoder = FlatDecoder::new(&UnitGaussianNormalizer::fit(data.targets()), &device);
        assert_half_squared_residual_is_mean_squared_error::<4, 3>(
            &model,
            &data,
            Some(&decoder),
            16,
        );
    }
}
