//! Library CM1.7h: mixed-precision training in `training_loop`.

use super::*;
use crate::neural_operators::data::dataset::OperatorDataset;
use crate::neural_operators::models::operator::Operator;
use crate::neural_operators::training::mixed_precision::{
    MixedPrecisionConfig, half_forward_model, unscale,
};
use burn::module::{ModuleVisitor, Param};
use burn::tensor::{DType, Distribution};

/// `n` smooth samples on a 16 × 16 grid: inputs `[n, 16, 16, 1]`, targets `[n, 16, 16]`
/// (a nonlinear map of the input, nonzero, so the relative L² is defined).
fn smooth_dataset_2d(n: usize, offset: usize) -> OperatorDataset<f64> {
    let field = |s: usize, i: usize, j: usize| {
        let (k, x, y) = ((s + offset) as f64, i as f64 / 16.0, j as f64 / 16.0);
        (std::f64::consts::TAU * (x + 0.3 * k)).sin()
            * (std::f64::consts::TAU * (y - 0.2 * k)).cos()
    };
    let inputs = ndarray::ArrayD::from_shape_fn(ndarray::IxDyn(&[n, 16, 16, 1]), |i| {
        field(i[0], i[1], i[2])
    });
    let targets = ndarray::ArrayD::from_shape_fn(ndarray::IxDyn(&[n, 16, 16]), |i| {
        1.5 + field(i[0], i[1], i[2]).powi(2) + 0.5 * field(i[0], i[2], i[1])
    });
    OperatorDataset::new(inputs, targets)
}

fn model_cfg() -> FNOConfig {
    FNOConfig::new(vec![4, 4], 1, 1)
        .with_hidden_channels(8)
        .with_n_layers(2)
}

fn train_cfg(mixed: Option<MixedPrecisionConfig>) -> TrainingConfig {
    TrainingConfig::new()
        .with_epochs(EPOCHS)
        .with_batch_size(4)
        .with_test_batch_size(4)
        .with_learning_rate(5e-3)
        .with_seed(7)
        .with_mixed_precision(mixed)
}

const EPOCHS: usize = 10;

/// Every arm from the same initial model, on the same data.
fn train_arms(arms: &[TrainingConfig]) -> Vec<(FNO<4>, Vec<EpochMetrics>)> {
    let device = Device::default().autodiff();
    let build = |cfg: &TrainingConfig| {
        build_components::<FNO<4>, 4, 3, _>(
            &model_cfg(),
            cfg,
            smooth_dataset_2d(16, 0),
            smooth_dataset_2d(8, 100),
            &device,
        )
    };
    // CM1.9c: a fixed init, not Flex's process-wide RNG (the gap depends on it)
    let first = deterministic_weights(
        build(&arms[0]).model,
        TINY_WEIGHT_SCALE,
        TINY_WEIGHT_PHASE,
        &device,
    );
    arms.iter()
        .map(|cfg| {
            let mut c = build(cfg);
            c.model = first.clone();
            training_loop(c, None, &mut |_, _| {}, None, None)
        })
        .collect()
}

/// The largest relative gap between two runs' train and test L² over the epochs.
fn max_rel_gap(a: &[EpochMetrics], e: &[EpochMetrics]) -> f32 {
    a.iter()
        .zip(e)
        .flat_map(|(a, e)| {
            [
                (a.train_l2 - e.train_l2).abs() / e.train_l2,
                (a.test_l2 - e.test_l2).abs() / e.test_l2,
            ]
        })
        .fold(0.0, f32::max)
}

/// Each parameter's dtype.
struct Dtypes(Vec<DType>);

impl ModuleVisitor for Dtypes {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.0.push(param.val().dtype());
    }
}

fn dtypes<M: Module>(model: &M) -> Vec<DType> {
    let mut v = Dtypes(Vec::new());
    model.visit(&mut v);
    v.0
}

/// A mixed run, without a loss scale and with 2^10, trains: its losses fall, differ from
/// f32's (the option reaches the forward) and stay within a tolerance of f32's (the worst
/// epoch's relative gap in train or test L², measured on Flex at CM1.9c's fixed init,
/// 2026-12-09: 5.6e-3 without a scale, 5.2e-3 with 2^10; on CI's Linux 6.07e-3 with 2^10);
/// the master weights stay f32.
#[test]
fn mixed_losses_track_f32() {
    let arms = [
        train_cfg(None),
        train_cfg(Some(MixedPrecisionConfig::new())),
        train_cfg(Some(
            MixedPrecisionConfig::new().with_loss_scale(Some(1024.0)),
        )),
    ];
    let runs = train_arms(&arms);
    let f32_metrics = &runs[0].1;
    let first = f32_metrics[0].train_l2;
    let last = f32_metrics[EPOCHS - 1].train_l2;
    println!("f32: train L² {first:.4e} → {last:.4e}");
    for (name, (model, metrics)) in ["mixed", "mixed, 2^10"].iter().zip(&runs[1..]) {
        let gap = max_rel_gap(metrics, f32_metrics);
        println!(
            "{name}: train L² {:.4e} → {:.4e}, worst gap to f32 {gap:.2e}",
            metrics[0].train_l2,
            metrics[EPOCHS - 1].train_l2
        );
        assert!(gap > 0.0, "{name}: the option changed nothing");
        assert!(gap <= MIXED_TOLERANCE, "{name}: {gap:.2e} from f32");
        assert!(
            metrics[EPOCHS - 1].train_l2 < 0.5 * metrics[0].train_l2,
            "{name}: did not train"
        );
        assert!(
            dtypes(model).iter().all(|&d| d == DType::F32),
            "{name}: master weights not f32"
        );
    }
}

/// The bound of [`mixed_losses_track_f32`], set by CM1.7h at about 3× the worst gap of a
/// random init (1.9e-3); random inits reached 8.0e-3 on CI (CM1.9c). At the fixed init the gap
/// is deterministic per platform: 5.6e-3 on the Mac, 6.07e-3 on CI's Linux runners (the 2^10
/// arm, CI run of #259, 2026-12-09), so the bound is 7e-3.
const MIXED_TOLERANCE: f32 = 7e-3;

/// The half copy's trainable parameters are f16 and a backward through it gives every
/// master parameter a finite f32 gradient (none lost: the spike's finding 4 at this size).
#[test]
fn half_forward_reaches_every_master_weight() {
    let device = Device::default().autodiff();
    let model = FNO::<4>::init(&model_cfg(), &device);
    let half = half_forward_model(&model);
    assert!(dtypes(&half).iter().all(|&d| d == DType::F16));
    let x = Tensor::<4>::random([2, 16, 16, 1], Distribution::Normal(0.0, 1.0), &device);
    let out = half.forward(x.cast(DType::F16));
    assert_eq!(out.dtype(), DType::F16);
    let loss = out
        .cast(DType::F32)
        .powf_scalar(2.0)
        .mean()
        .mul_scalar(1024.0);
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    struct Check<'a>(&'a GradientsParams, usize);
    impl ModuleVisitor for Check<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let g = self
                .0
                .get::<D>(param.id)
                .unwrap_or_else(|| panic!("parameter {}: no gradient", self.1));
            assert_eq!(g.dtype(), DType::F32, "parameter {}", self.1);
            let v = g.into_data().try_to_vec::<f32>().unwrap();
            assert!(v.iter().all(|g| g.is_finite()), "parameter {}", self.1);
            assert!(
                v.iter().any(|&g| g != 0.0),
                "parameter {}: all zero",
                self.1
            );
            self.1 += 1;
        }
    }
    model.visit(&mut Check(&grads, 0));
}

/// `unscale` of the gradients of 2^10 × a loss is the loss's gradients, bit for bit in f32
/// (a power of two scales exactly).
#[test]
fn unscale_undoes_a_power_of_two_scale() {
    let device = Device::default().autodiff();
    let model = FNO::<4>::init(&model_cfg(), &device);
    let x = Tensor::<4>::random([2, 16, 16, 1], Distribution::Normal(0.0, 1.0), &device);
    let loss = || model.forward(x.clone()).powf_scalar(2.0).mean();
    let plain = GradientsParams::from_grads(loss().backward(), &model);
    let scaled = unscale(
        GradientsParams::from_grads(loss().mul_scalar(1024.0).backward(), &model),
        &model,
        1024.0,
    );
    struct Same<'a>(&'a GradientsParams, &'a GradientsParams);
    impl ModuleVisitor for Same<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let bits = |g: &GradientsParams| {
                g.get::<D>(param.id)
                    .unwrap()
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(self.0), bits(self.1));
        }
    }
    model.visit(&mut Same(&plain, &scaled));
}

/// Mixed precision is the plain optimiser path's: Gauss–Newton is rejected.
#[test]
#[should_panic(expected = "mixed precision trains on the plain optimiser path")]
fn mixed_precision_rejects_gauss_newton() {
    let cfg = TrainingConfig::new()
        .with_epochs(1)
        .with_optimizer(Some(OptimizerConfig::GaussNewton(
            crate::neural_operators::optim::gauss_newton::GaussNewtonConfig::new(),
        )))
        .with_mixed_precision(Some(MixedPrecisionConfig::new()));
    let c = tiny_components(&cfg, 4, &Device::default().autodiff());
    training_loop(c, None, &mut |_, _| {}, None, None);
}

/// Batch norm's running statistics are buffers, which the f16 copy cannot cast (the master
/// model shares them): rejected with a message, not a dtype mismatch inside the backend.
#[test]
#[should_panic(expected = "batch norm's running statistics")]
fn mixed_precision_rejects_batch_norm() {
    let mut cfg = model_cfg();
    cfg.norm = Some(crate::neural_operators::layers::norm::NormKind::Batch);
    half_forward_model(&FNO::<4>::init(&cfg, &Device::default().autodiff()));
}

/// The trainer rejects it before its first epoch, not at its first batch.
#[test]
#[should_panic(expected = "batch norm's running statistics")]
fn training_rejects_batch_norm_up_front() {
    let mut model = model_cfg();
    model.norm = Some(crate::neural_operators::layers::norm::NormKind::Batch);
    let cfg = train_cfg(Some(MixedPrecisionConfig::new())).with_epochs(1);
    let c = build_components::<FNO<4>, 4, 3, _>(
        &model,
        &cfg,
        smooth_dataset_2d(4, 0),
        smooth_dataset_2d(4, 100),
        &Device::default().autodiff(),
    );
    training_loop(c, None, &mut |_, _| {}, None, None);
}
