//! The step schedule and the squared loss.

use super::*;
use crate::neural_operators::training::step::{StepLoss, squared_rel_l2};

/// The step schedule halves the learning rate every `every_epochs` epochs, at the
/// step that opens the epoch: with 3 steps per epoch and `every_epochs` 2, steps 0..15
/// run at lr (0–5), lr/2 (6–11) and lr/4 (12–14), bit for bit.
#[test]
fn step_schedule_halves_at_the_stated_epochs() {
    let lr = 1e-3;
    let cfg = TrainingConfig::new()
        .with_epochs(5)
        .with_batch_size(2)
        .with_learning_rate(lr)
        .with_lr_schedule(Some(LrSchedule::Step { every_epochs: 2 }));
    let mut c = tiny_components(&cfg, 5, &Device::default().autodiff());
    let got: Vec<u64> = (0..15)
        .map(|_| c.scheduler.step().base().to_bits())
        .collect();
    let want: Vec<u64> = (0..15)
        .map(|i| (lr * 0.5_f64.powi(i / 6)).to_bits())
        .collect();
    assert_eq!(got, want);
}

/// The squared loss changes the objective but not the metric: one batch per epoch, so
/// epoch 0's `train_l2` is the initial model's mean relative L² on the training set,
/// as with the default loss; the trained weights differ.
#[test]
fn squared_loss_trains_differently_and_reports_the_unsquared_l2() {
    let cfg = |loss| {
        TrainingConfig::new()
            .with_epochs(3)
            .with_batch_size(4)
            .with_loss(loss)
    };
    let [(squared, sq_metrics), (summed, metrics)] =
        trained_pair(&cfg(Some(TrainLoss::SquaredRelL2)), &cfg(None), 4);
    assert_eq!(
        sq_metrics[0].train_l2.to_bits(),
        metrics[0].train_l2.to_bits()
    );
    assert!(
        weights(&squared) != weights(&summed),
        "the loss changed nothing"
    );
}

/// The step the trainer takes under the squared loss is one optimiser step on
/// `squared_rel_l2`'s gradient, taken by hand from the same model, batch and fresh
/// optimiser: equal weights (bit for bit on flex).
#[test]
fn squared_loss_steps_on_the_squared_objective() {
    let cfg = TrainingConfig::new()
        .with_epochs(1)
        .with_batch_size(4)
        .with_loss(Some(TrainLoss::SquaredRelL2));
    let device = Device::default().autodiff();
    let build = || tiny_components(&cfg, 4, &device);
    let trained = build();
    let mut by_hand = build();
    let model = trained.model.clone();
    let (trained, _) = training_loop(trained, None, &mut |_, _| {}, None, None);

    let batch = by_hand.train_loader.iter().next().unwrap().unwrap();
    let StepLoss { out, target, .. } = forward_loss(&model, batch, None);
    let grads = GradientsParams::from_grads(squared_rel_l2(out, target).backward(), &model);
    let lr = by_hand.scheduler.step();
    let model = by_hand.optim.step(lr, model, grads);
    assert_same_weights(&trained, &model);
}
