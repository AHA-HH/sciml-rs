use super::*;
use crate::neural_operators::models::fno::FNO;
use crate::neural_operators::models::fno::FNOConfig;
use crate::neural_operators::optim::gauss_newton::{
    TINY_WEIGHT_PHASE, TINY_WEIGHT_SCALE, deterministic_weights,
};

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
fn step_changes_layer_0_only() {
    let device = Device::default();
    // CM1.9c: a fixed init; some of Flex's random ones made `other` equal `model`
    let model: FNO<4> = deterministic_weights(
        cfg(Some(vec![4, 5]), vec![2, 3]).init(&device),
        TINY_WEIGHT_SCALE,
        TINY_WEIGHT_PHASE,
        &device,
    );
    // 2.0.0's n_modes (4, 4), max (8, 5): stored [4, 3], ours [2, 3]
    let mut schedule = IncrementalModes::new(IncrementalAlgorithm::loss_gap(), &[4, 4], &[8, 5]);
    assert_eq!(schedule.max_modes(), vec![4, 5]);
    let model = schedule.step(model, 1.0);
    let model = schedule.step(model, 1.0);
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
fn step_decides_from_layer_0s_weight() {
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
    let model = by_model.step(model, 0.0);
    let _ = by_model.step(model, 0.0);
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

/// The state round-trips with a gradient round in progress (the accumulator kept),
/// decides as the original afterwards, and broken bytes are errors.
#[test]
fn state_bytes_round_trip() {
    let model: FNO<4> = cfg(Some(vec![4, 5]), vec![2, 3]).init(&Device::default());
    let weights = model.layer(0).corner_weights();
    let algorithm = IncrementalAlgorithm::Grad {
        eps: 2.0,
        buffer: 1,
        max_iter: 2,
    };
    let mut modes = IncrementalModes::new(algorithm, &[4, 4], &[8, 5]);
    modes.update(0.0, &weights);
    let mut resolution = IncrementalResolution::new(&[4, 2, 1], 17, &[1, 2], 3);
    resolution.step(3);
    let state = IncrementalState {
        modes: Some(modes),
        resolution: Some(resolution),
        ..Default::default()
    };
    let bytes = state.to_bytes();
    let back = IncrementalState::from_bytes(&bytes).unwrap();
    assert_eq!(back.to_bytes(), bytes);
    let (mut a, mut b) = (state.modes.unwrap(), back.modes.unwrap());
    a.update(0.0, &weights);
    b.update(0.0, &weights);
    assert_eq!(a.update(0.0, &weights), b.update(0.0, &weights));
    assert_eq!(a.n_modes(), b.n_modes());
    let r = back.resolution.unwrap();
    assert_eq!((r.rate(), r.resolution()), (2, 8));

    let gap = IncrementalState {
        modes: Some(IncrementalModes::new(
            IncrementalAlgorithm::loss_gap(),
            &[4],
            &[8],
        )),
        resolution: None,
        ..Default::default()
    };
    let bytes = gap.to_bytes();
    assert_eq!(
        IncrementalState::from_bytes(&bytes).unwrap().to_bytes(),
        bytes
    );
    assert_eq!(
        IncrementalState::from_bytes(&IncrementalState::default().to_bytes())
            .unwrap()
            .to_bytes(),
        IncrementalState::default().to_bytes()
    );
    let longer = [bytes.as_slice(), b"x"].concat();
    for broken in [&bytes[..bytes.len() - 1], &longer[..], &b"SCIMLCK1"[..]] {
        assert!(IncrementalState::from_bytes(broken).is_err());
    }
}

/// CM1.9b1 (F10): the serde codec keeps a diverged run's state: a NaN in the gradient
/// accumulator round-trips bit for bit, and a NaN previous loss decides as before.
#[test]
fn state_bytes_keep_nans() {
    let algorithm = IncrementalAlgorithm::Grad {
        eps: 2.0,
        buffer: 1,
        max_iter: 2,
    };
    let mut nan = ArrayD::<f32>::zeros(IxDyn(&[1, 2, 3]));
    nan[[0, 1, 2]] = f32::NAN;
    nan[[0, 0, 1]] = -0.0;
    let parts = [nan.clone(), nan];
    let mut grad = IncrementalModes::new(algorithm, &[4], &[8]);
    grad.update_host(0.0, &parts);
    let mut gap = IncrementalModes::new(IncrementalAlgorithm::loss_gap(), &[4], &[8]);
    gap.update_host(f64::NAN, &[]);
    for modes in [grad, gap] {
        let state = IncrementalState {
            modes: Some(modes),
            ..Default::default()
        };
        let bytes = state.to_bytes();
        let back = IncrementalState::from_bytes(&bytes).unwrap();
        assert_eq!(back.to_bytes(), bytes);
        let (mut a, mut b) = (state.modes.unwrap(), back.modes.unwrap());
        for loss in [0.5, 0.5, 0.5] {
            let (ra, rb) = (a.update_host(loss, &parts), b.update_host(loss, &parts));
            assert_eq!(ra.map(f64::to_bits), rb.map(f64::to_bits));
            assert_eq!(a.n_modes(), b.n_modes());
        }
    }
}

/// CM1.9b1 (plan review, finding 1): the loss gap's f64s round-trip bit for bit; serde_json
/// without `float_roundtrip` moves these by an ulp.
#[test]
fn state_bytes_keep_f64s_exact() {
    let (eps, previous) = (0.1 + 0.2, 5.511_637_860_425_724_4e-5);
    let mut gap = IncrementalModes::new(IncrementalAlgorithm::LossGap { eps }, &[4], &[8]);
    gap.update_host(previous, &[]);
    let state = IncrementalState {
        modes: Some(gap),
        ..Default::default()
    };
    let back = IncrementalState::from_bytes(&state.to_bytes()).unwrap();
    let Criterion::LossGap {
        eps: e,
        previous: p,
    } = back.modes.unwrap().criterion
    else {
        panic!("not the loss gap");
    };
    assert_eq!(e.to_bits(), eps.to_bits());
    assert_eq!(p.map(f64::to_bits), Some(previous.to_bits()));
}

/// `kept_points` are the flat indices of the points `regularize` keeps.
#[test]
fn kept_points_are_the_regularized_points() {
    let device = Device::default();
    let index = |n: usize| Tensor::<1, Int>::arange(0..n as i64, &device).float();
    let at = |rate: usize, d: usize| {
        IncrementalResolution::new(&[rate], 0, &(1..=d).collect::<Vec<_>>(), 1)
    };
    let check = |kept: Tensor<1>, spatial: &[usize], rate: usize| {
        let kept: Vec<i64> = kept.into_data().iter::<f32>().map(|v| v as i64).collect();
        assert_eq!(kept, kept_points(spatial, rate), "{spatial:?} at {rate}");
    };
    let t = index(8).reshape([1, 8]);
    check(at(3, 1).regularize(t.clone(), t).0.flatten(0, 1), &[8], 3);
    let t = index(35).reshape([1, 7, 5]);
    check(
        at(2, 2).regularize(t.clone(), t).0.flatten(0, 2),
        &[7, 5],
        2,
    );
    let t = index(60).reshape([1, 4, 3, 5]);
    check(
        at(2, 3).regularize(t.clone(), t).0.flatten(0, 3),
        &[4, 3, 5],
        2,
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
    let _ = s.step(model, 0.0);
}

#[test]
#[should_panic(expected = "no Fourier layer 2")]
fn missing_layer_panics() {
    let model: FNO<4> = cfg(None, vec![2, 3]).init(&Device::default());
    let _ = model.with_layer_modes(2, &[2, 3]);
}

/// `start` checks the mode schedule before training: the maximum against the stored modes,
/// and the gradient criterion against a separable layer 0 (code-quality review r2, N1).
mod start {
    use super::*;
    use crate::neural_operators::training::config::{
        IncrementalConfig, IncrementalModesConfig, TrainingConfig,
    };

    fn start_with(algorithm: IncrementalAlgorithm, max: [usize; 2], separable: bool) {
        let modes = IncrementalModesConfig::new(algorithm, vec![4, 4], max.to_vec());
        let train_cfg = TrainingConfig::new()
            .with_incremental(Some(IncrementalConfig::new().with_modes(Some(modes))));
        // stored [4, 5] in the crate's count (the last axis not halved): 2.0.0's max
        // (8, 5) fits, (10, 5) does not
        let model: FNO<4> = cfg(Some(vec![4, 5]), vec![2, 3])
            .with_separable(Some(separable))
            .init(&Device::default());
        let _ = IncrementalState::start(&train_cfg, model, &[12, 10]);
    }

    #[test]
    fn a_maximum_that_fits_starts() {
        start_with(IncrementalAlgorithm::loss_gap(), [8, 5], false);
    }

    #[test]
    #[should_panic(expected = "exceeds the stored")]
    fn a_maximum_above_the_stored_modes_panics_at_start() {
        start_with(IncrementalAlgorithm::loss_gap(), [10, 5], false);
    }

    #[test]
    #[should_panic(expected = "non-separable")]
    fn the_gradient_criterion_on_a_separable_layer_panics_at_start() {
        start_with(IncrementalAlgorithm::grad(), [8, 5], true);
    }
}

/// CM1.9b3, the author's answer of 2026-12-11: a schedule that can set an odd count below
/// the maximum on a non-last axis is rejected, naming the count; even counts, odd counts
/// at the maximum, the last axis and 1D are not.
#[test]
fn odd_counts_below_the_maximum_are_rejected() {
    let check = |n: &[usize], max: &[usize]| {
        IncrementalModes::new(IncrementalAlgorithm::loss_gap(), n, max).check_representable()
    };
    // 2.0.0's own 2D schedule fixture grows 4 -> 5 under 8
    let err = check(&[4, 4], &[8, 8]).unwrap_err();
    assert!(
        err.contains("odd count 5 below max_n_modes 8 on axis 0"),
        "{err}"
    );
    // the initial count of a leading axis other than the first
    let err = check(&[4, 7, 4], &[4, 8, 8]).unwrap_err();
    assert!(
        err.contains("odd count 7 below max_n_modes 8 on axis 1"),
        "{err}"
    );
    assert!(
        check(&[4, 7], &[5, 8]).is_ok(),
        "one step to an odd maximum"
    );
    assert!(check(&[4, 4], &[4, 9]).is_ok(), "no growth, odd last axis");
    assert!(check(&[7], &[24]).is_ok(), "1D: the last axis only");
}
