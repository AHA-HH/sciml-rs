//! Library CM1.7c: 2.0.0's incremental schedules on the fixed inputs of
//! `tools/parity/generate_incremental.py` (`incremental_f32`). The modes and the
//! resolution schedule must equal 2.0.0's exactly, the subsampled tensors bit for bit, and
//! the explained-variance ratios within D3.

// Each test binary uses part of the shared harness.
#[allow(dead_code)]
mod parity_common;

use burn::prelude::*;
use ndarray::{ArrayD, Axis};
use parity_common::{D3_F32, Fixture, assert_parity, centred_to_corners};
use sciml_rs::neural_operators::training::incremental::{
    IncrementalAlgorithm, IncrementalModes, IncrementalResolution,
};

const EPOCHS: usize = 12;

fn fixture() -> Fixture {
    Fixture::open("incremental_f32")
}

/// The fixture's `<case>.n_modes` as integers, one row per epoch.
fn n_modes(fx: &mut Fixture, case: &str) -> Vec<Vec<usize>> {
    let a = fx.array(&format!("{case}.n_modes"));
    a.outer_iter()
        .map(|row| row.iter().map(|&v| v as usize).collect())
        .collect()
}

/// The schedule's modes after each epoch of `epoch`.
fn run(
    schedule: &mut IncrementalModes,
    mut epoch: impl FnMut(&mut IncrementalModes, usize),
) -> Vec<Vec<usize>> {
    (0..EPOCHS)
        .map(|e| {
            epoch(schedule, e);
            schedule.n_modes().to_vec()
        })
        .collect()
}

fn loss_gap_case(case: &str, n: &[usize], max: &[usize]) {
    let mut fx = fixture();
    let losses = fx.array(&format!("{case}.loss"));
    let mut schedule = IncrementalModes::new(IncrementalAlgorithm::loss_gap(), n, max);
    // the loss gap reads no weights
    let got = run(&mut schedule, |s, e| {
        s.update::<3>(losses[e], &[]);
    });
    assert_eq!(got, n_modes(&mut fx, case), "{case}");
}

#[test]
fn loss_gap_2d_matches_2_0_0() {
    loss_gap_case("loss_gap_2d", &[4, 4], &[8, 8]);
}

#[test]
fn loss_gap_1d_matches_2_0_0() {
    // 2.0.0 halves the stored count again on every update: the modes shrink
    loss_gap_case("loss_gap_1d", &[16], &[24]);
}

/// Epoch `e`'s centred weight as the crate's `(re, im)` corners.
fn corners<const R: usize>(
    weights: &ArrayD<f64>,
    e: usize,
    device: &Device,
) -> Vec<(Tensor<R>, Tensor<R>)> {
    let w = weights.index_axis(Axis(0), e).to_owned();
    let part = |c: &ArrayD<f64>, k: usize| {
        let p = c.index_axis(Axis(R), k);
        let values: Vec<f32> = p.iter().map(|&v| v as f32).collect();
        Tensor::from_data(TensorData::new(values, p.shape().to_vec()), device)
    };
    centred_to_corners(w, R - 2)
        .iter()
        .map(|c| (part(c, 0), part(c, 1)))
        .collect()
}

/// Runs a gradient case; returns its schedule and ratios.
fn grad_case<const R: usize>(
    case: &str,
    algorithm: IncrementalAlgorithm,
    n: &[usize],
    max: &[usize],
) -> (Vec<Vec<usize>>, Vec<f64>) {
    let device = Device::default();
    let mut fx = fixture();
    let weights = fx.array(&format!("{case}.weight"));
    let mut schedule = IncrementalModes::new(algorithm, n, max);
    let mut ratios = Vec::new();
    // the gradient criterion reads no loss
    let got = run(&mut schedule, |s, e| {
        ratios.extend(s.update(f64::NAN, &corners::<R>(&weights, e, &device)));
    });
    (got, ratios)
}

fn check_grad_case<const R: usize>(
    case: &str,
    algorithm: IncrementalAlgorithm,
    n: &[usize],
    max: &[usize],
) {
    let (got, ratios) = grad_case::<R>(case, algorithm, n, max);
    let mut fx = fixture();
    assert_eq!(got, n_modes(&mut fx, case), "{case}");
    // 2.0.0 computes each decision once per axis, the same value
    let want = fx.array(&format!("{case}.ratio"));
    let want: Vec<f64> = want.iter().step_by(n.len()).copied().collect();
    assert_eq!(ratios.len(), want.len(), "{case}: decisions");
    // D3's measure, max |a − b| / max |b|; a NaN fails it
    assert!(
        ratios.iter().all(|r| r.is_finite()),
        "{case}: ratios {ratios:?}"
    );
    let diff = ratios.iter().zip(&want).map(|(a, b)| (a - b).abs());
    let err = diff.fold(0.0, f64::max) / want.iter().map(|b| b.abs()).fold(0.0, f64::max);
    println!("{case}: ratios {ratios:?}, error {err:.2e}");
    assert!(err <= D3_F32, "{case}: ratio error {err:.2e}");
}

#[test]
fn grad_2d_matches_2_0_0() {
    let algorithm = IncrementalAlgorithm::Grad {
        eps: 0.1,
        buffer: 2,
        max_iter: 2,
    };
    check_grad_case::<4>("grad_2d", algorithm, &[4, 4], &[8, 8]);
}

#[test]
fn grad_1d_matches_2_0_0() {
    // buffer 5 above the modes: compute_explained_variance's negative slice
    let algorithm = IncrementalAlgorithm::Grad {
        eps: 0.9,
        buffer: 5,
        max_iter: 1,
    };
    check_grad_case::<3>("grad_1d", algorithm, &[8], &[12]);
}

/// The control: the fixture tells another ε apart, so the parity above is not vacuous.
#[test]
fn grad_2d_control_with_another_eps_differs() {
    let algorithm = IncrementalAlgorithm::Grad {
        eps: 0.5,
        buffer: 2,
        max_iter: 2,
    };
    let (got, _) = grad_case::<4>("grad_2d", algorithm, &[4, 4], &[8, 8]);
    assert_ne!(got, n_modes(&mut fixture(), "grad_2d"));
}

#[test]
fn resolution_matches_2_0_0() {
    let device = Device::default();
    let mut fx = fixture();
    // channels-first (2, 1, 17, 17) to the crate's channels-last
    let x = fx
        .tensor::<4>("resolution.x", &device)
        .permute([0, 2, 3, 1]);
    let y = fx
        .tensor::<4>("resolution.y", &device)
        .permute([0, 2, 3, 1]);
    let schedule = fx.array("resolution.schedule");
    let mut r = IncrementalResolution::new(&[4, 2, 1], 17, &[1, 2], 3);
    for e in 0..EPOCHS {
        let mut out = None;
        for _ in 0..2 {
            out = Some(r.preprocess(x.clone(), y.clone(), e));
        }
        let (px, py) = out.expect("two batches");
        assert_eq!(
            [r.rate(), r.resolution()],
            [schedule[[e, 0]] as usize, schedule[[e, 1]] as usize],
            "epoch {e}"
        );
        let what = format!("resolution epoch {e}");
        assert_parity(
            px.permute([0, 3, 1, 2]),
            &fx.array(&format!("resolution.x.{e}")),
            0.0,
            &what,
        );
        assert_parity(
            py.permute([0, 3, 1, 2]),
            &fx.array(&format!("resolution.y.{e}")),
            0.0,
            &what,
        );
    }
}
