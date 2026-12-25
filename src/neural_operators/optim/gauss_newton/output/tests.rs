//! Tests of C1, C4 and the refresh rule (preconditioning CK1.2a), against dense host
//! definitions on a small kernel: B = 2 samples on a 4 × 4 grid, m = 32.

use super::*;
use ndarray::{Array1, Array2};

const SIDE: usize = 4;
const M: usize = 2 * SIDE * SIDE;

fn wave(n: usize, phase: f64) -> Vec<f64> {
    (0..n).map(|i| (i as f64 * 0.37 + phase).sin()).collect()
}

fn like() -> Tensor<1> {
    Tensor::zeros([M], &Device::default())
}

fn host(t: Tensor<1>) -> Array1<f64> {
    Array1::from(t.into_data().convert::<f64>().try_to_vec::<f64>().unwrap())
}

/// K = G Gᵀ, G `[m, 12]`: symmetric positive semidefinite of rank 12.
fn low_rank_kernel() -> Array2<f64> {
    let g = Array2::from_shape_vec((M, 12), wave(M * 12, 0.3)).unwrap();
    g.dot(&g.t())
}

/// K blockwise S diag(d) Sᵀ, the same d on both samples: diagonal in the sine basis.
fn sine_diagonal_kernel(d: &Array1<f64>) -> Array2<f64> {
    let s1 = read(&sine_basis(SIDE, &like()));
    let s = Array2::from_shape_fn((SIDE * SIDE, SIDE * SIDE), |(p, q)| {
        s1[[p / SIDE, q / SIDE]] * s1[[p % SIDE, q % SIDE]]
    });
    let block = s.dot(&Array2::from_diag(d)).dot(&s.t());
    let mut k = Array2::zeros((M, M));
    for b in 0..2 {
        let r = b * SIDE * SIDE..(b + 1) * SIDE * SIDE;
        k.slice_mut(ndarray::s![r.clone(), r]).assign(&block);
    }
    k
}

/// v ↦ K v through the device, as the optimiser's kernel products arrive.
fn kernel(k: &Array2<f64>) -> impl FnMut(&Tensor<1>) -> Tensor<1> + '_ {
    move |v| vector(k.dot(&host(v.clone())).to_vec(), &like())
}

/// (K + cI)⁻¹ r on the host, by K's eigendecomposition.
fn dense_solve(k: &Array2<f64>, c: f64, r: &Array1<f64>) -> Array1<f64> {
    let (w, v) = symmetric_eigen(k.clone());
    let gain = Array1::from_iter(w.iter().map(|x| 1.0 / (x + c)));
    v.dot(&(v.t().dot(r) * gain))
}

fn max_rel(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    let scale = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    (a - b).iter().fold(0.0_f64, |m, x| m.max(x.abs())) / scale
}

/// xᵀM⁻¹y = yᵀM⁻¹x and xᵀM⁻¹x > 0 on random vectors, at three shifts.
fn assert_spd(p: &dyn OutputPreconditioner) {
    for shift in [1e-3, 1.0, 10.0] {
        for k in 0..4 {
            let (x, y) = (wave(M, 0.9 + k as f64), wave(M, 2.3 + 1.7 * k as f64));
            let (xt, yt) = (vector(x.clone(), &like()), vector(y.clone(), &like()));
            let (x, y) = (Array1::from(x), Array1::from(y));
            let mx = host(p.apply(&xt, shift));
            let my = host(p.apply(&yt, shift));
            let (xmy, ymx) = (x.dot(&my), y.dot(&mx));
            assert!(
                (xmy - ymx).abs() <= 1e-5 * xmy.abs().max(ymx.abs()),
                "c = {shift}: {xmy} vs {ymx}"
            );
            assert!(x.dot(&mx) > 0.0, "c = {shift}: xᵀM⁻¹x = {}", x.dot(&mx));
        }
    }
}

#[test]
fn both_preconditioners_are_symmetric_positive_definite() {
    let k = low_rank_kernel();
    assert_spd(&SineDiagonal::build(SIDE, 8, 1, &like(), kernel(&k)));
    assert_spd(&Nystrom::build(5, 1, &like(), kernel(&k)));
    assert_spd(&Nystrom::build(12, 1, &like(), kernel(&k)));
}

/// On a kernel diagonal in the sine basis every probe gives the diagonal, so d̂ is exact and
/// M = K + cI: M⁻¹ is the dense (K + cI)⁻¹.
#[test]
fn c1_is_exact_on_a_kernel_diagonal_in_the_sine_basis() {
    let d = Array1::from_iter((0..SIDE * SIDE).map(|i| 1.0 / (1.0 + i as f64)));
    let k = sine_diagonal_kernel(&d);
    let c1 = SineDiagonal::build(SIDE, 3, 7, &like(), kernel(&k));
    let diagonal = host(c1.diagonal.clone().reshape([SIDE * SIDE]));
    assert!(max_rel(&diagonal, &d) < 1e-5, "{diagonal} vs {d}");
    let r = Array1::from(wave(M, 0.5));
    for c in [1e-2, 1.0] {
        let got = host(c1.apply(&vector(r.to_vec(), &like()), c));
        let want = dense_solve(&k, c, &r);
        assert!(max_rel(&got, &want) < 1e-4, "c = {c}");
    }
}

/// C4 from columns spanning K's range is K itself (C W⁺ Cᵀ = K), so M⁻¹ is the dense
/// (K + cI)⁻¹; from fewer columns K̂ ≼ K (Nyström's residual is positive semidefinite).
#[test]
fn c4_recovers_the_kernel_from_its_range_and_stays_below_it() {
    let k = low_rank_kernel();
    let norm = symmetric_eigen(k.clone()).0.into_iter().fold(0.0, f64::max);
    let approx = |p: &Nystrom| {
        let u = read(&p.basis);
        let w = Array2::from_diag(&host(p.values.clone()));
        u.dot(&w).dot(&u.t())
    };
    for columns in [12, M] {
        let c4 = Nystrom::build(columns, 3, &like(), kernel(&k));
        let error = (&approx(&c4) - &k)
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(error < 1e-4 * norm, "ℓ = {columns}: max |K̂ − K| {error}");
        let r = Array1::from(wave(M, 0.5));
        let got = host(c4.apply(&vector(r.to_vec(), &like()), 0.1));
        assert!(
            max_rel(&got, &dense_solve(&k, 0.1, &r)) < 1e-3,
            "ℓ = {columns}"
        );
    }
    let few = Nystrom::build(5, 3, &like(), kernel(&k));
    let (rest, _) = symmetric_eigen(&k - &approx(&few));
    let lowest = rest.into_iter().fold(f64::INFINITY, f64::min);
    assert!(lowest > -1e-4 * norm, "K − K̂ has eigenvalue {lowest}");
}

/// C4 from fewer columns than K's rank against its dense definition on the same columns:
/// K̂ = C W⁺ Cᵀ (W⁺ by W's eigendecomposition, the same cut) and M⁻¹ = (K̂ + cI)⁻¹.
#[test]
fn c4_equals_its_dense_definition_on_the_same_columns() {
    let k = low_rank_kernel();
    let picks = picked_columns(M, 5, 3);
    let c = k.select(ndarray::Axis(1), &picks);
    let (w, v) = symmetric_eigen(c.select(ndarray::Axis(0), &picks));
    let cut = cut(&w);
    let pinv = Array1::from_iter(w.iter().map(|&x| if x > cut { 1.0 / x } else { 0.0 }));
    let dense = c
        .dot(&v)
        .dot(&Array2::from_diag(&pinv))
        .dot(&v.t())
        .dot(&c.t());
    let c4 = Nystrom::build(5, 3, &like(), kernel(&k));
    let r = Array1::from(wave(M, 0.5));
    for shift in [1e-2, 1.0] {
        let got = host(c4.apply(&vector(r.to_vec(), &like()), shift));
        let want = dense_solve(&dense, shift, &r);
        // f32 columns and basis, amplified by M⁻¹'s 1/c: 3.4e-4 measured at c = 1e-2
        let error = max_rel(&got, &want);
        println!("c = {shift}: C4 against C W⁺ Cᵀ {error:.1e}");
        assert!(error < 1e-3, "c = {shift}: {error}");
    }
}

#[test]
fn the_rule_sets_references_and_triggers_above_its_ratio() {
    let rule = Refresh::D4A;
    let mut state = RefreshState::new(10);
    assert!(!state.due(&rule, 10));
    // the first step in a decade sets its reference and cannot trigger
    state.record(&rule, 2e-2, 20);
    assert!(!state.due(&rule, 11));
    state.record(&rule, 5e-2, 30); // exactly 1.5×: no trigger
    assert!(!state.due(&rule, 12));
    // a new decade: its own reference, even at a far larger count
    state.record(&rule, 5e-3, 200);
    assert!(!state.due(&rule, 13));
    assert_eq!(state.references, [(-2, 20), (-3, 200)]);
    state.record(&rule, 1.1e-2, 31); // above 1.5 × 20
    assert!(state.due(&rule, 14));
    // a rebuild starts afresh
    let fresh = RefreshState::new(14);
    assert!(!fresh.due(&rule, 14) && fresh.references.is_empty());
}

#[test]
fn the_age_cap_and_a_fixed_period_trigger() {
    let rule = Refresh::D4A;
    let state = RefreshState::new(3);
    assert!(!state.due(&rule, 52) && state.due(&rule, 53));
    let every = Refresh::Every { steps: 10 };
    assert!(!state.due(&every, 12) && state.due(&every, 13));
    // a fixed period ignores CG counts
    let mut counted = RefreshState::new(0);
    counted.record(&every, 1.0, 5);
    counted.record(&every, 1.0, 500);
    assert!(!counted.due(&every, 2) && counted.references.is_empty());
}

// --- Preconditioning CK1.5a: C1f, 2 samples of 16 periodic points (m = 32 as above) ---

const POINTS: usize = 16;

/// FᵀF = I at even s (with the alternating mode) and at odd s.
#[test]
fn the_fourier_basis_is_orthonormal() {
    for points in [POINTS, 7] {
        let f = read(&fourier_basis(points, &like()));
        let error = (&f.t().dot(&f) - &Array2::<f64>::eye(points))
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(error < 1e-6, "s = {points}: max |FᵀF − I| {error}");
    }
}

/// K blockwise F diag(d) Fᵀ, the same d on both samples: diagonal in the Fourier basis.
fn fourier_diagonal_kernel(d: &Array1<f64>) -> Array2<f64> {
    let f = read(&fourier_basis(POINTS, &like()));
    let block = f.dot(&Array2::from_diag(d)).dot(&f.t());
    let mut k = Array2::zeros((M, M));
    for b in 0..2 {
        let r = b * POINTS..(b + 1) * POINTS;
        k.slice_mut(ndarray::s![r.clone(), r]).assign(&block);
    }
    k
}

/// On a kernel diagonal in the Fourier basis every probe gives the diagonal, so d̂ is exact and
/// M = K + cI: C1f equals its dense definition, (K + cI)⁻¹.
#[test]
fn c1f_is_exact_on_a_kernel_diagonal_in_the_fourier_basis() {
    let d = Array1::from_iter((0..POINTS).map(|i| 1.0 / (1.0 + i as f64)));
    let k = fourier_diagonal_kernel(&d);
    let c1f = FourierDiagonal::build(POINTS, 3, 7, &like(), kernel(&k));
    let diagonal = host(c1f.diagonal.clone());
    assert!(max_rel(&diagonal, &d) < 1e-5, "{diagonal} vs {d}");
    let r = Array1::from(wave(M, 0.5));
    for c in [1e-2, 1.0] {
        let got = host(c1f.apply(&vector(r.to_vec(), &like()), c));
        let want = dense_solve(&k, c, &r);
        assert!(max_rel(&got, &want) < 1e-4, "c = {c}");
    }
}

#[test]
fn c1f_is_symmetric_positive_definite() {
    assert_spd(&FourierDiagonal::build(
        POINTS,
        8,
        1,
        &like(),
        kernel(&low_rank_kernel()),
    ));
}
