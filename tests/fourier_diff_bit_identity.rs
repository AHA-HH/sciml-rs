//! `FourierDiff`'s outputs, bit for bit (library CM2.4c, which moved its 1D paths onto one
//! kernel).
//!
//! Each case writes its results as raw f32 bytes to
//! `target/bit-identity/fourier_diff_<case>.bin`. The file uses only names on `main` since
//! CM2.4b, so `/verify` runs it on a `main` worktree and on the branch and `cmp`s the dumps:
//! the trusted path is `main`'s code. Here the test only checks that every case runs and is
//! deterministic within the process (Flex's bits need not agree across machines, so no
//! golden values).

use std::{fs, path::PathBuf};

use burn::tensor::{Device, Tensor, TensorData};
use sciml_rs::neural_operators::{
    layers::fourier_continuation::FourierContinuation,
    losses::differentiation::{FourierDiff, GridDiff},
};

/// A deterministic, non-periodic field of shape `dims` (no RNG).
fn field<const R: usize>(dims: [usize; R]) -> Tensor<R> {
    let len: usize = dims.iter().product();
    let values: Vec<f64> = (0..len)
        .map(|k| (k as f64 * 0.37).sin() + 0.5 * (k as f64 * 0.11 + 1.0).cos())
        .collect();
    Tensor::from_data(TensorData::new(values, dims), &Device::default())
}

fn bytes<const R: usize>(ts: Vec<Tensor<R>>) -> Vec<u8> {
    ts.into_iter()
        .flat_map(|t| t.into_data().try_to_vec::<f32>().unwrap())
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

/// Writes the case's bytes, after checking a second evaluation gives the same.
fn dump(case: &str, run: impl Fn() -> Vec<u8>) {
    let b = run();
    assert!(!b.is_empty(), "{case}: no output");
    assert_eq!(b, run(), "{case}: not deterministic");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/bit-identity");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join(format!("fourier_diff_{case}.bin")), b).unwrap();
}

/// `partial` without options (CM1.6c's path) on every axis, orders 1–4.
fn partials<const D: usize, const R: usize>(fd: &FourierDiff<D>, u: &Tensor<R>) -> Vec<u8> {
    let outs = (0..D)
        .flat_map(|a| (1..=4).map(move |p| (a, p)))
        .map(|(a, p)| fd.partial(u.clone(), a, p))
        .collect();
    bytes(outs)
}

#[test]
fn partial_without_options() {
    for n in [15, 16] {
        dump(&format!("partial_1d_n{n}"), || {
            partials(&FourierDiff::new([2.0]), &field([3, n]))
        });
    }
    dump("partial_2d", || {
        partials(&FourierDiff::new([1.0, 2.0]), &field([2, 1, 12, 9]))
    });
    dump("partial_3d", || {
        partials(&FourierDiff::new([1.0, 2.0, 3.0]), &field([1, 8, 7, 6]))
    });
}

/// The option sets of CM2.4b: the filter, Legendre and Gram continuation, both.
fn with_options<const D: usize>(l: [f64; D]) -> Vec<(&'static str, FourierDiff<D>)> {
    let filter = Some(0.4);
    vec![
        ("plain", FourierDiff::new(l)),
        (
            "filter",
            FourierDiff {
                low_pass_filter_ratio: filter,
                ..FourierDiff::new(l)
            },
        ),
        (
            "legendre",
            FourierDiff {
                fc: Some(FourierContinuation::legendre(4, 50)),
                ..FourierDiff::new(l)
            },
        ),
        (
            "gram_filter",
            FourierDiff {
                fc: Some(FourierContinuation::gram(4, 50)),
                low_pass_filter_ratio: filter,
                ..FourierDiff::new(l)
            },
        ),
    ]
}

#[test]
fn derivatives_with_options() {
    for n in [15, 16] {
        for (name, fd) in with_options([2.0]) {
            dump(&format!("derivatives_1d_n{n}_{name}"), || {
                let u = field([2, n]);
                let mut outs = fd.derivatives(u.clone(), &[[1], [2], [3], [4], [0]]);
                outs.push(fd.derivative(u.clone(), [3]));
                outs.push(fd.partial(u, 0, 1));
                bytes(outs)
            });
        }
    }
    for (name, fd) in with_options([1.0, 2.0]) {
        dump(&format!("derivatives_2d_{name}"), || {
            let u = field([1, 2, 12, 9]);
            let mut outs = fd.derivatives(u.clone(), &[[1, 0], [0, 2], [1, 1], [3, 0]]);
            outs.push(fd.partial(u, 1, 3));
            bytes(outs)
        });
    }
}
