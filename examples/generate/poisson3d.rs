//! 3D Poisson datasets on the Chebyshev grid (3D proposal §3.3, §6; D3, D5)
//!
//! Run with: cargo run --release --features datagen --example generate_poisson3d [-- <n> ...]
//!
//! Writes one `.npz` and one JSON sidecar per split to `datasets/poisson/` (git-ignored,
//! beside the 2D files), named `poisson3d_n{n}_K{K}_{split}`. Each sample is a 3D GRF forcing
//! f and its A3 solution u on the n × n × n CGL grid; every label is checked against the
//! exact sine-series solution (enforced at 1e-8 for n ≥ 65) and each split records its
//! transfer error (error 2). See `datasets/README.md`.
//!
//! Generates each of `catalogue::SPLITS` (train, test) of every set in
//! `catalogue::GENERATED_3D` (n = 33 and 65), or only the sets whose n are given: the Mac
//! writes n = 33, the VM n = 65 (D8). The n = 65 train file is 4.4 GB (zip64).

#[path = "split3d.rs"]
mod split3d;

use ndarray::Ix3;
use sciml_rs::neural_operators::data::catalogue::GENERATED_3D;

fn main() {
    split3d::generate::<Ix3, false>(&GENERATED_3D, "3D Poisson");
}
