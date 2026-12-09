//! 3D Laplace datasets on the Chebyshev grid (3D proposal §3.4; D6, D7; 3D CL5.1c)
//!
//! Run with: cargo run --release --features datagen --example generate_laplace3d [-- <n> ...]
//!
//! Writes one `.npz` and one JSON sidecar per split to `datasets/poisson/` (git-ignored,
//! beside the Poisson files), named `laplace3d_n{n}_K{K}_{split}`. Each sample draws g on the
//! six faces of the cube (ChaCha8 stream 4) and stores D6's input, the blend of g along the
//! face normals, as `g`, and the exact harmonic extension as `u`; every label is checked
//! against A3 with the discrete lifting (enforced at 1e-7 for n ≥ 65) and each split records
//! its transfer error (error 2). See `datasets/README.md`.
//!
//! Generates each of `catalogue::SPLITS` (train, test) of every set in
//! `catalogue::GENERATED_LAPLACE_3D` (n = 33 and 65), or only the sets whose n are given: the
//! Mac writes n = 33, the VM n = 65 (D8). The n = 65 train file is 4.4 GB (zip64).

#[path = "split3d.rs"]
mod split3d;

use sciml_rs::neural_operators::data::catalogue::GENERATED_LAPLACE_3D;
use sciml_rs::neural_operators::pde::poisson::laplace_dataset3d::Laplace3d;

fn main() {
    split3d::generate::<Laplace3d, true>(&GENERATED_LAPLACE_3D, "3D Laplace");
}
