//! 3D Laplace datasets on the CGL grid (3D proposal §3.4; D6, D7; 3D CL5.1c): the splits of
//! [`dataset`](super::dataset) for Δu = 0 on [−1, 1]³, u = g on ∂Ω.
//!
//! [`generate_laplace_3d`] builds one split: for sample i it draws the six faces' data of
//! seed `base_seed + i` ([`laplace3d`](super::laplace3d), ChaCha8 stream 4), and stores
//! - the input, D6's blend of g along the face normals ([`blend`]), under `g`;
//! - the label, the exact harmonic extension u ([`extension`]), the closed form (the
//!   author's answer to CL5.1b's Q1, 2026-12-09);
//! - the **label check**: A3 with the discrete lifting
//!   ([`CollocationSolver3d::solve_laplace`]) against the closed form, relative CC-L²,
//!   enforced at [`LAPLACE_LABEL_CHECK_TOL`] from n = 65
//!   ([`LABEL_CHECK_MIN_N`](super::dataset::LABEL_CHECK_MIN_N)), recorded below;
//! - **error 2**, the transfer round trip of u, recorded only.
//!
//! [`write_laplace_split_3d`] writes the split as one `.npz` and one JSON sidecar named by
//! [`Laplace3dSet`]. Split, generator, label check and writer are the Poisson ones of
//! [`dataset`](super::dataset), of kind [`Laplace3d`].

use ndarray::{ArrayView1, Ix3};
use std::io;
use std::path::{Path, PathBuf};

use super::collocation::CollocationSolver3d;
use super::dataset::{
    LabelCheckError, PoissonSplit, Sample, SplitKind, SplitSpec, generate_split, write_split_files,
};
use super::grf::{ALPHA, eps_k};
use super::laplace3d::{RNG, blend, draw_xi, extension, face_coeffs};
use crate::neural_operators::chebyshev::cc_rel_l2_error;
use crate::neural_operators::data::catalogue::Laplace3dSet;
use crate::neural_operators::data::loaders::poisson::PoissonField;

/// Bound on the Laplace label check, relative CC-L², enforced for n ≥ 65: A3 with the lifting
/// is 9.7e-9 from the closed form at n = 65, K = 32, seed 3 (`docs/laplace3d/results/cl5-1b.md`;
/// 9.4e-9 at seed 0, `cl5-1c.md`), at
/// the edge of Poisson's 1e-8, so the Laplace bound is 1e-7 (the author, 2026-12-09).
pub const LAPLACE_LABEL_CHECK_TOL: f64 = 1e-7;

/// The 3D Laplace split kind of the one generator and writer.
#[derive(Clone, Copy, Debug)]
pub struct Laplace3d;

impl SplitKind for Laplace3d {
    type Dim = Ix3;
    type Solver = CollocationSolver3d;
    const ALPHA: f64 = ALPHA;
    const RNG: &'static str = RNG;
    const AXES: &'static [&'static str] = &["x", "y", "z"];
    const INPUT: PoissonField = PoissonField::G;
    const LABEL_CHECK_TOL: f64 = LAPLACE_LABEL_CHECK_TOL;

    /// ε_K of g, each face a 2D draw.
    fn eps_k(k: usize) -> f64 {
        eps_k(k)
    }
    fn solver(n: usize) -> CollocationSolver3d {
        CollocationSolver3d::new(n, n, n)
    }
    fn sample(
        solver: &CollocationSolver3d,
        seed: u64,
        k: usize,
        x: ArrayView1<f64>,
    ) -> Sample<Ix3> {
        let u = extension(face_coeffs(draw_xi(seed).view(), k).view(), x, x, x);
        let lifted = solver.solve_laplace(u.view());
        Sample {
            input: blend(u.view(), x, x, x),
            check: cc_rel_l2_error(lifted.view(), u.view()),
            label: u,
        }
    }
    fn stem(n: usize, k: usize, split: &str) -> String {
        Laplace3dSet { n, k }.stem(split)
    }
}

/// One generated 3D Laplace split: `input` holds D6's input `[N, n, n, n]`, `u` the exact
/// solution, both 'ijk'.
pub type LaplaceSplit3d = PoissonSplit<Laplace3d>;

/// Generates one 3D Laplace split: the input, the closed-form label, the label check against
/// A3's lifting and error 2.
///
/// # Errors
/// [`LabelCheckError`] for the first sample whose label check exceeds
/// [`LAPLACE_LABEL_CHECK_TOL`], when n ≥ [`LABEL_CHECK_MIN_N`].
///
/// # Panics
/// If `count` is 0, `n < 3`, K is 0 or above [`K_MAX`], or `base_seed + i` overflows.
///
/// [`LABEL_CHECK_MIN_N`]: super::dataset::LABEL_CHECK_MIN_N
/// [`K_MAX`]: super::grf::K_MAX
pub fn generate_laplace_3d(spec: &SplitSpec) -> Result<LaplaceSplit3d, LabelCheckError> {
    generate_split(spec)
}

/// Writes a 3D Laplace split to `dir` as `{stem}.npz` and `{stem}.json`, the stem
/// [`Laplace3dSet::stem`] of the split's n and K. Creates `dir` if needed and overwrites
/// existing files.
///
/// The `.npz` holds `g` (D6's input) and `u` (`[N, n, n, n]`, f64, 'ijk') and the CGL nodes
/// `x`, `y` and `z`, uncompressed, as the 3D Poisson files. The sidecar is a
/// [`SidecarRecord`](crate::neural_operators::data::loaders::poisson::SidecarRecord) with the
/// face draws' α ([`ALPHA`]), RNG ([`RNG`]) and ε_K of g ([`eps_k`]), and the bound
/// [`LAPLACE_LABEL_CHECK_TOL`]. `name` is the split's name. Returns the two paths.
///
/// # Errors
/// Any I/O error from creating `dir` or writing either file.
pub fn write_laplace_split_3d(
    dir: &Path,
    name: &str,
    split: &LaplaceSplit3d,
    git_commit: &str,
) -> io::Result<(PathBuf, PathBuf)> {
    write_split_files(dir, name, split, git_commit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_operators::chebyshev::nodes;
    use crate::neural_operators::data::loaders::base_dataset::DatasetConfig;
    use crate::neural_operators::data::loaders::poisson::{
        PoissonConfig, SidecarRecord, load_laplace_uniform_3d, load_poisson_cheb_field_3d,
    };
    use crate::neural_operators::pde::poisson::dataset::{LABEL_CHECK_MIN_N, check_label};
    use crate::neural_operators::pde::poisson::grf::{K_MAX, TAU};
    use burn::config::Config;
    use ndarray::{Array3, Axis};
    use std::fs;

    fn spec(n: usize, base_seed: u64, count: usize) -> SplitSpec {
        SplitSpec {
            n,
            k: None,
            base_seed,
            count,
        }
    }

    #[test]
    fn generate_laplace_3d_matches_its_parts() {
        let split = generate_laplace_3d(&spec(17, 7, 2)).unwrap();
        assert_eq!(split.k, 8);
        assert_eq!(split.input.shape(), [2, 17, 17, 17]);
        assert!(!split.label_check_enforced);
        let x = nodes(17);
        let solver = CollocationSolver3d::new(17, 17, 17);
        let mut checks = Vec::new();
        for i in 0..2 {
            let c = face_coeffs(draw_xi(7 + i as u64).view(), 8);
            let u = extension(c.view(), x.view(), x.view(), x.view());
            let input = blend(u.view(), x.view(), x.view(), x.view());
            assert_eq!(split.input.index_axis(Axis(0), i), input, "g of sample {i}");
            assert_eq!(split.u.index_axis(Axis(0), i), u, "u of sample {i}");
            let lifted = solver.solve_laplace(u.view());
            checks.push(cc_rel_l2_error(lifted.view(), u.view()));
        }
        assert_eq!(split.label_check.max, checks[0].max(checks[1]));
        assert!(split.error2.max.is_finite());
        assert_eq!(split.stem("test"), "laplace3d_n17_K8_test");
    }

    #[test]
    fn label_check_enforces_the_laplace_bound() {
        let n = LABEL_CHECK_MIN_N;
        let exact = Array3::from_elem((n, n, n), 1.0);
        // relative CC-L² error 2e-8: passes the Laplace bound, fails Poisson's
        let close = &exact * (1.0 + 2e-8);
        assert!(check_label(close.view(), exact.view(), 0, 5, LAPLACE_LABEL_CHECK_TOL).is_ok());
        let far = &exact * (1.0 + 2e-7);
        let err = check_label(far.view(), exact.view(), 3, 8, LAPLACE_LABEL_CHECK_TOL).unwrap_err();
        assert_eq!((err.sample, err.seed, err.n), (3, 8, n));
        assert_eq!(err.tolerance, LAPLACE_LABEL_CHECK_TOL);
        assert!(err.to_string().contains("above 1e-7"), "{err}");
    }

    /// One n = 65, K = 32 sample, enforced: A3's lifting within 1e-7 of the closed form.
    #[test]
    #[ignore = "an n = 65 A3 solve; run in release"]
    fn label_check_passes_at_n65() {
        let split = generate_laplace_3d(&spec(65, 0, 1)).unwrap();
        assert!(split.label_check_enforced);
        println!("n = 65, K = 32: label check {:.2e}", split.label_check.max);
    }

    #[test]
    fn write_and_load_round_trip() {
        let dir = std::env::temp_dir().join(format!("sciml_rs_laplace3d_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let train = generate_laplace_3d(&spec(9, 50, 3)).unwrap();
        let test = generate_laplace_3d(&spec(9, 60, 2)).unwrap();
        let (train_path, json) = write_laplace_split_3d(&dir, "train", &train, "abc123").unwrap();
        let (test_path, _) = write_laplace_split_3d(&dir, "test", &test, "abc123").unwrap();
        assert!(train_path.ends_with("laplace3d_n9_K4_train.npz"));

        let sidecar = SidecarRecord::load(&json).unwrap();
        assert_eq!(sidecar.rng, RNG);
        assert_eq!((sidecar.alpha, sidecar.tau), (ALPHA, TAU));
        assert_eq!((sidecar.k, sidecar.k_max, sidecar.n), (4, K_MAX, 9));
        assert_eq!(sidecar.eps_k, eps_k(4));
        assert_eq!(sidecar.label_check.tolerance, LAPLACE_LABEL_CHECK_TOL);
        assert_eq!(sidecar.label_check.max, train.label_check.max);

        // The stored fields, read back raw on the CGL grid.
        let raw = |field| load_poisson_cheb_field_3d(&train_path, field, 9, 3).unwrap();
        assert_eq!(raw(PoissonField::G), train.input);
        assert_eq!(raw(PoissonField::U), train.u);

        // The loader's targets: the generated u through T_cu, in physical units.
        let config = PoissonConfig::new(
            DatasetConfig {
                n_train: 3,
                n_test: 2,
            },
            9,
        );
        let (tr, te, _) = load_laplace_uniform_3d::<f64>(&train_path, &test_path, &config).unwrap();
        let t = crate::neural_operators::chebyshev::Transfers::new(9);
        assert_eq!(*tr.targets(), t.to_uniform_all(train.u.view().into_dyn()));
        assert_eq!(*te.targets(), t.to_uniform_all(test.u.view().into_dyn()));
        let _ = fs::remove_dir_all(&dir);
    }
}
