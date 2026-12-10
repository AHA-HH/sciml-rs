//! Poisson dataset: config and constructors (design §5.2).
//!
//! `PoissonConfig` holds the Chebyshev size `n` on top of the shared `DatasetConfig`. The
//! files are named by [`PoissonSet`](crate::neural_operators::data::catalogue::PoissonSet)
//! in the dataset catalogue.
//! `load_poisson_uniform` (in `uniform`) builds train/test `OperatorDataset`s from the
//! `.npz` files that `generate_poisson` writes (`datasets/README.md`): forcing `f` and
//! solution `u` on the n × n CGL grid. It reads and validates them, transfers every sample
//! to the uniform grid of size s (`PoissonConfig::s`, default n − 1) and then normalizes,
//! as Darcy does. The same files load at any s, so every learning grid sees the same
//! forcings and the same test set. Inputs carry
//! the forcing only; the model appends the 2D grid coordinates itself (see `FNO::forward`).
//! With a [`SubsetConfig`] (in `subset`; Phase 7), the train split is the seeded nested
//! subset of `base.n_train` samples instead of the first ones, and the normalizers are
//! fitted on it alone.
//! `load_poisson_uniform_test` builds the test split alone, encoded with a run's saved
//! normalizers, so predict neither reads nor transfers the train split.
//!
//! Transfer: T_cu (`chebyshev::Transfers::to_uniform`, CONVENTIONS §12), the restriction R
//! at every s, is applied along both axes at load time, in f64, before normalization; transferred fields are never written
//! to disk. T_cu is polynomial interpolation on the CGL nodes, exact to round-off
//! (≤ 1e-15) on the analytic test fields, and for n ≥ 65 within 2e-8 on GRF solutions u
//! and 3.4e-6 on GRF forcings f (Phase 0 T3, `spikes/transfers/REPORT.md` table 1). The
//! round-trip error of design §7 (error 2) is recorded per split in the dataset's `.json`
//! sidecar by the generator; this loader does not read the sidecar. `SidecarRecord` is
//! that sidecar's type, which the generator writes and the evaluation reads.
//!
//! `load_poisson_cheb_field` (in `cheb`) reads one split's raw field, [`PoissonField::F`]
//! or [`PoissonField::U`], on the CGL grid, untransferred, with the same validation: the
//! reference for the errors on the Chebyshev grid (design §7).
//!
//! The 3D splits of `generate_poisson3d` (`Poisson3dSet`, stored 'ijk' with node fields
//! `x`, `y`, `z`; 3D CL3.3) load through the same `PoissonConfig`, validation and rows:
//! `load_poisson_uniform_3d` and `load_poisson_uniform_test_3d` (in `uniform3d`) and
//! `load_poisson_cheb_field_3d` (in `cheb`).
//!
//! Normalization (CONVENTIONS §10, as in `load_darcy_uniform`): both inputs are encoded
//! with the `x` normalizer fit on `x_train`; both target splits stay in physical units, and
//! predictions are decoded back to physical scale before the loss, not targets encoded
//! forward. The returned `normalizers.y` is what the caller needs to do that decode.

// Burn's `#[derive(Config)]` writes `field: field` in the `new` it generates, in an
// impl block outside the struct's attributes (burn-derive `config/analyzer_struct.rs`).
#![allow(clippy::redundant_field_names)]

mod cheb;
mod subset;
mod uniform;
mod uniform3d;

pub use cheb::{load_poisson_cheb_field, load_poisson_cheb_field_3d};
pub use subset::{SubsetConfig, indices_hash, subset_indices};
pub use uniform::{load_poisson_uniform, load_poisson_uniform_test};
pub use uniform3d::{
    load_laplace_uniform_3d, load_laplace_uniform_test_3d, load_poisson_uniform_3d,
    load_poisson_uniform_test_3d,
};

use crate::neural_operators::chebyshev::TRANSFER_DEGREE;
use crate::neural_operators::data::catalogue::Dataset3d;
use crate::neural_operators::data::io::{errors::LoadError, readers::npz::NpzFileReader};
use crate::neural_operators::data::loaders::base_dataset::DatasetConfig;
use burn::config::Config;
use burn::serde::{Deserialize, Serialize};
use ndarray::{Array1, ArrayD};
use std::fmt;

/// Poisson-specific config: the Chebyshev size `n` of the stored fields and the learning
/// grid size `s`.
#[derive(Config, Debug)]
pub struct PoissonConfig {
    /// Shared train/test sample counts.
    pub base: DatasetConfig,
    /// Number of CGL nodes per axis in the dataset files.
    pub n: usize,
    /// Uniform (learning) grid points per axis (CONVENTIONS §12). `None` (the default)
    /// means s = n − 1; an `Option` so that saved configs without this field still load,
    /// as s = n − 1.
    pub s: Option<usize>,
    /// Where the dataset came from, recorded by `train_poisson` since Phase 5 T4; `None`
    /// in older configs. The loaders do not read it.
    pub source: Option<DatasetSource>,
    /// The seeded train subset of `base.n_train` samples (design §13.5; Phase 7 T1).
    /// `None`, and every config saved before it, means the first `base.n_train` samples.
    pub subset: Option<SubsetConfig>,
}

/// Where a run's dataset came from (design §13.9): K, the prolongation degree d and both
/// split files with the commits that generated them.
#[derive(Config, Debug)]
pub struct DatasetSource {
    /// The GRF truncation K of the dataset files (design §5.3).
    pub k: usize,
    /// Degree d of the prolongation P = T_uc (CONVENTIONS §12).
    pub d: usize,
    /// The train split.
    pub train: SplitSource,
    /// The test split.
    pub test: SplitSource,
}

/// One split of a run's dataset: its file name and the generating commit from its sidecar
/// ([`SidecarRecord::git_commit`]).
#[derive(Config, Debug)]
pub struct SplitSource {
    /// The `.npz` file name, as `PoissonSet::npz` gives it.
    pub file: String,
    /// The sidecar's `git_commit`.
    pub git_commit: String,
}

impl PoissonConfig {
    /// Uniform (model) grid size: the configured s, else n − 1 (CONVENTIONS §12; design
    /// §12, decision 5). The default saturates at 0 for n = 0; `load_poisson_uniform`
    /// rejects n < 4 and s < 3.
    pub fn s(&self) -> usize {
        self.s.unwrap_or(self.n.saturating_sub(1))
    }

    /// The config of a run on one generated set (library CM1.9b4): `base` samples of the
    /// set whose split files and sidecars are `train` and `test` (each as its `.npz` file
    /// name and its [`SidecarRecord`]), on the learning grid `s`. n and K come from the
    /// sidecars, d is [`TRANSFER_DEGREE`], and each split's commit is its sidecar's; no
    /// subset. `train_poisson`, `train_poisson3d` and `poisson_parity` build their configs
    /// with it, so the parity export sees what the trainer sees.
    ///
    /// # Panics
    /// If the two sidecars differ in n or K.
    pub fn for_stage(
        base: DatasetConfig,
        s: usize,
        train: (String, &SidecarRecord),
        test: (String, &SidecarRecord),
    ) -> Self {
        let ((train_file, train), (test_file, test)) = (train, test);
        assert!(
            (train.n, train.k) == (test.n, test.k),
            "the sidecars are of different sets: train n = {}, K = {}; test n = {}, K = {}",
            train.n,
            train.k,
            test.n,
            test.k
        );
        let split =
            |file, sidecar: &SidecarRecord| SplitSource::new(file, sidecar.git_commit.clone());
        Self::new(base, train.n)
            .with_s(Some(s))
            .with_source(Some(DatasetSource::new(
                train.k,
                TRANSFER_DEGREE,
                split(train_file, train),
                split(test_file, test),
            )))
    }

    /// The 3D set of a 3D run's config (3D CL5.1d): the generated set, Poisson or Laplace,
    /// whose train file the source names.
    ///
    /// # Errors
    /// A message, naming the file, if the config has no source or its train file is no
    /// generated 3D set's.
    pub fn set_3d(&self) -> Result<Dataset3d, String> {
        let source = self
            .source
            .as_ref()
            .ok_or("the data config names no split files (no source)")?;
        let file = &source.train.file;
        Dataset3d::of_file(file).ok_or_else(|| format!("{file:?} is no generated 3D set's file"))
    }
}

/// A split's `.json` sidecar (datasets/README.md): written by the generator
/// (`pde::poisson::dataset::write_split`), read with [`Config::load`] by the evaluation.
///
/// The fields are declared in key order, as the files hold them sorted. Serde derives
/// with `Config` implemented by hand, not `#[derive(Config)]`, because the keys `K`,
/// `K_explicit`, `K_max` and `eps_K` need renames, which that derive does not carry into
/// its generated serde struct.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde")]
pub struct SidecarRecord {
    /// The GRF truncation K in effect.
    #[serde(rename = "K")]
    pub k: usize,
    /// Whether K was given explicitly rather than K(n).
    #[serde(rename = "K_explicit")]
    pub k_explicit: bool,
    /// The largest production truncation, `K_MAX`.
    #[serde(rename = "K_max")]
    pub k_max: usize,
    /// α of the GRF covariance.
    pub alpha: f64,
    /// Sample i uses seed `base_seed + i`.
    pub base_seed: u64,
    /// The `CONVENTION_VERSION` the split was generated under.
    pub convention_version: u32,
    /// The number of samples in the split.
    pub count: usize,
    /// The crate version that generated the split.
    pub crate_version: String,
    /// ε_K, the fraction of the GRF's expected energy outside the truncation K.
    #[serde(rename = "eps_K")]
    pub eps_k: f64,
    /// Error 2 (transfer) over the split.
    pub error2: SidecarError2,
    /// The commit that generated the split.
    pub git_commit: String,
    /// The label check over the split.
    pub label_check: SidecarLabelCheck,
    /// CGL nodes per axis.
    pub n: usize,
    /// The RNG the forcings were drawn with.
    pub rng: String,
    /// The uniform grid size s = n − 1.
    pub s: usize,
    /// The split's name, e.g. `"train"` or `"test"`.
    pub split: String,
    /// τ of the GRF covariance.
    pub tau: f64,
    /// The generation wall time in seconds.
    pub wall_time_s: f64,
}

impl Config for SidecarRecord {}

/// The sidecar's `error2` entry, in key order.
#[derive(Config, Debug)]
pub struct SidecarError2 {
    /// The transfer degree d.
    pub d: usize,
    /// Max over the split.
    pub max: f64,
    /// Mean over the split.
    pub mean: f64,
    /// The uniform grid size s.
    pub s: usize,
}

/// The sidecar's `label_check` entry, in key order.
#[derive(Config, Debug)]
pub struct SidecarLabelCheck {
    /// Whether the tolerance was enforced (n ≥ 65).
    pub enforced: bool,
    /// Max over the split.
    pub max: f64,
    /// Mean over the split.
    pub mean: f64,
    /// The label check's tolerance.
    pub tolerance: f64,
}

/// Tolerance on the stored `x`, `y` nodes against the closed-form CGL nodes.
const NODE_TOL: f64 = 1e-14;

/// A field of a Poisson or Laplace split file: the forcing `f`, D6's input `g` or the
/// solution `u`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoissonField {
    /// The forcing f.
    F,
    /// The Laplace input: the blend of the face data g (3D proposal §3.4, D6).
    G,
    /// The solution u.
    U,
}

impl PoissonField {
    /// The field's `.npz` key (datasets/README.md): `"f"`, `"g"` or `"u"`.
    pub fn key(self) -> &'static str {
        match self {
            Self::F => "f",
            Self::G => "g",
            Self::U => "u",
        }
    }
}

impl fmt::Display for PoissonField {
    /// Writes the field's `.npz` key, [`PoissonField::key`].
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.key())
    }
}

/// The node fields of a 2D split, in axis order.
const AXES_2D: [&str; 2] = ["x", "y"];

/// The node fields of a 3D split, in axis order.
const AXES_3D: [&str; 3] = ["x", "y", "z"];

/// Checks that the node fields `axes` (`["x", "y"]` in 2D, `["x", "y", "z"]` in 3D) are
/// `[n]` and within [`NODE_TOL`] of the CGL `nodes`. `split` only labels the error
/// messages.
fn check_nodes(
    reader: &mut NpzFileReader,
    split: &str,
    n: usize,
    nodes: &Array1<f64>,
    axes: &[&str],
) -> Result<(), LoadError> {
    for &name in axes {
        let field = reader.read_field(name)?;
        if field.shape() != [n] {
            return Err(LoadError::Invalid(format!(
                "{split} field '{name}' must be [{n}] (the CGL nodes), got shape {:?}",
                field.shape()
            )));
        }
        let err = field
            .iter()
            .zip(nodes)
            .map(|(a, b)| (a - b).abs())
            // unlike f64::max, keeps a NaN deviation so NaN nodes are rejected
            .fold(0.0, |m, d| if d.is_nan() || d > m { d } else { m });
        if err.is_nan() || err > NODE_TOL {
            return Err(LoadError::Invalid(format!(
                "{split} field '{name}' must hold the {n} ascending CGL nodes, \
                 max deviation {err:e}"
            )));
        }
    }
    Ok(())
}

/// Reads `field`, checks that it is `[samples, n, …, n]` with `dims` spatial axes and at
/// least `count` samples, and returns it whole. `split` only labels the error messages.
fn read_samples(
    reader: &mut NpzFileReader,
    split: &str,
    field: PoissonField,
    n: usize,
    dims: usize,
    count: usize,
) -> Result<ArrayD<f64>, LoadError> {
    let name = field.key();
    let field = reader.read_field(name)?;
    if field.ndim() != dims + 1 || field.shape()[1..].iter().any(|&m| m != n) {
        return Err(LoadError::Invalid(format!(
            "{split} field '{name}' must be [samples{}], got shape {:?}",
            format!(", {n}").repeat(dims),
            field.shape()
        )));
    }
    if count > field.shape()[0] {
        return Err(LoadError::Invalid(format!(
            "requested {count} {split} samples but '{name}' has {}",
            field.shape()[0]
        )));
    }
    Ok(field)
}

/// The test fixtures shared by the `cheb` and `uniform` tests.
#[cfg(test)]
mod fixtures {
    use super::*;
    use crate::neural_operators::chebyshev::nodes;
    use ndarray::{Array1, Array3, Array4, ArrayD};
    use ndarray_npy::NpzWriter;
    use std::fs::{self, File};
    use std::path::{Path, PathBuf};

    pub(super) const N: usize = 9;
    pub(super) const N_TRAIN: usize = 3;
    pub(super) const N_TEST: usize = 2;

    pub(super) fn cfg(n_train: usize, n_test: usize) -> PoissonConfig {
        PoissonConfig::new(DatasetConfig { n_train, n_test }, N)
    }

    /// A fresh, empty directory under the system temp dir, unique to `test` and this
    /// process.
    pub(super) fn fresh_dir(test: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("sciml_rs_poisson_{test}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Writes `f`, `u`, `x`, `y` to `dir/name` as an uncompressed `.npz`, as T2 does.
    pub(super) fn write_npz(
        dir: &Path,
        name: &str,
        f: &ArrayD<f64>,
        u: &ArrayD<f64>,
        x: &Array1<f64>,
        y: &Array1<f64>,
    ) -> PathBuf {
        let path = dir.join(name);
        let mut npz = NpzWriter::new(File::create(&path).unwrap());
        npz.add_array("f", f).unwrap();
        npz.add_array("u", u).unwrap();
        npz.add_array("x", x).unwrap();
        npz.add_array("y", y).unwrap();
        npz.finish().unwrap();
        path
    }

    /// A polynomial of degree < N in each variable, reproduced exactly by T_cu.
    fn poly(x: f64, y: f64) -> f64 {
        (1.0 + x - 2.0 * x.powi(3)) * (y * y + 0.5 * y.powi(4) - 0.3)
    }

    /// `[count, xs.len(), ys.len()]` with sample i = c_i · poly(x, y), where
    /// c_i = 1 + i + offset differs per sample so the pointwise std is nonzero.
    pub(super) fn poly_field(
        count: usize,
        offset: f64,
        xs: &Array1<f64>,
        ys: &Array1<f64>,
    ) -> ArrayD<f64> {
        Array3::from_shape_fn((count, xs.len(), ys.len()), |(i, a, b)| {
            (1.0 + i as f64 + offset) * poly(xs[a], ys[b])
        })
        .into_dyn()
    }

    /// Writes a valid train/test pair of polynomial fields on the CGL grid; f and u
    /// differ by scale (u = −2 f, test samples offset) so they are told apart.
    pub(super) fn write_valid_pair(dir: &Path) -> (PathBuf, PathBuf) {
        let x = nodes(N);
        let f_tr = poly_field(N_TRAIN, 0.0, &x, &x);
        let f_te = poly_field(N_TEST, 0.5, &x, &x);
        let train = write_npz(dir, "train.npz", &f_tr, &(&f_tr * -2.0), &x, &x);
        let test = write_npz(dir, "test.npz", &f_te, &(&f_te * -2.0), &x, &x);
        (train, test)
    }

    /// A polynomial of degree < N in each variable, reproduced exactly by T_cu.
    fn poly3(x: f64, y: f64, z: f64) -> f64 {
        (1.0 + x - 2.0 * x.powi(3)) * (y * y + 0.5 * y.powi(4) - 0.3) * (0.7 - z + z.powi(5))
    }

    /// `[count, xs.len(), xs.len(), xs.len()]`, sample i = (1 + i + offset) · poly3.
    pub(super) fn poly_field3(count: usize, offset: f64, xs: &Array1<f64>) -> ArrayD<f64> {
        let m = xs.len();
        Array4::from_shape_fn((count, m, m, m), |(i, a, b, c)| {
            (1.0 + i as f64 + offset) * poly3(xs[a], xs[b], xs[c])
        })
        .into_dyn()
    }

    /// Writes `f`, `u` and the node fields `axes` (each `x`) to `dir/name`.
    pub(super) fn write_npz3(
        dir: &Path,
        name: &str,
        f: &ArrayD<f64>,
        axes: &[(&str, &Array1<f64>)],
    ) -> PathBuf {
        write_npz3_as(dir, name, PoissonField::F, f, axes)
    }

    /// [`write_npz3`] with the input `values` under `input`'s key, u = −2 · values.
    fn write_npz3_as(
        dir: &Path,
        name: &str,
        input: PoissonField,
        values: &ArrayD<f64>,
        axes: &[(&str, &Array1<f64>)],
    ) -> PathBuf {
        let path = dir.join(name);
        let mut npz = NpzWriter::new(File::create(&path).unwrap());
        npz.add_array(input.key(), values).unwrap();
        npz.add_array("u", &(values * -2.0)).unwrap();
        for (key, x) in axes {
            npz.add_array(*key, *x).unwrap();
        }
        npz.finish().unwrap();
        path
    }

    /// A valid 3D train/test pair of polynomial fields, u = −2 f, test samples offset.
    pub(super) fn write_valid_pair3(dir: &Path) -> (PathBuf, PathBuf) {
        let x = nodes(N);
        let axes = [("x", &x), ("y", &x), ("z", &x)];
        let train = write_npz3(dir, "train.npz", &poly_field3(N_TRAIN, 0.0, &x), &axes);
        let test = write_npz3(dir, "test.npz", &poly_field3(N_TEST, 0.5, &x), &axes);
        (train, test)
    }

    /// [`write_valid_pair3`] as a Laplace pair: the same fields, the input under `g`.
    pub(super) fn write_laplace_pair3(dir: &Path) -> (PathBuf, PathBuf) {
        let x = nodes(N);
        let axes = [("x", &x), ("y", &x), ("z", &x)];
        let g = PoissonField::G;
        let train = write_npz3_as(dir, "train.npz", g, &poly_field3(N_TRAIN, 0.0, &x), &axes);
        let test = write_npz3_as(dir, "test.npz", g, &poly_field3(N_TEST, 0.5, &x), &axes);
        (train, test)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sidecar `generate_poisson` wrote, copied from `datasets/poisson/`.
    const SIDECAR_FIXTURE: &str =
        include_str!("../../../../../tests/fixtures/poisson_n65_K32_test.json");

    /// The stage config takes n and K from the sidecars, d as `TRANSFER_DEGREE`, and each
    /// split's commit from its own sidecar (CM1.9b4).
    #[test]
    fn for_stage_reads_the_sidecars() {
        let test = SidecarRecord::load_binary(SIDECAR_FIXTURE.as_bytes()).unwrap();
        let train = SidecarRecord {
            git_commit: "train123".to_string(),
            split: "train".to_string(),
            ..test.clone()
        };
        let base = DatasetConfig {
            n_train: 10,
            n_test: 5,
        };
        let file = |split: &str| format!("poisson_n65_K32_{split}.npz");
        let config =
            PoissonConfig::for_stage(base, 32, (file("train"), &train), (file("test"), &test));
        assert_eq!(
            (config.base.n_train, config.base.n_test, config.n, config.s),
            (10, 5, 65, Some(32))
        );
        assert!(config.subset.is_none());
        let source = config.source.expect("a source");
        assert_eq!((source.k, source.d), (32, TRANSFER_DEGREE));
        let pair = |s: &SplitSource| (s.file.clone(), s.git_commit.clone());
        assert_eq!(pair(&source.train), (file("train"), "train123".to_string()));
        assert_eq!(pair(&source.test), (file("test"), test.git_commit.clone()));
    }

    #[test]
    #[should_panic(expected = "the sidecars are of different sets")]
    fn for_stage_rejects_sidecars_of_two_sets() {
        let test = SidecarRecord::load_binary(SIDECAR_FIXTURE.as_bytes()).unwrap();
        let train = SidecarRecord {
            k: 64,
            ..test.clone()
        };
        let base = DatasetConfig {
            n_train: 1,
            n_test: 1,
        };
        let _ = PoissonConfig::for_stage(base, 32, ("a".into(), &train), ("b".into(), &test));
    }

    #[test]
    fn config_without_s_means_n_minus_1() {
        // a data_cfg.json as runs before phase 5 T3 saved it
        let old = r#"{"base": {"n_train": 1000, "n_test": 200}, "n": 65}"#;
        let config = PoissonConfig::load_binary(old.as_bytes()).unwrap();
        assert_eq!((config.n, config.s, config.s()), (65, None, 64));

        assert!(config.source.is_none());
        assert!(config.subset.is_none());

        let split = |file: &str| SplitSource::new(file.to_string(), "abc123".to_string());
        let source = DatasetSource::new(
            32,
            2,
            split("poisson_n65_K32_train.npz"),
            split("poisson_n65_K32_test.npz"),
        );
        let config = config
            .with_s(Some(32))
            .with_source(Some(source))
            .with_subset(Some(SubsetConfig::draw(1, 1000, 25)));
        let saved = burn::config::config_to_json(&config);
        let back = PoissonConfig::load_binary(saved.as_bytes()).unwrap();
        assert_eq!((back.n, back.s, back.s()), (65, Some(32), 32));
        let subset = back.subset.as_ref().expect("subset saved");
        assert_eq!((subset.seed, subset.population), (1, 1000));
        assert_eq!(subset.hash, indices_hash(&subset_indices(1000, 25, 1)));
        let source = back.source.expect("source saved");
        assert_eq!((source.k, source.d), (32, 2));
        let test = source.test;
        assert_eq!(
            (test.file.as_str(), test.git_commit.as_str()),
            ("poisson_n65_K32_test.npz", "abc123")
        );
    }

    #[test]
    fn set_3d_follows_the_source() {
        use crate::neural_operators::data::catalogue::Problem3d;
        let base = DatasetConfig {
            n_train: 2,
            n_test: 1,
        };
        let config = PoissonConfig::new(base, 33);
        assert!(config.set_3d().unwrap_err().contains("no source"));
        for problem in Problem3d::ALL {
            let set = Dataset3d::lookup(problem, 33).unwrap();
            let split = |name| SplitSource::new(set.npz(name), "abc123".to_string());
            let source = DatasetSource::new(16, 2, split("train"), split("test"));
            let config = config.clone().with_source(Some(source));
            assert_eq!(config.set_3d().unwrap(), set);
        }
        let split = |file: &str| SplitSource::new(file.to_string(), String::new());
        let source = DatasetSource::new(32, 2, split("poisson_n65_K32_train.npz"), split("x"));
        let msg = config.with_source(Some(source)).set_3d().unwrap_err();
        assert!(msg.contains("poisson_n65_K32_train.npz"), "{msg}");
    }

    #[test]
    fn sidecar_fixture_parses_and_round_trips() {
        let sidecar = SidecarRecord::load_binary(SIDECAR_FIXTURE.as_bytes()).unwrap();
        assert_eq!(
            (sidecar.n, sidecar.s, sidecar.k, sidecar.count),
            (65, 64, 32, 200)
        );
        assert_eq!(sidecar.split, "test");
        assert_eq!((sidecar.error2.d, sidecar.error2.s), (2, 64));
        assert!(sidecar.label_check.enforced);

        // Written back as the writer writes it (pretty, plus a newline), every line matches
        // the fixture: keys, nesting and layout byte for byte, and numbers to an ulp, as
        // serde_json parses floats to within an ulp without its `float_roundtrip` feature.
        let written = burn::config::config_to_json(&sidecar) + "\n";
        assert_eq!(written.lines().count(), SIDECAR_FIXTURE.lines().count());
        for (w, f) in written.lines().zip(SIDECAR_FIXTURE.lines()) {
            if w == f {
                continue;
            }
            let (wk, wv) = w.split_once(": ").expect(w);
            let (fk, fv) = f.split_once(": ").expect(f);
            assert_eq!(wk, fk);
            let num = |v: &str| v.trim_end_matches(',').parse::<f64>().expect(v);
            let (wv, fv) = (num(wv), num(fv));
            assert!((wv - fv).abs() <= 1e-15 * fv.abs(), "{w} vs {f}");
        }
    }
}
