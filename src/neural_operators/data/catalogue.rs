//! The dataset catalogue: the names of the dataset files under `datasets/`
//! (`datasets/README.md`), and the Poisson training stages.
//!
//! It loads nothing and sits below both the loaders and the generator
//! (`pde::poisson::dataset`), which name their files from here.

use std::fmt;

/// The Burgers dataset (FNO paper), one `.mat` file under `datasets/`.
pub struct BurgersFiles;

impl BurgersFiles {
    /// Both splits come from this one file (`load_burgers_uniform`).
    pub const DATA: &'static str = "burgers_data_R10.mat";
}

/// The Darcy dataset (FNO paper), one `.mat` file per split under `datasets/`.
pub struct DarcyFiles;

impl DarcyFiles {
    /// The train split.
    pub const TRAIN: &'static str = "piececonst_r421_N1024_smooth1.mat";
    /// The test split.
    pub const TEST: &'static str = "piececonst_r421_N1024_smooth2.mat";
}

/// Li et al.'s ν = 1e-3 Navier–Stokes vorticity data, one `.mat` file under `datasets/`
/// holding both splits (`load_navier_stokes`: train from the start, test from the end, so
/// the two files' test sets differ; replication CP4.3).
pub struct NavierStokesFiles;

impl NavierStokesFiles {
    /// 1,200 trajectories, the field `u` `[1200, 64, 64, 50]` only (sha256 `8a2d4f1e…fa51`).
    pub const V1E3_N1200: &'static str = "ns_V1e-3_N1200_T50.mat";
    /// 5,000 trajectories, the file PETScML's replication proposal names (§2.1; `a`, `u`
    /// `[5000, 64, 64, 50]`, `t`); likely MAT v7.3, which `MatFileReader` does not read yet.
    pub const V1E3_N5000: &'static str = "NavierStokes_V1e-3_N5000_T50.mat";
}

/// One Poisson dataset on disk, under `datasets/poisson/`, on the `D`-dimensional CGL grid:
/// `n` CGL nodes per axis and the GRF truncation `k` (design §5.3; 3D proposal §3.3, D5),
/// or with `LAPLACE` a 3D Laplace dataset, K the face draws' truncation (3D proposal §3.4,
/// D7). Its splits are files named by [`PoissonDataset::stem`], whose prefix carries the
/// dimension and the problem, so no file takes another set's name. Only [`PoissonSet`],
/// [`Poisson3dSet`] and [`Laplace3dSet`] name files; naming a file of any other kind fails
/// to compile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoissonDataset<const D: usize, const LAPLACE: bool = false> {
    /// CGL nodes per axis; the model grid is s = n − 1.
    pub n: usize,
    /// The GRF truncation K.
    pub k: usize,
}

/// A 2D Poisson dataset, `poisson_n{n}_K{K}_{split}`.
pub type PoissonSet = PoissonDataset<2>;

/// A 3D Poisson dataset, `poisson3d_n{n}_K{K}_{split}` (D5).
pub type Poisson3dSet = PoissonDataset<3>;

/// A 3D Laplace dataset, `laplace3d_n{n}_K{K}_{split}` (3D CL5.1c).
pub type Laplace3dSet = PoissonDataset<3, true>;

impl<const D: usize, const LAPLACE: bool> PoissonDataset<D, LAPLACE> {
    /// The file prefix of dimension `D` and the problem.
    const PREFIX: &'static str = match (D, LAPLACE) {
        (2, false) => "poisson",
        (3, false) => "poisson3d",
        (3, true) => "laplace3d",
        _ => panic!("Poisson datasets are 2D or 3D, Laplace datasets 3D"),
    };

    /// The file stem of one split, `poisson_n{n}_K{K}_{split}` in 2D (datasets/README.md),
    /// `poisson3d_n{n}_K{K}_{split}` in 3D and `laplace3d_n{n}_K{K}_{split}` for Laplace, so
    /// that sets differing only in K (stage 3 and the K = 32 set 3e) get distinct files.
    pub fn stem(&self, split: &str) -> String {
        format!("{}_n{}_K{}_{split}", Self::PREFIX, self.n, self.k)
    }

    /// The `.npz` file of one split: `{stem}.npz`.
    pub fn npz(&self, split: &str) -> String {
        format!("{}.npz", self.stem(split))
    }

    /// The `.json` sidecar of one split: `{stem}.json`.
    pub fn json(&self, split: &str) -> String {
        format!("{}.json", self.stem(split))
    }
}

/// The stages a model trains on (design §5.3): K = K(n) at n = 65, 129 and 257.
pub const STAGES: [PoissonSet; 3] = [
    PoissonSet { n: 65, k: 32 },
    PoissonSet { n: 129, k: 64 },
    PoissonSet { n: 257, k: 64 },
];

/// The splits of every Poisson set, in the order `generate_poisson` writes them.
pub const SPLITS: [&str; 2] = ["train", "test"];

/// Every set `generate_poisson` writes, in its order, each as the [`SPLITS`]:
/// stage 1 (n = 33, K = 16; tests and debugging), the [`STAGES`], then 3e and 4e, the
/// K = 32 fields of stage 2 at n = 129 and 257 for the resolution study (design §7).
pub const GENERATED: [PoissonSet; 6] = [
    PoissonSet { n: 33, k: 16 },
    STAGES[0],
    STAGES[1],
    STAGES[2],
    PoissonSet { n: 129, k: 32 },
    PoissonSet { n: 257, k: 32 },
];

/// Every 3D set `generate_poisson3d` writes, in its order, each as the [`SPLITS`] (D5):
/// n = 33 (tests and Mac runs) and n = 65 (training), at K(n) = (n − 1)/2 (D3).
pub const GENERATED_3D: [Poisson3dSet; 2] =
    [Poisson3dSet { n: 33, k: 16 }, Poisson3dSet { n: 65, k: 32 }];

/// The error of [`stage`]: no stage has this n.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoStage(pub usize);

impl fmt::Display for NoStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ns: Vec<usize> = STAGES.iter().map(|set| set.n).collect();
        write!(
            f,
            "no Poisson stage with n = {}; expected one of {ns:?}",
            self.0
        )
    }
}

impl std::error::Error for NoStage {}

/// The stage in [`STAGES`] with `n` CGL nodes per axis.
///
/// # Errors
/// [`NoStage`], whose message names the stages' n, if there is none.
pub fn stage(n: usize) -> Result<PoissonSet, NoStage> {
    STAGES.into_iter().find(|set| set.n == n).ok_or(NoStage(n))
}

/// Every set `generate_laplace3d` writes, each as the [`SPLITS`] (3D CL5.1c): n = 33
/// (K = 16; tests and Mac runs) and n = 65 (K = 32; training), K = (n − 1)/2 as D7.
pub const GENERATED_LAPLACE_3D: [Laplace3dSet; 2] =
    [Laplace3dSet { n: 33, k: 16 }, Laplace3dSet { n: 65, k: 32 }];

/// The error of [`set_3d`] and [`laplace_set_3d`]: no 3D set of the problem has this n.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoSet3d {
    /// The n asked for.
    pub n: usize,
    /// Whether a Laplace set was asked for ([`GENERATED_LAPLACE_3D`]), else a Poisson one
    /// ([`GENERATED_3D`]).
    pub laplace: bool,
}

impl fmt::Display for NoSet3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (problem, ns): (_, Vec<usize>) = if self.laplace {
            (
                "Laplace",
                GENERATED_LAPLACE_3D.iter().map(|set| set.n).collect(),
            )
        } else {
            ("Poisson", GENERATED_3D.iter().map(|set| set.n).collect())
        };
        write!(
            f,
            "no 3D {problem} set with n = {}; expected one of {ns:?}",
            self.n
        )
    }
}

impl std::error::Error for NoSet3d {}

/// The 3D set in [`GENERATED_3D`] with `n` CGL nodes per axis: [`stage`] for 3D.
///
/// # Errors
/// [`NoSet3d`], whose message names the sets' n, if there is none.
pub fn set_3d(n: usize) -> Result<Poisson3dSet, NoSet3d> {
    GENERATED_3D
        .into_iter()
        .find(|set| set.n == n)
        .ok_or(NoSet3d { n, laplace: false })
}

/// The 3D Laplace set in [`GENERATED_LAPLACE_3D`] with `n` CGL nodes per axis (3D CL5.1d).
///
/// # Errors
/// [`NoSet3d`], whose message names the sets' n, if there is none.
pub fn laplace_set_3d(n: usize) -> Result<Laplace3dSet, NoSet3d> {
    GENERATED_LAPLACE_3D
        .into_iter()
        .find(|set| set.n == n)
        .ok_or(NoSet3d { n, laplace: true })
}

/// A generated 3D set of either problem (3D CL5.1d), so `train_poisson3d` and
/// `predict_poisson3d` name a run's files through one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dataset3d {
    /// A set of [`GENERATED_3D`].
    Poisson(Poisson3dSet),
    /// A set of [`GENERATED_LAPLACE_3D`].
    Laplace(Laplace3dSet),
}

impl Dataset3d {
    /// The Laplace ([`laplace_set_3d`]) or Poisson ([`set_3d`]) set with `n` nodes per axis.
    ///
    /// # Errors
    /// [`NoSet3d`] if there is none.
    pub fn lookup(laplace: bool, n: usize) -> Result<Self, NoSet3d> {
        if laplace {
            laplace_set_3d(n).map(Self::Laplace)
        } else {
            set_3d(n).map(Self::Poisson)
        }
    }

    /// The set one of whose [`SPLITS`] is the `.npz` file `file`, as a run's data config
    /// records it, or `None`.
    pub fn of_file(file: &str) -> Option<Self> {
        let sets = GENERATED_3D
            .map(Self::Poisson)
            .into_iter()
            .chain(GENERATED_LAPLACE_3D.map(Self::Laplace));
        sets.into_iter()
            .find(|set| SPLITS.iter().any(|split| set.npz(split) == file))
    }

    /// Whether it is a Laplace set.
    pub fn is_laplace(self) -> bool {
        matches!(self, Self::Laplace(_))
    }

    /// The truncation K.
    pub fn k(self) -> usize {
        match self {
            Self::Poisson(set) => set.k,
            Self::Laplace(set) => set.k,
        }
    }

    /// The `.npz` file of one split ([`PoissonDataset::npz`]).
    pub fn npz(self, split: &str) -> String {
        match self {
            Self::Poisson(set) => set.npz(split),
            Self::Laplace(set) => set.npz(split),
        }
    }

    /// The `.json` sidecar of one split ([`PoissonDataset::json`]).
    pub fn json(self, split: &str) -> String {
        match self {
            Self::Poisson(set) => set.json(split),
            Self::Laplace(set) => set.json(split),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_names_its_split_files() {
        let set = PoissonSet { n: 129, k: 32 };
        assert_eq!(set.stem("test"), "poisson_n129_K32_test");
        assert_eq!(set.npz("train"), "poisson_n129_K32_train.npz");
        assert_eq!(set.json("train"), "poisson_n129_K32_train.json");
    }

    #[test]
    fn poisson3d_names() {
        let set = Poisson3dSet { n: 65, k: 32 };
        assert_eq!(set.stem("test"), "poisson3d_n65_K32_test");
        assert_eq!(set.npz("train"), "poisson3d_n65_K32_train.npz");
        assert_eq!(set.json("train"), "poisson3d_n65_K32_train.json");
        for set in GENERATED_3D {
            assert_eq!(set.k, (set.n - 1) / 2, "n = {}", set.n);
        }
        // No 3D file takes a 2D name.
        for set3 in GENERATED_3D {
            for set2 in GENERATED {
                for split in SPLITS {
                    assert_ne!(set3.npz(split), set2.npz(split));
                }
            }
        }
    }

    #[test]
    fn stage_finds_each_stage_and_rejects_other_n() {
        for set in STAGES {
            assert_eq!(stage(set.n).unwrap(), set);
        }
        let msg = stage(33).unwrap_err().to_string();
        assert!(msg.contains("[65, 129, 257]"), "{msg}");
    }

    #[test]
    fn laplace3d_names() {
        let set = Laplace3dSet { n: 65, k: 32 };
        assert_eq!(set.stem("test"), "laplace3d_n65_K32_test");
        assert_eq!(set.npz("train"), "laplace3d_n65_K32_train.npz");
        assert_eq!(set.json("train"), "laplace3d_n65_K32_train.json");
        for set in GENERATED_LAPLACE_3D {
            assert_eq!(set.k, (set.n - 1) / 2, "n = {}", set.n);
            for split in SPLITS {
                let poisson = GENERATED.iter().map(|p| p.npz(split));
                let poisson3d = GENERATED_3D.iter().map(|p| p.npz(split));
                assert!(poisson.chain(poisson3d).all(|p| p != set.npz(split)));
            }
        }
    }

    #[test]
    fn dataset_3d_lookup_and_files() {
        for (laplace, sets) in [
            (false, GENERATED_3D.map(Dataset3d::Poisson)),
            (true, GENERATED_LAPLACE_3D.map(Dataset3d::Laplace)),
        ] {
            for set in sets {
                let n = match set {
                    Dataset3d::Poisson(s) => s.n,
                    Dataset3d::Laplace(s) => s.n,
                };
                assert_eq!(Dataset3d::lookup(laplace, n).unwrap(), set);
                assert_eq!(set.is_laplace(), laplace);
                for split in SPLITS {
                    assert_eq!(Dataset3d::of_file(&set.npz(split)), Some(set));
                    assert!(
                        set.json(split)
                            .ends_with(&format!("_K{}_{split}.json", set.k()))
                    );
                }
            }
        }
        assert_eq!(Dataset3d::of_file("poisson_n65_K32_test.npz"), None);
        let msg = Dataset3d::lookup(true, 129).unwrap_err().to_string();
        assert!(
            msg.contains("Laplace set with n = 129") && msg.contains("[33, 65]"),
            "{msg}"
        );
    }

    #[test]
    fn set_3d_finds_each_set_and_rejects_other_n() {
        for set in GENERATED_3D {
            assert_eq!(set_3d(set.n).unwrap(), set);
        }
        let msg = set_3d(129).unwrap_err().to_string();
        assert!(msg.contains("n = 129") && msg.contains("[33, 65]"), "{msg}");
    }
}
