//! The driver `generate_poisson3d` and `generate_laplace3d` share (3D CL5.1d, CL5.1c review
//! F4): a train and a test split of every catalogued set, or of the n given on the command
//! line, written to `datasets/poisson/`. Included as `#[path] mod`; not an example.

use ndarray::Ix3;
use sciml_rs::neural_operators::data::catalogue::{GENERATED_3D, GENERATED_LAPLACE_3D};
use sciml_rs::neural_operators::data::catalogue::{PoissonDataset, Problem3d, SPLITS};
use sciml_rs::neural_operators::pde::poisson::dataset::{
    SplitKind, SplitSpec, generate_split, write_split_files,
};
use sciml_rs::neural_operators::pde::poisson::laplace_dataset3d::Laplace3d;
use sciml_rs::neural_operators::utils::backend::git_commit;
use std::path::Path;

/// Base seed of every training split: sample i uses seed TRAIN_SEED + i, as in 2D (the 3D
/// draws are on their own ChaCha8 stream, so the seeds never repeat a 2D sample).
const TRAIN_SEED: u64 = 0;
/// Base seed of every test split, far from the training seeds, the same at every n.
const TEST_SEED: u64 = 1_000_000;
const N_TRAIN: usize = 1000;
const N_TEST: usize = 200;

/// Generates and writes the splits of `problem`'s sets whose n is on the command line (all
/// of them without arguments).
///
/// # Panics
/// If an argument is not a number, no set has a given n, or a split fails its label check
/// or cannot be written.
pub fn generate(problem: Problem3d) {
    // the one place a split kind meets its catalogue
    match problem {
        Problem3d::Poisson => generate_sets::<Ix3, false>(&GENERATED_3D, problem),
        Problem3d::Laplace => generate_sets::<Laplace3d, true>(&GENERATED_LAPLACE_3D, problem),
    }
}

/// [`generate`] for the split kind `K` of the sets `catalogue`.
fn generate_sets<K: SplitKind, const LAPLACE: bool>(
    catalogue: &[PoissonDataset<3, LAPLACE>],
    problem: Problem3d,
) {
    let only: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| {
            a.parse()
                .unwrap_or_else(|_| panic!("expected n, got {a:?}"))
        })
        .collect();
    let sets: Vec<_> = catalogue
        .iter()
        .copied()
        .filter(|set| only.is_empty() || only.contains(&set.n))
        .collect();
    assert!(
        !sets.is_empty(),
        "no 3D {} set with n in {only:?}; expected some of {:?}",
        problem.name(),
        catalogue.iter().map(|set| set.n).collect::<Vec<_>>()
    );
    let out = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("datasets")
        .join("poisson");
    let commit = git_commit();
    println!("writing to {} (commit {commit})", out.display());

    for set in sets {
        // a kind paired with the other problem's catalogue fails here, before any work
        assert_eq!(
            K::stem(set.n, set.k, "train"),
            set.stem("train"),
            "split kind and catalogue disagree"
        );
        for (name, (base_seed, count)) in SPLITS
            .into_iter()
            .zip([(TRAIN_SEED, N_TRAIN), (TEST_SEED, N_TEST)])
        {
            let spec = SplitSpec::of_set(set, base_seed, count);
            let n = set.n;
            let split =
                generate_split::<K>(&spec).unwrap_or_else(|e| panic!("{name} at n = {n}: {e}"));
            let (npz, _) = write_split_files(&out, name, &split, &commit)
                .unwrap_or_else(|e| panic!("writing {name} at n = {n}: {e}"));
            let mb = std::fs::metadata(&npz).map_or(f64::NAN, |m| m.len() as f64 / 1e6);
            println!(
                "n = {n:2}, K = {:2}, {name:5} N = {count:4}: label check max {:.1e} mean {:.1e} \
                 ({}), error 2 max {:.1e} mean {:.1e}, {:.2} s, {mb:.1} MB",
                split.k,
                split.label_check.max,
                split.label_check.mean,
                if split.label_check_enforced {
                    "enforced"
                } else {
                    "recorded"
                },
                split.error2.max,
                split.error2.mean,
                split.wall_time.as_secs_f64(),
            );
        }
    }
}
