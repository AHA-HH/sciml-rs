//! The metric study of the fitted residual preconditioner (fitted-residual CF0.3,
//! `docs/design/fitted-residual-preconditioner.md` §15): whether a metric M_α made from the map
//! f → u, exact, fitted to the run's labels or probed, helps Gauss–Newton's solve or gradient
//! descent on the data loss of trained Poisson FNOs, against no metric, the labels' covariance,
//! the labels' span and the kernel's own sine diagonal. Definitions and the rules of the
//! verdicts: `docs/fitted-residual/tasks/CF0.3.md`.
//!
//! Run with (release, `--features datagen`):
//! - `cargo run … --example metric_study -- measure <out_dir> <s> <kernels_dir> <run_dir> ...`:
//!   reads the dense blocks `<kernels_dir>/<run>_s<s>/K<i><j>.npy` that `ntk_study -- kernels`
//!   writes, and writes `<out_dir>/<run>_s<s>.tsv` and `.facts.tsv`; finished matrices are kept.
//!   About 5 GB of memory at s = 64. Needs stage 3 in `datasets/poisson/`.
//! - `cargo run … --example metric_study -- tables <out.md> <measured.tsv> ...`: the tables and
//!   the verdicts, a column or a group of rows per file, in the order given.

mod linalg;
mod metrics;
mod solve;
mod tables;

use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use burn::prelude::*;
use ndarray::{Array1, Array2, Axis, ShapeBuilder, s};
use ndarray_npy::read_npy;
use sciml_rs::neural_operators::{
    data::{
        catalogue::stage,
        dataset::OperatorDataset,
        device_batcher::device_loader,
        loaders::poisson::{PoissonConfig, load_poisson_uniform, subset_indices},
        transforms::normalizers::FlatDecoder,
    },
    models::fno::FNO,
    optim::gauss_newton::LeastSquares,
    runs::RunDir,
    training::gn::GridResidual,
};

use linalg::{gaussian, solve_spd};
use metrics::{
    Arm, Facts, Family, Pairs, decay, exact_map, families, lowest_weight, normalised, sine_basis,
};
use solve::{Column, Damping, cg, descent, kappas, rotate, rotate_vector, step_error};
use tables::Row;

/// The powers of the metric (proposal D12) and the labels' tolerances (D14).
const ALPHAS: [f64; 5] = [0.5, 1.0, 1.5, 2.0, 3.0];
const TAUS: [f64; 3] = [1e-2, 1e-4, 1e-6];
/// The tolerance D14's rule admits.
const JUDGED_TAU: f64 = 1e-2;
/// The batch size and the damping of CK0.3: λ acts as the shift Bλ. The first λ is not judged.
const B: f64 = 100.0;
const LAMBDAS: [f64; 3] = [1e-2, 1e-5, 1e-8];
/// CG's relative residual and M0's cap (CK0.3's).
const CG_TOL: f64 = 1e-2;
const CG_CAP: usize = 5000;
/// The hierarchical form (CF0.2's) and `peel`'s oversampling (D17).
const LEAF: usize = 64;
const RANK: usize = 20;
const OVERSAMPLING: usize = 10;
/// The ridges ρ ‖F‖_F² tried for the fit.
const RIDGES: [f64; 5] = [1e-8, 1e-6, 1e-4, 1e-2, 1.0];
/// Samples with kernels, the first of Phase 7's subset 0 of 100.
const SAMPLES: usize = 4;
const POPULATION: usize = 1000;
const SUBSET_SIZE: usize = 100;

/// The systems and right-hand sides (the run's own error, or white) of [`Row::counts`].
const SYSTEMS: [(Damping, bool); 4] = [
    (Damping::Preconditioner, false),
    (Damping::Preconditioner, true),
    (Damping::InLoss, false),
    (Damping::InLoss, true),
];

/// The samples of each matrix at grid `s`: all of them, or pairs with sample 0 where CK0.3 formed
/// only those cross blocks.
fn matrices(s: usize) -> Vec<Vec<usize>> {
    if s < 64 {
        vec![(0..SAMPLES).collect()]
    } else {
        (1..SAMPLES).map(|j| vec![0, j]).collect()
    }
}

/// The matrix [K_ij] of `samples` (ascending), column-major.
fn kernel(dir: &Path, samples: &[usize], n: usize) -> Array2<f64> {
    let mut k = Array2::zeros((samples.len() * n, samples.len() * n).f());
    let range = |i: usize| i * n..(i + 1) * n;
    for (b, j) in samples.iter().enumerate() {
        for (a, i) in samples[..=b].iter().enumerate() {
            let path = dir.join(format!("K{i}{j}.npy"));
            let block: Array2<f64> =
                read_npy(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            k.slice_mut(s![range(a), range(b)]).assign(&block);
            k.slice_mut(s![range(b), range(a)]).assign(&block.t());
        }
    }
    k
}

/// The run's relative errors e on the kernels' samples at grid `s`, `[SAMPLES, s²]`, its
/// training pairs and the test pairs.
fn load(dir: &Path, s: usize) -> (Array2<f64>, Pairs, Pairs) {
    let run = RunDir::open(dir).unwrap_or_else(|e| panic!("open {}: {e}", dir.display()));
    let config: PoissonConfig = run.data_config().expect("the run's data config");
    let config = config.with_s(Some(s));
    let set = stage(config.n).unwrap_or_else(|e| panic!("{e}"));
    let datasets = Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/poisson");
    let (train, _, normalizers) = load_poisson_uniform::<f32>(
        datasets.join(set.npz("train")),
        datasets.join(set.npz("test")),
        &config,
    )
    .unwrap_or_else(|e| panic!("load stage {} at s = {s}: {e}", config.n));
    // The run's rows of the split, and the kernels' samples among them.
    let trained: Option<Vec<usize>> = config.subset.as_ref().map(|subset| {
        assert!(subset.seed == 0 && subset.population == POPULATION);
        subset.rows(config.base.n_train).expect("the run's subset")
    });
    let picked = match &trained {
        Some(_) => (0..SAMPLES).collect(),
        None => subset_indices(POPULATION, SUBSET_SIZE, 0)[..SAMPLES].to_vec(),
    };

    let device = Device::default();
    let model: FNO<4> = run
        .load_model(&device)
        .unwrap_or_else(|e| panic!("load the model: {e}"));
    let decoder = FlatDecoder::new(&normalizers.y, &device);
    let problem = GridResidual::<4, 3>::new(Some(&decoder));
    let pick = |a: &ndarray::ArrayD<f32>| a.select(Axis(0), &picked);
    let data = OperatorDataset::new(pick(train.inputs()), pick(train.targets()));
    let batches = device_loader::<4, 3, f32>(&data, &device, 1, None);
    let errors: Vec<f64> = batches
        .iter()
        .flat_map(|batch| {
            let batch = batch.unwrap_or_else(|e| panic!("batch a sample: {e}"));
            let e = problem.residual(&model, &batch).into_data();
            e.try_to_vec::<f32>().expect("f32 residuals")
        })
        .map(f64::from)
        .collect();
    let errors = Array2::from_shape_vec((SAMPLES, s * s), errors).expect("[SAMPLES, s²]");
    let pairs = Pairs::load(&datasets, set, "train", s, POPULATION, trained.as_deref());
    let held_out = Pairs::load(&datasets, set, "test", s, config.base.n_test, None);
    (errors, pairs, held_out)
}

/// The rows of `family` on the matrix `k` of the samples `id`, `e` their errors; `caps[λ][white or
/// own]` the most CG iterations.
fn measure_family(
    id: &str,
    k: &Array2<f64>,
    e: &Array1<f64>,
    family: &Family,
    caps: &[[usize; 2]; LAMBDAS.len()],
) -> Vec<Row> {
    let n = k.nrows();
    let a = rotate(k.view(), family.v.view());
    let e = rotate_vector(e.view(), family.v.view());
    let blocks = n / family.v.nrows();
    let white = gaussian(n, 1, 0).remove_axis(Axis(1));
    // m^½ on every sample, per arm and per shift it depends on.
    let roots: Vec<(usize, Array1<f64>)> = family
        .arms
        .iter()
        .enumerate()
        .flat_map(|(i, arm)| arm.m.iter().map(move |m| (i, m)))
        .map(|(i, m)| {
            (
                i,
                (0..blocks)
                    .flat_map(|_| m.iter().map(|m| m.sqrt()))
                    .collect(),
            )
        })
        .collect();
    // The entry of `roots` for an arm and a shift.
    let at = |arm: usize, l: usize| {
        let first = roots.iter().position(|r| r.0 == arm).expect("an arm's m");
        first + l.min(family.arms[arm].m.len() - 1)
    };
    let distinct: Vec<&Array1<f64>> = roots.iter().map(|r| &r.1).collect();
    let gd = descent(a.view(), &distinct, &e);

    let mut rows = Vec::new();
    let mut columns = Vec::new();
    let mut slots = Vec::new(); // the row and the place in its counts of each column
    for (l, lambda) in LAMBDAS.into_iter().enumerate() {
        let c = B * lambda;
        let d: Vec<&Array1<f64>> = (0..family.arms.len()).map(|i| distinct[at(i, l)]).collect();
        let mut shifted = a.clone();
        shifted.diag_mut().mapv_inplace(|x| x + c);
        let inverse = solve_spd(shifted.view(), Array2::eye(n).view());
        drop(shifted);
        let kappa = kappas(a.view(), inverse.view(), c, &d);
        drop(inverse);
        for (i, arm) in family.arms.iter().enumerate() {
            let judged = arm.tau.is_nan() || arm.tau == JUDGED_TAU;
            let step = if judged && l > 0 {
                step_error(a.view(), d[i], c, &e)
            } else {
                f64::NAN
            };
            for (slot, (damping, own)) in SYSTEMS.into_iter().enumerate() {
                // The sweep over τ reports the first count only.
                if judged || slot == 0 {
                    slots.push((rows.len(), slot));
                    columns.push(Column {
                        d: d[i],
                        damping,
                        c,
                        b: if own { &e * d[i] } else { white.clone() },
                        unscaled_stop: own && damping == Damping::Preconditioner,
                        cap: caps[l][usize::from(own)],
                    });
                }
            }
            rows.push(Row {
                matrix: id.into(),
                arm: arm.name.into(),
                alpha: arm.alpha,
                tau: arm.tau,
                lambda,
                kappa: kappa[i],
                counts: [f64::NAN; 4],
                step,
                descent: gd[at(i, l)],
            });
        }
    }
    for ((row, slot), count) in slots.into_iter().zip(cg(a.view(), &columns)) {
        rows[row].counts[slot] = count as f64;
    }
    rows
}

/// C1 on the mean sine diagonal `d` of the matrix's samples.
fn sine_family(v: Array2<f64>, d: &Array1<f64>, s: usize) -> Family {
    let weight = lowest_weight(v.view(), s);
    let m = LAMBDAS.map(|l| normalised(d.mapv(|d| (d + B * l).recip()), &weight));
    let arm = Arm {
        name: "C1",
        alpha: f64::NAN,
        tau: f64::NAN,
        m: m.into(),
    };
    Family { v, arms: vec![arm] }
}

/// Mex_α with C1's shift, (d₁₁M_α⁻¹ + c)⁻¹, for each arm of `exact`.
fn add_shifted(exact: &mut Family, d11: f64, s: usize) {
    let weight = lowest_weight(exact.v.view(), s);
    exact.arms.retain(|arm| arm.name == "Mex");
    let shifted: Vec<Arm> = exact
        .arms
        .iter()
        .map(|arm| Arm {
            name: "Mex, shifted",
            alpha: arm.alpha,
            tau: f64::NAN,
            m: LAMBDAS
                .map(|l| normalised(arm.m[0].mapv(|m| (d11 / m + B * l).recip()), &weight))
                .into(),
        })
        .collect();
    exact.arms.extend(shifted);
}

/// Every matrix of one run at grid `s` that `out` does not hold yet.
fn measure(out: &Path, s: usize, kernels: &Path, run: &Path) {
    let name = run.file_name().expect("a run directory").to_string_lossy();
    let name = format!("{name}_s{s}");
    let (path, n) = (out.join(format!("{name}.tsv")), s * s);
    let done = if path.exists() {
        tables::read_rows(&path)
    } else {
        Vec::new()
    };
    let id = |samples: &[usize]| samples.iter().map(usize::to_string).collect::<String>();
    let missing: Vec<Vec<usize>> = matrices(s)
        .into_iter()
        .filter(|m| !done.iter().any(|row| row.matrix == id(m)))
        .collect();
    if missing.is_empty() {
        return;
    }
    let start = Instant::now();
    let (errors, pairs, held_out) = load(run, s);
    let (mut families, mut facts) = families(exact_map(129, s).view(), &pairs, &held_out, s);
    println!(
        "{name}: the families, {:.0} s",
        start.elapsed().as_secs_f64()
    );
    let kernels = kernels.join(&name);
    let sine = sine_basis(s);
    let diagonals: Vec<Array1<f64>> = (0..SAMPLES)
        .map(|i| {
            let k = kernel(&kernels, &[i], n);
            let kv = linalg::dot(k.view(), sine.view());
            (&kv * &sine).sum_axis(Axis(0))
        })
        .collect();
    for (i, d) in diagonals.iter().enumerate() {
        for (modes, most) in [("k, l ≤ 12", 12), ("all", s)] {
            let (p, r) = decay(d, s, most);
            facts.push((format!("p of sample {i}, {modes}"), p));
            facts.push((format!("its correlation, sample {i}, {modes}"), r));
        }
    }
    write_facts(&out.join(format!("{name}.facts.tsv")), &facts);

    for samples in missing {
        let start = Instant::now();
        let k = kernel(&kernels, &samples, n);
        let e: Array1<f64> = samples
            .iter()
            .flat_map(|&i| errors.row(i).to_vec())
            .collect();
        let mean = samples.iter().map(|&i| &diagonals[i]);
        let mean = mean.fold(Array1::zeros(n), |sum, d| sum + d) / samples.len() as f64;
        add_shifted(&mut families[0], mean[s + 1], s);
        let id = id(&samples);
        let none = Family {
            v: Array2::eye(n),
            arms: vec![Arm {
                name: "M0",
                alpha: 0.0,
                tau: f64::NAN,
                m: vec![Array1::ones(n)],
            }],
        };
        let mut rows = measure_family(&id, &k, &e, &none, &[[CG_CAP; 2]; LAMBDAS.len()]);
        let caps = std::array::from_fn(|l| [0, 1].map(|own| rows[l].counts[own] as usize));
        println!(
            "{name} {id}: M0 {caps:?}, {:.0} s",
            start.elapsed().as_secs_f64()
        );
        let own = sine_family(sine.clone(), &mean, s);
        for family in std::iter::once(&own).chain(&families) {
            rows.extend(measure_family(&id, &k, &e, family, &caps));
            println!(
                "{name} {id}: {}, {:.0} s",
                family.arms[0].name,
                start.elapsed().as_secs_f64()
            );
        }
        // In one write, so that a matrix is there whole or not at all.
        let text: String = rows.iter().map(Row::line).collect();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        file.write_all(text.as_bytes()).expect("write the rows");
    }
}

fn write_facts(path: &Path, facts: &Facts) {
    let text: String = facts
        .iter()
        .map(|(name, value)| format!("{name}\t{value:e}\n"))
        .collect();
    std::fs::write(path, text).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["measure", out, s, kernels, ref runs @ ..] if !runs.is_empty() => {
            std::fs::create_dir_all(out).expect("create the output directory");
            let s = s.parse().expect("s is a grid size");
            for run in runs {
                measure(Path::new(out), s, Path::new(kernels), Path::new(run));
            }
        }
        ["tables", out, ref files @ ..] if !files.is_empty() => {
            tables::write(Path::new(out), files);
        }
        _ => panic!(
            "usage: metric_study measure <out_dir> <s> <kernels_dir> <run_dir> ... \
             | tables <out.md> <measured.tsv> ..."
        ),
    }
}
