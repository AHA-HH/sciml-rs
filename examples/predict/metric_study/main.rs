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

mod data;
mod linalg;
mod metrics;
mod solve;
mod tables;

use std::path::Path;
use std::time::Instant;

use ndarray::{Array1, Array2, Axis};

use data::{id, kernel, load, matrices};
use linalg::{gaussian, solve_spd};
use metrics::{Arm, Basis, Facts, Family, decay, exact_map, families, sine_basis};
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
/// CG's relative residual and its cap (CK0.3's).
const CG_TOL: f64 = 1e-2;
const CG_CAP: usize = 5000;
/// The hierarchical form (CF0.2's) and `peel`'s oversampling (D17).
const LEAF: usize = 64;
const RANK: usize = 20;
const OVERSAMPLING: usize = 10;
/// The ridges ρ ‖F‖_F² tried for the fit.
const RIDGES: [f64; 5] = [1e-8, 1e-6, 1e-4, 1e-2, 1.0];
/// The places in [`Row::counts`]: M as a preconditioner, then in the loss (V1).
const WHITE: usize = 0;
const OWN: usize = 1;
const V1_WHITE: usize = 2;
const V1_OWN: usize = 3;
/// The system of each of them, and whether its right-hand side is the run's own error or white.
const SYSTEMS: [(Damping, bool); 4] = {
    let mut systems = [(Damping::Preconditioner, false); 4];
    systems[OWN] = (Damping::Preconditioner, true);
    systems[V1_WHITE] = (Damping::InLoss, false);
    systems[V1_OWN] = (Damping::InLoss, true);
    systems
};

/// The rows of `arms` on the matrix `k` of the samples `id`, `e` their errors.
fn measure_arms(
    id: &str,
    k: &Array2<f64>,
    e: &Array1<f64>,
    basis: &Basis,
    arms: &[Arm],
) -> Vec<Row> {
    let (n, block) = (k.nrows(), basis.v.nrows());
    let a = rotate(k.view(), basis.v.view());
    let e = rotate_vector(e.view(), basis.v.view());
    let white = gaussian(n, 1, 0).remove_axis(Axis(1));
    // m^½ on every sample, per shift and arm.
    let roots = LAMBDAS.map(|lambda| -> Vec<Array1<f64>> {
        let root = |arm| {
            let m = basis.eigenvalues(arm, B * lambda);
            Array1::from_shape_fn(n, |p| m[p % block].sqrt())
        };
        arms.iter().map(root).collect()
    });
    // Descent has no damping: a shifted arm's is that of the least shift.
    let gd = descent(a.view(), &roots[LAMBDAS.len() - 1], &e);

    let mut rows = Vec::new();
    let mut columns = Vec::new();
    let mut slots = Vec::new(); // the row and the place in its counts of each column
    for (lambda, d) in LAMBDAS.into_iter().zip(&roots) {
        let c = B * lambda;
        let mut shifted = a.clone();
        shifted.diag_mut().mapv_inplace(|x| x + c);
        let inverse = solve_spd(shifted.view(), Array2::eye(n).view());
        let inverse = inverse.expect("K + cI is positive definite");
        drop(shifted);
        let kappa = kappas(a.view(), inverse.view(), c, d);
        drop(inverse);
        for (i, arm) in arms.iter().enumerate() {
            let judged = arm.tau.is_nan() || arm.tau == JUDGED_TAU;
            let step = if judged && lambda < LAMBDAS[0] {
                step_error(a.view(), &d[i], c, &e)
            } else {
                f64::NAN
            };
            for (slot, (damping, own)) in SYSTEMS.into_iter().enumerate() {
                // The sweep over τ reports the first count only.
                if judged || slot == WHITE {
                    slots.push((rows.len(), slot));
                    columns.push(Column {
                        d: &d[i],
                        damping,
                        c,
                        b: if own { &e * &d[i] } else { white.clone() },
                        unscaled_stop: own && damping == Damping::Preconditioner,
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
                descent: gd[i],
            });
        }
    }
    for ((row, slot), count) in slots.into_iter().zip(cg(a.view(), &columns)) {
        rows[row].counts[slot] = count as f64;
    }
    rows
}

/// Every matrix of one run at grid `s` that `out` does not hold yet.
fn measure(out: &Path, s: usize, kernels: &Path, run: &Path) {
    let name = run.file_name().expect("a run directory").to_string_lossy();
    let name = format!("{name}_s{s}");
    let (path, n) = (out.join(format!("{name}.tsv")), s * s);
    let mut done = if path.exists() {
        tables::read_rows(&path)
    } else {
        Vec::new()
    };
    let missing: Vec<Vec<usize>> = matrices(s)
        .into_iter()
        .filter(|m| !done.iter().any(|row| row.matrix == id(m)))
        .collect();
    if missing.is_empty() {
        return;
    }
    let start = Instant::now();
    let seconds = |start: Instant| start.elapsed().as_secs_f64();
    let (errors, pairs) = load(run, s);
    let (exact, others, mut facts) = families(exact_map(129, s).view(), &pairs, s);
    println!("{name}: the families, {:.0} s", seconds(start));
    let kernels = kernels.join(&name);
    let sine = sine_basis(s);
    let diagonals = [0, 1, 2, 3].map(|i| {
        let k = kernel(&kernels, &[i], n);
        (&linalg::dot(k.view(), sine.view()) * &sine).sum_axis(Axis(0))
    });
    drop(sine);
    for (i, d) in diagonals.iter().enumerate() {
        for (modes, most) in [("k, l ≤ 12", 12), ("all", s)] {
            let (p, r) = decay(d, s, most);
            facts.push((format!("p of sample {i}, {modes}"), p));
            facts.push((format!("its correlation, sample {i}, {modes}"), r));
        }
    }
    write_facts(&out.join(format!("{name}.facts.tsv")), &facts);

    for samples in missing {
        let (start, id) = (Instant::now(), id(&samples));
        let k = kernel(&kernels, &samples, n);
        let e: Array1<f64> = samples
            .iter()
            .flat_map(|&i| errors.row(i).to_vec())
            .collect();
        let sum = samples.iter().map(|&i| &diagonals[i]);
        let sum = sum.fold(Array1::zeros(n), |sum, d| sum + d);
        let mean: Array1<f64> = sum / samples.len() as f64;
        let mut measured = |basis: &Basis, arms: &[Arm]| {
            let rows = measure_arms(&id, &k, &e, basis, arms);
            println!(
                "{name} {id}: {}, {:.0} s, white {:?}",
                arms[0].name,
                seconds(start),
                rows.iter()
                    .step_by(arms.len())
                    .map(|r| r.counts[WHITE])
                    .collect::<Vec<_>>()
            );
            done.extend(rows);
        };
        let exact_arms = exact.with_shifted(mean[s + 1]);
        for family in [Family::none(s), Family::sine(mean, s)] {
            measured(&family.basis, &family.arms);
        }
        measured(&exact.basis, &exact_arms);
        for family in &others {
            measured(&family.basis, &family.arms);
        }
        // Through a second file, so that a matrix is there whole or not at all.
        let part = path.with_extension("part");
        let text: String = done.iter().map(Row::line).collect();
        std::fs::write(&part, text).expect("write the rows");
        std::fs::rename(&part, &path).expect("rename the rows");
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

#[cfg(test)]
mod tests {
    use super::metrics::Spectrum;
    use super::*;

    /// Each row holds the measures of its own arm, shift and system, taken alone.
    #[test]
    fn a_row_holds_its_own_arms_measures() {
        let (s, n) = (4, 32); // two samples
        let g = gaussian(n, n, 1);
        let k = linalg::dot(g.view(), g.t()) / n as f64 + Array2::<f64>::eye(n) * 0.2;
        let e = gaussian(n, 1, 2).remove_axis(Axis(1));
        let family = Family::sine(Array1::linspace(40.0, 1.0, s * s), s);
        let mut arms = family.arms.clone();
        for (name, tau) in [("fixed", f64::NAN), ("swept", TAUS[1])] {
            arms.push(Arm {
                name,
                tau,
                spectrum: Spectrum::Fixed(Array1::linspace(1.0, 9.0, s * s)),
                ..arms[0].clone()
            });
        }
        let rows = measure_arms("01", &k, &e, &family.basis, &arms);
        assert_eq!(rows.len(), arms.len() * LAMBDAS.len());
        let a = rotate(k.view(), family.basis.v.view());
        let e = rotate_vector(e.view(), family.basis.v.view());
        let root = |arm: &Arm, lambda: f64| {
            let m = family.basis.eigenvalues(arm, B * lambda);
            Array1::from_shape_fn(n, |p| m[p % (s * s)].sqrt())
        };
        let close = |x: f64, y: f64| (x / y - 1.0).abs() < 1e-3;
        for (row, i) in rows.iter().zip(0..) {
            let (arm, lambda) = (&arms[i % arms.len()], LAMBDAS[i / arms.len()]);
            assert_eq!((row.arm.as_str(), row.lambda), (arm.name, lambda));
            let (d, c, swept) = (root(arm, lambda), B * lambda, arm.name == "swept");
            for (slot, (damping, own)) in SYSTEMS.into_iter().enumerate() {
                let white = gaussian(n, 1, 0).remove_axis(Axis(1));
                let column = Column {
                    d: &d,
                    damping,
                    c,
                    b: if own { &e * &d } else { white },
                    unscaled_stop: slot == OWN,
                };
                if swept && slot != WHITE {
                    assert!(row.counts[slot].is_nan());
                } else {
                    assert_eq!(row.counts[slot], cg(a.view(), &[column])[0] as f64);
                }
            }
            let system = linalg::scaled((&a + &(Array2::<f64>::eye(n) * c)).view(), &d, &d);
            let w = linalg::eigh(system.view()).0;
            assert!(close(row.kappa, w[n - 1] / w[0]));
            if swept || lambda == LAMBDAS[0] {
                assert!(row.step.is_nan());
            } else {
                assert!(close(row.step, step_error(a.view(), &d, c, &e)));
            }
            // The least shift's metric at every λ.
            let last = root(arm, LAMBDAS[LAMBDAS.len() - 1]);
            let alone = descent(a.view(), &[last], &e)[0];
            assert!(row.descent.iter().zip(alone).all(|(&x, y)| close(x, y)));
        }
    }
}
