//! The measurements on a directory of kernel blocks, resumable, and their tables.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use ndarray::{Array2, ArrayView2, s};
use ndarray_npy::read_npy;
use sciml_rs::neural_operators::hmatrix::ClusterTree;

use super::linalg::*;
use super::{
    BUDGET, LAMBDAS, LEAF, SAMPLES, SWEEP, SWEEP_OVERSAMPLING, TOLERANCES, cross_pairs, shifts,
};

/// The columns of the batch's matrix within [`BUDGET`]: one is a VJP on its sample and a J v on
/// all of them, (1 + [`SAMPLES`])/2 single-sample products K v.
const BATCH_COLUMNS: usize = 2 * BUDGET / (1 + SAMPLES);

/// One kernel directory's finished measurements, `measurements.tsv` in it: a line per
/// measurement, appended as it is made, so that a rerun skips it.
struct Store {
    path: PathBuf,
    done: BTreeMap<String, Vec<f64>>,
}

impl Store {
    fn open(dir: &Path) -> Self {
        let path = dir.join("measurements.tsv");
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        // An interrupted write leaves a last line without its end: drop it.
        let whole = &text[..text.rfind('\n').map_or(0, |i| i + 1)];
        std::fs::write(&path, whole).expect("write the measurements");
        let done = whole
            .lines()
            .map(|line| {
                let (key, values) = line.split_once('\t').expect("key, tab, values");
                let values = values.split(' ').map(|v| v.parse().expect("a number"));
                (key.to_owned(), values.collect())
            })
            .collect();
        Self { path, done }
    }

    fn has(&self, key: &str) -> bool {
        self.done.contains_key(key)
    }

    fn get(&self, key: &str) -> &[f64] {
        self.done
            .get(key)
            .unwrap_or_else(|| panic!("{}: no {key:?}", self.path.display()))
    }

    /// The values at `index` of the measurements "`prefix` <sample or samples>", or of
    /// `prefix` itself.
    fn column(&self, prefix: &str, index: usize) -> Vec<f64> {
        let of = |key: &str| key == prefix || key.rsplit_once(' ').is_some_and(|k| k.0 == prefix);
        let found = self.done.iter().filter(|(key, _)| of(key));
        let values: Vec<f64> = found.map(|(_, v)| v[index]).collect();
        assert!(!values.is_empty(), "no measurement {prefix:?}");
        values
    }

    fn put(&mut self, key: &str, values: Vec<f64>) {
        let text: Vec<String> = values.iter().map(|v| format!("{v:e}")).collect();
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&self.path)
            .expect("open the measurements");
        file.write_all(format!("{key}\t{}\n", text.join(" ")).as_bytes())
            .expect("append a measurement");
        println!("{} {key}", self.path.display());
        self.done.insert(key.to_owned(), values);
    }

    fn measure(&mut self, key: &str, values: impl FnOnce() -> Vec<f64>) {
        if !self.has(key) {
            self.put(key, values());
        }
    }

    /// The preconditioner `build` gives, measured against each (key, kernel) not yet done.
    fn arm<'a>(
        &mut self,
        targets: impl IntoIterator<Item = (String, ArrayView2<'a, f64>)>,
        build: impl FnOnce() -> Precond,
    ) {
        let todo: Vec<_> = targets.into_iter().filter(|(k, _)| !self.has(k)).collect();
        if !todo.is_empty() {
            let p = build();
            for (key, kernel) in todo {
                self.put(&key, p.measure(kernel, &shifts()));
            }
        }
    }
}

/// A kernel directory `<run>_s<s>`: its path, the run's name and s.
struct Kernels {
    dir: PathBuf,
    run: String,
    s: usize,
}

impl Kernels {
    fn open(dir: &Path) -> Self {
        let name = dir.file_name().expect("a directory").to_string_lossy();
        let (run, s) = name.rsplit_once("_s").expect("<run>_s<s>");
        Self {
            dir: dir.to_path_buf(),
            run: run.to_owned(),
            s: s.parse().expect("the grid size"),
        }
    }

    fn block(&self, i: usize, j: usize) -> Array2<f64> {
        let path = self.dir.join(format!("K{i}{j}.npy"));
        read_npy(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// Every measurement not yet in the directory's [`Store`].
    fn measure(&self) -> Store {
        let mut store = Store::open(&self.dir);
        let s = self.s;
        let own: Vec<Array2<f64>> = (0..SAMPLES).map(|i| self.block(i, i)).collect();
        let norm: Vec<f64> = own.iter().map(|k| frobenius(k.view())).collect();
        for (i, k) in own.iter().enumerate() {
            store.measure(&format!("spectrum {i}"), || spectrum(k.view()));
            store.measure(&format!("ranks {i}"), || ranks(k.view(), s));
        }
        for j in 0..SAMPLES {
            for i in 0..j {
                store.measure(&format!("spread {i}{j}"), || {
                    let scale = (norm[i] * norm[j]).sqrt();
                    let cosine = (&own[i] * &own[j]).sum() / (norm[i] * norm[j]);
                    vec![frobenius((&own[i] - &own[j]).view()) / scale, cosine]
                });
            }
        }
        for (i, j) in cross_pairs(s) {
            store.measure(&format!("cross {i}{j}"), || {
                vec![frobenius(self.block(i, j).view()) / (norm[i] * norm[j]).sqrt()]
            });
        }
        let (k1, p1) = affordable(s, 1);
        let (k3, p3) = affordable(s, SAMPLES - 1);
        for (j, k) in own.iter().enumerate() {
            let held_out = (j + 1) % SAMPLES;
            // One sample's kernel: for that sample (C3), and for another (C2 at b = 1).
            let both = |arm: &str| {
                [
                    (format!("own {arm} {j}"), k.view()),
                    (format!("one {arm} {held_out}"), own[held_out].view()),
                ]
            };
            store.arm([both("exact")[1].clone()], || Precond::new(k.view()));
            store.arm(both("peel"), || {
                Precond::new(peeled(k.view(), s, k1, p1).view())
            });
            store.arm(both("truncated"), || {
                Precond::new(truncated(k.view(), s, k1).view())
            });
            store.arm(both("nystrom"), || {
                Precond::new(nystrom(k.view(), BUDGET).view())
            });
        }
        for i in 0..SAMPLES {
            let target = |arm: &str| [(format!("mean {arm} {i}"), own[i].view())];
            let mean = mean_of(own.iter().enumerate().filter(|(j, _)| *j != i).map(|x| x.1));
            let mean = mean.view();
            store.arm(target("sine"), || sine_diagonal(mean, s));
            store.arm(target("exact"), || Precond::new(mean));
            store.arm(target("scaled"), || {
                Precond::new((&mean * (norm[i] / frobenius(mean))).view())
            });
            store.arm(target("peel"), || {
                Precond::new(peeled(mean, s, k3, p3).view())
            });
            store.arm(target("truncated"), || {
                Precond::new(truncated(mean, s, k3).view())
            });
            store.arm(target("nystrom"), || {
                Precond::new(nystrom(mean, BUDGET / (SAMPLES - 1)).view())
            });
        }
        if s < super::FEW_CROSS_FROM {
            self.measure_batch(&mut store, &own);
        }
        store
    }

    /// The whole [`SAMPLES`]-sample matrix [Kᵢⱼ] under block-diagonal preconditioners and a
    /// global Nyström one.
    fn measure_batch(&self, store: &mut Store, own: &[Array2<f64>]) {
        let n = self.s * self.s;
        let mut k = Array2::zeros((n * SAMPLES, n * SAMPLES));
        let mut set = |i: usize, j: usize, block: ArrayView2<f64>| {
            k.slice_mut(s![i * n..(i + 1) * n, j * n..(j + 1) * n])
                .assign(&block);
        };
        for (i, block) in own.iter().enumerate() {
            set(i, i, block.view());
        }
        for (i, j) in cross_pairs(self.s) {
            let block = self.block(i, j);
            set(i, j, block.view());
            set(j, i, block.t());
        }
        let mean = mean_of(own.iter());
        let target = |arm: &str| [(format!("batch {arm}"), k.view())];
        let repeat = |p: Precond| Precond::block_diagonal(&[&p; SAMPLES]);
        store.measure("batch none", || unpreconditioned(&eigh(k.view(), false).0));
        store.arm(target("sine"), || {
            repeat(sine_diagonal(mean.view(), self.s))
        });
        store.arm(target("exact mean"), || repeat(Precond::new(mean.view())));
        store.arm(target("exact own"), || {
            let own: Vec<Precond> = own.iter().map(|k| Precond::new(k.view())).collect();
            Precond::block_diagonal(&own.iter().collect::<Vec<_>>())
        });
        let (k1, p1) = affordable(self.s, 1);
        store.arm(target("peel"), || {
            repeat(Precond::new(peeled(own[0].view(), self.s, k1, p1).view()))
        });
        for (arm, columns) in [("nystrom", BUDGET), ("nystrom-budget", BATCH_COLUMNS)] {
            store.arm(target(arm), || {
                Precond::new(nystrom(k.view(), columns).view())
            });
        }
    }
}

fn mean_of<'a>(kernels: impl Iterator<Item = &'a Array2<f64>>) -> Array2<f64> {
    let kernels: Vec<_> = kernels.collect();
    let mut sum = kernels[0].clone();
    for k in &kernels[1..] {
        sum += *k;
    }
    sum / kernels.len() as f64
}

/// λ₁, λ₁₀, λ₁₀₀, λ₁₀₀₀ and λ_n of `k`, its eigenvalues above each shift, then
/// [`unpreconditioned`].
fn spectrum(k: ArrayView2<f64>) -> Vec<f64> {
    let (w, _) = eigh(k, false);
    let n = w.len();
    let mut out: Vec<f64> = [1, 10, 100, 1000, n].iter().map(|i| w[n - i]).collect();
    out.extend(
        shifts()
            .iter()
            .map(|c| w.iter().filter(|x| *x > c).count() as f64),
    );
    out.extend(unpreconditioned(&w));
    out
}

/// Per tolerance: the largest rank of each level with the singular values cut relative to
/// the block's largest, the same cut relative to ‖K‖₂, and the error of the first cut. Then
/// the errors at each rank of [`SWEEP`] of `from_dense`, of [`peel`] at p =
/// [`SWEEP_OVERSAMPLING`] and of [`peel`] at p = k.
fn ranks(k: ArrayView2<f64>, s: usize) -> Vec<f64> {
    let (w, _) = eigh(k, false);
    let top = w[w.len() - 1];
    let full = full_hodlr(k, s);
    let per_level = |rank: &dyn Fn(&[f64]) -> usize| -> Vec<f64> {
        full.blocks()
            .iter()
            .map(|level| {
                let ranks = level.iter().map(|b| rank(&singular_values(&b.lower)));
                ranks.max().expect("≥ 1 block") as f64
            })
            .collect()
    };
    let mut out = Vec::new();
    for tol in TOLERANCES {
        let block = |sv: &[f64]| above(sv, tol * sv.first().copied().unwrap_or(0.0));
        out.extend(per_level(&block));
        out.extend(per_level(&|sv| above(sv, tol * top)));
        out.push(rel_error(cut(&full, block).to_dense().view(), k));
    }
    let dense = SWEEP.map(|r| rel_error(cut(&full, |sv| r.min(sv.len())).to_dense().view(), k));
    out.extend(dense);
    out.extend(SWEEP.map(|r| rel_error(peeled(k, s, r, SWEEP_OVERSAMPLING).view(), k)));
    out.extend(SWEEP.map(|r| rel_error(peeled(k, s, r, r).view(), k)));
    out
}

pub fn tables(out: &Path, dirs: &[PathBuf]) {
    let measured: Vec<(Kernels, Store)> = dirs
        .iter()
        .map(|d| {
            let kernels = Kernels::open(d);
            let store = kernels.measure();
            (kernels, store)
        })
        .collect();
    std::fs::write(out, render(&measured)).expect("write the tables");
    println!("wrote {}", out.display());
}

fn sci(x: f64) -> String {
    format!("{x:.2e}")
}

fn count(x: f64) -> String {
    format!("{x:.0}")
}

fn geometric_mean(values: &[f64]) -> f64 {
    (values.iter().map(|v| v.ln()).sum::<f64>() / values.len() as f64).exp()
}

/// The geometric mean of `values` and, if they differ, their range.
fn summary(values: &[f64], show: impl Fn(f64) -> String) -> String {
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if lo == hi {
        return show(lo);
    }
    format!(
        "{} [{}, {}]",
        show(geometric_mean(values)),
        show(lo),
        show(hi)
    )
}

/// A Markdown table; `columns` and every row are cells already joined by " | ".
fn table(md: &mut String, title: &str, text: &str, columns: &str, rows: Vec<String>) {
    let rule = " --- |".repeat(columns.split(" | ").count());
    let rows = rows
        .iter()
        .map(|r| format!("| {r} |\n"))
        .collect::<String>();
    write!(
        md,
        "\n### {title}\n\n{text}\n\n| {columns} |\n|{rule}\n{rows}"
    )
    .unwrap();
}

/// Cells of the κ and then the CG counts per λ, the values from `first` on of the
/// measurements under `prefix`.
fn lambda_cells(store: &Store, prefix: &str, first: usize) -> String {
    let l = LAMBDAS.len();
    let cell = |i| {
        summary(
            &store.column(prefix, first + i),
            if i < l { sci } else { count },
        )
    };
    (0..2 * l).map(cell).collect::<Vec<_>>().join(" | ")
}

/// Columns of one measure per λ.
fn per_lambda(what: &str) -> String {
    LAMBDAS.map(|l| format!("{what}, λ = {l:e}")).join(" | ")
}

fn render(measured: &[(Kernels, Store)]) -> String {
    let mut md = String::new();
    let levels = |s: usize| ClusterTree::new(&[s, s], LEAF).levels();
    let each = |row: &dyn Fn(&Kernels, &Store) -> String| -> Vec<String> {
        let id = |k: &Kernels| format!("`{}` | {}", k.run, k.s);
        measured
            .iter()
            .map(|(k, st)| format!("{} | {}", id(k), row(k, st)))
            .collect()
    };

    let rows = each(&|_, store| {
        let top = store.column("spectrum", 0);
        let decay = (1..5).map(|i| {
            let values = store.column("spectrum", i);
            let ratios: Vec<f64> = values
                .iter()
                .zip(&top)
                .map(|(x, t)| x.max(0.0) / t)
                .collect();
            summary(&ratios, sci)
        });
        let above = (5..8).map(|i| summary(&store.column("spectrum", i), count));
        let cells: Vec<String> = decay.chain(above).collect();
        format!("{} | {}", summary(&top, sci), cells.join(" | "))
    });
    let columns = format!(
        "run | s | λ₁ | λ₁₀/λ₁ | λ₁₀₀/λ₁ | λ₁₀₀₀/λ₁ | λ_n/λ₁ | {}",
        per_lambda("eigenvalues above Bλ")
    );
    table(&mut md, "Spectra of Kᵢ", "", &columns, rows);

    let mut rows = Vec::new();
    for (t, tol) in TOLERANCES.iter().enumerate() {
        rows.extend(each(&|k, store| {
            let l = levels(k.s);
            let at = t * (2 * l + 1);
            let max = |i: usize| {
                store
                    .column("ranks", at + i)
                    .into_iter()
                    .fold(0.0, f64::max)
            };
            let by_level: Vec<f64> = (0..l).map(max).collect();
            let list: Vec<String> = by_level.iter().map(f64::to_string).collect();
            format!(
                "{tol:e} | {} | {} | {} | {}",
                by_level.iter().copied().fold(0.0, f64::max),
                list.join(", "),
                (l..2 * l).map(max).fold(0.0, f64::max),
                summary(&store.column("ranks", at + 2 * l), sci)
            )
        }));
    }
    let text = format!(
        "Kᵢ on a cluster tree with leaves of {LEAF} points: the largest rank over blocks and \
         samples, each block's singular values cut at tol times its own largest, or at tol · \
         ‖K‖₂. The error is the first cut's, relative, in the Frobenius norm."
    );
    let columns =
        "run | s | tol | max rank | by level, coarsest first | max rank at tol · ‖K‖₂ | error";
    table(&mut md, "HODLR ranks", &text, columns, rows);

    let rows = each(&|k, store| {
        let first = TOLERANCES.len() * (2 * levels(k.s) + 1);
        let error = |i: usize| sci(geometric_mean(&store.column("ranks", first + i)));
        let n = SWEEP.len();
        let cell = |i| format!("{} / {} / {}", error(i + n), error(i + 2 * n), error(i));
        (0..n).map(cell).collect::<Vec<_>>().join(" | ")
    });
    let text = format!(
        "Relative Frobenius errors of Kᵢ at rank k in every block: `peel` with p = \
         {SWEEP_OVERSAMPLING} / `peel` with p = k / `from_dense`; geometric means over the samples."
    );
    let columns = format!(
        "run | s | {}",
        SWEEP.map(|r| format!("k = {r}")).join(" | ")
    );
    table(
        &mut md,
        "`peel` against `from_dense`",
        &text,
        &columns,
        rows,
    );

    let mut grids: Vec<usize> = measured.iter().map(|m| m.0.s).collect();
    grids.sort_unstable();
    grids.dedup();
    let rows = grids.iter().flat_map(|&s| {
        (1..SAMPLES).map(move |b| {
            let (k, p) = affordable(s, b);
            let used = b * (2 * (k + p) * levels(s) + LEAF);
            format!("{s} | {b} | {} | {k} | {p} | {used}", BUDGET / b)
        })
    });
    let text = format!(
        "2(k + p)·levels + {LEAF} products with a mean of b samples cost b times as many \
         single-sample products; the largest k + p within {BUDGET} of those, halved."
    );
    let columns =
        "s | samples per probe b | products with the mean | k | p | single-sample products";
    table(
        &mut md,
        "What the budget buys",
        &text,
        columns,
        rows.collect(),
    );

    let rows = each(&|_, store| {
        format!(
            "{} | {} | {}",
            summary(&store.column("spread", 0), sci),
            summary(&store.column("spread", 1), |x| format!("{x:.4}")),
            summary(&store.column("cross", 0), sci)
        )
    });
    let text = "i ≠ j, Frobenius norms; the cosine is ⟨Kᵢ, Kⱼ⟩ / (‖Kᵢ‖‖Kⱼ‖), 1 for kernels equal \
                up to scale; the last column is the size of the cross-sample block Kᵢⱼ.";
    let columns = "run | s | ‖Kᵢ − Kⱼ‖ / √(‖Kᵢ‖‖Kⱼ‖) | cosine | ‖Kᵢⱼ‖ / √(‖Kᵢ‖‖Kⱼ‖)";
    table(&mut md, "Between samples", text, columns, rows);

    // Value 0 of an arm is its first κ with P's shift Bλ, value 2·λs the first with δ.
    let floored = 2 * LAMBDAS.len();
    let lambdas = format!("{} | {}", per_lambda("κ"), per_lambda("CG"));
    let both = |store: &Store, arms: &[(String, &str)]| -> Vec<String> {
        let arm = |(label, key): &(String, &str)| {
            [(0, "Bλ"), (floored, "δ")].map(|(first, shift)| {
                format!("{label} | {shift} | {}", lambda_cells(store, key, first))
            })
        };
        arms.iter().flat_map(arm).collect()
    };
    for (k, store) in measured {
        let ((k1, p1), (k3, p3)) = (affordable(k.s, 1), affordable(k.s, SAMPLES - 1));
        let third = BUDGET / (SAMPLES - 1);
        let mut rows = vec![format!(
            "C0d, none | | {}",
            lambda_cells(store, "spectrum", 8)
        )];
        rows.extend(both(
            store,
            &[
                ("C1, sine diagonal".into(), "mean sine"),
                (
                    format!("**C2**, `peel`, b = 1, k = {k1}, p = {p1}"),
                    "one peel",
                ),
                (
                    format!("C2, `from_dense`, b = 1, k = {k1}"),
                    "one truncated",
                ),
                ("C2's limit, b = 1".into(), "one exact"),
                (
                    format!("C2, `peel`, b = 3, k = {k3}, p = {p3}"),
                    "mean peel",
                ),
                (
                    format!("C2, `from_dense`, b = 3, k = {k3}"),
                    "mean truncated",
                ),
                ("C2's limit, b = 3".into(), "mean exact"),
                ("C2's limit, b = 3, scaled to ‖Kᵢ‖".into(), "mean scaled"),
                (format!("C3, `peel`, k = {k1}, p = {p1}"), "own peel"),
                (format!("C3, `from_dense`, k = {k1}"), "own truncated"),
                (format!("Nyström, b = 1, {BUDGET} columns"), "one nystrom"),
                (format!("Nyström, b = 3, {third} columns"), "mean nystrom"),
                (format!("Nyström of Kᵢ, {BUDGET} columns"), "own nystrom"),
            ],
        ));
        let title = format!("κ of Kᵢ + BλI: `{}`, s = {}", k.run, k.s);
        table(
            &mut md,
            &title,
            "",
            &format!("preconditioner | shift of P | {lambdas}"),
            rows,
        );
    }

    let mut rows = Vec::new();
    for (first, shift) in [(0, "Bλ"), (floored, "δ")] {
        rows.extend(each(&|_, store| {
            let ratio = |l: usize| {
                let of = |arm: &str, i: usize| store.get(&format!("{arm} {i}"))[first + l];
                let per_sample = (0..SAMPLES).map(|i| of("mean sine", i) / of("one peel", i));
                summary(&per_sample.collect::<Vec<_>>(), sci)
            };
            format!("{shift} | {}", [0, 1, 2].map(ratio).join(" | "))
        }));
    }
    let text = "C2 by `peel` at b = 1, within the budget, both arms with the same rule for P's \
                shift. The gate asks for at least 10.";
    let columns = format!("run | s | shift of P | {}", per_lambda("κ(C1)/κ(C2)"));
    table(&mut md, "The gate's κ bar", text, &columns, rows);

    for (k, store) in measured.iter().filter(|m| m.1.has("batch none")) {
        let mut rows = vec![format!("none | | {}", lambda_cells(store, "batch none", 0))];
        rows.extend(both(
            store,
            &[
                ("C1".into(), "batch sine"),
                ("C2, `peel` of K₀".into(), "batch peel"),
                ("C2's limit, the mean kernel".into(), "batch exact mean"),
                ("C3's limit, each Kᵢ".into(), "batch exact own"),
                (
                    format!("Nyström of the whole matrix, {BUDGET} columns"),
                    "batch nystrom",
                ),
                (
                    format!("Nyström of the whole matrix, {BATCH_COLUMNS} columns"),
                    "batch nystrom-budget",
                ),
            ],
        ));
        let title = format!("κ of the {SAMPLES}-sample matrix: `{}`, s = {}", k.run, k.s);
        table(
            &mut md,
            &title,
            "",
            &format!("preconditioner | shift of P | {lambdas}"),
            rows,
        );
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rerun_keeps_finished_measurements_only() {
        let dir = std::env::temp_dir().join(format!("ntk_study_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Store::open(&dir).put("a 0", vec![1.5, 2e-9]);
        let path = dir.join("measurements.tsv");
        let whole = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{whole}b 0\t3.2")).unwrap();
        let mut store = Store::open(&dir);
        assert_eq!(store.get("a 0"), [1.5, 2e-9]);
        assert!(!store.has("b 0"));
        store.measure("a 0", || panic!("measured twice"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
