//! The measurements on a directory of kernel blocks, resumable.

use std::collections::BTreeMap;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2, ArrayView2, s};
use ndarray_npy::read_npy;

use super::kernels::block_path;
use super::linalg::{
    Approx, Arm, PerShift, Precond, above, cut_error, eigh, frobenius, full_hodlr, nystrom, peeled,
    rel_error, sine_diagonal, singular_values, unpreconditioned,
};
use super::{
    B, BUDGET, CG_CAP, CG_TOL, LAMBDAS, LEAF, SAMPLES, SEED, SWEEP, SWEEP_OVERSAMPLING, TOLERANCES,
    cross_pairs, shifts,
};

/// The columns of the batch's matrix within [`BUDGET`]: one is a VJP on its sample and a J v on
/// all of them, (1 + [`SAMPLES`])/2 single-sample products K v.
pub const BATCH_COLUMNS: usize = 2 * BUDGET / (1 + SAMPLES);

/// The samples in the mean kernel for a held-out one.
pub const OTHERS: usize = SAMPLES - 1;

/// A measurement as a line of numbers in the [`Store`].
pub trait Record {
    fn to_values(&self) -> Vec<f64>;
    /// # Panics
    /// If `values` is not of [`Self::to_values`]'s length.
    fn from_values(values: &[f64]) -> Self;
}

impl<const N: usize> Record for [f64; N] {
    fn to_values(&self) -> Vec<f64> {
        self.to_vec()
    }

    fn from_values(values: &[f64]) -> Self {
        values.try_into().expect("a record of another length")
    }
}

impl Record for PerShift {
    fn to_values(&self) -> Vec<f64> {
        [&self.kappa[..], &self.cg].concat()
    }

    fn from_values(values: &[f64]) -> Self {
        assert_eq!(values.len(), 2 * LAMBDAS.len());
        let (kappa, cg) = values.split_at(LAMBDAS.len());
        Self {
            kappa: kappa.to_vec(),
            cg: cg.to_vec(),
        }
    }
}

impl Record for Arm {
    fn to_values(&self) -> Vec<f64> {
        let mut out = self.plain.to_values();
        out.extend(self.floored.to_values());
        out.push(self.delta);
        out
    }

    fn from_values(values: &[f64]) -> Self {
        let (delta, shifts) = values.split_last().expect("δ");
        let (plain, floored) = shifts.split_at(shifts.len() / 2);
        Self {
            plain: PerShift::from_values(plain),
            floored: PerShift::from_values(floored),
            delta: *delta,
        }
    }
}

/// One sample's kernel.
#[derive(Debug, PartialEq)]
pub struct Spectrum {
    /// λ₁, λ₁₀, λ₁₀₀, λ₁₀₀₀ and λ_n.
    pub top: [f64; 5],
    /// The eigenvalues above each shift.
    pub above: Vec<f64>,
    /// Without a preconditioner.
    pub none: PerShift,
}

impl Spectrum {
    fn of(k: ArrayView2<f64>) -> Self {
        let (w, _) = eigh(k, false);
        let n = w.len();
        let above = |c: &f64| w.iter().filter(|x| *x > c).count() as f64;
        Self {
            top: [1, 10, 100, 1000, n].map(|i| w[n - i]),
            above: shifts().iter().map(above).collect(),
            none: unpreconditioned(&w),
        }
    }
}

impl Record for Spectrum {
    fn to_values(&self) -> Vec<f64> {
        [&self.top[..], &self.above, &self.none.to_values()].concat()
    }

    fn from_values(values: &[f64]) -> Self {
        let (top, rest) = values.split_at(5);
        let (above, none) = rest.split_at(LAMBDAS.len());
        Self {
            top: Record::from_values(top),
            above: above.to_vec(),
            none: PerShift::from_values(none),
        }
    }
}

/// The HODLR ranks at one tolerance, per level, coarsest first.
#[derive(Debug, PartialEq)]
pub struct TolRanks {
    /// The singular values cut relative to the block's largest.
    pub block: Vec<f64>,
    /// Cut relative to ‖K‖₂.
    pub norm: Vec<f64>,
    /// The relative error of the first cut.
    pub error: f64,
}

/// One kernel's HODLR ranks, and its approximations' relative errors at the ranks of [`SWEEP`].
#[derive(Debug, PartialEq)]
pub struct Ranks {
    /// Per [`TOLERANCES`].
    pub by_tol: Vec<TolRanks>,
    pub from_dense: [f64; SWEEP.len()],
    /// `peel` at p = [`SWEEP_OVERSAMPLING`].
    pub peel_fixed: [f64; SWEEP.len()],
    /// `peel` at p = k.
    pub peel_equal: [f64; SWEEP.len()],
}

impl Ranks {
    fn of(k: ArrayView2<f64>, s: usize) -> Self {
        let (w, _) = eigh(k, false);
        let top = w[w.len() - 1];
        let norm = frobenius(k);
        let full = full_hodlr(k, s);
        let per_level = |rank: &dyn Fn(&[f64]) -> usize| -> Vec<f64> {
            let of_level = full.blocks().iter().map(|level| {
                let ranks = level.iter().map(|b| rank(&singular_values(&b.lower)));
                ranks.max().expect("≥ 1 block") as f64
            });
            of_level.collect()
        };
        let by_tol = TOLERANCES.map(|tol| {
            let block = |sv: &[f64]| above(sv, tol * sv.first().copied().unwrap_or(0.0));
            TolRanks {
                block: per_level(&block),
                norm: per_level(&|sv| above(sv, tol * top)),
                error: cut_error(&full, norm, block),
            }
        });
        Self {
            by_tol: by_tol.into(),
            from_dense: SWEEP.map(|r| cut_error(&full, norm, |sv| r.min(sv.len()))),
            peel_fixed: SWEEP.map(|r| rel_error(peeled(k, s, r, SWEEP_OVERSAMPLING).view(), k)),
            peel_equal: SWEEP.map(|r| rel_error(peeled(k, s, r, r).view(), k)),
        }
    }
}

impl Record for Ranks {
    fn to_values(&self) -> Vec<f64> {
        let tols = self.by_tol.iter();
        let mut out: Vec<f64> = tols
            .flat_map(|t| [&t.block[..], &t.norm, &[t.error]].concat())
            .collect();
        for errors in [&self.from_dense, &self.peel_fixed, &self.peel_equal] {
            out.extend(errors);
        }
        out
    }

    fn from_values(values: &[f64]) -> Self {
        let n = SWEEP.len();
        let (tols, errors) = values.split_at(values.len() - 3 * n);
        let each = tols.len() / TOLERANCES.len();
        let levels = each / 2;
        assert_eq!(tols.len(), TOLERANCES.len() * (2 * levels + 1));
        let by_tol = tols.chunks(each).map(|t| TolRanks {
            block: t[..levels].to_vec(),
            norm: t[levels..2 * levels].to_vec(),
            error: t[2 * levels],
        });
        Self {
            by_tol: by_tol.collect(),
            from_dense: Record::from_values(&errors[..n]),
            peel_fixed: Record::from_values(&errors[n..2 * n]),
            peel_equal: Record::from_values(&errors[2 * n..]),
        }
    }
}

/// The first line of a [`Store`]: the constants its values depend on. It does not tell a
/// change of the algorithms.
fn settings() -> String {
    format!(
        "# B={B} lambdas={LAMBDAS:?} samples={SAMPLES} budget={BUDGET} leaf={LEAF} \
         tolerances={TOLERANCES:?} sweep={SWEEP:?} p={SWEEP_OVERSAMPLING} \
         cg_tol={CG_TOL} cg_cap={CG_CAP} seed={SEED}\n"
    )
}

/// One kernel directory's finished measurements, `measurements.tsv` in it: a settings line, then
/// a line per measurement, appended as it is made, so that a rerun skips it.
pub struct Store {
    path: PathBuf,
    done: BTreeMap<String, Vec<f64>>,
}

impl Store {
    /// # Panics
    /// If the file was measured with other settings.
    pub fn open(dir: &Path, settings: &str) -> Self {
        let path = dir.join("measurements.tsv");
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == ErrorKind::NotFound => String::new(),
            Err(e) => panic!("read {}: {e}", path.display()),
        };
        // An interrupted write leaves a last line without its end: drop it.
        let whole = &text[..text.rfind('\n').map_or(0, |i| i + 1)];
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        if whole.len() < text.len() {
            file.set_len(whole.len() as u64)
                .expect("drop the partial line");
        }
        if whole.is_empty() {
            file.write_all(settings.as_bytes())
                .expect("write the settings");
        }
        let lines = whole.strip_prefix(settings);
        assert!(
            whole.is_empty() || lines.is_some(),
            "{}: measured with other settings, move it away",
            path.display()
        );
        let done = lines
            .unwrap_or_default()
            .lines()
            .map(|line| {
                let (key, values) = line.split_once('\t').expect("key, tab, values");
                let values = values.split(' ').map(|v| v.parse().expect("a number"));
                (key.to_owned(), values.collect())
            })
            .collect();
        Self { path, done }
    }

    pub fn has(&self, key: &str) -> bool {
        self.done.contains_key(key)
    }

    pub fn get<R: Record>(&self, key: &str) -> R {
        let values = self.done.get(key);
        R::from_values(values.unwrap_or_else(|| panic!("{}: no {key:?}", self.path.display())))
    }

    /// The measurements "`prefix` <sample or samples>", or `prefix` itself.
    pub fn all<R: Record>(&self, prefix: &str) -> Vec<R> {
        let of = |key: &str| key == prefix || key.rsplit_once(' ').is_some_and(|k| k.0 == prefix);
        let found = self.done.iter().filter(|(key, _)| of(key));
        let records: Vec<R> = found.map(|(_, v)| R::from_values(v)).collect();
        assert!(!records.is_empty(), "no measurement {prefix:?}");
        records
    }

    fn put(&mut self, key: &str, record: &impl Record) {
        let values = record.to_values();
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

    pub fn measure<R: Record>(&mut self, key: &str, record: impl FnOnce() -> R) {
        if !self.has(key) {
            self.put(key, &record());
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
                self.put(&key, &p.measure(kernel, &shifts()));
            }
        }
    }
}

/// A kernel directory `<run>_s<s>`: its path, the run's name and s.
pub struct Kernels {
    pub dir: PathBuf,
    pub run: String,
    pub s: usize,
}

impl Kernels {
    pub fn open(dir: &Path) -> Self {
        let name = dir.file_name().expect("a directory").to_string_lossy();
        let (run, s) = name.rsplit_once("_s").expect("<run>_s<s>");
        Self {
            dir: dir.to_path_buf(),
            run: run.to_owned(),
            s: s.parse().expect("the grid size"),
        }
    }

    pub fn block(&self, i: usize, j: usize) -> Array2<f64> {
        let path = block_path(&self.dir, i, j);
        read_npy(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    /// The matrix [Kᵢⱼ] of the first `b` samples.
    pub fn batch_matrix(&self, b: usize) -> Array2<f64> {
        let n = self.s * self.s;
        let mut k = Array2::zeros((b * n, b * n));
        let range = |i: usize| i * n..(i + 1) * n;
        for j in 0..b {
            for i in 0..=j {
                let block = self.block(i, j);
                k.slice_mut(s![range(i), range(j)]).assign(&block);
                k.slice_mut(s![range(j), range(i)]).assign(&block.t());
            }
        }
        k
    }

    /// The Gauss–Newton residual of the first `b` samples.
    pub fn residual(&self, b: usize) -> Array1<f64> {
        let path = self.dir.join("residual.npy");
        let all: Array2<f32> =
            read_npy(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        Array1::from_iter(all.slice(s![..b, ..]).iter().map(|&r| f64::from(r)))
    }

    /// Every measurement not yet in the directory's [`Store`]. The arms' keys: "own" from the
    /// sample's kernel (C3), "one" from another sample's and "mean" from the mean of the other
    /// samples' (C2 at b = 1 and [`OTHERS`]), "batch" on the whole matrix.
    pub fn measure(&self) -> Store {
        let mut store = Store::open(&self.dir, &settings());
        let s = self.s;
        let own: Vec<Array2<f64>> = (0..SAMPLES).map(|i| self.block(i, i)).collect();
        let norm: Vec<f64> = own.iter().map(|k| frobenius(k.view())).collect();
        for (i, k) in own.iter().enumerate() {
            store.measure(&format!("spectrum {i}"), || Spectrum::of(k.view()));
            store.measure(&format!("ranks {i}"), || Ranks::of(k.view(), s));
        }
        for j in 0..SAMPLES {
            for i in 0..j {
                store.measure(&format!("spread {i}{j}"), || {
                    let scale = (norm[i] * norm[j]).sqrt();
                    let cosine = (&own[i] * &own[j]).sum() / (norm[i] * norm[j]);
                    [frobenius((&own[i] - &own[j]).view()) / scale, cosine]
                });
            }
        }
        for (i, j) in cross_pairs(s, SAMPLES) {
            store.measure(&format!("cross {i}{j}"), || {
                [frobenius(self.block(i, j).view()) / (norm[i] * norm[j]).sqrt()]
            });
        }
        for (j, k) in own.iter().enumerate() {
            let held_out = (j + 1) % SAMPLES;
            for approx in Approx::ALL {
                let mut targets = vec![(
                    format!("{} {held_out}", approx.key("one")),
                    own[held_out].view(),
                )];
                // The sample's own kernel, exact, has κ = 1.
                if !matches!(approx, Approx::Exact) {
                    targets.push((format!("{} {j}", approx.key("own")), k.view()));
                }
                store.arm(targets, || approx.build(k.view(), s, 1));
            }
        }
        for i in 0..SAMPLES {
            let target = |arm: &str| [(format!("{arm} {i}"), own[i].view())];
            let mean = mean_of(
                own.iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|x| x.1.view()),
            );
            store.arm(target("mean sine"), || sine_diagonal(mean.view(), s));
            store.arm(target("mean scaled"), || {
                Precond::new((&mean * (norm[i] / frobenius(mean.view()))).view())
            });
            for approx in Approx::ALL {
                store.arm(target(&approx.key("mean")), || {
                    approx.build(mean.view(), s, OTHERS)
                });
            }
        }
        if s < super::FEW_CROSS_FROM {
            self.measure_batch(&mut store, &own);
        }
        store
    }

    /// The whole [`SAMPLES`]-sample matrix [Kᵢⱼ] under block-diagonal preconditioners and a
    /// global Nyström one.
    fn measure_batch(&self, store: &mut Store, own: &[Array2<f64>]) {
        let k = self.batch_matrix(SAMPLES);
        let mean = mean_of(own.iter().map(|k| k.view()));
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
        store.arm(target("peel"), || {
            repeat(Approx::Peel.build(own[0].view(), self.s, 1))
        });
        for (arm, columns) in [("nystrom", BUDGET), ("nystrom-budget", BATCH_COLUMNS)] {
            store.arm(target(arm), || {
                Precond::new(nystrom(k.view(), columns).view())
            });
        }
    }
}

pub fn mean_of<'a>(kernels: impl IntoIterator<Item = ArrayView2<'a, f64>>) -> Array2<f64> {
    let mut kernels = kernels.into_iter();
    let mut sum = kernels.next().expect("≥ 1 kernel").to_owned();
    let mut n = 1;
    for k in kernels {
        sum += &k;
        n += 1;
    }
    sum / f64::from(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ntk_study_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_rerun_keeps_finished_measurements_only() {
        let dir = scratch("rerun");
        Store::open(&dir, &settings()).put("a 0", &[1.5, 2e-9]);
        let path = dir.join("measurements.tsv");
        let whole = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{whole}b 0\t3.2")).unwrap();
        let mut store = Store::open(&dir, &settings());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), whole);
        assert_eq!(store.get::<[f64; 2]>("a 0"), [1.5, 2e-9]);
        assert!(!store.has("b 0"));
        store.measure::<[f64; 2]>("a 0", || panic!("measured twice"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[should_panic(expected = "other settings")]
    fn a_store_of_other_settings_is_refused() {
        let dir = scratch("settings");
        std::fs::write(dir.join("measurements.tsv"), "# B=1\na 0\t1e0\n").unwrap();
        Store::open(&dir, &settings());
    }

    /// Every record comes back from its line as it was, each field its own.
    #[test]
    fn records_round_trip() {
        fn check<R: Record + PartialEq + std::fmt::Debug>(record: R) {
            assert_eq!(R::from_values(&record.to_values()), record);
        }
        let per_shift = |x: f64| PerShift {
            kappa: vec![x, x + 1.0, x + 2.0],
            cg: vec![x + 3.0, x + 4.0, x + 5.0],
        };
        check(Arm {
            plain: per_shift(1.0),
            floored: per_shift(10.0),
            delta: 20.0,
        });
        check(Spectrum {
            top: [1.0, 2.0, 3.0, 4.0, 5.0],
            above: vec![6.0, 7.0, 8.0],
            none: per_shift(10.0),
        });
        let tol = |x: f64| TolRanks {
            block: vec![x, x + 1.0],
            norm: vec![x + 2.0, x + 3.0],
            error: x + 4.0,
        };
        check(Ranks {
            by_tol: vec![tol(1.0), tol(10.0)],
            from_dense: [20.0, 21.0, 22.0, 23.0],
            peel_fixed: [30.0, 31.0, 32.0, 33.0],
            peel_equal: [40.0, 41.0, 42.0, 43.0],
        });
    }
}
