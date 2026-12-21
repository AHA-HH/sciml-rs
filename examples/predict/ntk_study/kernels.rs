//! The dense kernel blocks of a run, from its gradients.

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::{
    module::{Module, ModuleVisitor, Param},
    prelude::*,
};
use ndarray::{Array2, Axis, s};
use ndarray_npy::{WritableElement, write_npy};
use sciml_rs::neural_operators::{
    data::{
        batcher::Batch,
        catalogue::stage,
        dataset::OperatorDataset,
        device_batcher::device_loader,
        loaders::poisson::{PoissonConfig, load_poisson_uniform, subset_indices},
        transforms::normalizers::{FlatDecoder, UnitGaussianNormalizer},
    },
    models::fno::FNO,
    optim::gauss_newton::{LeastSquares, vjp},
    runs::RunDir,
    training::gn::GridResidual,
};

use super::{THREADS, cross_pairs};

/// The training split Phase 7's subsets are drawn from, and subset 0's size.
const POPULATION: usize = 1000;
const SUBSET_SIZE: usize = 100;
/// The Jacobians held for later samples' blocks, beside the sample's own: one is 0.33 GB at
/// s = 32 and 1.3 GB at s = 64.
const HELD: usize = 4;

/// The parameters' shapes, in the order of [`vjp`]'s flat vector.
struct Shapes(Vec<Vec<usize>>);

impl ModuleVisitor for Shapes {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.0.push(param.val().dims().to_vec());
    }
}

/// One corner's complex spectral weight `[c_in, c_out, modes]` in the flat gradient.
struct Spectral {
    re: usize,
    im: usize,
    c_in: usize,
    c_out: usize,
    modes: usize,
}

/// Where a 2D FNO's parameters sit in the flat gradient: its spectral weights, and the
/// ranges of all others.
struct Layout {
    spectral: Vec<Spectral>,
    dense: Vec<std::ops::Range<usize>>,
}

impl Layout {
    /// # Panics
    /// If the spectral weights are not the dense, non-separable layers', stored per layer as
    /// the two corners' real parts, then their imaginary parts.
    fn of(model: &FNO<4>) -> Self {
        let mut shapes = Shapes(Vec::new());
        model.visit(&mut shapes);
        let (mut start, mut dense, mut quads) = (0, Vec::new(), Vec::new());
        for dims in shapes.0 {
            let n: usize = dims.iter().product();
            if dims.len() == 4 && dims[2] * dims[3] > 1 {
                quads.push((start, dims));
            } else {
                dense.push(start..start + n);
            }
            start += n;
        }
        let spectral = quads
            .chunks(4)
            .flat_map(|q| {
                assert!(
                    q.len() == 4 && q.iter().all(|w| w.1 == q[0].1),
                    "Layout: a layer's weights must be [re, re, im, im] of one shape"
                );
                (0..2).map(|c| Spectral {
                    re: q[c].0,
                    im: q[c + 2].0,
                    c_in: q[c].1[0],
                    c_out: q[c].1[1],
                    modes: q[c].1[2] * q[c].1[3],
                })
            })
            .collect();
        Self { spectral, dense }
    }

    /// The columns of a factored Jacobian: 2 · c_out per mode, and the other parameters.
    fn width(&self) -> usize {
        let spectral: usize = self.spectral.iter().map(|w| 2 * w.c_out * w.modes).sum();
        spectral + self.dense.iter().map(|r| r.len()).sum::<usize>()
    }
}

/// One sample's Jacobian J, factored. For one sample the gradient of a mode's complex weight
/// (its real part's plus i times its imaginary part's) is conj(x̂(in)) ĝ(out), with x̂ the
/// layer's input spectrum, the same for every output point. So it is q(in) g̃(out), q =
/// conj(x̂)/‖x̂‖; `rows` keeps g̃ only.
struct Jacobian {
    /// Per spectral weight, q as (re, im), `[modes, c_in]`.
    q: Vec<(Array2<f64>, Array2<f64>)>,
    /// `[n_points, width]`: per spectral weight, per mode and output channel, (Re g̃, Im g̃);
    /// then the other parameters.
    rows: Array2<f32>,
}

impl Jacobian {
    /// The Jacobian whose row p is `gradient(p)`, p < `n`. q comes from the gradient at the
    /// grid's centre.
    ///
    /// # Panics
    /// If a gradient is not of the factored form: what the factors miss must be below 1e-5 of
    /// its norm.
    fn new(layout: &Layout, n: usize, gradient: impl Fn(usize) -> Vec<f32>) -> Self {
        let side = n.isqrt();
        let centre = gradient(side / 2 * side + side / 2);
        let q: Vec<_> = layout
            .spectral
            .iter()
            .map(|w| w.input_direction(&centre))
            .collect();
        let mut rows = Array2::<f32>::zeros((n, layout.width()));
        for (p, mut row) in rows.outer_iter_mut().enumerate() {
            let g = gradient(p);
            let (mut at, mut missed) = (0, 0.0);
            for (w, q) in layout.spectral.iter().zip(&q) {
                let first = at;
                w.project(&g, q, |v| {
                    row[at] = v as f32;
                    at += 1;
                });
                let kept = row.slice(s![first..at]);
                missed += w.missed(&g, q, kept.as_slice().expect("a contiguous row"));
            }
            for r in &layout.dense {
                for &v in &g[r.clone()] {
                    row[at] = v;
                    at += 1;
                }
            }
            let full: f64 = g.iter().map(|v| f64::from(*v).powi(2)).sum();
            let error = (missed / full).sqrt();
            assert!(
                error < 1e-5,
                "Jacobian: the factored gradient at point {p} misses {error:e} of it"
            );
        }
        Self { q, rows }
    }

    /// J Jₒᵀ, `[n, n]`, in f64.
    fn gram(&self, other: &Self, layout: &Layout) -> Array2<f64> {
        // Per mode, ⟨q g̃, qₒ g̃ₒ⟩ = Re(z g̃ · conj(g̃ₒ)), z = Σ_in q conj(qₒ).
        let z: Vec<(f64, f64)> = self
            .q
            .iter()
            .zip(&other.q)
            .zip(&layout.spectral)
            .flat_map(|((a, b), w)| {
                let re = (&a.0 * &b.0 + &a.1 * &b.1).sum_axis(Axis(1));
                let im = (&a.1 * &b.0 - &a.0 * &b.1).sum_axis(Axis(1));
                re.into_iter()
                    .zip(im)
                    .flat_map(|z| std::iter::repeat_n(z, w.c_out))
            })
            .collect();
        let (n, width) = self.rows.dim();
        const CHUNK: usize = 2048; // even: a (Re, Im) pair stays in one chunk
        // ndarray's product runs on one thread here; each worker holds its own n × n sum.
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|t| {
                    let z = &z;
                    scope.spawn(move || {
                        let mut k = Array2::<f64>::zeros((n, n));
                        for start in (t * CHUNK..width).step_by(THREADS * CHUNK) {
                            let cols = s![.., start..(start + CHUNK).min(width)];
                            let mut a = self.rows.slice(cols).mapv(f64::from);
                            for (pair, &(zr, zi)) in
                                z.iter().skip(start / 2).take(CHUNK / 2).enumerate()
                            {
                                for mut row in a.outer_iter_mut() {
                                    let (re, im) = (row[2 * pair], row[2 * pair + 1]);
                                    row[2 * pair] = zr * re - zi * im;
                                    row[2 * pair + 1] = zr * im + zi * re;
                                }
                            }
                            let b = other.rows.slice(cols).mapv(f64::from);
                            ndarray::linalg::general_mat_mul(1.0, &a, &b.t(), 1.0, &mut k);
                        }
                        k
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|w| w.join().expect("a Gram worker"))
                .reduce(|a, b| a + b)
                .expect("≥ 1 worker")
        })
    }
}

impl Spectral {
    fn at(&self, g: &[f32], i: usize, o: usize, m: usize) -> (f64, f64) {
        let k = (i * self.c_out + o) * self.modes + m;
        (f64::from(g[self.re + k]), f64::from(g[self.im + k]))
    }

    /// q per mode, `[modes, c_in]` (re, im), from the output channel with the largest
    /// gradient; 0 where the mode's gradient is 0.
    fn input_direction(&self, g: &[f32]) -> (Array2<f64>, Array2<f64>) {
        let mut q = (
            Array2::zeros((self.modes, self.c_in)),
            Array2::zeros((self.modes, self.c_in)),
        );
        for m in 0..self.modes {
            let norm = |o: usize| -> f64 {
                (0..self.c_in)
                    .map(|i| self.at(g, i, o, m))
                    .map(|(re, im)| re * re + im * im)
                    .sum::<f64>()
                    .sqrt()
            };
            let (o, size) = (0..self.c_out)
                .map(|o| (o, norm(o)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .expect("≥ 1 channel");
            if size > 0.0 {
                for i in 0..self.c_in {
                    let (re, im) = self.at(g, i, o, m);
                    q.0[[m, i]] = re / size;
                    q.1[[m, i]] = im / size;
                }
            }
        }
        q
    }

    /// g̃(out) = Σ_in conj(q(in)) G(in, out) per mode, pushed as (re, im).
    fn project(&self, g: &[f32], q: &(Array2<f64>, Array2<f64>), mut push: impl FnMut(f64)) {
        for m in 0..self.modes {
            for o in 0..self.c_out {
                let (mut re, mut im) = (0.0, 0.0);
                for i in 0..self.c_in {
                    let (gr, gi) = self.at(g, i, o, m);
                    let (qr, qi) = (q.0[[m, i]], q.1[[m, i]]);
                    re += qr * gr + qi * gi;
                    im += qr * gi - qi * gr;
                }
                push(re);
                push(im);
            }
        }
    }

    /// ‖G − q g̃‖², g̃ as [`Self::project`] pushed it.
    fn missed(&self, g: &[f32], q: &(Array2<f64>, Array2<f64>), kept: &[f32]) -> f64 {
        let mut sum = 0.0;
        for m in 0..self.modes {
            for o in 0..self.c_out {
                let at = 2 * (m * self.c_out + o);
                let (re, im) = (f64::from(kept[at]), f64::from(kept[at + 1]));
                for i in 0..self.c_in {
                    let (gr, gi) = self.at(g, i, o, m);
                    let (qr, qi) = (q.0[[m, i]], q.1[[m, i]]);
                    sum += (gr - (qr * re - qi * im)).powi(2) + (gi - (qr * im + qi * re)).powi(2);
                }
            }
        }
        sum
    }
}

/// Row p of sample `batch`'s Jacobian (of [`GridResidual`], B = 1) for p < n = s².
fn gradient(
    model: &FNO<4>,
    problem: &GridResidual<4, 3>,
    batch: &Batch<4, 3>,
    n: usize,
    p: usize,
) -> Vec<f32> {
    let mut e = vec![0.0_f32; n];
    e[p] = 1.0;
    let e = Tensor::<1>::from_floats(e.as_slice(), &batch.inputs.device());
    vjp(problem, model, batch, &e)
        .to_flat()
        .into_data()
        .try_to_vec::<f32>()
        .expect("f32 gradients")
}

/// The first `count` samples of Phase 7's subset 0 at grid `s`, and the target's normaliser,
/// refit at `s` on the run's training set (decision 18).
///
/// # Panics
/// If the run trained on another subset.
fn samples(run: &RunDir, s: usize, count: usize) -> (OperatorDataset<f32>, UnitGaussianNormalizer) {
    let trained: PoissonConfig = run.data_config().expect("the run's data config");
    let set = stage(trained.n).unwrap_or_else(|e| panic!("{e}"));
    let datasets = Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/poisson");
    let (train, _, normalizers) = load_poisson_uniform::<f32>(
        datasets.join(set.npz("train")),
        datasets.join(set.npz("test")),
        &trained.clone().with_s(Some(s)),
    )
    .unwrap_or_else(|e| panic!("load stage {} at s = {s}: {e}", trained.n));
    let rows: Vec<usize> = match &trained.subset {
        None => {
            assert_eq!(train.len(), POPULATION, "subset 0 is of the whole split");
            subset_indices(POPULATION, SUBSET_SIZE, 0)[..count].to_vec()
        }
        // A run trained on subset 0 holds only its rows.
        Some(sub) => {
            assert!(
                sub.seed == 0 && sub.population == POPULATION && train.len() == SUBSET_SIZE,
                "the run trained on another subset"
            );
            (0..count).collect()
        }
    };
    let pick = |a: &ndarray::ArrayD<f32>| a.select(Axis(0), &rows);
    (
        OperatorDataset::new(pick(train.inputs()), pick(train.targets())),
        normalizers.y,
    )
}

/// The file of block (i, j), i ≤ j < 100: no two share a name, as j has no fewer digits than i.
pub fn block_path(dir: &Path, i: usize, j: usize) -> PathBuf {
    dir.join(format!("K{i}{j}.npy"))
}

/// A run's model, its first `count` samples at grid `s`, one per batch, and its decoder there.
fn load(dir: &Path, s: usize, count: usize, device: &Device) -> Loaded {
    let run = RunDir::open(dir).unwrap_or_else(|e| panic!("open {}: {e}", dir.display()));
    let model = run
        .load_model(device)
        .unwrap_or_else(|e| panic!("load the model: {e}"));
    let (data, normalizer) = samples(&run, s, count);
    let batches = device_loader::<4, 3, f32>(&data, device, 1, None);
    Loaded {
        model,
        batches: batches
            .iter()
            .enumerate()
            .map(|(j, batch)| batch.unwrap_or_else(|e| panic!("batch sample {j}: {e}")))
            .collect(),
        decoder: FlatDecoder::new(&normalizer, device),
    }
}

/// What [`load`] returns.
struct Loaded {
    model: FNO<4>,
    batches: Vec<Batch<4, 3>>,
    decoder: FlatDecoder,
}

/// The run's name, and its kernel directory `<run>_s<s>` in `out`, created.
fn kernel_dir(out: &Path, s: usize, dir: &Path) -> (String, PathBuf) {
    let name = dir.file_name().expect("a run directory");
    let name = name.to_string_lossy().into_owned();
    let out = out.join(format!("{name}_s{s}"));
    std::fs::create_dir_all(&out).expect("create the kernel directory");
    (name, out)
}

/// Writes `array` under another name first, so that an interrupted write leaves no `path`.
fn write_whole<T: WritableElement>(path: &Path, array: &Array2<T>) {
    let partial = path.with_extension("partial");
    write_npy(&partial, array).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    std::fs::rename(&partial, path).expect("name the finished file");
}

/// Writes `residual.npy`, `[count, s²]`, beside one run's kernel blocks: the [`GridResidual`] of
/// each of its first `count` samples on its own (B = 1).
pub fn residuals(out: &Path, s: usize, count: usize, dir: &Path, device: &Device) {
    let run = load(dir, s, count, device);
    let problem = GridResidual::<4, 3>::new(Some(&run.decoder));
    let residuals = run.batches.iter().flat_map(|batch| {
        let r = problem.residual(&run.model, batch).into_data();
        r.try_to_vec::<f32>().expect("f32 residuals")
    });
    let residuals = Array2::from_shape_vec((count, s * s), residuals.collect());
    let (_, out) = kernel_dir(out, s, dir);
    write_whole(&out.join("residual.npy"), &residuals.expect("[count, s²]"));
}

/// Writes one run's kernel blocks at grid `s` between its first `count` samples.
pub fn kernels(out: &Path, s: usize, count: usize, dir: &Path, device: &Device) {
    let Loaded {
        model,
        batches,
        decoder,
    } = load(dir, s, count, device);
    let problem = GridResidual::<4, 3>::new(Some(&decoder));
    let (name, out) = kernel_dir(out, s, dir);
    let layout = Layout::of(&model);
    let n = s * s;
    // The blocks still to build: a rerun skips those on disk.
    let missing: Vec<(usize, usize)> = (0..count)
        .map(|i| (i, i))
        .chain(cross_pairs(s, count))
        .filter(|&(i, j)| !block_path(&out, i, j).exists())
        .collect();
    // The rows of blocks in groups of HELD, each with the Jacobians of its own samples held.
    for first in (0..count).step_by(HELD) {
        let missing: Vec<(usize, usize)> = missing
            .iter()
            .copied()
            .filter(|(i, _)| (first..first + HELD).contains(i))
            .collect();
        let mut kept: Vec<(usize, Jacobian)> = Vec::new();
        for (j, batch) in batches.iter().enumerate() {
            if !missing.iter().any(|&(a, b)| a == j || b == j) {
                continue;
            }
            let start = Instant::now();
            let jac = Jacobian::new(&layout, n, |p| gradient(&model, &problem, batch, n, p));
            let products = start.elapsed().as_secs_f64();
            kept.push((j, jac));
            let jac = &kept[kept.len() - 1].1;
            for (i, other) in &kept {
                if missing.contains(&(*i, j)) {
                    write_whole(&block_path(&out, *i, j), &other.gram(jac, &layout));
                }
            }
            println!(
                "{name} s = {s} sample {j}: {n} VJPs {products:.1} s, with the Grams {:.1} s",
                start.elapsed().as_secs_f64()
            );
            // Keep only what a later sample's cross block needs.
            kept.retain(|&(i, _)| missing.iter().any(|&(a, b)| a == i && b > j));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::rel_error;
    use sciml_rs::neural_operators::models::fno::FNOConfig;

    /// The factored Jacobians' Grams against ⟨Jᵢᵀe_p, Jⱼᵀe_q⟩ of the whole gradients, on one
    /// sample and across two.
    #[test]
    fn factored_gram_matches_the_gradients_dot_products() {
        let device = Device::default().autodiff();
        let model: FNO<4> = FNOConfig::new(vec![2, 2], 1, 1)
            .with_hidden_channels(3)
            .with_n_layers(2)
            .init(&device);
        let layout = Layout::of(&model);
        let n = 36;
        let gradients: Vec<Vec<Vec<f32>>> = (0..2)
            .map(|i| {
                let x: Vec<f32> = (0..n).map(|p| ((p * p + 7 * i) as f32).sin()).collect();
                let x = Tensor::<1>::from_floats(x.as_slice(), &device).reshape([1, 6, 6, 1]);
                let batch = Batch {
                    inputs: x,
                    targets: Tensor::<3>::ones([1, 6, 6], &device),
                };
                let problem = GridResidual::<4, 3>::new(None);
                (0..n)
                    .map(|p| gradient(&model, &problem, &batch, n, p))
                    .collect()
            })
            .collect();
        let jac: Vec<Jacobian> = gradients
            .iter()
            .map(|g| Jacobian::new(&layout, n, |p| g[p].clone()))
            .collect();
        assert!(jac[0].rows.ncols() < gradients[0][0].len());
        for (i, j) in [(0, 0), (0, 1)] {
            let expected = Array2::from_shape_fn((n, n), |(p, q)| {
                let pairs = gradients[i][p].iter().zip(&gradients[j][q]);
                pairs
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum::<f64>()
            });
            let error = rel_error(jac[i].gram(&jac[j], &layout).view(), expected.view());
            assert!(error < 1e-6, "K{i}{j}: {error:e}");
        }
    }
}
