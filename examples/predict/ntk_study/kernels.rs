//! The dense kernel blocks of a run, from its gradients.

use std::path::Path;
use std::time::Instant;

use burn::{
    module::{Module, ModuleVisitor, Param},
    prelude::*,
};
use ndarray::{Array2, Axis, s};
use ndarray_npy::write_npy;
use sciml_rs::neural_operators::{
    data::{
        batcher::Batch,
        catalogue::stage,
        dataset::OperatorDataset,
        device_batcher::device_loader,
        loaders::poisson::{PoissonConfig, load_poisson_uniform, subset_indices},
        transforms::normalizers::FlatDecoder,
    },
    models::fno::FNO,
    optim::gauss_newton::vjp,
    runs::RunDir,
    training::gn::GridResidual,
};

use super::{SAMPLES, cross_pairs};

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
    /// If a gradient is not of the factored form: its norm must be kept to 1e-5 relative.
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
            let mut at = 0;
            for (w, q) in layout.spectral.iter().zip(&q) {
                w.project(&g, q, |v| {
                    row[at] = v as f32;
                    at += 1;
                });
            }
            for r in &layout.dense {
                for &v in &g[r.clone()] {
                    row[at] = v;
                    at += 1;
                }
            }
            let sq = |v: &f32| f64::from(*v).powi(2);
            let (full, kept): (f64, f64) = (g.iter().map(sq).sum(), row.iter().map(sq).sum());
            assert!(
                (kept / full - 1.0).abs() < 1e-5,
                "Jacobian: the factored gradient at point {p} keeps {kept:e} of {full:e}"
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
        let threads = 4;
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads)
                .map(|t| {
                    let z = &z;
                    scope.spawn(move || {
                        let mut k = Array2::<f64>::zeros((n, n));
                        for start in (t * CHUNK..width).step_by(threads * CHUNK) {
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

/// Writes one run's kernel blocks at grid `s`.
pub fn kernels(out: &Path, s: usize, dir: &Path, device: &Device) {
    let run = RunDir::open(dir).unwrap_or_else(|e| panic!("open {}: {e}", dir.display()));
    let model: FNO<4> = run
        .load_model(device)
        .unwrap_or_else(|e| panic!("load the model: {e}"));
    let trained: PoissonConfig = run.data_config().expect("the run's data config");
    let set = stage(trained.n).unwrap_or_else(|e| panic!("{e}"));
    let datasets = Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/poisson");
    // The normalisers are refit at s on the run's training set (decision 18).
    let (train, _, normalizers) = load_poisson_uniform::<f32>(
        datasets.join(set.npz("train")),
        datasets.join(set.npz("test")),
        &trained.clone().with_s(Some(s)),
    )
    .unwrap_or_else(|e| panic!("load stage {} at s = {s}: {e}", trained.n));
    // The first samples of subset 0 of 100; a run trained on that subset holds only its rows.
    let rows: Vec<usize> = match &trained.subset {
        None => subset_indices(train.len(), 100, 0)[..SAMPLES].to_vec(),
        Some(sub) => {
            assert!(
                sub.seed == 0 && train.len() == 100,
                "the run trained on another subset"
            );
            (0..SAMPLES).collect()
        }
    };
    let decoder = FlatDecoder::new(&normalizers.y, device);
    let problem = GridResidual::<4, 3>::new(Some(&decoder));
    let name = dir
        .file_name()
        .expect("a run directory")
        .to_string_lossy()
        .into_owned();
    let out = out.join(format!("{name}_s{s}"));
    std::fs::create_dir_all(&out).expect("create the kernel directory");
    let layout = Layout::of(&model);
    let path = |i: usize, j: usize| out.join(format!("K{i}{j}.npy"));
    // The blocks still to build: a rerun skips those on disk.
    let missing: Vec<(usize, usize)> = (0..SAMPLES)
        .map(|i| (i, i))
        .chain(cross_pairs(s))
        .filter(|&(i, j)| !path(i, j).exists())
        .collect();
    let mut kept: Vec<(usize, Jacobian)> = Vec::new();
    for (j, &row) in rows.iter().enumerate() {
        if !missing.iter().any(|&(a, b)| a == j || b == j) {
            continue;
        }
        let start = Instant::now();
        let pick = |a: &ndarray::ArrayD<f32>| a.select(Axis(0), &[row]);
        let one = OperatorDataset::new(pick(train.inputs()), pick(train.targets()));
        let batch: Batch<4, 3> = device_loader::<4, 3, f32>(&one, device, 1, None)
            .iter()
            .next()
            .expect("one sample")
            .unwrap_or_else(|e| panic!("batch the sample: {e}"));
        let n = s * s;
        let jac = Jacobian::new(&layout, n, |p| gradient(&model, &problem, &batch, n, p));
        let products = start.elapsed().as_secs_f64();
        kept.push((j, jac));
        let jac = &kept[kept.len() - 1].1;
        for (i, other) in &kept {
            if missing.contains(&(*i, j)) {
                // Written under another name first, so an interrupted write is not a block.
                let partial = path(*i, j).with_extension("partial");
                write_npy(&partial, &other.gram(jac, &layout)).expect("write a kernel block");
                std::fs::rename(&partial, path(*i, j)).expect("name the kernel block");
            }
        }
        println!(
            "{name} s = {s} sample {j}: {n} VJPs {products:.1} s, with the Grams {:.1} s",
            start.elapsed().as_secs_f64()
        );
        // Keep only what a later sample's cross block needs (1.3 GB each at s = 64).
        kept.retain(|&(i, _)| missing.iter().any(|&(a, b)| a == i && b > j));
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
