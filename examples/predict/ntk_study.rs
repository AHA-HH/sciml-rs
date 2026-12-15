//! Preconditioning CK0.3 (docs/preconditioning/tasks/CK0.3.md; proposal
//! docs/design/ntk-preconditioning.md §10): the empirical tangent kernel Kᵢ = JᵢJᵢᵀ of
//! trained Poisson FNOs on single samples: its HODLR ranks, its spread between samples, the
//! cross-sample blocks, and the condition number of K + λI under the candidate
//! preconditioners C1 (sine-diagonal), C2 (one mean HODLR kernel), C3 (a HODLR kernel per
//! sample) and Nyström (column sampling, D-NGD, arXiv:2505.21404).
//!
//! Run with (both in release, `--features datagen`):
//! - `cargo run … --example ntk_study -- kernels <out_dir> <s> <run_dir> ...`: writes the dense
//!   blocks Kᵢⱼ = JᵢJⱼᵀ of the first [`SAMPLES`] samples of Phase 7's subset 0 at grid s, to
//!   `<out_dir>/<run>_s<s>/K<i><j>.npy` (f64, i ≤ j; from s = 64 on only i = j and i = 0).
//!   One VJP per grid point and sample. Needs stage 3 in `datasets/poisson/`.
//! - `cargo run … --example ntk_study -- tables <out.md> <kernel_dir> ...`: the tables.
//!
//! K is the f64 Gram of the f32 gradients, not a sequence of products J(Jᵀv): the
//! finite-difference J v's error, times the largest eigenvalue, would hide the small ones.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::{
    module::{Module, ModuleVisitor, Param},
    prelude::*,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, ShapeBuilder, concatenate, s};
use ndarray_npy::{read_npy, write_npy};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};
use rlst::dense::linalg::lapack::interface::ev::{Ev, EvUplo, JobZEv};
use sciml_rs::neural_operators::{
    data::{
        batcher::Batch,
        catalogue::stage,
        dataset::OperatorDataset,
        device_batcher::device_loader,
        loaders::poisson::{PoissonConfig, load_poisson_uniform, subset_indices},
        transforms::normalizers::FlatDecoder,
    },
    hmatrix::{ClusterTree, Hodlr, LowRank, OffDiagonal, Truncation, peel},
    models::fno::FNO,
    optim::gauss_newton::vjp,
    runs::RunDir,
    training::gn::GridResidual,
};

/// Samples per run, the first of Phase 7's subset 0 of 100 (Phase 10 T4's training set).
const SAMPLES: usize = 4;
/// From this grid on, only the cross-sample blocks with sample 0 are formed.
const FEW_CROSS_FROM: usize = 64;
/// The batch size B of the Gauss–Newton step (D5's full batch on N = 100): the batch's block
/// is Kᵢ/B, so λ acts on Kᵢ as the shift Bλ.
const B: f64 = 100.0;
/// The damping λ: about the last of T4's run, an intermediate one, and GN200-D's last.
const LAMBDAS: [f64; 3] = [1e-2, 1e-5, 1e-8];
/// The gate's budget, in single-sample products.
const BUDGET: usize = 500;
/// Points per leaf of the cluster tree.
const LEAF: usize = 64;
/// The ranks of the `peel` against `from_dense` table, with [`SWEEP_OVERSAMPLING`].
const SWEEP: [usize; 4] = [4, 8, 16, 32];
const SWEEP_OVERSAMPLING: usize = 8;
/// The relative residual and the cap of the CG iteration counts.
const CG_TOL: f64 = 1e-2;
const CG_CAP: usize = 5000;
/// The tolerances of the rank tables (HC1).
const TOLERANCES: [f64; 2] = [1e-1, 1e-2];
/// HC1's bar on the ranks.
const RANK_BAR: usize = 32;
/// Seed of the probes and of the Nyström columns.
const SEED: u64 = 0;

// ---------------------------------------------------------------------------------------
// The kernels
// ---------------------------------------------------------------------------------------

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
fn kernels(out: &Path, s: usize, dir: &Path, device: &Device) {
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
        .flat_map(|j| (0..=j).map(move |i| (i, j)))
        .filter(|&(i, j)| i == j || i == 0 || s < FEW_CROSS_FROM)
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

// ---------------------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------------------

/// The eigenvalues of symmetric `a`, ascending, and its eigenvectors as columns if `vectors`.
fn eigh(a: ArrayView2<f64>, vectors: bool) -> (Array1<f64>, Array2<f64>) {
    let n = a.nrows();
    let mut f = Array2::zeros((n, n).f());
    f.assign(&a);
    let mut w = vec![0.0; n];
    let job = if vectors {
        JobZEv::Compute
    } else {
        JobZEv::None
    };
    let buffer = f.as_slice_memory_order_mut().expect("column-major");
    f64::ev(job, EvUplo::Lower, n, buffer, n, &mut w).expect("dsyev failed");
    (w.into(), f)
}

/// A preconditioner P = V (diag(w) + c) Vᵀ for any shift c, V orthogonal, w ≥ 0.
struct Precond {
    v: Array2<f64>,
    w: Array1<f64>,
}

impl Precond {
    /// From a symmetric approximation of the kernel, its negative eigenvalues set to 0.
    fn new(approx: ArrayView2<f64>) -> Self {
        let (w, v) = eigh(approx, true);
        Self {
            v,
            w: w.mapv(|x| x.max(0.0)),
        }
    }

    /// The block-diagonal preconditioner of `blocks`.
    fn block_diagonal(blocks: &[&Self]) -> Self {
        let m = blocks[0].w.len();
        let mut v = Array2::zeros((m * blocks.len(), m * blocks.len()));
        for (i, b) in blocks.iter().enumerate() {
            let r = i * m..(i + 1) * m;
            v.slice_mut(s![r.clone(), r]).assign(&b.v);
        }
        let w: Vec<_> = blocks.iter().map(|b| b.w.view()).collect();
        Self {
            v,
            w: concatenate(Axis(0), &w).expect("one axis"),
        }
    }

    /// [`conditioning`] of P^(−1/2) (K + cI) P^(−1/2) for each shift c: every κ, then every
    /// iteration count.
    fn measure(&self, k: ArrayView2<f64>, shifts: &[f64]) -> Vec<f64> {
        let a = self.v.t().dot(&k).dot(&self.v);
        let per_shift = shifts.iter().map(|&c| {
            let d = self.w.mapv(|w| (w + c).sqrt().recip());
            let mut m = &a * &d * d.view().insert_axis(Axis(1));
            m.diag_mut().scaled_add(c, &d.mapv(|x| x * x));
            conditioning(&eigh(m.view(), false).0)
        });
        kappas_then_iterations(per_shift)
    }
}

fn kappas_then_iterations(per_shift: impl Iterator<Item = (f64, f64)>) -> Vec<f64> {
    let (kappas, iterations): (Vec<f64>, Vec<f64>) = per_shift.unzip();
    [kappas, iterations].concat()
}

/// κ of a symmetric positive definite matrix from its eigenvalues `w`, ascending, and the CG
/// iterations to a relative residual of [`CG_TOL`] on a right-hand side with equal parts in
/// every eigenvector (at most [`CG_CAP`]): CG depends on a matrix through those alone.
fn conditioning(w: &Array1<f64>) -> (f64, f64) {
    let mut r = Array1::<f64>::ones(w.len());
    let mut p = r.clone();
    let mut rr = r.dot(&r);
    let target = CG_TOL * CG_TOL * rr;
    let mut iterations = 0;
    while rr > target && iterations < CG_CAP {
        let ap = w * &p;
        r.scaled_add(-rr / p.dot(&ap), &ap);
        let next = r.dot(&r);
        p = &r + &(p * (next / rr));
        rr = next;
        iterations += 1;
    }
    (w[w.len() - 1] / w[0], iterations as f64)
}

/// The orthogonal 1D basis of C1 on `s` uniform points: the s − 2 discrete sine modes, which
/// vanish at both ends, and the two end points' unit vectors.
fn sine_basis_1d(s: usize) -> Array2<f64> {
    let m = (s - 1) as f64;
    Array2::from_shape_fn((s, s), |(a, k)| match k {
        0 => f64::from(a == 0),
        k if k == s - 1 => f64::from(a == s - 1),
        k => (2.0 / m).sqrt() * (std::f64::consts::PI * (a * k % (2 * (s - 1))) as f64 / m).sin(),
    })
}

/// C1: the 2D sine basis (tensor product of [`sine_basis_1d`]) with the diagonal of `k` in it.
fn sine_diagonal(k: ArrayView2<f64>, s: usize) -> Precond {
    let s1 = sine_basis_1d(s);
    let v = Array2::from_shape_fn((s * s, s * s), |(p, q)| {
        s1[[p / s, q / s]] * s1[[p % s, q % s]]
    });
    let w = (&v * &k.dot(&v)).sum_axis(Axis(0));
    Precond { v, w }
}

/// The column-sampled Nyström approximation C W⁺ Cᵀ of `k` from `l` distinct uniform columns.
/// Eigenvalues of W below 1e-12 of its largest are dropped.
fn nystrom(k: ArrayView2<f64>, l: usize) -> Array2<f64> {
    let n = k.nrows();
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut columns: Vec<usize> = (0..n).collect();
    for i in 0..l {
        let j = i + (rng.next_u64() % (n - i) as u64) as usize;
        columns.swap(i, j);
    }
    columns.truncate(l);
    let c = k.select(Axis(1), &columns);
    let (w, u) = eigh(c.select(Axis(0), &columns).view(), true);
    let cut = 1e-12 * w[l - 1];
    let scale = w.mapv(|x| if x > cut { x.sqrt().recip() } else { 0.0 });
    let f = c.dot(&u) * &scale;
    f.dot(&f.t())
}

fn frobenius(a: ArrayView2<f64>) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// ‖a − b‖_F / ‖b‖_F.
fn rel_error(a: ArrayView2<f64>, b: ArrayView2<f64>) -> f64 {
    frobenius((&a - &b).view()) / frobenius(b)
}

/// `h` with every off-diagonal block cut to the rank `keep` gives for its singular values
/// (those of [`Hodlr::from_dense`], the norms of U's columns).
fn cut(h: &Hodlr, keep: impl Fn(&[f64]) -> usize) -> Hodlr {
    let cut = |b: &LowRank| {
        let r = keep(&singular_values(b));
        LowRank {
            u: b.u.slice(s![.., ..r]).to_owned(),
            v: b.v.slice(s![.., ..r]).to_owned(),
        }
    };
    let blocks = h
        .blocks()
        .iter()
        .map(|level| {
            level
                .iter()
                .map(|b| OffDiagonal {
                    upper: cut(&b.upper),
                    lower: cut(&b.lower),
                })
                .collect()
        })
        .collect();
    Hodlr::from_parts(h.tree().clone(), h.leaves().to_vec(), blocks)
}

fn singular_values(b: &LowRank) -> Vec<f64> {
    b.u.columns()
        .into_iter()
        .map(|c| c.dot(&c).sqrt())
        .collect()
}

fn above(sv: &[f64], cut: f64) -> usize {
    sv.iter().take_while(|&&x| x > cut).count()
}

/// `from_dense` with nothing truncated, from which [`cut`] gives every rank.
fn full_hodlr(k: ArrayView2<f64>, s: usize) -> Hodlr {
    let all = Truncation {
        max_rank: usize::MAX,
        rel_tol: 0.0,
    };
    Hodlr::from_dense(k, ClusterTree::new(&[s, s], LEAF), all)
}

/// [`peel`] of `k` at rank `rank`, densified and symmetrised (its leaves carry the sketches'
/// asymmetric error), and the products with `k` it took.
fn peeled(k: ArrayView2<f64>, s: usize, rank: usize, oversampling: usize) -> (Array2<f64>, usize) {
    let mut products = 0;
    let truncation = Truncation {
        max_rank: rank,
        rel_tol: 0.0,
    };
    let tree = ClusterTree::new(&[s, s], LEAF);
    let h = peel(tree, truncation, oversampling, SEED, |x| {
        products += x.ncols();
        k.dot(&x)
    });
    let a = h.to_dense();
    ((&a + &a.t()) / 2.0, products)
}

/// The largest k + p that `peel` can take on an s × s grid within [`BUDGET`] single-sample
/// products at `b` samples per probe, as (k, p) with p = 8, or half of k + p if less.
fn affordable(s: usize, b: usize) -> (usize, usize) {
    let levels = ClusterTree::new(&[s, s], LEAF).levels();
    let r = (BUDGET / b).saturating_sub(LEAF) / (2 * levels);
    assert!(r >= 2, "no rank fits {BUDGET} products at b = {b}");
    let p = (r / 2).min(8);
    (r - p, p)
}

// ---------------------------------------------------------------------------------------
// The tables
// ---------------------------------------------------------------------------------------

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

/// Bλ for each of [`LAMBDAS`].
fn shifts() -> Vec<f64> {
    LAMBDAS.iter().map(|l| B * l).collect()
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

    fn pairs(&self) -> Vec<(usize, usize)> {
        (0..SAMPLES)
            .flat_map(|j| (0..j).map(move |i| (i, j)))
            .filter(|&(i, _)| i == 0 || self.s < FEW_CROSS_FROM)
            .collect()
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
        for (i, j) in self.pairs() {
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
                Precond::new(peeled(k.view(), s, k1, p1).0.view())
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
            store.arm(target("peel"), || {
                Precond::new(peeled(mean, s, k3, p3).0.view())
            });
            store.arm(target("truncated"), || {
                Precond::new(truncated(mean, s, k3).view())
            });
            store.arm(target("nystrom"), || {
                Precond::new(nystrom(mean, BUDGET / (SAMPLES - 1)).view())
            });
        }
        if s < FEW_CROSS_FROM {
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
        for (i, j) in self.pairs() {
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
            repeat(Precond::new(peeled(own[0].view(), self.s, k1, p1).0.view()))
        });
        store.arm(target("nystrom"), || {
            Precond::new(nystrom(k.view(), BUDGET).view())
        });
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

/// [`conditioning`] of K + cI from K's eigenvalues `w`, for each shift.
fn unpreconditioned(w: &Array1<f64>) -> Vec<f64> {
    kappas_then_iterations(shifts().into_iter().map(|c| conditioning(&(w + c))))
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
/// the errors of `from_dense` at each rank of [`SWEEP`], and those of [`peel`].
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
    let peel = SWEEP.map(|r| rel_error(peeled(k, s, r, SWEEP_OVERSAMPLING).0.view(), k));
    out.extend(dense);
    out.extend(peel);
    out
}

/// `from_dense` at rank `rank`, densified.
fn truncated(k: ArrayView2<f64>, s: usize, rank: usize) -> Array2<f64> {
    let truncation = Truncation {
        max_rank: rank,
        rel_tol: 0.0,
    };
    Hodlr::from_dense(k, ClusterTree::new(&[s, s], LEAF), truncation).to_dense()
}

fn tables(out: &Path, dirs: &[PathBuf]) {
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

/// The geometric mean of `values` and, if they differ, their range.
fn summary(values: &[f64], show: impl Fn(f64) -> String) -> String {
    let mean = (values.iter().map(|v| v.ln()).sum::<f64>() / values.len() as f64).exp();
    let (lo, hi) = range(values);
    if lo == hi {
        return show(lo);
    }
    format!("{} [{}, {}]", show(mean), show(lo), show(hi))
}

fn range(values: &[f64]) -> (f64, f64) {
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    (lo, values.iter().copied().fold(f64::NEG_INFINITY, f64::max))
}

/// The values at `index` of the measurements whose key starts with `prefix`.
fn column(store: &Store, prefix: &str, index: usize) -> Vec<f64> {
    let values: Vec<f64> = store
        .done
        .iter()
        .filter(|(key, _)| key.starts_with(prefix))
        .map(|(_, v)| v[index])
        .collect();
    assert!(!values.is_empty(), "no measurement {prefix:?}");
    values
}

fn header(w: &mut String, title: &str, text: &str, columns: &[String]) {
    writeln!(w, "\n### {title}\n\n{text}\n").unwrap();
    writeln!(w, "| {} |", columns.join(" | ")).unwrap();
    writeln!(w, "|{}", " --- |".repeat(columns.len())).unwrap();
}

fn row(w: &mut String, cells: &[String]) {
    writeln!(w, "| {} |", cells.join(" | ")).unwrap();
}

fn names(columns: &[&str]) -> Vec<String> {
    columns.iter().map(|c| (*c).to_owned()).collect()
}

/// The κ and iteration columns, one of each per λ.
fn lambda_columns() -> Vec<String> {
    let of = |what: &str| LAMBDAS.map(|l| format!("{what}, λ = {l:e}"));
    [of("κ"), of("CG")].concat()
}

/// The cells of [`lambda_columns`]: the measurements of `prefix`, from value `first` on.
fn lambda_cells(store: &Store, prefix: &str, first: usize) -> Vec<String> {
    (0..2 * LAMBDAS.len())
        .map(|i| {
            let values = column(store, prefix, first + i);
            if i < LAMBDAS.len() {
                summary(&values, sci)
            } else {
                summary(&values, |x| format!("{x:.0}"))
            }
        })
        .collect()
}

fn render(measured: &[(Kernels, Store)]) -> String {
    let mut md = String::new();
    let w = &mut md;
    let id = |k: &Kernels| vec![format!("`{}`", k.run), k.s.to_string()];
    let levels = |s: usize| ClusterTree::new(&[s, s], LEAF).levels();

    let columns = names(&[
        "run",
        "s",
        "λ₁",
        "λ₁₀/λ₁",
        "λ₁₀₀/λ₁",
        "λ₁₀₀₀/λ₁",
        "λ_n/λ₁",
        "above 1e-2·B",
        "above 1e-5·B",
        "above 1e-8·B",
    ]);
    header(
        w,
        "Spectra of Kᵢ",
        "The last columns count the eigenvalues above Bλ.",
        &columns,
    );
    for (k, store) in measured {
        let top = column(store, "spectrum", 0);
        let mut cells = id(k);
        cells.push(summary(&top, sci));
        for i in 1..5 {
            let v: Vec<f64> = column(store, "spectrum", i)
                .iter()
                .zip(&top)
                .map(|(x, t)| x.max(0.0) / t)
                .collect();
            cells.push(summary(&v, sci));
        }
        for i in 5..8 {
            cells.push(summary(&column(store, "spectrum", i), |x| {
                format!("{x:.0}")
            }));
        }
        row(w, &cells);
    }

    let columns = names(&[
        "run",
        "s",
        "tolerance",
        "max rank",
        "by level, coarsest first",
        "max rank, cut at tol · ‖K‖₂",
        "error of the first cut",
    ]);
    let text = format!(
        "Kᵢ on a cluster tree with leaves of {LEAF} points: the largest rank over blocks and \
         samples, each block's singular values cut at tol times its own largest; HC1's bar is \
         {RANK_BAR}. Errors are relative, in the Frobenius norm."
    );
    header(w, "HODLR ranks", &text, &columns);
    for (k, store) in measured {
        let l = levels(k.s);
        for (t, tol) in TOLERANCES.iter().enumerate() {
            let at = t * (2 * l + 1);
            let max = |i: usize| range(&column(store, "ranks", at + i)).1;
            let by_level: Vec<f64> = (0..l).map(max).collect();
            let global: Vec<f64> = (l..2 * l).map(max).collect();
            let mut cells = id(k);
            cells.push(format!("{tol:e}"));
            cells.push(range(&by_level).1.to_string());
            let list: Vec<String> = by_level.iter().map(f64::to_string).collect();
            cells.push(list.join(", "));
            cells.push(range(&global).1.to_string());
            cells.push(summary(&column(store, "ranks", at + 2 * l), sci));
            row(w, &cells);
        }
    }

    let mut columns = names(&["run", "s"]);
    columns.extend(SWEEP.map(|r| format!("k = {r}")));
    let text = format!(
        "Relative Frobenius errors, `peel` (p = {SWEEP_OVERSAMPLING}) / `from_dense`, of Kᵢ at the \
         same rank k in every block; geometric means over the samples."
    );
    header(w, "`peel` against `from_dense`", &text, &columns);
    for (k, store) in measured {
        let first = TOLERANCES.len() * (2 * levels(k.s) + 1);
        let mut cells = id(k);
        for i in 0..SWEEP.len() {
            let mean = |at: usize| {
                let v = column(store, "ranks", first + at);
                sci((v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp())
            };
            cells.push(format!("{} / {}", mean(i + SWEEP.len()), mean(i)));
        }
        row(w, &cells);
    }

    let columns = names(&[
        "s",
        "samples per probe b",
        "products allowed",
        "k + p",
        "k",
        "p",
        "single-sample products",
    ]);
    let text = format!(
        "2(k + p)·levels + {LEAF} products with a mean of b samples cost b times as many \
         single-sample products; the largest k + p within {BUDGET} of those."
    );
    header(w, "What the budget buys", &text, &columns);
    let mut grids: Vec<usize> = measured.iter().map(|m| m.0.s).collect();
    grids.sort_unstable();
    grids.dedup();
    for s in grids {
        for b in 1..SAMPLES {
            let (k, p) = affordable(s, b);
            let used = b * (2 * (k + p) * levels(s) + LEAF);
            row(
                w,
                &[s, b, BUDGET / b, k + p, k, p, used].map(|x| x.to_string()),
            );
        }
    }

    let columns = names(&[
        "run",
        "s",
        "‖Kᵢ − Kⱼ‖ / √(‖Kᵢ‖‖Kⱼ‖)",
        "cosine of Kᵢ and Kⱼ",
        "‖Kᵢⱼ‖ / √(‖Kᵢ‖‖Kⱼ‖)",
    ]);
    header(
        w,
        "Between samples",
        "i ≠ j, Frobenius norms. The cosine is ⟨Kᵢ, Kⱼ⟩ / (‖Kᵢ‖‖Kⱼ‖), 1 for kernels equal up to \
         scale; the last column is the cross-sample block's size.",
        &columns,
    );
    for (k, store) in measured {
        let mut cells = id(k);
        cells.push(summary(&column(store, "spread", 0), sci));
        cells.push(summary(&column(store, "spread", 1), |x| format!("{x:.4}")));
        cells.push(summary(&column(store, "cross", 0), sci));
        row(w, &cells);
    }

    for (k, store) in measured {
        let (k1, p1) = affordable(k.s, 1);
        let (k3, p3) = affordable(k.s, SAMPLES - 1);
        let mut columns = names(&["preconditioner"]);
        columns.extend(lambda_columns());
        header(
            w,
            &format!("κ of Kᵢ + BλI: `{}`, s = {}", k.run, k.s),
            "",
            &columns,
        );
        let mut arm = |label: String, prefix: &str, first: usize| {
            let mut cells = vec![label];
            cells.extend(lambda_cells(store, prefix, first));
            row(w, &cells);
        };
        let third = BUDGET / (SAMPLES - 1);
        arm("C0d, none".into(), "spectrum", 8);
        arm(
            "C1, sine diagonal of the mean of the others".into(),
            "mean sine",
            0,
        );
        arm(
            format!("**C2**, `peel`, b = 1, k = {k1}, p = {p1}"),
            "one peel",
            0,
        );
        arm(
            format!("C2, `from_dense`, b = 1, k = {k1}"),
            "one truncated",
            0,
        );
        arm(
            "C2's limit at b = 1: another sample's kernel, uncompressed".into(),
            "one exact",
            0,
        );
        arm(
            format!("C2, `peel`, b = 3, k = {k3}, p = {p3}"),
            "mean peel",
            0,
        );
        arm(
            format!("C2, `from_dense`, b = 3, k = {k3}"),
            "mean truncated",
            0,
        );
        arm(
            "C2's limit at b = 3: the mean of the others, uncompressed".into(),
            "mean exact",
            0,
        );
        arm(
            format!("C3, `peel` of Kᵢ, k = {k1}, p = {p1}"),
            "own peel",
            0,
        );
        arm(
            format!("C3, `from_dense` of Kᵢ, k = {k1}"),
            "own truncated",
            0,
        );
        arm(
            format!("Nyström, b = 1, {BUDGET} columns"),
            "one nystrom",
            0,
        );
        arm(
            format!("Nyström, b = 3, {third} columns"),
            "mean nystrom",
            0,
        );
        arm(format!("Nyström of Kᵢ, {BUDGET} columns"), "own nystrom", 0);
    }

    let mut columns = names(&["run", "s"]);
    columns.extend(LAMBDAS.map(|l| format!("κ(C1)/κ(C2), λ = {l:e}")));
    header(
        w,
        "The gate's κ bar",
        "C2 by `peel` at b = 1, within the budget; per sample, then the geometric mean \
         and range. The gate asks for at least 10.",
        &columns,
    );
    for (k, store) in measured {
        let mut cells = id(k);
        for l in 0..LAMBDAS.len() {
            let ratios: Vec<f64> = (0..SAMPLES)
                .map(|i| {
                    let at = |arm: &str| store.get(&format!("{arm} {i}"))[l];
                    at("mean sine") / at("one peel")
                })
                .collect();
            cells.push(summary(&ratios, sci));
        }
        row(w, &cells);
    }

    for (k, store) in measured.iter().filter(|m| m.1.has("batch none")) {
        let mut columns = names(&["preconditioner"]);
        columns.extend(lambda_columns());
        let title = format!("κ of the {SAMPLES}-sample batch: `{}`, s = {}", k.run, k.s);
        header(w, &title, "", &columns);
        for (label, key) in [
            ("none", "batch none"),
            ("C1, block-diagonal", "batch sine"),
            ("C2, `peel` of K₀ at b = 1", "batch peel"),
            (
                "C2's limit: the mean kernel, uncompressed",
                "batch exact mean",
            ),
            ("C3's limit: each Kᵢ, uncompressed", "batch exact own"),
            ("Nyström of the whole matrix, 500 columns", "batch nystrom"),
        ] {
            let mut cells = names(&[label]);
            cells.extend(lambda_cells(store, key, 0));
            row(w, &cells);
        }
    }
    md
}

fn main() {
    let usage =
        "usage: ntk_study kernels <out_dir> <s> <run_dir> ... | tables <out.md> <kernel_dir> ...";
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["kernels", out, s, ref runs @ ..] if !runs.is_empty() => {
            let s = s.parse().expect("s is a grid size");
            let device = Device::default().autodiff();
            println!("device {device:?}");
            for run in runs {
                kernels(Path::new(out), s, Path::new(run), &device);
            }
        }
        ["tables", out, ref dirs @ ..] if !dirs.is_empty() => {
            let dirs: Vec<PathBuf> = dirs.iter().map(PathBuf::from).collect();
            tables(Path::new(out), &dirs);
        }
        _ => panic!("{usage}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sciml_rs::neural_operators::models::fno::FNOConfig;

    fn gaussian_like(n: usize, m: usize, seed: u64) -> Array2<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        Array2::from_shape_simple_fn((n, m), || {
            f64::from(rng.next_u32()) / f64::from(u32::MAX) - 0.5
        })
    }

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
                let x = gaussian_like(n, 1, i)
                    .mapv(|v| v as f32)
                    .into_raw_vec_and_offset()
                    .0;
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

    /// κ is 1 under the kernel itself; with P = I and a diagonal kernel it is the ratio of the
    /// shifted ends, and CG needs one iteration per distinct eigenvalue at most.
    #[test]
    fn kappa_closed_forms() {
        let g = gaussian_like(20, 20, 1);
        let k = g.dot(&g.t());
        let exact = Precond::new(k.view()).measure(k.view(), &[1e-3]);
        assert!((exact[0] - 1.0).abs() < 1e-8 && exact[1] == 1.0);
        let k = Array2::from_diag(&Array1::from(vec![7.0, 1.0, 1.0]));
        let none = Precond {
            v: Array2::eye(3),
            w: Array1::zeros(3),
        };
        let measured = none.measure(k.view(), &[1.0]);
        assert!((measured[0] - 4.0).abs() < 1e-12 && measured[1] == 2.0);
        assert_eq!(
            unpreconditioned(&Array1::from(vec![0.0, 1.0])).len(),
            2 * LAMBDAS.len()
        );
    }

    /// C1's basis is orthogonal, so a kernel diagonal in it has κ = 1 under C1.
    #[test]
    fn sine_diagonal_inverts_a_sine_diagonal_kernel() {
        let s = 6;
        let s1 = sine_basis_1d(s);
        assert!(rel_error(s1.t().dot(&s1).view(), Array2::eye(s).view()) < 1e-14);
        let v = sine_diagonal(Array2::eye(s * s).view(), s).v;
        let w = Array1::from_iter((0..s * s).map(|i| (i + 1) as f64));
        let k = (&v * &w).dot(&v.t());
        let kappa = sine_diagonal(k.view(), s).measure(k.view(), &[0.1])[0];
        assert!((kappa - 1.0).abs() < 1e-10, "{kappa}");
    }

    /// Nyström from at least rank-many columns reproduces a low-rank kernel.
    #[test]
    fn nystrom_is_exact_at_the_rank() {
        let g = gaussian_like(30, 5, 2);
        let k = g.dot(&g.t());
        assert!(rel_error(nystrom(k.view(), 10).view(), k.view()) < 1e-8);
    }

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
