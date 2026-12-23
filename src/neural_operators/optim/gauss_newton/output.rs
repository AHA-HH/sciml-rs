//! The output-space preconditioners [`GaussNewton`](super::GaussNewton) builds from its own
//! kernel products (preconditioning CK1.2a; proposal §5.1, §5.2, §5.5): C1 ([`SineDiagonal`]),
//! its 1D periodic form C1f ([`FourierDiagonal`], CK1.5a, §5.7) and C4 ([`Nystrom`]) as
//! [`OutputPreconditioner`]s, all applied on the device for any shift, and D4a's rebuild rule ([`Refresh`], [`RefreshState`]). The definitions are CK0.4's,
//! the measured ones (`examples/predict/ntk_study/linalg.rs`, `system.rs`).

use burn::{config::Config, prelude::*, tensor::TensorData};
use ndarray::Array2;
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

use super::dual::OutputPreconditioner;
use crate::neural_operators::optim::soap::host::{read, symmetric_eigen, write};

/// Which output-space preconditioner the optimiser builds and keeps (preconditioning CK1.2a).
#[derive(Config, Debug, PartialEq)]
pub enum OutputPreconditionerConfig {
    /// C1: each sample's block in the 2D sine basis of its `side` × `side` grid, with the
    /// batch's mean diagonal of SᵀKᵢS there, estimated from `probes` kernel products.
    SineDiagonal {
        /// The grid's side s: the residual is `[B · s²]`, sample-major, each sample row-major.
        side: usize,
        /// Hutchinson probes per build, one kernel product each.
        probes: usize,
    },
    /// C4: a Nyström approximation of the whole batch kernel from `columns` sampled columns,
    /// one kernel product each.
    Nystrom {
        /// ℓ, the columns.
        columns: usize,
    },
    /// C1f (preconditioning CK1.5a, D21): each sample's block in the orthonormal real Fourier
    /// basis of its `points` periodic points, with the batch's mean diagonal of FᵀKᵢF there,
    /// estimated from `probes` kernel products.
    FourierDiagonal {
        /// The points s of a sample: the residual is `[B · s]`, sample-major.
        points: usize,
        /// Hutchinson probes per build, one kernel product each.
        probes: usize,
    },
}

impl OutputPreconditionerConfig {
    /// The preconditioner, from `kernel`'s products K v (seeded by `seed`; `like` the residual,
    /// `[m]`), and the products it took.
    ///
    /// # Panics
    /// As [`SineDiagonal::build`], [`Nystrom::build`] or [`FourierDiagonal::build`].
    pub(super) fn build(
        &self,
        seed: u64,
        like: &Tensor<1>,
        kernel: impl FnMut(&Tensor<1>) -> Tensor<1>,
    ) -> (OutputFactors, usize) {
        match *self {
            OutputPreconditionerConfig::SineDiagonal { side, probes } => (
                OutputFactors::SineDiagonal(SineDiagonal::build(side, probes, seed, like, kernel)),
                probes,
            ),
            OutputPreconditionerConfig::Nystrom { columns } => (
                OutputFactors::Nystrom(Nystrom::build(columns, seed, like, kernel)),
                columns,
            ),
            OutputPreconditionerConfig::FourierDiagonal { points, probes } => (
                OutputFactors::FourierDiagonal(FourierDiagonal::build(
                    points, probes, seed, like, kernel,
                )),
                probes,
            ),
        }
    }

    /// Whether `factors` is of this kind (for C1 and C1f, on this grid): a state built under
    /// another config is not resumed under this one.
    pub(super) fn matches(&self, factors: &OutputFactors) -> bool {
        match (self, factors) {
            (Self::SineDiagonal { side, .. }, OutputFactors::SineDiagonal(p)) => {
                p.basis.dims()[0] == *side
            }
            (Self::Nystrom { .. }, OutputFactors::Nystrom(_)) => true,
            (Self::FourierDiagonal { points, .. }, OutputFactors::FourierDiagonal(p)) => {
                p.basis.dims()[0] == *points
            }
            _ => false,
        }
    }
}

/// When the optimiser rebuilds its output-space preconditioner.
#[derive(Config, Debug, PartialEq)]
pub enum Refresh {
    /// D4a: rebuild when a step's CG count exceeds `ratio` times the first count after the
    /// last build in the same decade of λ (a decade without a reference sets it and cannot
    /// trigger), or at `max_age` steps old.
    Rule {
        /// ρ of the rule (1.5 signed off).
        ratio: f64,
        /// T_max (50 signed off).
        max_age: u64,
    },
    /// Every `steps` steps (the fixed T logged beside the rule).
    Every {
        /// T.
        steps: u64,
    },
}

impl Refresh {
    /// D4a as signed off 2026-12-21: ratio 1.5, at most 50 steps old.
    pub const D4A: Refresh = Refresh::Rule {
        ratio: 1.5,
        max_age: 50,
    };
}

/// When the held preconditioner was built and what D4a's rule has seen since.
#[derive(Clone, Debug, PartialEq)]
pub struct RefreshState {
    /// The step it was built at.
    pub built_at: u64,
    /// The rule's reference CG count per decade of λ (⌊log₁₀ λ⌋), since that build.
    pub references: Vec<(i64, usize)>,
    /// A step since that build asked for a rebuild.
    pub stale: bool,
}

impl RefreshState {
    /// A preconditioner built at `step`, nothing seen yet.
    pub fn new(step: u64) -> Self {
        Self {
            built_at: step,
            references: Vec::new(),
            stale: false,
        }
    }

    /// Whether step `step` rebuilds first under `refresh`: a step asked for it, or the
    /// preconditioner is `max_age` (or `steps`) steps old.
    pub fn due(&self, refresh: &Refresh, step: u64) -> bool {
        let limit = match *refresh {
            Refresh::Rule { max_age, .. } => max_age,
            Refresh::Every { steps } => steps,
        };
        self.stale || step.saturating_sub(self.built_at) >= limit
    }

    /// Takes a step's damping `lambda` and CG count under `refresh` (nothing to take for
    /// [`Refresh::Every`]).
    pub fn record(&mut self, refresh: &Refresh, lambda: f64, cg_iterations: usize) {
        let Refresh::Rule { ratio, .. } = *refresh else {
            return;
        };
        let decade = lambda.log10().floor() as i64;
        match self.references.iter().find(|(d, _)| *d == decade) {
            Some(&(_, reference)) => self.stale |= cg_iterations as f64 > ratio * reference as f64,
            None => self.references.push((decade, cg_iterations)),
        }
    }
}

/// C1 built: S₁ and d̂. M = S(diag(d̂) + cI)Sᵀ on each sample's block, S = S₁ ⊗ S₁.
#[derive(Clone, Debug)]
pub struct SineDiagonal {
    /// S₁, `[s, s]`: CK0.4's 1D basis, the s − 2 discrete sine modes and the two end points'
    /// unit vectors; orthogonal and symmetric.
    pub basis: Tensor<2>,
    /// d̂ in sine coordinates, `[s, s]`, ≥ 0.
    pub diagonal: Tensor<2>,
}

impl SineDiagonal {
    /// d̂ from `probes` Rademacher probes z in sine coordinates, drawn by `seed`: the mean over
    /// probes and samples of (Sᵀ K S z) ⊙ z, clamped at 0. `kernel` computes K v; `like` is the
    /// residual, `[m]`, m = B s² (its device and dtype).
    ///
    /// # Panics
    /// If `side` < 3, `probes` is 0, or m is not a multiple of s².
    pub fn build(
        side: usize,
        probes: usize,
        seed: u64,
        like: &Tensor<1>,
        mut kernel: impl FnMut(&Tensor<1>) -> Tensor<1>,
    ) -> Self {
        assert!(
            side >= 3 && probes > 0,
            "SineDiagonal: need side >= 3 and probes > 0"
        );
        let [m] = like.dims();
        assert!(
            m % (side * side) == 0,
            "SineDiagonal: {m} outputs are not samples of {side}²"
        );
        let basis = sine_basis(side, like);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut sum = like.zeros_like();
        for _ in 0..probes {
            let signs: Vec<f64> = (0..m)
                .map(|_| if rng.next_u32() & 1 == 0 { -1.0 } else { 1.0 })
                .collect();
            let z = vector(signs, like);
            let kz = kernel(&transform(&basis, &z, side));
            sum = sum + transform(&basis, &kz, side) * z;
        }
        let samples = m / (side * side);
        let diagonal = sum
            .reshape([samples, side, side])
            .mean_dim(0)
            .reshape([side, side])
            .div_scalar(probes as f64)
            .clamp_min(0.0);
        Self { basis, diagonal }
    }
}

impl OutputPreconditioner for SineDiagonal {
    fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1> {
        let [side, _] = self.basis.dims();
        let [m] = r.dims();
        let scale = self.diagonal.clone().add_scalar(shift).unsqueeze::<3>();
        let z = transform(&self.basis, r, side).reshape([m / (side * side), side, side]) / scale;
        transform(&self.basis, &z.reshape([m]), side)
    }
}

/// C1f built: F and d̂. M = F(diag(d̂) + cI)Fᵀ on each sample's block (preconditioning CK1.5a).
#[derive(Clone, Debug)]
pub struct FourierDiagonal {
    /// F, `[s, s]`: the orthonormal real Fourier basis of s periodic points, one mode a column:
    /// the constant, then cos and sin of each frequency below s/2, and at even s the
    /// alternating mode.
    pub basis: Tensor<2>,
    /// d̂ in Fourier coordinates, `[s]`, ≥ 0.
    pub diagonal: Tensor<1>,
}

impl FourierDiagonal {
    /// d̂ from `probes` Rademacher probes z in Fourier coordinates, drawn by `seed`: the mean
    /// over probes and samples of (Fᵀ K F z) ⊙ z, clamped at 0 (proposal §5.7). `kernel`
    /// computes K v; `like` is the residual, `[m]`, m = B s (its device and dtype).
    ///
    /// # Panics
    /// If `points` < 2, `probes` is 0, or m is not a multiple of s.
    pub fn build(
        points: usize,
        probes: usize,
        seed: u64,
        like: &Tensor<1>,
        mut kernel: impl FnMut(&Tensor<1>) -> Tensor<1>,
    ) -> Self {
        assert!(
            points >= 2 && probes > 0,
            "FourierDiagonal: need points >= 2 and probes > 0"
        );
        let [m] = like.dims();
        assert!(
            m % points == 0,
            "FourierDiagonal: {m} outputs are not samples of {points}"
        );
        let basis = fourier_basis(points, like);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut sum = like.zeros_like().reshape([m / points, points]);
        for _ in 0..probes {
            let signs: Vec<f64> = (0..m)
                .map(|_| if rng.next_u32() & 1 == 0 { -1.0 } else { 1.0 })
                .collect();
            let z = vector(signs, like).reshape([m / points, points]);
            let kz = kernel(&from_modes(&basis, z.clone()));
            sum = sum + to_modes(&basis, &kz) * z;
        }
        let diagonal = sum
            .mean_dim(0)
            .reshape([points])
            .div_scalar(probes as f64)
            .clamp_min(0.0);
        Self { basis, diagonal }
    }
}

impl OutputPreconditioner for FourierDiagonal {
    fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1> {
        let scale = self.diagonal.clone().add_scalar(shift).unsqueeze::<2>();
        from_modes(&self.basis, to_modes(&self.basis, r) / scale)
    }
}

/// C4 built: U and Λ. M = UΛUᵀ + cI, as CK0.4 measured it.
#[derive(Clone, Debug)]
pub struct Nystrom {
    /// U, `[m, k]`, orthonormal columns.
    pub basis: Tensor<2>,
    /// Λ, `[k]`, positive.
    pub values: Tensor<1>,
}

impl Nystrom {
    /// From `columns` distinct uniform columns C = K E (`kernel` computes K v), drawn by
    /// `seed`: W the rows of C at those columns, F = C U_W diag(w^(−1/2)) for W = U_W diag(w)
    /// U_Wᵀ, then U and Λ from FᵀF = Q diag(Λ) Qᵀ, U = F Q Λ^(−1/2), so UΛUᵀ = C W⁺ Cᵀ.
    /// Eigenvalues at or below 1e-12 of the largest are dropped at both stages. `like` is the
    /// residual, `[m]`. W and FᵀF are symmetrised and solved on the host in f64 (SOAP's
    /// Jacobi), the rest on the device.
    ///
    /// # Panics
    /// If `columns` is 0 or exceeds m, or the columns are all zero.
    pub fn build(
        columns: usize,
        seed: u64,
        like: &Tensor<1>,
        mut kernel: impl FnMut(&Tensor<1>) -> Tensor<1>,
    ) -> Self {
        let [m] = like.dims();
        assert!(
            (1..=m).contains(&columns),
            "Nystrom: need 1 <= columns <= {m}"
        );
        let picks = picked_columns(m, columns, seed);
        let unit = |j: usize| {
            let mut e = vec![0.0; m];
            e[j] = 1.0;
            vector(e, like)
        };
        let c = Tensor::stack::<2>(picks.iter().map(|&j| kernel(&unit(j))).collect(), 1);
        let rows = Tensor::<1, Int>::from_data(
            TensorData::new(picks.iter().map(|&j| j as i64).collect(), [columns]),
            &like.device(),
        );
        let template = like_matrix(like);
        let (w, u_w) = symmetric_eigen(symmetric(read(&c.clone().select(0, rows))));
        let f = c.matmul(write(scaled_columns(u_w, &w), &template));
        let gram = f.clone().transpose().matmul(f.clone());
        let (lambda, q) = symmetric_eigen(symmetric(read(&gram)));
        let cut = cut(&lambda);
        let kept: Vec<usize> = (0..lambda.len()).filter(|&i| lambda[i] > cut).collect();
        assert!(
            !kept.is_empty(),
            "Nystrom: the sampled columns are all zero"
        );
        let q = q.select(ndarray::Axis(1), &kept);
        let lambda: Vec<f64> = kept.iter().map(|&i| lambda[i]).collect();
        let basis = f.matmul(write(scaled_columns(q, &lambda), &template));
        Self {
            basis,
            values: vector(lambda, like),
        }
    }
}

impl OutputPreconditioner for Nystrom {
    fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1> {
        let [m] = r.dims();
        let [k] = self.values.dims();
        // M⁻¹ = U((Λ + c)⁻¹ − c⁻¹)Uᵀ + c⁻¹I
        let gain = self
            .values
            .clone()
            .add_scalar(shift)
            .recip()
            .sub_scalar(1.0 / shift);
        let t = self
            .basis
            .clone()
            .transpose()
            .matmul(r.clone().reshape([m, 1]));
        let y = self
            .basis
            .clone()
            .matmul(t * gain.reshape([k, 1]))
            .reshape([m]);
        y + r.clone().div_scalar(shift)
    }
}

/// A built output-space preconditioner, as the optimiser holds and checkpoints it.
#[derive(Clone, Debug)]
pub enum OutputFactors {
    /// C1.
    SineDiagonal(SineDiagonal),
    /// C4.
    Nystrom(Nystrom),
    /// C1f.
    FourierDiagonal(FourierDiagonal),
}

impl OutputFactors {
    /// Whether it applies to a residual of length `m`: C4 is built on one batch's outputs, so a
    /// batch of another size rebuilds it (one of the same size is the trainer's to judge).
    fn fits(&self, m: usize) -> bool {
        match self {
            OutputFactors::SineDiagonal(p) => m.is_multiple_of(p.basis.dims()[0].pow(2)),
            OutputFactors::Nystrom(p) => p.basis.dims()[0] == m,
            OutputFactors::FourierDiagonal(p) => m.is_multiple_of(p.basis.dims()[0]),
        }
    }
}

impl OutputPreconditioner for OutputFactors {
    fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1> {
        match self {
            OutputFactors::SineDiagonal(p) => p.apply(r, shift),
            OutputFactors::Nystrom(p) => p.apply(r, shift),
            OutputFactors::FourierDiagonal(p) => p.apply(r, shift),
        }
    }
}

/// The preconditioner the optimiser holds and the rule's state: what it checkpoints.
#[derive(Clone, Debug)]
pub struct OutputState {
    /// The preconditioner.
    pub factors: OutputFactors,
    /// When it was built and what the rule has seen since.
    pub refresh: RefreshState,
}

impl OutputState {
    /// Makes `held` the preconditioner `config` asks for at step `step`: built (from
    /// `kernel`'s products, seeded by `seed`; `like` the residual) when none is held, `refresh`
    /// says one is due, or the held one does not fit the residual's length; else kept.
    /// Returns what the step does with it.
    pub(super) fn prepare(
        held: &mut Option<Box<OutputState>>,
        config: &OutputPreconditionerConfig,
        refresh: &Refresh,
        step: u64,
        seed: u64,
        like: &Tensor<1>,
        kernel: impl FnMut(&Tensor<1>) -> Tensor<1>,
    ) -> OutputStep {
        let [m] = like.dims();
        let kept = held
            .as_deref()
            .filter(|o| o.factors.fits(m) && !o.refresh.due(refresh, step));
        if let Some(o) = kept {
            return OutputStep {
                age: step - o.refresh.built_at,
                rebuilt: false,
                construction_products: 0,
            };
        }
        let (factors, construction_products) = config.build(seed, like, kernel);
        *held = Some(Box::new(OutputState {
            factors,
            refresh: RefreshState::new(step),
        }));
        OutputStep {
            age: 0,
            rebuilt: true,
            construction_products,
        }
    }
}

/// What the last step did with the output-space preconditioner, for the step's record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputStep {
    /// Steps since the preconditioner it used was built (0 on a building step).
    pub age: u64,
    /// The step built it.
    pub rebuilt: bool,
    /// Kernel products the build took (each a VJP and a JVP), counted in the step's passes;
    /// 0 when it did not build.
    pub construction_products: usize,
}

/// `columns` distinct uniform indices below `m`, drawn by `seed` (a partial Fisher–Yates, as
/// CK0.4's `nystrom_factor`).
fn picked_columns(m: usize, columns: usize, seed: u64) -> Vec<usize> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut picks: Vec<usize> = (0..m).collect();
    for i in 0..columns {
        picks.swap(i, i + (rng.next_u64() % (m - i) as u64) as usize);
    }
    picks.truncate(columns);
    picks
}

/// S x for x `[m]` read as `[B, s, s]`: S₁ X S₁ per sample (S₁ symmetric, so also Sᵀx).
fn transform(basis: &Tensor<2>, x: &Tensor<1>, side: usize) -> Tensor<1> {
    let [m] = x.dims();
    let samples = m / (side * side);
    let s = basis.clone().unsqueeze::<3>().expand([samples, side, side]);
    s.clone()
        .matmul(x.clone().reshape([samples, side, side]))
        .matmul(s)
        .reshape([m])
}

/// CK0.4's 1D basis on `side` uniform points (`ntk_study`'s `sine_basis_1d`), on `like`'s
/// device and dtype.
fn sine_basis(side: usize, like: &Tensor<1>) -> Tensor<2> {
    let n = (side - 1) as f64;
    let s1 = Array2::from_shape_fn((side, side), |(a, k)| match k {
        0 => f64::from(a == 0),
        k if k == side - 1 => f64::from(a == side - 1),
        k => {
            (2.0 / n).sqrt() * (std::f64::consts::PI * (a * k % (2 * (side - 1))) as f64 / n).sin()
        }
    });
    write(s1, &like_matrix(like))
}

/// Fᵀx per sample for x `[m]` read as `[B, s]`: the Fourier coefficients, `[B, s]`.
fn to_modes(basis: &Tensor<2>, x: &Tensor<1>) -> Tensor<2> {
    let [points, _] = basis.dims();
    let [m] = x.dims();
    x.clone()
        .reshape([m / points, points])
        .matmul(basis.clone())
}

/// F c per sample for coefficients `[B, s]`: the values, `[m]`.
fn from_modes(basis: &Tensor<2>, c: Tensor<2>) -> Tensor<1> {
    let [samples, points] = c.dims();
    c.matmul(basis.clone().transpose())
        .reshape([samples * points])
}

/// The orthonormal real Fourier basis of `points` periodic points, one mode a column, on
/// `like`'s device and dtype: the constant, then cos and sin of each frequency j < s/2, and at
/// even s the alternating mode (−1)ᵃ.
fn fourier_basis(points: usize, like: &Tensor<1>) -> Tensor<2> {
    let s = points as f64;
    let f = Array2::from_shape_fn((points, points), |(a, k)| {
        let j = k.div_ceil(2);
        let angle = 2.0 * std::f64::consts::PI * ((a * j) % points) as f64 / s;
        match k {
            0 => s.sqrt().recip(),
            _ if 2 * j == points => (if a % 2 == 0 { 1.0 } else { -1.0 }) / s.sqrt(),
            k if k % 2 == 1 => (2.0 / s).sqrt() * angle.cos(),
            _ => (2.0 / s).sqrt() * angle.sin(),
        }
    });
    write(f, &like_matrix(like))
}

/// `values` as a `[n]` tensor on `like`'s device and dtype.
fn vector(values: Vec<f64>, like: &Tensor<1>) -> Tensor<1> {
    let n = values.len();
    let data = TensorData::new(values, [n]).convert_dtype(like.dtype());
    Tensor::from_data(data, &like.device())
}

/// A `[1, 1]` matrix on `like`'s device and dtype: the template SOAP's `write` takes.
fn like_matrix(like: &Tensor<1>) -> Tensor<2> {
    like.clone().narrow(0, 0, 1).reshape([1, 1])
}

/// (A + Aᵀ)/2: the host matrices come from f32 kernel products, symmetric only to rounding.
fn symmetric(a: Array2<f64>) -> Array2<f64> {
    (&a + &a.t()) * 0.5
}

/// The drop threshold: 1e-12 of the largest eigenvalue.
fn cut(values: &[f64]) -> f64 {
    1e-12 * values.iter().copied().fold(0.0, f64::max)
}

/// V's columns scaled by λ^(−1/2) where λ is above [`cut`], zeroed elsewhere.
fn scaled_columns(mut v: Array2<f64>, values: &[f64]) -> Array2<f64> {
    let cut = cut(values);
    for (mut column, &x) in v.columns_mut().into_iter().zip(values) {
        column *= if x > cut { x.sqrt().recip() } else { 0.0 };
    }
    v
}

#[cfg(test)]
mod tests;
