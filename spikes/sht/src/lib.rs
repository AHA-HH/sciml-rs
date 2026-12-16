//! Library CM3.1: the scalar spherical harmonic transform of torch_harmonics 0.7.4
//! (`RealSHT`, `InverseRealSHT`, `norm="ortho"`, Condon–Shortley phase) on Burn's `rfft`,
//! `irfft` and batched matmul. Tables are built in f64 on the host and rounded once to the
//! `dtype` given, which must be the input's. Latitudes run from θ = 0 (north) to π,
//! longitudes over [0, 2π).

use std::f64::consts::PI;

use burn::{
    prelude::*,
    tensor::{DType, signal},
};
use ndarray::{Array1, Array2, Array3, Axis, s};
use sciml_rs::neural_operators::chebyshev::clencurt;

/// The latitude grids `SphericalConv` offers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Grid {
    /// Equally spaced θ, poles included, with Clenshaw–Curtis weights.
    Equiangular,
    /// Gauss–Legendre nodes in cos θ.
    LegendreGauss,
}

impl Grid {
    /// cos θ_k for θ from north to south, and the quadrature weights in cos θ (summing to 2).
    pub fn rule(self, nlat: usize) -> (Vec<f64>, Vec<f64>) {
        match self {
            Grid::Equiangular => {
                let h = PI / (nlat - 1) as f64;
                let x = (0..nlat).map(|k| (k as f64 * h).cos()).collect();
                (x, clencurt(nlat).to_vec())
            }
            Grid::LegendreGauss => gauss_legendre(nlat),
        }
    }
}

/// The n-point Gauss–Legendre rule, nodes descending, by Newton's method on P_n.
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    (0..n)
        .map(|i| {
            // Tricomi's starting point lies in Newton's basin of root i for every n.
            let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 0.0;
            // quadratic convergence: 4 to 5 steps reach round-off from there
            for _ in 0..8 {
                let (mut p0, mut p1) = (1.0, x);
                for l in 2..=n {
                    let l = l as f64;
                    (p0, p1) = (p1, ((2.0 * l - 1.0) * x * p1 - (l - 1.0) * p0) / l);
                }
                dp = n as f64 * (p0 - x * p1) / ((1.0 - x) * (1.0 + x));
                x -= p1 / dp;
            }
            (x, 2.0 / ((1.0 - x) * (1.0 + x) * dp * dp))
        })
        .unzip()
}

/// P̄_lm(x_k), shape `[lmax, x.len()]` (zero for l < m), for one order m: orthonormal, so that
/// Y_lm(θ, φ) = P̄_lm(cos θ) e^{imφ} has unit norm on the sphere, with the sign (−1)^m.
/// torch_harmonics' recurrence: the diagonal l = m by a product, then upwards in l.
///
/// shortcut: the diagonal leaves f64's range where P̄_lm does not for lmax above about 1,900
/// (REPORT.md, "Quadrature and degree"); beyond it, carry the diagonal's exponent apart.
pub fn legendre(m: usize, lmax: usize, x: &[f64]) -> Array2<f64> {
    let mut p = Array2::zeros((lmax, x.len()));
    if m >= lmax {
        return p;
    }
    let mf = m as f64;
    for (k, &x) in x.iter().enumerate() {
        let mut pmm = 1.0 / (4.0 * PI).sqrt();
        for j in 1..=m {
            let j = j as f64;
            pmm *= -((2.0 * j + 1.0) * (1.0 + x) * (1.0 - x) / (2.0 * j)).sqrt();
        }
        p[[m, k]] = pmm;
        if m + 1 < lmax {
            p[[m + 1, k]] = (2.0 * mf + 3.0).sqrt() * x * pmm;
        }
        for l in m + 2..lmax {
            let lf = l as f64;
            let a = ((2.0 * lf - 1.0) / (lf - mf) * (2.0 * lf + 1.0) / (lf + mf)).sqrt();
            let b = ((lf + mf - 1.0) / (lf - mf) * (2.0 * lf + 1.0) / (2.0 * lf - 3.0)
                * (lf - mf - 1.0)
                / (lf + mf))
                .sqrt();
            p[[l, k]] = x * a * p[[l - 1, k]] - b * p[[l - 2, k]];
        }
    }
    p
}

/// P̄_lm(x_k) for every l < lmax and m < mmax, shape `[mmax, lmax, x.len()]`.
pub fn legendre_table((lmax, mmax): (usize, usize), x: &[f64]) -> Array3<f64> {
    let mut t = Array3::zeros((mmax, lmax, x.len()));
    for m in 0..mmax {
        t.slice_mut(s![m, .., ..]).assign(&legendre(m, lmax, x));
    }
    t
}

/// max |2π Σ_k w_k P̄_lm P̄_l'm − δ_ll'| over l, l' in m..lmax: how far analysis on this grid is
/// from inverting synthesis at order m.
///
/// # Panics
/// If an entry is not finite.
pub fn gram_error(m: usize, lmax: usize, grid: Grid, nlat: usize) -> f64 {
    let (x, w) = grid.rule(nlat);
    let p = legendre(m, lmax, &x).slice_move(s![m.., ..]);
    let gram = (&p * &Array1::from(w)).dot(&p.t()) * (2.0 * PI);
    (gram - Array2::<f64>::eye(lmax - m))
        .iter()
        .fold(0.0, |e, g| {
            assert!(g.is_finite(), "gram_error: not finite at m = {m}");
            g.abs().max(e)
        })
}

/// `table` on `device` in `dtype`.
fn upload(table: Array3<f64>, device: &Device, dtype: DType) -> Tensor<3> {
    let (a, b, c) = table.dim();
    let values: Vec<f64> = table.iter().copied().collect();
    let data = TensorData::new(values, [a, b, c]).convert_dtype(dtype);
    Tensor::from_data(data, (device, dtype))
}

/// Multiplies `re` and `im` `[B, C, J, M]` along J by `table` `[M, I, J]`, order by order:
/// each `[B, C, I, M]`.
fn contract(table: &Tensor<3>, re: Tensor<4>, im: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
    let [b, c, j, m] = re.dims();
    let i = table.dims()[1];
    // the table is real: both parts go through one batched matmul
    let x = Tensor::cat(vec![re, im], 1)
        .permute([3, 2, 0, 1])
        .reshape([m, j, 2 * b * c]);
    let y = table
        .clone()
        .matmul(x)
        .reshape([m, i, b, 2 * c])
        .permute([2, 3, 1, 0]);
    (y.clone().narrow(1, 0, c), y.narrow(1, c, c))
}

/// `RealSHT`: a real field on the sphere to its coefficients.
pub struct RealSht {
    /// 2π/nlon · w_k P̄_lm(cos θ_k), `[mmax, lmax, nlat]`.
    table: Tensor<3>,
    nlon: usize,
}

impl RealSht {
    /// The transform of an `[nlat, nlon]` field to degrees l < lmax and orders m < mmax.
    ///
    /// # Panics
    /// If `mmax` exceeds the `nlon / 2 + 1` orders the longitudes resolve.
    pub fn new(
        (nlat, nlon): (usize, usize),
        (lmax, mmax): (usize, usize),
        grid: Grid,
        device: &Device,
        dtype: DType,
    ) -> Self {
        assert!(mmax <= nlon / 2 + 1, "RealSht: mmax {mmax}, nlon {nlon}");
        let (x, w) = grid.rule(nlat);
        let mut table = legendre_table((lmax, mmax), &x);
        for (mut row, w) in table.axis_iter_mut(Axis(2)).zip(&w) {
            row *= w * 2.0 * PI / nlon as f64;
        }
        let table = upload(table, device, dtype);
        Self { table, nlon }
    }

    /// `x`: `[B, C, nlat, nlon]`; returns `(re, im)`, each `[B, C, lmax, mmax]`.
    ///
    /// # Panics
    /// If the field is not `[nlat, nlon]`: `rfft` would crop or pad it silently.
    pub fn forward(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let [mmax, _, nlat] = self.table.dims();
        let [_, _, h, w] = x.dims();
        assert_eq!([h, w], [nlat, self.nlon], "RealSht: the field's grid");
        let (re, im) = signal::rfft(x, 3, Some(self.nlon));
        contract(&self.table, re.narrow(3, 0, mmax), im.narrow(3, 0, mmax))
    }
}

/// `InverseRealSHT`: coefficients to the real field.
pub struct InverseRealSht {
    /// nlon · P̄_lm(cos θ_k), `[mmax, nlat, lmax]`.
    table: Tensor<3>,
    nlon: usize,
}

impl InverseRealSht {
    /// The synthesis, on an `[nlat, nlon]` grid, of degrees l < lmax and orders m < mmax.
    ///
    /// # Panics
    /// As [`RealSht::new`].
    pub fn new(
        (nlat, nlon): (usize, usize),
        (lmax, mmax): (usize, usize),
        grid: Grid,
        device: &Device,
        dtype: DType,
    ) -> Self {
        assert!(
            mmax <= nlon / 2 + 1,
            "InverseRealSht: mmax {mmax}, nlon {nlon}"
        );
        // Burn's irfft divides by nlon; torch's norm="forward" inverse does not
        let table = legendre_table((lmax, mmax), &grid.rule(nlat).0) * nlon as f64;
        let table = upload(table.permuted_axes([0, 2, 1]), device, dtype);
        Self { table, nlon }
    }

    /// `re`, `im`: `[B, C, lmax, mmax]`; returns `[B, C, nlat, nlon]`. The imaginary part of
    /// order 0 (and of order nlon/2) does not reach a real field, as in torch's `irfft`.
    ///
    /// # Panics
    /// If the coefficients are not `[lmax, mmax]`.
    pub fn forward(&self, re: Tensor<4>, im: Tensor<4>) -> Tensor<4> {
        let [mmax, _, lmax] = self.table.dims();
        let [_, _, l, m] = re.dims();
        assert_eq!([l, m], [lmax, mmax], "InverseRealSht: the modes");
        let (re, im) = contract(&self.table, re, im);
        signal::irfft(re, im, 3, Some(self.nlon))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    fn close(a: f64, e: f64, tol: f64) {
        assert!((a - e).abs() <= tol, "{a} against {e}");
    }

    #[test]
    fn gauss_legendre_closed_forms_and_exactness() {
        let (x, w) = gauss_legendre(2);
        close(x[0], 1.0 / 3f64.sqrt(), 1e-15);
        close(w[0], 1.0, 1e-15);
        let (x, w) = gauss_legendre(3);
        close(x[0], 0.6f64.sqrt(), 1e-15);
        close(x[1], 0.0, 1e-15);
        close(w[0], 5.0 / 9.0, 1e-15);
        close(w[1], 8.0 / 9.0, 1e-15);
        // exact for (1 + x)^{2n−1}; not for x^{2n}
        let (x, w) = gauss_legendre(6);
        let moment = |d: i32| -> f64 { x.iter().zip(&w).map(|(x, w)| w * x.powi(d)).sum() };
        let q: f64 = x.iter().zip(&w).map(|(x, w)| w * (1.0 + x).powi(11)).sum();
        close(q, 4096.0 / 12.0, 1e-12);
        assert!((moment(12) - 2.0 / 13.0).abs() > 1e-5);
    }

    #[test]
    fn clenshaw_curtis_exactness() {
        for n in [8, 9] {
            let (x, w) = Grid::Equiangular.rule(n);
            for d in 0..n as i32 {
                let q: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(d)).sum();
                let e = if d % 2 == 0 {
                    2.0 / (d as f64 + 1.0)
                } else {
                    0.0
                };
                close(q, e, 1e-15);
            }
        }
    }

    #[test]
    fn legendre_closed_forms() {
        for x in [-0.9f64, -0.2, 0.0, 0.5, 1.0] {
            let s = (1.0 - x * x).sqrt();
            let p = |l: usize, m: usize| legendre(m, 3, &[x])[[l, 0]];
            close(p(0, 0), (1.0 / (4.0 * PI)).sqrt(), 1e-15);
            close(p(1, 0), (3.0 / (4.0 * PI)).sqrt() * x, 1e-15);
            close(p(1, 1), -(3.0 / (8.0 * PI)).sqrt() * s, 1e-15);
            close(
                p(2, 0),
                (5.0 / (16.0 * PI)).sqrt() * (3.0 * x * x - 1.0),
                2e-15,
            );
            close(p(2, 1), -(15.0 / (8.0 * PI)).sqrt() * x * s, 1e-15);
            close(p(2, 2), (15.0 / (32.0 * PI)).sqrt() * s * s, 1e-15);
            close(p(0, 1), 0.0, 0.0);
        }
    }

    #[test]
    fn orthonormal_under_gauss_legendre() {
        let n = 24;
        for m in 0..n {
            close(gram_error(m, n, Grid::LegendreGauss, n), 0.0, 1e-13);
        }
    }

    /// 2 Y_10 + Re-part harmonics of order 1 and 2, sampled from their closed forms.
    #[test]
    fn known_harmonics_give_their_coefficients() {
        let (nlat, nlon) = (9, 12); // a length that goes through Bluestein
        let device = Device::default();
        for grid in [Grid::Equiangular, Grid::LegendreGauss] {
            let (x, _) = grid.rule(nlat);
            let mut f = Vec::new();
            for &x in &x {
                let s = ((1.0 - x) * (1.0 + x)).sqrt();
                for j in 0..nlon {
                    let phi = 2.0 * PI * j as f64 / nlon as f64;
                    // a real field counts ±m: coefficient c gives 2 Re(c Y_lm)
                    let y11 = -(3.0 / (8.0 * PI)).sqrt() * s;
                    let y22 = (15.0 / (32.0 * PI)).sqrt() * s * s;
                    f.push(
                        (2.0 * (3.0 / (4.0 * PI)).sqrt() * x + 2.0 * 0.5 * y11 * phi.cos()
                            - 2.0 * 3.0 * y22 * (2.0 * phi).sin()) as f32,
                    );
                }
            }
            let f = Tensor::from_data(TensorData::new(f, [1, 1, nlat, nlon]), &device);
            let sht = RealSht::new((nlat, nlon), (4, 4), grid, &device, DType::F32);
            let (re, im) = sht.forward(f);
            let (re, im) = (re.into_data(), im.into_data());
            let mut want = (vec![0f32; 16], vec![0f32; 16]);
            want.0[4] = 2.0; // l = 1, m = 0
            want.0[5] = 0.5; // l = 1, m = 1
            want.1[2 * 4 + 2] = 3.0; // l = 2, m = 2
            for (got, want) in [(re, want.0), (im, want.1)] {
                for (g, w) in got.try_to_vec::<f32>().unwrap().iter().zip(want) {
                    close(*g as f64, w as f64, 3e-6);
                }
            }
        }
    }

    #[test]
    fn analysis_inverts_synthesis() {
        let device = Device::default();
        for (grid, shape, modes) in [
            (Grid::LegendreGauss, (16, 32), (16, 12)),
            // Clenshaw–Curtis is exact for l + l' ≤ nlat when nlat is odd
            (Grid::Equiangular, (31, 60), (16, 16)),
        ] {
            let sht = RealSht::new(shape, modes, grid, &device, DType::F32);
            let isht = InverseRealSht::new(shape, modes, grid, &device, DType::F32);
            let rand = || {
                let d = Distribution::Uniform(-1.0, 1.0);
                Tensor::<4>::random([2, 3, modes.0, modes.1], d, &device)
            };
            // a representable spectrum: l ≥ m, real at m = 0
            let re = rand().tril(0);
            let im = rand().tril(0)
                * Tensor::<1, Int>::arange(0..modes.1 as i64, &device)
                    .float()
                    .clamp(0, 1)
                    .reshape([1, 1, 1, modes.1]);
            let (re2, im2) = sht.forward(isht.forward(re.clone(), im.clone()));
            for (a, e) in [(re2, re), (im2, im)] {
                let err: f32 = (a - e).abs().max().into_scalar();
                assert!(err < 1e-5, "{grid:?}: {err}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "the field's grid")]
    fn rejects_another_longitude_count() {
        let device = Device::default();
        let sht = RealSht::new((8, 16), (4, 4), Grid::Equiangular, &device, DType::F32);
        sht.forward(Tensor::zeros([1, 1, 8, 12], &device));
    }

    #[test]
    #[should_panic(expected = "the modes")]
    fn rejects_other_modes() {
        let device = Device::default();
        let isht = InverseRealSht::new((8, 16), (4, 1), Grid::Equiangular, &device, DType::F32);
        let c = Tensor::<4>::zeros([1, 1, 4, 3], &device);
        isht.forward(c.clone(), c);
    }
}
