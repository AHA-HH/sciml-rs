//! Main's discrete-continuous (DISCO) convolution on an equidistant 2D grid
//! (`layers/discrete_continuous_convolution.py`, `EquidistantDiscreteContinuousConv2d`;
//! Liu-Schiaffini et al. 2024), with torch_harmonics 0.7.4's piecewise-linear filter basis
//! (library CM2.3a): a learnt combination of fixed hat functions on a disc of radius
//! `radius_cutoff`, integrated by the grid's quadrature, run as one strided `conv2d`.

use std::f64::consts::PI;

use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    nn::Initializer,
    tensor::{DType, Device, TensorData, module::conv2d, ops::ConvOptions},
};

/// Main's `EquidistantDiscreteContinuousConv2d(in_channels, out_channels, in_shape, out_shape,
/// kernel_shape, basis_type="piecewise_linear", domain_length=None, periodic=False, groups=1,
/// bias=True, radius_cutoff=None)`, with LocalNO's `kernel_shape` `[2, 4]` as the default;
/// [`EquidistantDiscoConv2dConfig::init`] builds it. `periodic` is left out: main's forward
/// never reads it.
#[derive(Config, Debug)]
pub struct EquidistantDiscoConv2dConfig {
    /// Input channels.
    pub in_channels: usize,
    /// Output channels.
    pub out_channels: usize,
    /// The input grid's extents.
    pub in_shape: [usize; 2],
    /// The output grid's extents, each dividing its `in_shape` extent.
    pub out_shape: [usize; 2],
    /// `[k0, k1]`: `k0` radial and `k1` angular collocation points; `k1 = 1` is isotropic.
    #[config(default = "[2, 4]")]
    pub kernel_shape: [usize; 2],
    /// The physical domain's extents (main's `None` is `[2, 2]`).
    #[config(default = "[2.0, 2.0]")]
    pub domain_length: [f64; 2],
    /// The disc's radius; `None` is `max(domain_length[i] / out_shape[i])`.
    pub radius_cutoff: Option<f64>,
    /// Channel groups.
    #[config(default = 1)]
    pub groups: usize,
    /// Whether the layer has a bias.
    #[config(default = true)]
    pub bias: bool,
}

impl EquidistantDiscoConv2dConfig {
    /// The layer: weight `N(0, 1 / (in / groups))`, bias zero, as main; its filter computed now,
    /// in f64 on an f64 device and in f32 otherwise, as main's default dtype (a layer cast to
    /// another precision afterwards keeps it).
    ///
    /// # Panics
    /// If `groups` does not divide both widths, the cutoff is not positive, an `out_shape`
    /// extent does not divide its `in_shape` extent (as main), or a `kernel_shape` entry is 0.
    pub fn init(&self, device: &Device) -> EquidistantDiscoConv2d {
        let (c_in, c_out, groups) = (self.in_channels, self.out_channels, self.groups);
        let (in_shape, out_shape, length) = (self.in_shape, self.out_shape, self.domain_length);
        assert!(
            groups > 0 && c_in.is_multiple_of(groups) && c_out.is_multiple_of(groups),
            "groups {groups} must divide {c_in} and {c_out}"
        );
        let rc = self.radius_cutoff.unwrap_or_else(|| {
            (length[0] / out_shape[0] as f64).max(length[1] / out_shape[1] as f64)
        });
        assert!(rc > 0.0, "Error, radius_cutoff has to be positive.");
        for i in 0..2 {
            assert!(
                in_shape[i] >= out_shape[i] && in_shape[i].is_multiple_of(out_shape[i]),
                "out_shape {out_shape:?} must divide in_shape {in_shape:?}"
            );
        }
        let [k0, k1] = self.kernel_shape;
        assert!(
            k0 >= 1 && k1 >= 1,
            "kernel_shape {:?} needs both at least 1",
            self.kernel_shape
        );
        let weight = Initializer::Normal {
            mean: 0.0,
            std: (1.0 / (c_in / groups) as f64).sqrt(),
        }
        .init(
            [c_out, c_in / groups, weight_slots(self.kernel_shape)],
            device,
        );
        let q_weight = length[0] * length[1] / (in_shape[0] * in_shape[1]) as f64;
        let filter = if weight.val().dtype() == DType::F64 {
            Filter::new::<f64>(self, rc, q_weight)
        } else {
            Filter::new::<f32>(self, rc, q_weight)
        };
        EquidistantDiscoConv2d {
            weight,
            bias: self.bias.then(|| Initializer::Zeros.init([c_out], device)),
            groups,
            stride: [in_shape[0] / out_shape[0], in_shape[1] / out_shape[1]],
            q_weight,
            filter,
        }
    }
}

/// Main's `EquidistantDiscreteContinuousConv2d` with the piecewise-linear basis. Built by
/// [`EquidistantDiscoConv2dConfig::init`].
///
/// As main: the weight has `(k0 − 1)·k1 + 1` kernel slots while the basis fills
/// `(k0 / 2)·k1 + k0 % 2` of them (the others meet zero filter rows), and the forward always
/// pads with zeros.
#[derive(Module, Debug)]
pub struct EquidistantDiscoConv2d {
    /// `[out, in / groups, kernel_size]`, main's `weight`.
    pub weight: Param<Tensor<3>>,
    /// `[out]`, main's `bias`.
    pub bias: Option<Param<Tensor<1>>>,
    groups: usize,
    /// `in_shape / out_shape` per axis.
    stride: [usize; 2],
    /// `domain_length[0]·domain_length[1] / (in_h·in_w)`, which the filter was normalised by.
    q_weight: f64,
    #[module(skip)]
    filter: Filter,
}

/// Main's `get_local_filter_matrix()`, `[kernel_size, psi_w, psi_h]`, its values (computed in
/// f32 or f64) held in f64.
#[derive(Clone, Debug)]
struct Filter {
    values: Vec<f64>,
    /// `[kernel_size, psi_w, psi_h]`: main's permute puts the local grid's second extent first.
    shape: [usize; 3],
}

impl EquidistantDiscoConv2d {
    /// Main's `get_local_filter_matrix()`, `[kernel_size, psi_w, psi_h]`, on `device`.
    pub fn filter(&self, device: &Device) -> Tensor<3> {
        let f = &self.filter;
        Tensor::<3>::from_data(TensorData::new(f.values.clone(), f.shape), device)
            .cast(self.weight.val().dtype())
    }

    /// `[B, in, h, w]` → `[B, out, h', w']`: `conv2d(q · x, Σ_k W[.., k] ψ_k)` with the stride,
    /// zero-padded by `(psi + 1) / 2 − 1`. As main, `h', w'` are `conv2d`'s extents: `out_shape`
    /// when the local grid is square and the stride 1, not always otherwise (main's `(16, 20)` to
    /// `(8, 10)` with a 5 × 3 local grid gives 9 × 9).
    ///
    /// # Panics
    /// If `x` is not `in` channels wide.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        // shortcut: the filter is uploaded on every call; keep it on the device if this shows
        // in a profile.
        let w = self.weight.val();
        let [out, group_size, kernel_size] = w.dims();
        let [_, psi_w, psi_h] = self.filter.shape;
        let kernel = w
            .reshape([out * group_size, kernel_size])
            .matmul(
                self.filter(&x.device())
                    .reshape([kernel_size, psi_w * psi_h]),
            )
            .reshape([out, group_size, psi_w, psi_h]);
        let options = ConvOptions::new(
            self.stride,
            [psi_h.div_ceil(2) - 1, psi_w.div_ceil(2) - 1],
            [1, 1],
            self.groups,
        );
        conv2d(
            x * self.q_weight,
            kernel,
            self.bias.as_ref().map(Param::val),
            options,
        )
    }
}

impl Filter {
    /// Main's `__init__` from `x = linspace(−rc, rc, psi_h)` on, in the float type `T` main's
    /// default dtype would be (f32, or f64): the basis on the local grid, normalised
    /// (`_normalize_convolution_filter_matrix`), dense, then permuted and flipped as
    /// `get_local_filter_matrix`. Main's default cutoff puts the support's edge on grid points
    /// (`r = rc`), where the values are rounding residue that the normalisation scales up, so
    /// the arithmetic follows torch's, operation by operation, in `T`.
    fn new<T: Real>(config: &EquidistantDiscoConv2dConfig, rc: f64, q_weight: f64) -> Self {
        let (in_shape, domain_length) = (config.in_shape, config.domain_length);
        let kernel_size = weight_slots(config.kernel_shape);
        let psi_h = (2.0 * rc * in_shape[0] as f64 / domain_length[0]).floor() as usize + 1;
        let psi_w = (2.0 * rc * in_shape[1] as f64 / domain_length[1]).floor() as usize + 1;
        let x = linspace::<T>(rc, psi_h);
        let y = linspace::<T>(rc, psi_w);
        // dense[k][a·psi_w + b], the basis function k at (x_a, y_b).
        let basis = PiecewiseLinear::new(config.kernel_shape);
        let mut dense = vec![vec![T::of(0.0); psi_h * psi_w]; kernel_size];
        let pi = T::of(PI);
        for (a, &xa) in x.iter().enumerate() {
            for (b, &yb) in y.iter().enumerate() {
                let r = (xa * xa + yb * yb).sqrt();
                let phi = yb.atan2(xa) + pi;
                for (k, v) in basis.support(r, phi, rc) {
                    dense[k][a * psi_w + b] = v;
                }
            }
        }
        let (q, eps) = (T::of(q_weight), T::of(1e-9));
        for row in dense.iter_mut().take(basis.kernel_size()) {
            let norm = row
                .iter()
                .filter(|v| **v != T::of(0.0))
                .fold(T::of(0.0), |acc, &v| acc + v * q);
            row.iter_mut().for_each(|v| *v = *v / (norm + eps));
        }
        // get_local_filter_matrix: G[k, i, j] = dense[k][(psi_h − 1 − j)·psi_w + psi_w − 1 − i].
        let mut values = Vec::with_capacity(kernel_size * psi_w * psi_h);
        for row in &dense {
            for i in 0..psi_w {
                for j in 0..psi_h {
                    values.push(row[(psi_h - 1 - j) * psi_w + psi_w - 1 - i].to_f64());
                }
            }
        }
        Self {
            values,
            shape: [kernel_size, psi_w, psi_h],
        }
    }
}

/// The float type the filter is computed in, f32 or f64, as torch's default dtype; each
/// operation rounds as torch's does in that type (a Python scalar is cast to it first).
trait Real:
    Copy
    + PartialOrd
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Div<Output = Self>
    + core::ops::Neg<Output = Self>
{
    fn of(x: f64) -> Self;
    fn to_f64(self) -> f64;
    fn sqrt(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn abs(self) -> Self;
    fn min(self, other: Self) -> Self;
}

macro_rules! real {
    ($t:ty) => {
        impl Real for $t {
            fn of(x: f64) -> Self {
                x as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            /// Correctly rounded, as torch's vectorised f32 `arctan2` on these grids (libm's
            /// `atan2f` gives π one ulp low at `(0, −x)`, which moves a point across the
            /// support's edge).
            fn atan2(self, x: Self) -> Self {
                (self as f64).atan2(x as f64) as $t
            }
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
            fn min(self, other: Self) -> Self {
                <$t>::min(self, other)
            }
        }
    };
}
real!(f32);
real!(f64);

/// `torch.linspace(−rc, rc, n)` in `T`: the step in `T`, the second half filled from the end.
fn linspace<T: Real>(rc: f64, n: usize) -> Vec<T> {
    let (start, end) = (T::of(-rc), T::of(rc));
    if n == 1 {
        return vec![start];
    }
    let step = (end - start) / T::of((n - 1) as f64);
    (0..n)
        .map(|i| {
            if i < n / 2 {
                start + step * T::of(i as f64)
            } else {
                end - step * T::of((n - 1 - i) as f64)
            }
        })
        .collect()
}

/// The weight's kernel slots and the filter's rows, main's `(k0 − 1)·k1 + 1` for the
/// piecewise-linear basis.
fn weight_slots([k0, k1]: [usize; 2]) -> usize {
    (k0 - 1) * k1 + 1
}

/// torch_harmonics 0.7.4's `PiecewiseLinearFilterBasis` of `[nr, nphi]`.
struct PiecewiseLinear {
    nr: usize,
    nphi: usize,
}

impl PiecewiseLinear {
    fn new([nr, nphi]: [usize; 2]) -> Self {
        Self { nr, nphi }
    }

    /// The basis's own count, `(nr / 2)·nphi + nr % 2`.
    fn kernel_size(&self) -> usize {
        (self.nr / 2) * self.nphi + self.nr % 2
    }

    /// The basis functions whose support holds `(r, phi)`, and their values there:
    /// `compute_support_vals` at one point.
    fn support<T: Real>(&self, r: T, phi: T, rc: f64) -> Vec<(usize, T)> {
        let (nr, nphi) = (self.nr, self.nphi);
        // Python doubles, each cast to T where it meets a tensor.
        let dr_f = 2.0 * rc / (nr + 1) as f64;
        let (dr, rc, one, pi) = (T::of(dr_f), T::of(rc), T::of(1.0), T::of(PI));
        let mut out = Vec::new();
        if nphi == 1 {
            for k in 0..self.kernel_size() {
                let ik = if nr % 2 == 1 {
                    k as f64
                } else {
                    k as f64 + 0.5
                };
                let ir = T::of(ik) * dr;
                if (r - ir).abs() <= dr && r <= rc {
                    out.push((k, one - (r - ir).abs() / dr));
                }
            }
            return out;
        }
        let dphi = T::of(2.0 * PI / nphi as f64);
        for k in 0..self.kernel_size() {
            if nr % 2 == 1 {
                // torch's floor division and modulo of k − 1 (−1 // nphi = −1 at k = 0).
                let km1 = k as i64 - 1;
                let ir = T::of((km1.div_euclid(nphi as i64) + 1) as f64) * dr;
                let iphi = T::of(km1.rem_euclid(nphi as i64) as f64) * dphi - pi;
                let cond_r = (r - ir).abs() <= dr && r <= rc;
                let cond_phi = k == 0 || circle_dist(phi, iphi).abs() <= dphi;
                if cond_r && cond_phi {
                    let mut v = one - (r - ir).abs() / dr;
                    if k > 0 {
                        v = v * (one - circle_dist(phi, iphi) / dphi);
                    }
                    out.push((k, v));
                }
            } else {
                let ir = T::of((k / nphi) as f64 + 0.5) * dr;
                let iphi = T::of((k % nphi) as f64) * dphi - pi;
                // The inner functions reach through the centre: the point mirrored.
                let rn = -r;
                let phin = if phi + pi >= pi { phi - pi } else { phi + pi };
                let cond_r = (r - ir).abs() <= dr && r <= rc;
                let cond_phi = circle_dist(phi, iphi).abs() <= dphi;
                let cond_rn = (rn - ir).abs() <= dr && rn <= rc;
                let cond_phin = circle_dist(phin, iphi) <= dphi;
                if (cond_r && cond_phi) || (cond_rn && cond_phin) {
                    let on = |c: bool| T::of(if c { 1.0 } else { 0.0 });
                    let v = on(cond_r)
                        * (one - (r - ir).abs() / dr)
                        * (on(cond_phi) * (one - circle_dist(phi, iphi) / dphi));
                    let vn = on(cond_rn)
                        * (one - (rn - ir).abs() / dr)
                        * (on(cond_phin) * (one - circle_dist(phin, iphi) / dphi));
                    out.push((k, v + vn));
                }
            }
        }
        out
    }
}

/// torch_harmonics' `_circle_dist`: `min(|x − y|, |2π − |x − y||)`.
fn circle_dist<T: Real>(x: T, y: T) -> T {
    let d = (x - y).abs();
    d.min((T::of(2.0 * PI) - d).abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_matches_torch_endpoints() {
        let x = linspace::<f64>(0.5, 5);
        assert_eq!(x[0], -0.5);
        assert_eq!(x[4], 0.5);
        assert_eq!(x[2], 0.0);
    }

    /// Each normalised basis function integrates to 1 under the quadrature (up to main's eps);
    /// the weight's slots beyond the basis's `(k0 / 2)·k1 + k0 % 2` meet zero rows.
    #[test]
    fn filter_rows_integrate_to_one_and_the_extra_slots_are_zero() {
        let q = 4.0 / (16.0 * 16.0);
        let config =
            EquidistantDiscoConv2dConfig::new(1, 1, [16, 16], [16, 16]).with_kernel_shape([3, 4]);
        let f = Filter::new::<f64>(&config, 0.25, q);
        let per_row = f.shape[1] * f.shape[2];
        for (k, row) in f.values.chunks(per_row).enumerate() {
            let s: f64 = row.iter().sum::<f64>() * q;
            let want = if k < 5 { 1.0 } else { 0.0 };
            assert!((s - want).abs() < 1e-6, "row {k}: {s}");
        }
    }

    #[test]
    #[should_panic(expected = "must divide")]
    fn out_shape_must_divide_in_shape() {
        EquidistantDiscoConv2dConfig::new(2, 2, [8, 8], [3, 3]).init(&Device::default());
    }
}
