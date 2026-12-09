//! Factorised spectral weights: `neuraloperator` 2.0.0's `factorization="tucker" | "cp" |
//! "tt"` (tltorch's factorised tensors), library CM2.1a.
//!
//! The dense complex weight `[in, out, M_0, .., M_{D-1}]` of a [`SpectralConv`] is held as a
//! Tucker, CP or tensor-train decomposition and rebuilt by [`FactorizedWeight::reconstruct`]
//! on every forward. Its mode axes are in corner order (CONVENTIONS §5, D5): on a non-last
//! axis `M = 2m`, the rows `0..m` the frequencies `0..m` and the rows `m..2m` the
//! frequencies `-m..-1`; the last axis `m` rows, `0..m`. 2.0.0's factors are centred
//! (after `fftshift`); as the decompositions are linear in each factor's rows, a roll of
//! those rows converts them (and a zero row pads an odd count, as for the dense weight).
//!
//! Each complex tensor is two real parameters, its real and imaginary parts, as the dense
//! layer's weights.
//!
//! [`SpectralConv`]: super::SpectralConv

use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    tensor::{Device, Distribution},
};

/// The decomposition of a factorised spectral weight (2.0.0's `factorization`).
#[derive(Config, Debug, PartialEq, Copy)]
pub enum Factorization {
    /// Tucker: a core of the ranks and one factor `(n_k, r_k)` per axis (2.0.0's default
    /// for `TFNO`).
    Tucker,
    /// CP (canonical polyadic): weights `(r,)` and one factor `(n_k, r)` per axis.
    Cp,
    /// Tensor train: one core `(r_k, n_k, r_{k+1})` per axis, `r_0 = r_D = 1`.
    Tt,
}

/// A complex tensor as two real parameters.
#[derive(Module, Debug)]
pub struct ComplexParam<const D: usize> {
    /// The real part.
    pub re: Param<Tensor<D>>,
    /// The imaginary part.
    pub im: Param<Tensor<D>>,
}

impl<const D: usize> ComplexParam<D> {
    /// Both parts drawn from `N(0, std²/2)`: torch's complex `normal_(0, std)`.
    fn normal(shape: [usize; D], std: f64, device: &Device) -> Self {
        let part = Distribution::Normal(0.0, std / 2f64.sqrt());
        Self {
            re: Param::from_tensor(Tensor::random(shape, part, device)),
            im: Param::from_tensor(Tensor::random(shape, part, device)),
        }
    }

    fn val(&self) -> Complex<D> {
        (self.re.val(), self.im.val())
    }
}

/// A complex tensor's `(real, imaginary)` parts.
type Complex<const D: usize> = (Tensor<D>, Tensor<D>);

/// `(a + bi)(c + di)`, elementwise with broadcasting.
fn mul<const D: usize>((a, b): Complex<D>, (c, d): Complex<D>) -> Complex<D> {
    (a.clone() * c.clone() - b.clone() * d.clone(), a * d + b * c)
}

/// The complex matrix product, by the four real products.
fn matmul<const D: usize>((a, b): Complex<D>, (c, d): Complex<D>) -> Complex<D> {
    (
        a.clone().matmul(c.clone()) - b.clone().matmul(d.clone()),
        a.matmul(d) + b.matmul(c),
    )
}

/// Both parts reshaped.
fn reshape<const D: usize, const E: usize>((a, b): Complex<D>, shape: [usize; E]) -> Complex<E> {
    (a.reshape(shape), b.reshape(shape))
}

/// A factorised complex weight of rank `R` (`in`, `out`, then the mode axes).
#[derive(Module, Debug)]
pub enum FactorizedWeight<const R: usize> {
    /// Tucker: `W = core ×_0 U_0 ×_1 .. ×_{R-1} U_{R-1}`.
    Tucker {
        /// The core, of the ranks' shape.
        core: ComplexParam<R>,
        /// One factor `(n_k, r_k)` per axis.
        factors: Vec<ComplexParam<2>>,
    },
    /// CP: `W[i] = Σ_r λ_r Π_k U_k[i_k, r]`.
    Cp {
        /// `λ`, `(r,)`.
        weights: ComplexParam<1>,
        /// One factor `(n_k, r)` per axis.
        factors: Vec<ComplexParam<2>>,
    },
    /// Tensor train: `W[i] = G_0[:, i_0, :] · .. · G_{R-1}[:, i_{R-1}, :]`.
    Tt {
        /// One core `(r_k, n_k, r_{k+1})` per axis.
        cores: Vec<ComplexParam<3>>,
    },
}

impl<const R: usize> FactorizedWeight<R> {
    /// A weight of `shape`, its ranks by tensorly's rule for the fraction `rank` of the
    /// dense weight's parameters (2.0.0's float `rank`; [`tucker_ranks`], [`cp_rank`],
    /// [`tt_ranks`]), drawn as tltorch's `normal_(0, std)`: the reconstructed weight has
    /// mean 0 and standard deviation `std` for Tucker and CP, and `std / √(Π r_k)` for a
    /// tensor train (tltorch's TT scale divides by `Π r_k` where its Tucker one divides by
    /// `Π √r_k`; 2.0.0's distribution is kept).
    ///
    /// # Panics
    /// If `rank` is not positive, or for CP if the rank rounds to 0 ([`cp_rank`]).
    pub fn new(
        device: &Device,
        factorization: Factorization,
        shape: [usize; R],
        rank: f64,
        std: f64,
    ) -> Self {
        assert!(rank > 0.0, "FactorizedWeight: rank {rank} is not positive");
        let order = R as f64;
        match factorization {
            Factorization::Tucker => {
                let ranks = tucker_ranks(&shape, rank);
                let r: f64 = ranks.iter().map(|&r| (r as f64).sqrt()).product();
                let s = (std / r).powf(1.0 / (order + 1.0));
                let core = ComplexParam::normal(ranks.clone().try_into().unwrap(), s, device);
                let factors = (shape.iter().zip(&ranks))
                    .map(|(&n, &r)| ComplexParam::normal([n, r], s, device))
                    .collect();
                Self::Tucker { core, factors }
            }
            Factorization::Cp => {
                let r = cp_rank(&shape, rank);
                let s = (std / (r as f64).sqrt()).powf(1.0 / order);
                // tltorch fills the weights with 1 (imaginary part 0).
                let weights = ComplexParam {
                    re: Param::from_tensor(Tensor::ones([r], device)),
                    im: Param::from_tensor(Tensor::zeros([r], device)),
                };
                let factors = shape
                    .iter()
                    .map(|&n| ComplexParam::normal([n, r], s, device))
                    .collect();
                Self::Cp { weights, factors }
            }
            Factorization::Tt => {
                let ranks = tt_ranks(&shape, rank);
                let p: f64 = ranks.iter().map(|&r| r as f64).product();
                let s = (std / p).powf(1.0 / order);
                let cores = (0..R)
                    .map(|k| ComplexParam::normal([ranks[k], shape[k], ranks[k + 1]], s, device))
                    .collect();
                Self::Tt { cores }
            }
        }
    }

    /// The dense weight's shape: the factors' extents.
    ///
    /// # Panics
    /// If there are fewer than `R` factors.
    pub fn shape(&self) -> [usize; R] {
        core::array::from_fn(|k| match self {
            Self::Tucker { factors, .. } | Self::Cp { factors, .. } => factors[k].re.dims()[0],
            Self::Tt { cores } => cores[k].re.dims()[1],
        })
    }

    /// Checks the decomposition is consistent: `R` factors (or cores), real and imaginary
    /// parts of one shape, the Tucker core of the factors' ranks, the CP weights and factors
    /// of one rank, the TT cores chained with boundary ranks 1.
    ///
    /// # Panics
    /// If any of these fails.
    pub fn validate(&self) {
        fn parts<const D: usize>(c: &ComplexParam<D>) -> [usize; D] {
            let shape = c.re.dims();
            assert_eq!(
                shape,
                c.im.dims(),
                "FactorizedWeight: real and imaginary parts differ"
            );
            shape
        }
        let count = match self {
            Self::Tucker { factors, .. } | Self::Cp { factors, .. } => factors.len(),
            Self::Tt { cores } => cores.len(),
        };
        assert_eq!(count, R, "FactorizedWeight: {count} factors for rank {R}");
        match self {
            Self::Tucker { core, factors } => {
                let ranks: Vec<usize> = factors.iter().map(|f| parts(f)[1]).collect();
                assert_eq!(
                    parts(core).to_vec(),
                    ranks,
                    "FactorizedWeight: Tucker core ≠ ranks"
                );
            }
            Self::Cp { weights, factors } => {
                let [r] = parts(weights);
                assert!(
                    factors.iter().all(|f| parts(f)[1] == r),
                    "FactorizedWeight: CP ranks differ"
                );
            }
            Self::Tt { cores } => {
                let mut r = 1;
                for g in cores {
                    let [a, _, b] = parts(g);
                    assert_eq!(a, r, "FactorizedWeight: TT ranks do not chain");
                    r = b;
                }
                assert_eq!(r, 1, "FactorizedWeight: TT's last rank is not 1");
            }
        }
    }

    /// The dense complex weight, `(re, im)`, each of [`shape`](Self::shape).
    pub fn reconstruct(&self) -> (Tensor<R>, Tensor<R>) {
        let shape = self.shape();
        match self {
            Self::Tucker { core, factors } => {
                // One mode product per axis: axis k to the end, times U_kᵀ, back.
                let mut w = core.val();
                for (k, factor) in factors.iter().enumerate() {
                    let (re, im) = w;
                    let (re, im) = (re.swap_dims(k, R - 1), im.swap_dims(k, R - 1));
                    let dims = re.dims();
                    let rest: usize = dims[..R - 1].iter().product();
                    let flat: Complex<2> = reshape((re, im), [rest, dims[R - 1]]);
                    let (u_re, u_im) = factor.val();
                    let prod = matmul(flat, (u_re.transpose(), u_im.transpose()));
                    let mut out = dims;
                    out[R - 1] = shape[k];
                    let (re, im) = reshape(prod, out);
                    w = (re.swap_dims(k, R - 1), im.swap_dims(k, R - 1));
                }
                w
            }
            Self::Cp { weights, factors } => {
                // Khatri–Rao: rows of every index combination so far, one column per rank.
                let r = weights.re.dims()[0];
                let (l_re, l_im) = weights.val();
                let lambda: Complex<2> = (l_re.reshape([1, r]), l_im.reshape([1, r]));
                let mut t = mul(factors[0].val(), lambda);
                for factor in &factors[1..] {
                    let (p, n) = (t.0.dims()[0], factor.re.dims()[0]);
                    let left: Complex<3> = reshape(t, [p, 1, r]);
                    let right: Complex<3> = reshape(factor.val(), [1, n, r]);
                    t = reshape(mul(left, right), [p * n, r]);
                }
                let (re, im) = t;
                reshape((re.sum_dim(1), im.sum_dim(1)), shape)
            }
            Self::Tt { cores } => {
                let first = &cores[0];
                let mut t: Complex<2> = reshape(first.val(), [shape[0], first.re.dims()[2]]);
                for core in &cores[1..] {
                    let [r0, n, r1] = core.re.dims();
                    let p = t.0.dims()[0];
                    let g: Complex<2> = reshape(core.val(), [r0, n * r1]);
                    t = reshape(matmul(t, g), [p * n, r1]);
                }
                reshape(t, shape)
            }
        }
    }
}

/// tensorly's `round`: numpy's, half to even.
fn round(x: f64) -> usize {
    x.round_ties_even() as usize
}

/// The Tucker ranks keeping the fraction `rank` of the parameters of a tensor of `shape`:
/// tensorly 0.9.0's `validate_tucker_rank` without fixed modes. The c in `(0, max(rank,
/// 1)]` with `c^N P + c Σ n_k² = rank · P` (`P = Π n_k`; tensorly by `brentq`, here by
/// bisection to the last bit), then `max(round(c n_k), 1)`.
pub fn tucker_ranks(shape: &[usize], rank: f64) -> Vec<usize> {
    let p: f64 = shape.iter().map(|&n| n as f64).product();
    let sq: f64 = shape.iter().map(|&n| (n * n) as f64).sum();
    let f = |c: f64| p * c.powi(shape.len() as i32) + sq * c - rank * p;
    let (mut lo, mut hi) = (0.0, rank.max(1.0));
    // f is increasing on c ≥ 0, f(0) < 0.
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if f(mid) < 0.0 { lo = mid } else { hi = mid }
    }
    let c = 0.5 * (lo + hi);
    shape.iter().map(|&n| round(n as f64 * c).max(1)).collect()
}

/// The CP rank keeping the fraction `rank` of the parameters: tensorly 0.9.0's
/// `validate_cp_rank`, `round(rank · Π n_k / Σ n_k)`.
///
/// # Panics
/// If that rounds to 0.
pub fn cp_rank(shape: &[usize], rank: f64) -> usize {
    let p: f64 = shape.iter().map(|&n| n as f64).product();
    let s: f64 = shape.iter().map(|&n| n as f64).sum();
    let r = round(p * rank / s);
    assert!(r > 0, "cp_rank: rank {rank} of {shape:?} rounds to 0");
    r
}

/// The tensor-train ranks `[1, r_1, .., r_{D-1}, 1]` keeping the fraction `rank` of the
/// parameters: tensorly 0.9.0's `validate_tt_rank` (not constant rank). Each inner rank is
/// proportional to the mean of its two neighbouring extents, `d_k = (n_k + n_{k+1}) / 2`,
/// scaled by the positive root of `a x² + b x = rank · P`.
///
/// # Panics
/// If `shape` has fewer than three axes (tensorly's matrix case, not used here).
pub fn tt_ranks(shape: &[usize], rank: f64) -> Vec<usize> {
    let d = shape.len();
    assert!(d >= 3, "tt_ranks: {d} axes");
    let n: Vec<f64> = shape.iter().map(|&n| n as f64).collect();
    let avg: Vec<f64> = (0..d - 1).map(|i| (n[i] + n[i + 1]) / 2.0).collect();
    let a: f64 = (1..d - 1).map(|i| avg[i - 1] * n[i] * avg[i]).sum();
    let b = n[0] * avg[0] + n[d - 1] * avg[d - 2];
    let c = -n.iter().product::<f64>() * rank;
    let x = (-b + (b * b - 4.0 * a * c).sqrt()) / (2.0 * a);
    let mut ranks = vec![1];
    ranks.extend(avg.iter().map(|&m| round(m * x).max(1)));
    ranks.push(1);
    ranks
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    fn host<const D: usize>(t: Tensor<D>) -> Vec<f64> {
        t.into_data()
            .convert::<f64>()
            .try_into_vec::<f64>()
            .unwrap()
    }

    fn part<const D: usize>(v: &[f32], shape: [usize; D], device: &Device) -> Param<Tensor<D>> {
        Param::from_tensor(Tensor::from_data(
            TensorData::new(v.to_vec(), shape),
            device,
        ))
    }

    /// A complex tensor of `shape` with distinct, non-trivial entries.
    fn values<const D: usize>(shape: [usize; D], seed: f32, device: &Device) -> ComplexParam<D> {
        let n: usize = shape.iter().product();
        let re: Vec<f32> = (0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect();
        let im: Vec<f32> = (0..n).map(|i| ((i as f32 + seed) * 0.53).cos()).collect();
        ComplexParam {
            re: part(&re, shape, device),
            im: part(&im, shape, device),
        }
    }

    fn host_c<const D: usize>(c: &ComplexParam<D>) -> (Vec<f64>, Vec<f64>) {
        (host(c.re.val()), host(c.im.val()))
    }

    fn cmul((a, b): (f64, f64), (c, d): (f64, f64)) -> (f64, f64) {
        (a * c - b * d, a * d + b * c)
    }

    /// Asserts the reconstruction of `w` (rank 3, `shape`) equals `direct(i, j, k)`.
    /// Asserts the reconstruction of `w` (rank 3) equals `direct(i, j, k)` within a relative
    /// max error (D3's measure) of 1e-6, over both parts.
    fn assert_reconstructs(
        w: &FactorizedWeight<3>,
        direct: impl Fn(usize, usize, usize) -> (f64, f64),
    ) {
        let shape = w.shape();
        let (re, im) = w.reconstruct();
        assert_eq!(re.dims(), shape);
        let (re, im) = (host(re), host(im));
        let (mut err, mut scale, mut flat) = (0.0_f64, 0.0_f64, 0);
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let (er, ei) = direct(i, j, k);
                    err = err.max((re[flat] - er).abs()).max((im[flat] - ei).abs());
                    scale = scale.max(er.abs()).max(ei.abs());
                    flat += 1;
                }
            }
        }
        assert!(err / scale < 1e-6, "relative max error {:.3e}", err / scale);
    }

    /// A Tucker weight of full rank with identity factors is its core, bit for bit.
    #[test]
    fn tucker_with_identity_factors_is_its_core() {
        let device = Device::default();
        let n = [2, 3, 4];
        let core = values(n, 0.0, &device);
        let identity = |k: usize| ComplexParam {
            re: Param::from_tensor(Tensor::eye(n[k], &device)),
            im: Param::from_tensor(Tensor::zeros([n[k], n[k]], &device)),
        };
        let (want_re, want_im) = core.val();
        let w = FactorizedWeight::Tucker {
            core,
            factors: (0..3).map(identity).collect(),
        };
        let (re, im) = w.reconstruct();
        re.into_data().assert_eq(&want_re.into_data(), true);
        im.into_data().assert_eq(&want_im.into_data(), true);
    }

    #[test]
    fn tucker_reconstruction_is_the_mode_products() {
        let device = Device::default();
        let (n, r) = ([2, 3, 4], [2, 1, 3]);
        let core = values(r, 0.0, &device);
        let factors: Vec<_> = (0..3)
            .map(|k| values([n[k], r[k]], k as f32 + 1.0, &device))
            .collect();
        let (g, u) = (
            host_c(&core),
            factors.iter().map(host_c).collect::<Vec<_>>(),
        );
        let at = |(re, im): &(Vec<f64>, Vec<f64>), idx: usize| (re[idx], im[idx]);
        let w = FactorizedWeight::Tucker { core, factors };
        assert_reconstructs(&w, |i, j, k| {
            let mut s = (0.0, 0.0);
            for a in 0..r[0] {
                for b in 0..r[1] {
                    for c in 0..r[2] {
                        let mut t = at(&g, (a * r[1] + b) * r[2] + c);
                        t = cmul(t, at(&u[0], i * r[0] + a));
                        t = cmul(t, at(&u[1], j * r[1] + b));
                        t = cmul(t, at(&u[2], k * r[2] + c));
                        s = (s.0 + t.0, s.1 + t.1);
                    }
                }
            }
            s
        });
    }

    #[test]
    fn cp_reconstruction_is_the_weighted_sum_of_rank_ones() {
        let device = Device::default();
        let (n, r) = ([2, 3, 4], 3);
        let weights = values([r], 0.5, &device);
        let factors: Vec<_> = (0..3)
            .map(|k| values([n[k], r], k as f32 + 1.0, &device))
            .collect();
        let (l, u) = (
            host_c(&weights),
            factors.iter().map(host_c).collect::<Vec<_>>(),
        );
        let at = |(re, im): &(Vec<f64>, Vec<f64>), idx: usize| (re[idx], im[idx]);
        let w = FactorizedWeight::Cp { weights, factors };
        assert_reconstructs(&w, |i, j, k| {
            (0..r).fold((0.0, 0.0), |s, q| {
                let t = cmul(
                    cmul(cmul(at(&l, q), at(&u[0], i * r + q)), at(&u[1], j * r + q)),
                    at(&u[2], k * r + q),
                );
                (s.0 + t.0, s.1 + t.1)
            })
        });
    }

    #[test]
    fn tt_reconstruction_is_the_product_of_core_slices() {
        let device = Device::default();
        let (n, r) = ([2, 3, 4], [1, 2, 3, 1]);
        let cores: Vec<_> = (0..3)
            .map(|k| values([r[k], n[k], r[k + 1]], k as f32, &device))
            .collect();
        let g: Vec<_> = cores.iter().map(host_c).collect();
        let at = |(re, im): &(Vec<f64>, Vec<f64>), idx: usize| (re[idx], im[idx]);
        let w = FactorizedWeight::Tt { cores };
        assert_reconstructs(&w, |i, j, k| {
            let mut s = (0.0, 0.0);
            for a in 0..r[1] {
                for b in 0..r[2] {
                    let t = cmul(
                        at(&g[0], i * r[1] + a),
                        at(&g[1], (a * n[1] + j) * r[2] + b),
                    );
                    let t = cmul(t, at(&g[2], b * n[2] + k));
                    s = (s.0 + t.0, s.1 + t.1);
                }
            }
            s
        });
    }

    /// The draw's scale: every drawn part (each real and imaginary entry of the core and
    /// factors; CP's weights are ones) has tltorch's standard deviation `s / √2`, with `s`
    /// Tucker's `(σ / Π √r_k)^(1/(D+1))`, CP's `(σ / √r)^(1/D)` and TT's
    /// `(σ / Π r_k)^(1/D)`, within 5 %. (The reconstruction's E|w|² is heavy-tailed, a
    /// product of D + 1 normals, so its sample mean is no tight test.)
    #[test]
    fn draws_have_tltorchs_scale() {
        let device = Device::default();
        let shape = [16, 16, 12, 7];
        let (std, d) = (0.25, 4.0);
        for f in [Factorization::Tucker, Factorization::Cp, Factorization::Tt] {
            let w = FactorizedWeight::<4>::new(&device, f, shape, 0.5, std);
            let mut drawn: Vec<f64> = Vec::new();
            let mut push = |c: Complex<2>| {
                drawn.extend(host(c.0));
                drawn.extend(host(c.1));
            };
            let s = match &w {
                FactorizedWeight::Tucker { core, factors } => {
                    let n = core.re.dims().iter().product();
                    push(reshape(core.val(), [n, 1]));
                    factors.iter().for_each(|u| push(u.val()));
                    let r: f64 = tucker_ranks(&shape, 0.5)
                        .iter()
                        .map(|&r| (r as f64).sqrt())
                        .product();
                    (std / r).powf(1.0 / (d + 1.0))
                }
                FactorizedWeight::Cp { factors, .. } => {
                    factors.iter().for_each(|u| push(u.val()));
                    (std / (cp_rank(&shape, 0.5) as f64).sqrt()).powf(1.0 / d)
                }
                FactorizedWeight::Tt { cores } => {
                    for g in cores {
                        let [a, n, b] = g.re.dims();
                        push(reshape(g.val(), [a, n * b]));
                    }
                    let p: usize = tt_ranks(&shape, 0.5).iter().product();
                    (std / p as f64).powf(1.0 / d)
                }
            };
            let n = drawn.len() as f64;
            let sd = (drawn.iter().map(|v| v * v).sum::<f64>() / n).sqrt();
            let want = s / 2f64.sqrt();
            assert!(
                (sd / want - 1.0).abs() < 0.05,
                "{f:?}: part std {sd:.4e}, want {want:.4e} ({n} values)"
            );
        }
    }

    #[test]
    #[should_panic(expected = "rounds to 0")]
    fn a_cp_rank_of_zero_panics() {
        cp_rank(&[3, 4, 8, 4], 0.01);
    }
}

#[cfg(test)]
mod validate_tests {
    use super::*;

    #[test]
    #[should_panic(expected = "TT ranks do not chain")]
    fn a_tt_with_a_boundary_rank_above_1_panics() {
        let device = Device::default();
        let cores = vec![
            ComplexParam::normal([2, 2, 1], 1.0, &device),
            ComplexParam::normal([1, 2, 1], 1.0, &device),
            ComplexParam::normal([1, 2, 1], 1.0, &device),
        ];
        FactorizedWeight::<3>::Tt { cores }.validate();
    }

    #[test]
    #[should_panic(expected = "Tucker core ≠ ranks")]
    fn a_tucker_core_of_other_ranks_panics() {
        let device = Device::default();
        let w = FactorizedWeight::<3>::Tucker {
            core: ComplexParam::normal([2, 2, 2], 1.0, &device),
            factors: (0..3)
                .map(|_| ComplexParam::normal([3, 1], 1.0, &device))
                .collect(),
        };
        w.validate();
    }
}
