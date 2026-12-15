//! Library CM1.6a: `FiniteDiff`, the Sobolev losses (H1, Hdiv), `PointwiseQuantileLoss`,
//! `mse_loss` and `LpLoss::rel` against `neuraloperator` 2.0.0's, on the fixtures
//! `tests/fixtures/parity/losses{1,2,3}d_{f32,f64}`; CM1.6b: the aggregators on
//! `meta_losses_{f32,f64}`; CM2.5: the equation losses on `equation_losses_{f32,f64}`, and
//! CM2.0f: main's `ICLoss` on `ic_loss2d_{f32,f64}` (all written by
//! `tools/parity/generate_losses.py`); CM1.6c: `FourierDiff` and `non_uniform_fd` on
//! `derivatives_{f32,f64}`; CM2.4a: `FourierContinuation` on `fourier_continuation_{f32,f64}`;
//! CM2.4b: `FourierDiff`'s options on `fourier_diff_options_{f32,f64}`.
//! Used by `tests/parity_losses.rs` (f32) and `tests/parity_losses_f64.rs`.

use burn::{prelude::*, tensor::TensorData};
use sciml_rs::neural_operators::layers::fourier_continuation::FourierContinuation;
use sciml_rs::neural_operators::losses::{
    data_losses::{LpLoss, Reduction},
    differentiation::{FiniteDiff, FourierDiff, GridDiff},
    equation_losses::{
        BurgersEqnLoss, PoissonEqnLoss, ic_loss, poisson_boundary_loss, poisson_interior_loss,
    },
    meta_losses::{Field, FieldwiseAggregatorLoss, LossFn, Relobralo, SoftAdapt, WeightedSumLoss},
    non_uniform_fd::NonUniformFd,
    pointwise::{PointwiseQuantileLoss, mse_loss},
    sobolev::SobolevLoss,
};

use crate::parity_common::{Fixture, Precision, assert_parity};

/// The fixtures' finite-difference steps, domain measures and quantile level
/// (`generate_losses.py`).
const H: [f64; 3] = [0.1, 0.2, 0.3];
const MEASURE: [f64; 3] = [1.0, 2.0, 0.5];
const ALPHA: f64 = 0.1;
/// The bound on `lp.rel`: 2.0.0's eps of 1e-8 against norms ‖y‖ ≳ 1 (measured: 1.9e-9 at
/// most, in f64).
const LP_EPS_GAP: f64 = 1e-8;

/// `FourierDiff`'s domain lengths and derivative orders in `derivatives_*`.
const FOURIER_L: [f64; 3] = [2.0, 3.0, 1.5];
const FOURIER_ORDERS: [usize; 3] = [1, 2, 3];

/// The bound on 2.0.0's regularised `non_uniform_fd` in f64: its condition ≈ 5e6 times ε
/// (measured: 6.4e-11).
const RIDGE_BOUND_F64: f64 = 1e-9;

/// The bound on 2.0.0's `FCLegendre` in f64: its boundary map `Q pinv(X)` is off by about
/// cond(X) · ε, cond(X) = 5.2e4 at d = 5 (measured: 1.9e-12 against exact rational arithmetic,
/// where ours is 5.9e-16); ours is checked against the exact map within D3. Valid for the
/// fixture's d ≤ 5 (2.0.0's error is 3.6e-10 at d = 8). Signed off by the author 2026-12-02.
const LEGENDRE_BOUND_F64: f64 = 1e-11;

/// The bound on `FourierDiff` with Fourier continuation: each axis extended to n + 50
/// points, f32 rounding grows with k² in a second derivative, and 2.0.0's own f32 and f64
/// differ by up to 1.2e-3 on these keys (ours against its f32: 9.5e-4 at most). A domain
/// scaled by one point too many is off by about 1e-2 (`fourier_fc_domain_scale_fails_parity`).
/// Signed off by the author 2026-12-02.
pub const FC_DIFF_BOUND: f64 = 2e-3;

/// The Poisson point cloud's boundary points, first in the list (`generate_losses.py`).
const POISSON_BOUNDARY: usize = 6;

/// An open fixture and the worst D3 error seen on it so far.
struct Checks {
    fx: Fixture,
    worst: f64,
}

impl Checks {
    /// Asserts `actual` matches the fixture's `key` within D3, and keeps the worst error.
    fn check<const N: usize>(&mut self, actual: Tensor<N>, key: &str) {
        self.check_within(actual, key, self.fx.precision.d3());
    }

    /// Asserts `actual` matches the fixture's `key` within `tol`, and keeps the worst error.
    fn check_within<const N: usize>(&mut self, actual: Tensor<N>, key: &str, tol: f64) {
        let expected = self.fx.array(key);
        let err = assert_parity(actual, &expected, tol, key);
        self.worst = self.worst.max(err);
    }
}

/// The Laplacian, gradient, divergence and curl (D = 2, 3) of `diff` on `u` and `v` against
/// the keys `key("laplacian")` and so on. `drop_1d_axis`: the 1D reference gradient has no
/// component axis.
fn vector_calculus<O, const D: usize, const R: usize, const G: usize, const V: usize>(
    c: &mut Checks,
    diff: &O,
    u: &Tensor<R>,
    v: &Tensor<R>,
    key: impl Fn(&str) -> String,
    drop_1d_axis: bool,
) where
    O: GridDiff<D>,
{
    c.check(diff.laplacian(u.clone()), &key("laplacian"));
    let grad: Tensor<G> = diff.gradient(u.clone());
    if D == 1 && drop_1d_axis {
        c.check(grad.reshape(u.dims()), &key("gradient"));
    } else {
        c.check(grad, &key("gradient"));
    }
    c.check(diff.divergence::<R, V>(v.clone()), &key("divergence"));
    if D == 2 {
        c.check(diff.curl_2d::<R, V>(v.clone()), &key("curl"));
    } else if D == 3 {
        c.check(diff.curl_3d(v.clone()), &key("curl"));
    }
}

/// Periodicity per axis by the fixture's boundary name: `per`, `non`, `mix` (x one-sided).
fn boundaries<const D: usize>() -> Vec<(&'static str, [bool; D])> {
    let mut out = vec![("per", [true; D]), ("non", [false; D])];
    if D >= 2 {
        let mut mix = [true; D];
        mix[0] = false;
        out.push(("mix", mix));
    }
    out
}

/// Every comparison of one fixture, on `device`. `R` = D + 2 (x, y, v), `G` = R + 1
/// (gradient), `V` = R − 1 (divergence; curl in 2D).
pub fn run<const D: usize, const R: usize, const G: usize, const V: usize>(
    name: &str,
    device: &Device,
) {
    let mut fx = Fixture::open(name);
    let x: Tensor<R> = fx.tensor("x", device);
    let y: Tensor<R> = fx.tensor("y", device);
    let v: Tensor<R> = fx.tensor("v", device);
    let mut c = Checks { fx, worst: 0.0 };
    let h: [f64; D] = std::array::from_fn(|a| H[a]);
    let measure: [f64; D] = std::array::from_fn(|a| MEASURE[a]);

    for (bc, periodic) in boundaries::<D>() {
        let fd = FiniteDiff { h, periodic };
        for (a, axis) in ["x", "y", "z"].into_iter().take(D).enumerate() {
            for order in [1, 2] {
                let key = format!("fd.d{axis}{order}.{bc}");
                c.check(fd.partial(x.clone(), a, order), &key);
            }
        }
        let key = |what: &str| format!("fd.{what}.{bc}");
        // 2.0.0's `FiniteDiff` gradient has no component axis in 1D; ours keeps one of length 1.
        vector_calculus::<_, D, R, G, V>(&mut c, &fd, &x, &v, key, true);

        for (norm, loss) in [
            ("h1", SobolevLoss::<D>::h1(Reduction::Sum)),
            ("hdiv", SobolevLoss::<D>::hdiv(Reduction::Sum)),
        ] {
            let loss = SobolevLoss {
                measure,
                periodic,
                ..loss
            };
            let key = format!("{norm}.rel.{bc}.sum");
            c.check(loss.rel(x.clone(), y.clone()), &key);
            let key = format!("{norm}.abs.{bc}.sum");
            c.check(loss.abs(x.clone(), y.clone()), &key);
        }
    }
    let h1_mean = SobolevLoss {
        measure,
        ..SobolevLoss::<D>::h1(Reduction::Mean)
    };
    let out = h1_mean.rel(x.clone(), y.clone());
    c.check(out, "h1.rel.per.mean");

    for (red, reduction) in [("sum", Reduction::Sum), ("mean", Reduction::Mean)] {
        let out = PointwiseQuantileLoss::new(ALPHA, reduction).loss(x.clone(), y.clone());
        c.check(out, &format!("quantile.{red}"));
    }
    c.check(mse_loss(x.clone(), y.clone()), "mse");

    // 2.0.0 reduces over batch and channel: flatten both into the crate's batch axis.
    let dims = x.dims();
    let rows: usize = dims[..R - D].iter().product();
    let flat = |t: Tensor<R>| t.reshape([rows as i32, -1]);
    let out = LpLoss::new(2, Reduction::Sum).rel(flat(x), flat(y));
    // 2.0.0 divides by ‖y‖ + 1e-8, the crate by ‖y‖ (CONVENTIONS §11, constraint 1): a
    // relative gap of about 1e-8 / ‖y‖, inside the f32 bound but not the f64 one.
    let expected = c.fx.array("lp.rel");
    let tol = c.fx.precision.d3().max(LP_EPS_GAP);
    let lp = assert_parity(out, &expected, tol, "lp.rel");

    println!(
        "{name}: worst relative max error {:.3e}; lp.rel {lp:.3e}",
        c.worst
    );
}

/// The aggregator comparisons of `meta_losses_<precision>` (CM1.6b), on `device`; the
/// adaptive ones on its autodiff form, for the gradient with respect to each loss.
pub fn run_meta(name: &str, device: &Device) {
    let mut fx = Fixture::open(name);
    let x: Tensor<3> = fx.tensor("x", device);
    let y: Tensor<3> = fx.tensor("y", device);
    let pred: Tensor<2> = fx.tensor("pred", device);
    let truth: Tensor<2> = fx.tensor("truth", device);
    let rho_default = fx.array("relobralo.rho");
    let rho_w = fx.array("relobralo_w.rho");
    let ad = device.clone().autodiff();
    let table: Tensor<2> = fx.tensor("table", &ad);
    let mut c = Checks { fx, worst: 0.0 };

    let pair = || -> Vec<LossFn<3>> {
        vec![
            Box::new(|a, b| SobolevLoss::<1>::h1(Reduction::Sum).rel(a, b)),
            Box::new(mse_loss),
        ]
    };
    let out = WeightedSumLoss::new(pair(), None).loss(x.clone(), y.clone());
    c.check(out, "wsum.default");
    let out = WeightedSumLoss::new(pair(), Some(vec![0.3, 0.7])).loss(x, y);
    c.check(out, "wsum.weighted");

    let fieldwise = FieldwiseAggregatorLoss::new(vec![
        Field {
            axis: 1,
            channels: 0..1,
            loss: Box::new(mse_loss),
        },
        Field {
            axis: 1,
            channels: 2..3,
            loss: Box::new(|a, b| PointwiseQuantileLoss::new(ALPHA, Reduction::Sum).loss(a, b)),
        },
    ]);
    c.check(fieldwise.loss(pred, truth), "fieldwise");

    let mut soft = SoftAdapt::new(3, None);
    adaptive(&mut c, &table, "softadapt", |l, s| soft.forward(l, s));
    let mut soft = SoftAdapt::new(3, Some(vec![1.0, 2.0, 1.0]));
    adaptive(&mut c, &table, "softadapt_w", |l, s| soft.forward(l, s));

    // torch's recorded draws for steps 1.. replace the seeded ones.
    let rho = |draws: &ndarray::ArrayD<f64>, s: usize| s > 0 && draws[[s - 1]] == 1.0;
    let mut relo = Relobralo::new(3, None, 0);
    adaptive(&mut c, &table, "relobralo", |l, s| {
        relo.forward_with_rho(l, s, rho(&rho_default, s))
    });
    let mut relo = Relobralo::new(3, Some(vec![1.0, 1.0, 0.5]), 0);
    (relo.alpha, relo.beta, relo.tau) = (0.9, 0.5, 2.0);
    adaptive(&mut c, &table, "relobralo_w", |l, s| {
        relo.forward_with_rho(l, s, rho(&rho_w, s))
    });

    println!("{name}: worst relative max error {:.3e}", c.worst);
}

/// Runs an adaptive aggregator over the rows of `table` (`[steps, losses]`), each loss a
/// leaf, and checks `<name>.loss`, `<name>.weights` and `<name>.grad` (d aggregate / d loss).
fn adaptive(
    c: &mut Checks,
    table: &Tensor<2>,
    name: &str,
    mut step: impl FnMut(Vec<Tensor<1>>, usize) -> (Tensor<1>, Vec<f64>),
) {
    let [steps, n] = table.dims();
    let (mut loss, mut weights, mut grads) = (vec![], vec![], vec![]);
    for s in 0..steps {
        let leaves: Vec<Tensor<1>> = (0..n)
            .map(|i| {
                let l: Tensor<1> = table.clone().slice([s..s + 1, i..i + 1]).reshape([1]);
                l.detach().require_grad()
            })
            .collect();
        let (out, w) = step(leaves.clone(), s);
        let g = out.backward();
        grads.extend(
            leaves
                .iter()
                .map(|l| l.grad(&g).unwrap().into_scalar::<f64>()),
        );
        loss.push(out.into_scalar::<f64>());
        weights.extend(w);
    }
    let device = table.device();
    let host = |v: Vec<f64>| Tensor::<2>::from_data(TensorData::new(v, [steps, n]), &device);
    let loss = Tensor::<1>::from_data(TensorData::new(loss, [steps]), &device);
    c.check(loss, &format!("{name}.loss"));
    c.check(host(weights), &format!("{name}.weights"));
    c.check(host(grads), &format!("{name}.grad"));
}

/// The equation-loss comparisons of `equation_losses_<precision>` (CM2.5), on `device`.
/// 2.0.0 differentiates the Poisson u by autograd with respect to the query points; the
/// fixture stores those derivatives, from which the crate's left-hand side is formed.
pub fn run_equation(name: &str, device: &Device) {
    let mut fx = Fixture::open(name);
    let u: Tensor<4> = fx.tensor("u", device);
    let x: Tensor<4> = fx.tensor("x", device);
    let mut p = |key: &str| -> Tensor<1> { fx.tensor(&format!("poisson.{key}"), device) };
    let (pu, ux, uy, lap, f) = (p("u"), p("u_x"), p("u_y"), p("lap"), p("f"));
    let y: Tensor<3> = fx.tensor("poisson.y", device);
    let mut c = Checks { fx, worst: 0.0 };

    c.check(BurgersEqnLoss::default().loss(u.clone()), "burgers.default");
    let visc = BurgersEqnLoss {
        visc: 0.05,
        domain_length: [2.0, 3.0],
    };
    c.check(visc.loss(u.clone()), "burgers.visc");
    c.check(ic_loss(u, x), "ic");

    let n = pu.dims()[0];
    let y = y.reshape([n]);
    let inner = pu.clone().narrow(0, POISSON_BOUNDARY, n - POISSON_BOUNDARY);
    let interior = poisson_interior_loss(inner, [ux.clone(), uy.clone()], lap.clone(), f.clone());
    c.check(interior, "poisson.interior");
    let boundary = poisson_boundary_loss(pu.clone(), y.clone(), POISSON_BOUNDARY);
    c.check(boundary, "poisson.boundary");
    let eqn = PoissonEqnLoss {
        interior_weight: 0.5,
        boundary_weight: 2.0,
    };
    let out = eqn.points(pu, y, POISSON_BOUNDARY, [ux, uy], lap, f);
    c.check(out, "poisson.eqn");

    println!("{name}: worst relative max error {:.3e}", c.worst);
}

/// Main's `ICLoss` on 3 channels and a 2D grid, `ic_loss2d_<precision>` (CM2.0f), on `device`.
pub fn run_ic2d(name: &str, device: &Device) {
    let mut fx = Fixture::open(name);
    let y_pred: Tensor<5> = fx.tensor("y_pred", device);
    let y: Tensor<5> = fx.tensor("y", device);
    let mut c = Checks { fx, worst: 0.0 };
    c.check(ic_loss(y_pred, y), "ic");
    println!("{name}: relative error {:.3e}", c.worst);
}

/// The `FourierDiff` comparisons of `derivatives_<precision>` (CM1.6c) in `D` dimensions, on
/// `device`. `R` = D + 2 (u, v), `G` = R + 1 (gradient), `V` = R − 1 (divergence; curl in 2D).
pub fn run_fourier<const D: usize, const R: usize, const G: usize, const V: usize>(
    name: &str,
    device: &Device,
) {
    let mut fx = Fixture::open(name);
    let u: Tensor<R> = fx.tensor(&format!("u{D}"), device);
    let v: Tensor<R> = fx.tensor(&format!("v{D}"), device);
    let mut c = Checks { fx, worst: 0.0 };
    let fd = FourierDiff::<D>::new(std::array::from_fn(|a| FOURIER_L[a]));
    let key = |what: &str| format!("fourier{D}.{what}");
    for (a, axis) in ["x", "y", "z"].into_iter().take(D).enumerate() {
        for order in FOURIER_ORDERS {
            c.check(
                fd.partial(u.clone(), a, order),
                &key(&format!("d{axis}{order}")),
            );
        }
    }
    // 2.0.0's `FourierDiff` keeps the 1D gradient's component axis, as ours.
    vector_calculus::<_, D, R, G, V>(&mut c, &fd, &u, &v, key, false);
    println!(
        "{name} fourier{D}: worst relative max error {:.3e}",
        c.worst
    );
}

/// The `non_uniform_fd` comparisons of `derivatives_<precision>` (CM1.6c), on `device`: the
/// weights in f64 on the host, the derivatives on `device`. The ridge case
/// (`regularize_lstsq`) is checked against `ridge_reference`'s result: 2.0.0's system has
/// condition ≈ ‖AᵀA‖ / 1e-6 ≈ 5e6, and its own f32 result is about 4e-2 from its f64 one on
/// the same inputs (the f32 points cast), so the f32 test passes the f64 fixture, within D3,
/// and the f64 test its own, within [`RIDGE_BOUND_F64`].
pub fn run_non_uniform(name: &str, ridge_reference: &str, device: &Device) {
    let base = |derivative_indices: Vec<usize>| NonUniformFd {
        derivative_indices,
        ..NonUniformFd::default()
    };
    let cases = [
        ("nu2", base(vec![0, 1])),
        (
            "nu2_radius",
            NonUniformFd {
                radius: Some(0.2),
                ..base(vec![0, 1])
            },
        ),
        (
            "nu2_reg",
            NonUniformFd {
                regularize: true,
                ..base(vec![0, 1])
            },
        ),
        (
            "nu3",
            NonUniformFd {
                num_neighbors: 7,
                ..base(vec![0, 2])
            },
        ),
    ];
    let mut c = Checks {
        fx: Fixture::open(name),
        worst: 0.0,
    };
    let mut ridge_fx = Fixture::open(ridge_reference);
    for (case, op) in cases {
        let points = c.fx.array(&format!("{case}.points"));
        let points = points.into_dimensionality().unwrap();
        let values: Tensor<1> = c.fx.tensor(&format!("{case}.values"), device);
        let out = op.derivatives(&points, values);
        let key = format!("{case}.d");
        if !op.regularize {
            c.check(out, &key);
            continue;
        }
        let tol = match c.fx.precision {
            Precision::F32 => Precision::F32.d3(),
            Precision::F64 => RIDGE_BOUND_F64,
        };
        let err = assert_parity(out, &ridge_fx.array(&key), tol, &key);
        println!("{name} {key} against {ridge_reference}: relative max error {err:.3e}");
        c.worst = c.worst.max(err);
    }
    println!(
        "{name} non_uniform_fd: worst relative max error {:.3e}",
        c.worst
    );
}

/// The configurations of `fourier_continuation_*` (`generate_losses.py`): 2.0.0's
/// `FCLegendre` and `FCGram` at their defaults, and each with an odd count of points; whether
/// it is Legendre's.
fn fc_configs() -> [(&'static str, FourierContinuation, bool); 4] {
    [
        ("legendre", FourierContinuation::legendre(5, 50), true),
        ("legendre_odd", FourierContinuation::legendre(3, 21), true),
        ("gram", FourierContinuation::gram(5, 50), false),
        ("gram_odd", FourierContinuation::gram(3, 51), false),
    ]
}

/// The `FourierContinuation` comparisons of `fourier_continuation_<precision>` (CM2.4a), on
/// `device`: per configuration the extension matrix of an axis of 20 points, and `extend`
/// and `restrict` of `x1` (2, 2, 20) along its last axis, `x2` (2, 1, 16, 13) along its last
/// two, `x3` (1, 1, 12, 3, 11) along axes 2 and 4. Legendre's in f64 within
/// [`LEGENDRE_BOUND_F64`] of 2.0.0's and within D3 of the exact extension matrix.
pub fn run_fourier_continuation(name: &str, device: &Device) {
    let mut fx = Fixture::open(name);
    let x1: Tensor<3> = fx.tensor("x1", device);
    let x2: Tensor<4> = fx.tensor("x2", device);
    let x3: Tensor<5> = fx.tensor("x3", device);
    let precision = fx.precision;
    let mut c = Checks { fx, worst: 0.0 };
    for (config, fc, legendre) in fc_configs() {
        let tol = match (legendre, precision) {
            (true, Precision::F64) => LEGENDRE_BOUND_F64,
            _ => precision.d3(),
        };
        let m = fc.extension_matrix(20);
        let (rows, cols) = m.dim();
        let m = Tensor::<2>::from_data(
            TensorData::new(m.iter().copied().collect(), [rows, cols]),
            device,
        );
        if legendre {
            let key = format!("{config}.ext_mat_exact");
            let exact = c.fx.array(&key);
            let err = assert_parity(m.clone(), &exact, precision.d3(), &key);
            println!("{name} {config}: exact matrix {err:.3e}");
        }
        c.check_within(m, &format!("{config}.ext_mat"), tol);
        let key = |op: &str, x: &str| format!("{config}.{op}.{x}");
        let e1 = fc.extend(x1.clone(), &[2]);
        c.check_within(fc.restrict(e1.clone(), &[2]), &key("restrict", "x1"), tol);
        c.check_within(e1, &key("extend", "x1"), tol);
        let e2 = fc.extend(x2.clone(), &[2, 3]);
        c.check_within(
            fc.restrict(e2.clone(), &[2, 3]),
            &key("restrict", "x2"),
            tol,
        );
        c.check_within(e2, &key("extend", "x2"), tol);
        let e3 = fc.extend(x3.clone(), &[2, 4]);
        c.check_within(
            fc.restrict(e3.clone(), &[2, 4]),
            &key("restrict", "x3"),
            tol,
        );
        c.check_within(e3, &key("extend", "x3"), tol);
        println!("{name} {config}: worst relative max error {:.3e}", c.worst);
        c.worst = 0.0;
    }
}

/// The `FourierDiff` configurations of `fourier_diff_options_*` (`generate_losses.py`) present
/// in `D` dimensions: 2.0.0's `use_fc` at its defaults (degree 4, 50 points), Legendre at
/// degree 3 with 21 points (1D), the low-pass filter at r = 0.5, alone and with Legendre.
pub fn fourier_options<const D: usize>() -> Vec<(&'static str, FourierDiff<D>)> {
    let with = |fc: Option<FourierContinuation>, r: Option<f64>| FourierDiff {
        fc,
        low_pass_filter_ratio: r,
        ..FourierDiff::<D>::new(std::array::from_fn(|a| FOURIER_L[a]))
    };
    let legendre = || Some(FourierContinuation::legendre(4, 50));
    // name, configuration, the largest D it is in (`FD_OPTIONS` in `generate_losses.py`)
    [
        ("legendre", with(legendre(), None), 3),
        (
            "gram",
            with(Some(FourierContinuation::gram(4, 50)), None),
            3,
        ),
        ("low_pass", with(None, Some(0.5)), 3),
        (
            "legendre3_21",
            with(Some(FourierContinuation::legendre(3, 21)), None),
            1,
        ),
        ("low_pass_legendre", with(legendre(), Some(0.5)), 2),
    ]
    .into_iter()
    .filter(|&(_, _, max_d)| D <= max_d)
    .map(|(name, fd, _)| (name, fd))
    .collect()
}

/// The comparisons of `fourier_diff_options_<precision>` (CM2.4b) in `D` dimensions, on
/// `device`: each configuration's `dx` of orders 1 and 2, `dy` (D ≥ 2) and Laplacian; without
/// options `derivative` at mixed orders and `derivatives` (2.0.0's
/// `compute_multiple_derivatives`). `R` = D + 2. Within D3, those with Fourier continuation
/// within [`FC_DIFF_BOUND`].
pub fn run_fourier_options<const D: usize, const R: usize>(
    name: &str,
    mixed: [usize; D],
    multiple: &[[usize; D]],
    device: &Device,
) {
    let mut fx = Fixture::open(name);
    let u: Tensor<R> = fx.tensor(&format!("u{D}"), device);
    let mut c = Checks { fx, worst: 0.0 };
    let d3 = c.fx.precision.d3();
    for (config, fd) in fourier_options::<D>() {
        let key = |what: &str| format!("{config}{D}.{what}");
        let tol = if fd.fc.is_some() { FC_DIFF_BOUND } else { d3 };
        c.check_within(fd.partial(u.clone(), 0, 1), &key("dx1"), tol);
        c.check_within(fd.partial(u.clone(), 0, 2), &key("dx2"), tol);
        if D >= 2 {
            c.check_within(fd.partial(u.clone(), 1, 1), &key("dy1"), tol);
        }
        c.check_within(fd.laplacian(u.clone()), &key("laplacian"), tol);
    }
    let fd = FourierDiff::<D>::new(std::array::from_fn(|a| FOURIER_L[a]));
    c.check(
        fd.derivative(u.clone(), mixed),
        &format!("mixed{D}.derivative"),
    );
    for (i, t) in fd.derivatives(u, multiple).into_iter().enumerate() {
        c.check(t, &format!("mixed{D}.multiple.{i}"));
    }
    println!(
        "{name} options {D}D: worst relative max error {:.3e}",
        c.worst
    );
}
