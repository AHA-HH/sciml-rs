//! The output-space Gauss–Newton step (preconditioning CK1.1; proposal §2.1, §4, §6):
//! [`cg_dual`], conjugate gradients on flattened output vectors, the
//! [`OutputPreconditioner`] it takes, and the solve behind
//! [`Solve::Dual`](super::Solve::Dual).
//!
//! By the Woodbury identity the primal system (JᵀJ + cI) p = −(Jᵀr + μθ), c = λ + μ, has the
//! solution p = −Jᵀy − (μ/c)θ with (JJᵀ + cI) y = r − (μ/c)Jθ. JJᵀ is the empirical neural
//! tangent kernel K on the batch, indexed by the residual's entries (sample, grid point),
//! where a spatial preconditioner applies. A CG iteration costs a VJP and a JVP in either
//! form; the two steps agree when CG converges and differ when it is truncated.

use burn::{module::Module, prelude::*};

use super::{
    cg::{CgConfig, CgResult, pcg},
    param_vec::ParamVec,
    products::{LeastSquares, jvp_chunks, vjp_chunks},
    step::{
        CG_PRODUCT, Candidate, GaussNewtonConfig, Point, Selection, Solved, select_among,
        squared_norm,
    },
};

/// (forward, backward) passes of a J v: two forwards (finite differences).
const JVP: (usize, usize) = (2, 0);
/// (forward, backward) passes of a Jᵀu.
const VJP: (usize, usize) = (1, 1);

/// A preconditioner M ≈ K + cI of the output-space system, K = JJᵀ, on flattened output
/// vectors.
///
/// The optimiser sees only the flattened residual; a preconditioner that needs its layout
/// (samples and grid points, as preconditioning CK1.2's C1 and C4) carries it, so the
/// optimiser still imports no model.
pub trait OutputPreconditioner {
    /// M⁻¹ r for the system's shift c (λ + μ in a step). `r` is `[m]`, the residual's length,
    /// on the model's device without autodiff; the result is `[m]` on the same device. M must
    /// be symmetric positive definite for every c > 0, as preconditioned CG needs.
    fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1>;
}

/// Solves (K + `shift`·I) y = `b` by preconditioned conjugate gradients from y = 0, with
/// [`cg`](super::cg)'s stopping rules, kept iterates and Ritz values; `kernel` computes K v
/// for a symmetric positive semidefinite K, `[m]` to `[m]`, e.g. J(Jᵀv) from a
/// [`vjp`](super::vjp) and a [`jvp`](super::jvp). `precond` is applied as
/// `precond.apply(r, shift)`; `None` is M = I.
///
/// # Panics
/// If `keep_ratio` ≤ 1, or if `kernel` or `precond` returns a vector of another length.
pub fn cg_dual(
    mut kernel: impl FnMut(&Tensor<1>) -> Tensor<1>,
    shift: f64,
    b: &Tensor<1>,
    precond: Option<&dyn OutputPreconditioner>,
    cfg: &CgConfig,
) -> CgResult<Tensor<1>> {
    let precondition = |r: &Tensor<1>| match precond {
        Some(m) => m.apply(r, shift),
        None => r.clone(),
    };
    pcg(
        |v: &Tensor<1>| kernel(v) + v.clone().mul_scalar(shift),
        b,
        None,
        precondition,
        cfg,
    )
}

/// The output-space solve of a step at λ = `lambda`: [`cg_dual`] on
/// (JJᵀ + cI) y = r − (μ/c)Jθ (the right-hand side's JVP only at μ > 0), each kept iterate
/// mapped to its step p = −Jᵀy − (μ/c)θ (one VJP) when [`select_among`] tries it (`phi_at` is
/// Φ(θ + p)), and the judged step's m(p) − m(0) = gᵀp + ½‖J p‖² + ½μ‖p‖² from one JVP (CG's
/// quadratic is the dual's, not m's). No warm start: the previous step's y lives on the
/// previous batch's outputs.
pub(super) fn solve_dual<M: Module, P: LeastSquares<M>>(
    cfg: &GaussNewtonConfig,
    lambda: f64,
    at: &Point<'_, M, P>,
    output: Option<&dyn OutputPreconditioner>,
    cg_cfg: &CgConfig,
    phi_at: impl Fn(&ParamVec) -> f64,
) -> Solved {
    let mu = cfg.weight_decay;
    let shift = lambda + mu;
    let jvp = |v: &ParamVec| {
        at.passes.add(JVP, 1);
        jvp_chunks(at.problem, at.model, at.chunks, v, cfg.jvp_rel_step)
    };
    let step_of = |y: &Tensor<1>| {
        at.passes.add(VJP, 1);
        let jty = vjp_chunks(at.problem, at.model, at.chunks, y);
        at.theta.scale(-mu / shift).axpy(-1.0, &jty)
    };
    // shortcut: a zero right-hand side (r = (μ/c)Jθ exactly) yields no candidate, as a zero
    // gradient does in the primal, where the exact step is −(μ/c)θ; measure zero
    let rhs = if mu == 0.0 {
        at.r.clone()
    } else {
        at.r.clone() - jvp(at.theta).mul_scalar(mu / shift)
    };
    let kernel = |v: &Tensor<1>| {
        let jtv = vjp_chunks(at.problem, at.model, at.chunks, v);
        at.passes.add(CG_PRODUCT, 1);
        jvp_chunks(at.problem, at.model, at.chunks, &jtv, cfg.jvp_rel_step)
    };
    let solve = cg_dual(kernel, shift, &rhs, output, cg_cfg);

    let mut tried = Vec::new();
    let choice = select_among(&solve.iterates, at.phi_before, |y| {
        let p = step_of(y);
        let phi = phi_at(&p);
        tried.push(p);
        phi
    });
    let judged = choice.judged().map(|(it, phi)| {
        // `select_among` tries CG's final iterate first and stops at the first that lowers
        // Φ: an accepted step was tried last, a rejected final one first
        let step = match choice {
            Selection::Accepted { .. } => tried.pop(),
            Selection::Rejected { .. } => tried.into_iter().next(),
        }
        .expect("select_among tried the judged iterate");
        let predicted =
            at.g.dot(&step) + 0.5 * squared_norm(&jvp(&step)) + 0.5 * mu * step.dot(&step);
        Candidate {
            iteration: it.iteration,
            step,
            phi,
            predicted,
        }
    });
    Solved::new(&solve, &choice, judged)
}

#[cfg(test)]
mod tests {
    use burn::{
        config::{Config, config_to_json},
        nn::{Linear, LinearConfig},
    };

    use super::*;
    use crate::neural_operators::optim::gauss_newton::{
        CgStop, GaussNewton, Solve, TINY_WEIGHT_PHASE, TINY_WEIGHT_SCALE, deterministic_weights,
        param_vec::replace, params, vjp,
    };

    fn wave(n: usize, phase: f64) -> Vec<f64> {
        (0..n).map(|i| (i as f64 * 0.37 + phase).sin()).collect()
    }

    fn tensor(values: &[f64], device: &Device) -> Tensor<1> {
        let v: Vec<f32> = values.iter().map(|x| *x as f32).collect();
        Tensor::from_floats(v.as_slice(), device)
    }

    fn host(t: Tensor<1>) -> Vec<f64> {
        t.into_data().convert::<f64>().try_to_vec::<f64>().unwrap()
    }

    fn distance(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// Inputs `[n, 3]`, targets `[n, 2]`.
    struct Data {
        x: Tensor<2>,
        y: Tensor<2>,
    }

    fn flatten(t: Tensor<2>) -> Tensor<1> {
        let [n, c] = t.dims();
        t.reshape([n * c])
    }

    /// Inputs sin(0.61 i² + 0.3) (a full-rank design), targets 0.5 sin(0.37 i + 2.1).
    fn data(n: usize, device: &Device) -> Data {
        let x: Vec<f64> = (0..3 * n)
            .map(|i| ((i * i) as f64 * 0.61 + 0.3).sin())
            .collect();
        Data {
            x: tensor(&x, device).reshape([n, 3]),
            y: tensor(&wave(2 * n, 2.1), device)
                .reshape([n, 2])
                .mul_scalar(0.5),
        }
    }

    /// r = tanh(x W + b) − y with its exact J v: tanh′(x W + b) times the tangent model's
    /// forward x V_W + v_b. The primal and the dual system then agree to rounding.
    struct ExactTanh;

    impl LeastSquares<Linear> for ExactTanh {
        type Batch = Data;
        fn residual(&self, model: &Linear, batch: &Data) -> Tensor<1> {
            flatten(model.forward(batch.x.clone()).tanh() - batch.y.clone())
        }
        fn jvp(&self, model: &Linear, batch: &Data, v: &ParamVec) -> Option<Tensor<1>> {
            let t = model.forward(batch.x.clone()).inner().tanh();
            let tangent = replace(model.clone(), v, false).forward(batch.x.clone());
            Some(flatten(
                (t.clone() * t).neg().add_scalar(1.0) * tangent.inner(),
            ))
        }
    }

    /// `Linear(3, 2)`, 8 parameters, with `tiny_fno`'s deterministic weights.
    fn linear(device: &Device) -> Linear {
        let model = LinearConfig::new(3, 2).init(device);
        deterministic_weights(model, TINY_WEIGHT_SCALE, TINY_WEIGHT_PHASE, device)
    }

    /// CG to a relative residual of 1e-6, without Martens' rule.
    fn converged() -> GaussNewtonConfig {
        GaussNewtonConfig::new()
            .with_cg_rel_tol(1e-6)
            .with_cg_progress_tol(0.0)
            .with_cg_max_iters(100)
    }

    /// J by rows on the host: row i is Jᵀeᵢ.
    fn explicit_jacobian(model: &Linear, data: &Data, m: usize) -> Vec<Vec<f64>> {
        let device = model.weight.val().device().inner();
        (0..m)
            .map(|i| {
                let mut e = vec![0.0; m];
                e[i] = 1.0;
                host(vjp(&ExactTanh, model, data, &tensor(&e, &device)).to_flat())
            })
            .collect()
    }

    /// Solves A x = b by Gaussian elimination with partial pivoting (f64, host).
    fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
                .unwrap();
            a.swap(col, pivot);
            b.swap(col, pivot);
            for row in col + 1..n {
                let f = a[row][col] / a[col][col];
                let (top, bottom) = a.split_at_mut(row);
                for (x, p) in bottom[0][col..].iter_mut().zip(&top[col][col..]) {
                    *x -= f * p;
                }
                b[row] -= f * b[col];
            }
        }
        let mut x = vec![0.0; n];
        for row in (0..n).rev() {
            let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
            x[row] = (b[row] - s) / a[row][row];
        }
        x
    }

    /// M = K + cI exactly, for a dense symmetric K on the host: preconditioned CG takes one
    /// iteration, and only with the right shift.
    struct ExactInverse {
        k: Vec<Vec<f64>>,
    }

    impl OutputPreconditioner for ExactInverse {
        fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1> {
            let mut a = self.k.clone();
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += shift;
            }
            tensor(&solve(a, host(r.clone())), &r.device())
        }
    }

    /// M = diag(K) + cI (Jacobi).
    struct Jacobi {
        diagonal: Vec<f64>,
    }

    impl OutputPreconditioner for Jacobi {
        fn apply(&self, r: &Tensor<1>, shift: f64) -> Tensor<1> {
            let d: Vec<f64> = self.diagonal.iter().map(|k| k + shift).collect();
            r.clone() / tensor(&d, &r.device())
        }
    }

    /// K = H diag(1, 2, …, 8) H with the Householder reflection H = I − 2wwᵀ/‖w‖².
    fn spd_matrix() -> Vec<Vec<f64>> {
        let n = 8;
        let w: Vec<f64> = (0..n).map(|i| 1.0 + 0.3 * i as f64).collect();
        let ww: f64 = w.iter().map(|x| x * x).sum();
        let h = |i: usize, j: usize| f64::from(u8::from(i == j)) - 2.0 * w[i] * w[j] / ww;
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (0..n).map(|k| h(i, k) * (k + 1) as f64 * h(k, j)).sum())
                    .collect()
            })
            .collect()
    }

    fn matvec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        a.iter()
            .map(|row| row.iter().zip(x).map(|(p, q)| p * q).sum())
            .collect()
    }

    #[test]
    fn cg_dual_solves_the_shifted_system_with_and_without_a_preconditioner() {
        let device = Device::default();
        let (k, shift) = (spd_matrix(), 0.5);
        let kernel = |v: &Tensor<1>| tensor(&matvec(&k, &host(v.clone())), &device);
        let y_star: Vec<f64> = (0..8).map(|i| (i as f64 * 0.7).cos()).collect();
        let b: Vec<f64> = matvec(&k, &y_star)
            .iter()
            .zip(&y_star)
            .map(|(ky, y)| ky + shift * y)
            .collect();
        let b = tensor(&b, &device);
        let cfg = CgConfig {
            rel_tol: 1e-6,
            progress_tol: 0.0,
            ..CgConfig::default()
        };
        let error = |y: Tensor<1>| distance(&host(y), &y_star);

        let plain = cg_dual(kernel, shift, &b, None, &cfg);
        assert_eq!(plain.stop, CgStop::Converged);
        assert!(error(plain.x) < 1e-4);
        assert_eq!(plain.iterates.last().unwrap().iteration, plain.iterations);

        let jacobi = Jacobi {
            diagonal: (0..8).map(|i| k[i][i]).collect(),
        };
        let pre = cg_dual(kernel, shift, &b, Some(&jacobi), &cfg);
        assert_eq!(pre.stop, CgStop::Converged);
        assert!(error(pre.x) < 1e-4);

        let exact = ExactInverse { k: k.clone() };
        let one = cg_dual(kernel, shift, &b, Some(&exact), &cfg);
        assert_eq!((one.stop, one.iterations), (CgStop::Converged, 1));
        assert!(error(one.x) < 1e-4);

        let zero = cg_dual(kernel, shift, &b.zeros_like(), None, &cfg);
        assert_eq!((zero.stop, zero.iterations), (CgStop::ZeroRhs, 0));
    }

    /// The acceptance with exact products: the dual step equals the primal one at full CG
    /// convergence, with fewer outputs than parameters (m = 6 < 8) and more (m = 12), at
    /// μ = 0 and μ > 0, at λ = 1 and 1e-3.
    #[test]
    fn the_dual_step_equals_the_primal_step_with_exact_products() {
        let device = Device::default().autodiff();
        let theta0 = host(params(&linear(&device)).to_flat());
        let cases = [3, 6].into_iter().flat_map(|n| {
            [(1.0, 0.0), (1.0, 0.1), (1e-3, 0.0), (1e-3, 0.1)].map(|(l, mu)| (n, l, mu))
        });
        for (n, lambda, mu) in cases {
            let data = data(n, &device);
            let cfg = converged().with_lambda_init(lambda).with_weight_decay(mu);
            let (primal, p) =
                GaussNewton::new(cfg.clone()).step(linear(&device), &ExactTanh, &data);
            let dual_cfg = cfg.with_solve(Some(Solve::Dual));
            let (dual, d) = GaussNewton::new(dual_cfg).step(linear(&device), &ExactTanh, &data);
            let case = format!("m = {}, λ = {lambda}, μ = {mu}", 2 * n);
            assert_eq!(p.cg_stop, CgStop::Converged, "{case}");
            assert_eq!(d.cg_stop, CgStop::Converged, "{case}");
            assert!(p.accepted && d.accepted, "{case}");
            let (tp, td) = (
                host(params(&primal).to_flat()),
                host(params(&dual).to_flat()),
            );
            let gap = distance(&td, &tp) / distance(&tp, &theta0);
            let rho = (d.rho - p.rho).abs() / p.rho.abs();
            let phi = (d.phi_after - p.phi_after).abs() / p.phi_after;
            println!("{case}: step gap {gap:.1e}, ρ {rho:.1e}, Φ {phi:.1e}");
            // f32 rounding times κ: up to 8.9e-5 at λ = 1e-3, m = 12, where K is singular
            assert!(gap < 1e-3, "{case}: step gap {gap}");
            assert!(rho < 1e-4, "{case}: ρ {} vs {}", d.rho, p.rho);
            assert!(phi < 1e-4, "{case}: Φ {} vs {}", d.phi_after, p.phi_after);
            assert_eq!(d.lambda_next, p.lambda_next, "{case}");
        }
    }

    /// The output preconditioner reaches the step: with M = K + cI exactly, the dual step
    /// takes one CG iteration and equals the unpreconditioned one, so the step passes c.
    #[test]
    fn a_preconditioned_dual_step_equals_the_unpreconditioned_one() {
        let device = Device::default().autodiff();
        let data = data(6, &device);
        let m = 12;
        let j = explicit_jacobian(&linear(&device), &data, m);
        let k: Vec<Vec<f64>> = (0..m)
            .map(|a| {
                (0..m)
                    .map(|b| j[a].iter().zip(&j[b]).map(|(x, y)| x * y).sum())
                    .collect()
            })
            .collect();
        let cfg = converged()
            .with_weight_decay(0.1)
            .with_solve(Some(Solve::Dual));
        let (plain, p) = GaussNewton::new(cfg.clone()).step(linear(&device), &ExactTanh, &data);
        let exact = ExactInverse { k };
        let (pre, e) = GaussNewton::new(cfg).step_chunked_with(
            linear(&device),
            &ExactTanh,
            std::slice::from_ref(&data),
            Some(&exact),
        );
        assert_eq!((e.cg_stop, e.cg_iterations), (CgStop::Converged, 1));
        assert!(p.cg_iterations > 1, "{}", p.cg_iterations);
        let theta0 = host(params(&linear(&device)).to_flat());
        let (tp, te) = (host(params(&plain).to_flat()), host(params(&pre).to_flat()));
        let gap = distance(&te, &tp) / distance(&tp, &theta0);
        assert!(gap < 1e-4, "step gap {gap}");
    }

    /// `None` and `Some(Solve::Primal)` are today's step, bit for bit.
    #[test]
    fn primal_and_none_take_the_same_step() {
        let device = Device::default().autodiff();
        let data = data(6, &device);
        let (a, ra) = GaussNewton::new(converged()).step(linear(&device), &ExactTanh, &data);
        let primal = converged().with_solve(Some(Solve::Primal));
        let (b, rb) = GaussNewton::new(primal).step(linear(&device), &ExactTanh, &data);
        assert_eq!(ra, rb);
        assert_eq!(
            params(&a).to_flat().into_data(),
            params(&b).to_flat().into_data()
        );
    }

    /// A config saved before CK1.1 has no `solve` and loads with the primal solve; the dual
    /// one round-trips.
    #[test]
    fn an_old_config_loads_with_the_primal_solve() {
        let json = config_to_json(&GaussNewtonConfig::new());
        let old: Vec<&str> = json.lines().filter(|l| !l.contains("\"solve\"")).collect();
        let old = old.join("\n");
        assert!(json.contains("\"solve\"") && !old.contains("\"solve\""));
        assert_eq!(
            GaussNewtonConfig::load_binary(old.as_bytes())
                .unwrap()
                .solve,
            None
        );
        let dual = GaussNewtonConfig::new().with_solve(Some(Solve::Dual));
        let back = GaussNewtonConfig::load_binary(config_to_json(&dual).as_bytes()).unwrap();
        assert_eq!(back.solve, Some(Solve::Dual));
    }

    #[test]
    #[should_panic(expected = "needs the dual solve")]
    fn an_output_preconditioner_needs_the_dual_solve() {
        let device = Device::default().autodiff();
        let data = data(3, &device);
        let jacobi = Jacobi {
            diagonal: vec![1.0; 6],
        };
        let _ = GaussNewton::new(converged()).step_chunked_with(
            linear(&device),
            &ExactTanh,
            std::slice::from_ref(&data),
            Some(&jacobi),
        );
    }
}
