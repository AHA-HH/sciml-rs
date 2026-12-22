//! CG, κ, the damped step and gradient descent under many metrics at once.
//!
//! In a basis V of the metrics' eigenvectors, repeated on every sample's block, M = diag(m) and
//! K is A = VᵀKV, so with d = m^½ every system is a diagonal scaling of the same A. All of a
//! family's metrics, shifts and right-hand sides then share one matrix product per iteration.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Zip, s};

use super::CG_TOL;
use super::linalg::{dot, largest_eigenvalues, norm, scaled, solve_spd};

/// The steps at which [`descent`] reports.
pub const STEPS: [usize; 3] = [10, 100, 1000];

/// VᵀKV for `v: [m, m]` on each diagonal block of `k: [bm, bm]`, k symmetric.
pub fn rotate(k: ArrayView2<f64>, v: ArrayView2<f64>) -> Array2<f64> {
    let (n, m) = (k.nrows(), v.nrows());
    let mut out = super::linalg::fortran(k);
    let range = |i: usize| i * m..(i + 1) * m;
    for i in 0..n / m {
        for j in i..n / m {
            let block = dot(dot(v.t(), k.slice(s![range(i), range(j)])).view(), v);
            out.slice_mut(s![range(j), range(i)]).assign(&block.t());
            out.slice_mut(s![range(i), range(j)]).assign(&block);
        }
    }
    out
}

/// Vᵀe on each sample's part of `e: [bm]`.
pub fn rotate_vector(e: ArrayView1<f64>, v: ArrayView2<f64>) -> Array1<f64> {
    let parts = e.exact_chunks(v.nrows()).into_iter();
    parts.flat_map(|e| v.t().dot(&e).into_iter()).collect()
}

/// How the damping enters.
#[derive(Clone, Copy, PartialEq)]
pub enum Damping {
    /// M^½(K + cI)M^½: M preconditions the data loss's system.
    Preconditioner,
    /// M^½KM^½ + cI: M in the loss (the proposal's V1).
    InLoss,
}

/// One system and right-hand side of [`cg`].
pub struct Column<'a> {
    /// m^½, `[n]`.
    pub d: &'a Array1<f64>,
    pub damping: Damping,
    pub c: f64,
    pub b: Array1<f64>,
    /// Stop on the residual divided by d, the unpreconditioned system's.
    pub unscaled_stop: bool,
    pub cap: usize,
}

impl Column<'_> {
    /// The diagonal the damping adds.
    fn shift(&self) -> Array1<f64> {
        match self.damping {
            Damping::Preconditioner => self.d.mapv(|d| self.c * d * d),
            Damping::InLoss => Array1::from_elem(self.d.len(), self.c),
        }
    }
}

/// The CG iterations of each column to a relative residual of [`CG_TOL`], at most its cap.
pub fn cg(a: ArrayView2<f64>, columns: &[Column]) -> Vec<usize> {
    let n = a.nrows();
    let gather = |f: &dyn Fn(&Column) -> Array1<f64>| {
        let mut out = Array2::zeros((columns.len(), n));
        for (mut row, column) in out.outer_iter_mut().zip(columns) {
            row.assign(&f(column));
        }
        out.reversed_axes() // column-major
    };
    let mut d = gather(&|c| c.d.clone());
    let mut shift = gather(&|c| c.shift());
    let mut weight = gather(&|c| match c.unscaled_stop {
        true => c.d.mapv(|d| (d * d).recip()),
        false => Array1::ones(n),
    });
    let mut r = gather(&|c| c.b.clone());
    let mut p = r.clone();
    let size = |r: ArrayView1<f64>, w: ArrayView1<f64>| {
        Zip::from(r).and(w).fold(0.0, |sum, r, w| sum + r * r * w)
    };
    let mut target: Vec<f64> = (0..columns.len())
        .map(|j| CG_TOL * CG_TOL * size(r.column(j), weight.column(j)))
        .collect();
    let mut rr: Vec<f64> = r.columns().into_iter().map(|r| r.dot(&r)).collect();
    let mut index: Vec<usize> = (0..columns.len()).collect();
    let mut counts = vec![0; columns.len()];
    for iteration in 0.. {
        let going: Vec<usize> = (0..index.len())
            .filter(|&j| {
                let on = iteration < columns[index[j]].cap
                    && size(r.column(j), weight.column(j)) > target[j];
                if !on {
                    counts[index[j]] = iteration;
                }
                on
            })
            .collect();
        if going.is_empty() {
            break;
        }
        if going.len() < index.len() {
            for x in [&mut d, &mut shift, &mut weight, &mut r, &mut p] {
                *x = super::linalg::fortran(x.select(Axis(1), &going).view());
            }
            target = going.iter().map(|&j| target[j]).collect();
            rr = going.iter().map(|&j| rr[j]).collect();
            index = going.iter().map(|&j| index[j]).collect();
        }
        let mut ap = dot(a, (&d * &p).view());
        Zip::from(&mut ap)
            .and(&d)
            .and(&shift)
            .and(&p)
            .for_each(|y, d, s, p| *y = *y * d + s * p);
        for (j, rr) in rr.iter_mut().enumerate() {
            let ap = ap.column(j);
            r.column_mut(j).scaled_add(-*rr / p.column(j).dot(&ap), &ap);
            let next = r.column(j).dot(&r.column(j));
            let beta = next / *rr;
            Zip::from(p.column_mut(j))
                .and(r.column(j))
                .for_each(|p, r| *p = r + beta * *p);
            *rr = next;
        }
    }
    counts
}

fn stack(d: &[&Array1<f64>]) -> Array2<f64> {
    let mut out = Array2::zeros((d.len(), d[0].len()));
    for (mut row, d) in out.outer_iter_mut().zip(d) {
        row.assign(d);
    }
    out.reversed_axes()
}

/// κ of D(A + cI)D for each diagonal of `d`, `inverse` = (A + cI)⁻¹.
pub fn kappas(
    a: ArrayView2<f64>,
    inverse: ArrayView2<f64>,
    c: f64,
    d: &[&Array1<f64>],
) -> Vec<f64> {
    let (n, d) = (a.nrows(), stack(d));
    let top = largest_eigenvalues(n, d.ncols(), |x| {
        let x = &d * &x;
        (dot(a, x.view()) + &x * c) * &d
    });
    let bottom = largest_eigenvalues(n, d.ncols(), |x| dot(inverse, (&x / &d).view()) / &d);
    top.iter().zip(bottom).map(|(a, b)| a * b).collect()
}

/// ‖e + JΔθ‖ for the converged damped step of the metric loss, `e` in the basis.
pub fn step_error(a: ArrayView2<f64>, d: &Array1<f64>, c: f64, e: &Array1<f64>) -> f64 {
    let mut system = scaled(a, d, d);
    system.diag_mut().mapv_inplace(|x| x + c);
    let b = (e * d).insert_axis(Axis(1));
    let y = solve_spd(system.view(), b.view()).remove_axis(Axis(1));
    c * norm((y / d).insert_axis(Axis(1)).view())
}

/// The L² error of linearised gradient descent on each metric's loss after each of [`STEPS`],
/// from `e` (in the basis), each at the step 1/λ₁(DAD).
pub fn descent(a: ArrayView2<f64>, d: &[&Array1<f64>], e: &Array1<f64>) -> Vec<[f64; STEPS.len()]> {
    let d = stack(d);
    let top = largest_eigenvalues(a.nrows(), d.ncols(), |x| dot(a, (&d * &x).view()) * &d);
    let rate = Array1::from(top).mapv(f64::recip);
    let mut z = &d * &e.view().insert_axis(Axis(1));
    let mut errors = vec![[0.0; STEPS.len()]; d.ncols()];
    let mut done = 0;
    for (i, steps) in STEPS.into_iter().enumerate() {
        for _ in done..steps {
            z -= &(dot(a, (&d * &z).view()) * &d * &rate);
        }
        done = steps;
        for (errors, z) in errors.iter_mut().zip((&z / &d).columns()) {
            errors[i] = z.dot(&z).sqrt();
        }
    }
    errors
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{eigh, fortran, gaussian};

    /// A kernel on two samples of 12 points with eigenvalues from about 1e3 down, an orthogonal V, a
    /// metric in it and M^½ dense.
    fn problem() -> (Array2<f64>, Array2<f64>, Array1<f64>, Array2<f64>) {
        let g = gaussian(24, 24, 5) * Array1::from_shape_fn(24, |j| 0.7_f64.powi(j as i32) * 6.0);
        let k = fortran(g.dot(&g.t()).view());
        let v = eigh((&gaussian(12, 12, 6) + &gaussian(12, 12, 6).t()).view()).1;
        let d = Array1::from_shape_fn(24, |i| 1.0 + 0.25 * (i % 12) as f64);
        let mut wide = Array2::zeros((24, 24));
        wide.slice_mut(s![..12, ..12]).assign(&v);
        wide.slice_mut(s![12.., 12..]).assign(&v);
        let half = (&wide * &d).dot(&wide.t());
        (k, v, d, half)
    }

    /// CK0.3's count: CG on the eigenvalues, a right-hand side with equal parts in each.
    fn conditioning(w: &Array1<f64>) -> usize {
        let mut r = Array1::<f64>::ones(w.len());
        let mut p = r.clone();
        let mut rr = r.dot(&r);
        let target = CG_TOL * CG_TOL * rr;
        let mut iterations = 0;
        while rr > target {
            let ap = w * &p;
            r.scaled_add(-rr / p.dot(&ap), &ap);
            let next = r.dot(&r);
            p = &r + &(p * (next / rr));
            rr = next;
            iterations += 1;
        }
        iterations
    }

    #[test]
    fn counts_and_kappa_match_the_dense_systems() {
        let (k, v, d, half) = problem();
        let a = rotate(k.view(), v.view());
        let c = 50.0; // counts below n = 24, where rounding does not decide them
        let eye = Array2::<f64>::eye(24);
        let dense = [
            (
                Damping::Preconditioner,
                half.dot(&(&k + &(c * &eye))).dot(&half),
            ),
            (Damping::InLoss, half.dot(&k).dot(&half) + c * &eye),
        ];
        let mut expected = Vec::new();
        let mut columns = Vec::new();
        for (damping, dense) in &dense {
            let (w, q) = eigh(dense.view());
            expected.push(conditioning(&w));
            let b = rotate_vector(q.sum_axis(Axis(1)).view(), v.view());
            for cap in [1000, 2] {
                columns.push(Column {
                    d: &d,
                    damping: *damping,
                    c,
                    b: b.clone(),
                    unscaled_stop: false,
                    cap,
                });
            }
        }
        assert!(expected.iter().all(|&n| n > 5 && n < 20), "{expected:?}");
        assert_eq!(
            cg(a.view(), &columns),
            [expected[0], 2, expected[1], 2],
            "a converged column must not disturb the others"
        );
        let inverse = solve_spd((&a + &(c * &eye)).view(), eye.view());
        let (w, _) = eigh(dense[0].1.view());
        let found = kappas(a.view(), inverse.view(), c, &[&d])[0];
        assert!((found / (w[23] / w[0]) - 1.0).abs() < 1e-3, "{found}");
    }

    /// Stopping on the unpreconditioned residual: the first iterate, in the dense Krylov space of
    /// the scaled system, whose residual in the original one is within the tolerance.
    #[test]
    fn the_unscaled_stop_sees_the_original_residual() {
        let (k, v, d, half) = problem();
        let a = rotate(k.view(), v.view());
        let e = gaussian(24, 1, 8).remove_axis(Axis(1));
        let system = half
            .dot(&(&k + &(50.0 * &Array2::<f64>::eye(24))))
            .dot(&half);
        let b = half.dot(&e);
        let (mut r, mut p, mut expected) = (b.clone(), b, 0);
        let original = |r: &Array1<f64>| {
            let r = crate::linalg::solve_lu(half.view(), r.view().insert_axis(Axis(1)));
            norm(r.view())
        };
        while original(&r) > CG_TOL * e.dot(&e).sqrt() {
            let (ap, rr) = (system.dot(&p), r.dot(&r));
            r.scaled_add(-rr / p.dot(&ap), &ap);
            p = &r + &(p * (r.dot(&r) / rr));
            expected += 1;
        }
        assert!(expected > 5 && expected < 20, "{expected}");
        let column = Column {
            d: &d,
            damping: Damping::Preconditioner,
            c: 50.0,
            b: rotate_vector(e.view(), v.view()) * &d,
            unscaled_stop: true,
            cap: 1000,
        };
        assert_eq!(cg(a.view(), &[column]), [expected]);
    }

    /// The step and descent against e − KM^½(M^½KM^½ + cI)⁻¹M^½e and (I − ηKM)ᵗe.
    #[test]
    fn step_and_descent_match_the_dense_formulas() {
        let (k, v, d, half) = problem();
        let a = rotate(k.view(), v.view());
        let e = gaussian(24, 1, 7).remove_axis(Axis(1));
        let rotated = rotate_vector(e.view(), v.view());
        let system = half.dot(&k).dot(&half);
        let shifted = &system + &(0.5 * &Array2::<f64>::eye(24));
        let y = solve_spd(shifted.view(), half.dot(&e).insert_axis(Axis(1)).view());
        let left = &e - &k.dot(&half).dot(&y.remove_axis(Axis(1)));
        let found = step_error(a.view(), &d, 0.5, &rotated);
        assert!((found / left.dot(&left).sqrt() - 1.0).abs() < 1e-8);

        let rate = eigh(system.view()).0[23].recip();
        let step = Array2::<f64>::eye(24) - k.dot(&half).dot(&half) * rate;
        let found = descent(a.view(), &[&d, &d], &rotated);
        // Only ‖M^½x‖ falls at every step, so each reported error is compared.
        let (mut x, mut done) = (e, 0);
        for (i, steps) in STEPS.into_iter().enumerate() {
            for _ in done..steps {
                x = step.dot(&x);
            }
            done = steps;
            let ratio = found[1][i] / x.dot(&x).sqrt();
            assert!((ratio - 1.0).abs() < 1e-3, "after {steps}: {ratio}");
        }
    }
}
