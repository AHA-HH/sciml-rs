//! The discrete problem in the scaled norm: L, its dense inverse G, the projector on the
//! forcings' span, κ(P L), and the errors of an approximate G.

use std::ops::Range;
use std::path::Path;

use ndarray::{Array1, Array2, ArrayView1, Axis, Zip, s};
use rlst::dense::linalg::lapack::interface::{
    getrf::Getrf,
    getrs::{Getrs, GetrsTransMode},
};
use sciml_rs::neural_operators::{
    chebyshev::{diff2_matrix, nodes},
    data::{
        catalogue::PoissonSet,
        loaders::poisson::{PoissonField, load_poisson_cheb_field},
    },
    hmatrix::{ClusterTree, Hodlr, OffDiagonal},
    pde::poisson::{collocation::CollocationSolver, grf::k_default},
};

use crate::dense::{basis, compress, matvec, matvec_t, norm, par_rows, sigma_max};

/// Label or held-out pairs, scaled, `[N, count]`, a pair per column.
pub struct Pairs {
    pub f: Array2<f64>,
    pub u: Array2<f64>,
}

impl Pairs {
    pub fn subset(&self, rows: &[usize]) -> Self {
        Self {
            f: self.f.select(Axis(1), rows),
            u: self.u.select(Axis(1), rows),
        }
    }

    /// The mean over the pairs of ‖g f − u‖ / ‖u‖.
    pub fn mean_error(&self, g: &Hodlr) -> f64 {
        let e = g.apply(self.f.view()) - &self.u;
        let rel = |(e, u): (ArrayView1<f64>, ArrayView1<f64>)| (e.dot(&e) / u.dot(&u)).sqrt();
        let pairs = e.columns().into_iter().zip(self.u.columns());
        pairs.map(rel).sum::<f64>() / self.u.ncols() as f64
    }
}

/// (Π₁ ⊗ Π₁) x for `pi1: [m, m]`.
fn project(pi1: &Array2<f64>, x: ArrayView1<f64>) -> Array1<f64> {
    let x = x.into_shape_with_order(pi1.dim()).expect("N = m²");
    pi1.dot(&x).dot(pi1).flatten().into_owned()
}

/// ‖A Π‖_F and ‖A (I − Π)‖_F for the n × n matrix of rows `row(i)`.
fn split_norms(
    n: usize,
    pi1: &Array2<f64>,
    row: impl Fn(usize) -> Array1<f64> + Sync,
) -> (f64, f64) {
    let mut sq = Array2::<f64>::zeros((n, 2));
    par_rows(&mut sq, |i, mut out| {
        let a = row(i);
        let on = project(pi1, a.view());
        out[0] = on.dot(&on);
        let off = a - on;
        out[1] = off.dot(&off);
    });
    let total = sq.sum_axis(Axis(0)).mapv(f64::sqrt);
    (total[0], total[1])
}

/// −Δ on the m × m interior CGL nodes, N = m², with its exact inverse, all in the norm of the
/// per-axis weights: matrices are W^½ · W^−½. Dense matrices are `[N, N]`, row-major.
pub struct Problem {
    pub m: usize,
    /// (w_i w_j)^½, `[N]`.
    pub sqrt_w: Array1<f64>,
    /// The 1D interior D², `[m, m]`.
    pub d2: Array2<f64>,
    /// G = L⁻¹.
    pub g: Array2<f64>,
    /// The Jacobi preconditioner 1 / diag(L), `[N]` (unchanged by the scaling).
    pub jacobi: Array1<f64>,
    /// The 1D projector on the scaled sine modes k ≤ K, `[m, m]`; Π is its Kronecker square.
    pub pi1: Array2<f64>,
    /// ‖G Π‖_F and ‖G (I − Π)‖_F.
    pub g_split: (f64, f64),
    pub tree: ClusterTree,
}

impl Problem {
    /// The problem on the n × n grid with forcings truncated at K = `k`; the norm's 1D
    /// weights are `w: [n]`.
    pub fn new(n: usize, k: usize, w: ArrayView1<f64>, leaf: usize) -> Self {
        let m = n - 2;
        let sw1 = w.slice(s![1..=m]).mapv(f64::sqrt);
        let sqrt_w = Array1::from_shape_fn(m * m, |p| sw1[p / m] * sw1[p % m]);
        let d2 = diff2_matrix(n).slice(s![1..=m, 1..=m]).to_owned();
        let solver = CollocationSolver::new(n, n);
        let mut gt = Array2::zeros((m * m, m * m));
        par_rows(&mut gt, |j, mut column| {
            let mut e = Array2::zeros((m, m));
            e[[j / m, j % m]] = 1.0 / sqrt_w[j];
            let u = solver.solve(e.view());
            Zip::from(&mut column)
                .and(&u.flatten())
                .and(&sqrt_w)
                .for_each(|c, u, w| *c = u * w);
        });
        let g = gt.t().as_standard_layout().into_owned();
        drop(gt);
        let x = nodes(n);
        let sines = Array2::from_shape_fn((m, k), |(i, j)| {
            sw1[i] * ((j + 1) as f64 * std::f64::consts::PI * (x[i + 1] + 1.0) / 2.0).sin()
        });
        let q = basis(sines.view()).q;
        assert_eq!(q.ncols(), k, "the sine modes are independent on the grid");
        let pi1 = q.dot(&q.t());
        let g_split = split_norms(m * m, &pi1, |i| g.row(i).to_owned());
        Self {
            m,
            jacobi: Array1::from_shape_fn(m * m, |p| {
                -1.0 / (d2[[p / m, p / m]] + d2[[p % m, p % m]])
            }),
            sqrt_w,
            d2,
            g,
            pi1,
            g_split,
            tree: ClusterTree::new(&[m, m], leaf),
        }
    }

    pub fn len(&self) -> usize {
        self.m * self.m
    }

    /// L x, or Lᵀ x.
    pub fn laplacian(&self, x: &Array1<f64>, transposed: bool) -> Array1<f64> {
        let (scaled, out) = if transposed {
            (x * &self.sqrt_w, self.sqrt_w.mapv(f64::recip))
        } else {
            (x / &self.sqrt_w, self.sqrt_w.clone())
        };
        let x = scaled
            .into_shape_with_order((self.m, self.m))
            .expect("N = m²");
        let d = if transposed {
            self.d2.t()
        } else {
            self.d2.view()
        };
        -(d.dot(&x) + x.dot(&d.t())).flatten().into_owned() * out
    }

    /// Π x.
    pub fn project(&self, x: ArrayView1<f64>) -> Array1<f64> {
        project(&self.pi1, x)
    }

    /// ‖(P − G) Π‖_F / ‖G Π‖_F and ‖(P − G)(I − Π)‖_F / ‖G (I − Π)‖_F.
    pub fn split_error(&self, p: &Array2<f64>) -> (f64, f64) {
        let (on, off) = split_norms(self.len(), &self.pi1, |i| &self.g.row(i) - &p.row(i));
        (on / self.g_split.0, off / self.g_split.1)
    }

    /// P Π + J (I − Π): `p` on the forcings' span, Jacobi off it.
    pub fn with_tail(&self, mut p: Array2<f64>) -> Array2<f64> {
        par_rows(&mut p, |i, mut row| {
            row[i] -= self.jacobi[i];
            let on = self.project(row.view());
            row.assign(&on);
            row[i] += self.jacobi[i];
        });
        p
    }

    /// J + (`gq` − J Q) Qᵀ for an orthonormal `q: [N, r]` and `gq` = P Q: P on Q's span, Jacobi
    /// off it.
    pub fn on_span_of(&self, q: &Array2<f64>, gq: Array2<f64>) -> Array2<f64> {
        let left = gq - q * &self.jacobi.view().insert_axis(Axis(1));
        let mut dense = Array2::zeros((self.len(), self.len()));
        par_rows(&mut dense, |i, mut row| {
            row.assign(&q.dot(&left.row(i)));
            row[i] += self.jacobi[i];
        });
        dense
    }

    /// κ(P L) = σ_max / σ_min for a dense P; infinite when P is singular to working
    /// precision (a pivot of its LU below N ε of the largest). The pivots miss some singular P:
    /// κ(P) ≤ κ(P L) κ(L), so only a κ below 1e16 / κ(L) is sure to carry digits.
    pub fn kappa(&self, mut p: Array2<f64>) -> f64 {
        let n = self.len();
        let top = sigma_max(
            n,
            |x| matvec(&p, &self.laplacian(x, false)),
            |x| self.laplacian(&matvec_t(&p, x), true),
        );
        // LAPACK is column-major, so this factorises Pᵀ, in place.
        let mut ipiv = vec![0; n];
        let lu = p.as_slice_mut().expect("row-major");
        if f64::getrf(n, n, lu, n, &mut ipiv).is_err() {
            return f64::INFINITY;
        }
        let pivots = (0..n).map(|i| lu[i * n + i].abs());
        let (least, most) = pivots.fold((f64::INFINITY, 0.0), |(lo, hi), x| {
            (f64::min(lo, x), f64::max(hi, x))
        });
        if least < n as f64 * f64::EPSILON * most {
            return f64::INFINITY;
        }
        let solve = |trans, x: &Array1<f64>| {
            let mut y = x.to_vec();
            f64::getrs(trans, n, 1, lu, n, &ipiv, &mut y, n).expect("LU solve");
            Array1::from(y)
        };
        let inverse = sigma_max(
            n,
            |x| matvec(&self.g, &solve(GetrsTransMode::Transpose, x)),
            |x| solve(GetrsTransMode::NoTranspose, &matvec_t(&self.g, x)),
        );
        top * inverse
    }

    /// G's block on the tree positions `rows` × `cols`.
    pub fn g_block(&self, rows: Range<usize>, cols: Range<usize>) -> Array2<f64> {
        let perm = self.tree.perm();
        let (r, c) = (&perm[rows], &perm[cols]);
        Array2::from_shape_fn((r.len(), c.len()), |(i, j)| self.g[[r[i], c[j]]])
    }

    /// G's own HODLR form at rank `k`.
    pub fn exact_hodlr(&self, k: usize) -> Hodlr {
        let leaves = self.tree.leaves().map(|r| self.g_block(r.clone(), r));
        let blocks = (0..self.tree.levels()).map(|l| {
            let nodes = self.tree.nodes(l).map(|(c1, c2)| OffDiagonal {
                upper: compress(self.g_block(c1.clone(), c2.clone()).view(), k),
                lower: compress(self.g_block(c2, c1).view(), k),
            });
            nodes.collect()
        });
        Hodlr::from_parts(self.tree.clone(), leaves.collect(), blocks.collect())
    }

    /// The relative Frobenius error of `h`'s blocks, per level 0, …, L − 1, then the leaves.
    pub fn level_errors(&self, h: &Hodlr) -> Vec<f64> {
        let rel = |parts: &mut dyn Iterator<Item = (Array2<f64>, Array2<f64>)>| {
            let (mut e, mut g) = (0.0, 0.0);
            for (approx, exact) in parts {
                g += norm(exact.view()).powi(2);
                e += norm((approx - exact).view()).powi(2);
            }
            (e / g).sqrt()
        };
        let levels = h.blocks().iter().enumerate().map(|(l, level)| {
            let nodes = level.iter().zip(self.tree.nodes(l));
            rel(&mut nodes.flat_map(|(b, (c1, c2))| {
                [
                    (b.upper.to_dense(), self.g_block(c1.clone(), c2.clone())),
                    (b.lower.to_dense(), self.g_block(c2, c1)),
                ]
            }))
        });
        let mut errors: Vec<f64> = levels.collect();
        let leaves = h.leaves().iter().zip(self.tree.leaves());
        errors.push(rel(
            &mut leaves.map(|(leaf, r)| (leaf.clone(), self.g_block(r.clone(), r)))
        ));
        errors
    }

    /// The largest number of columns of a block of level `l`.
    pub fn block_columns(&self, l: usize) -> usize {
        self.tree
            .nodes(l)
            .map(|(c1, c2)| c1.len().max(c2.len()))
            .max()
            .expect("a level has nodes")
    }

    /// The scaled interior values of the first `count` samples of one split.
    pub fn pairs(&self, n: usize, split: &str, count: usize) -> Pairs {
        let set = PoissonSet { n, k: k_default(n) };
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("datasets/poisson")
            .join(set.npz(split));
        let load = |field| {
            let a = load_poisson_cheb_field(&path, field, n, count)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let a = a.slice(s![.., 1..=self.m, 1..=self.m]).to_owned();
            let a = a
                .into_shape_with_order((count, self.len()))
                .expect("N = m²");
            (a * &self.sqrt_w).reversed_axes()
        };
        Pairs {
            f: load(PoissonField::F),
            u: load(PoissonField::U),
        }
    }
}
