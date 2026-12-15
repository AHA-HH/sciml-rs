//! HODLR matrices fitted to data pairs, by two routes
//! (`docs/design/fitted-residual-preconditioner.md` §5.2).

use super::hodlr::{Hodlr, LowRank, OffDiagonal, Truncation};
use super::linalg::{kept_rank, svd};
use super::tree::ClusterTree;
use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use std::ops::Range;

/// The HODLR form of the dense ridge fit to the pairs `f`, `u: [n, m]` (a pair per column,
/// grid order): the minimiser of ‖G F − U‖_F² + `ridge` ‖G‖_F² over every n × n matrix (at
/// `ridge` 0 the one of least norm, U F⁺), each off-diagonal block then compressed under
/// `truncation`, as [`Hodlr::from_dense`] would.
///
/// The dense fit is W Pᵀ with factors of at most m columns, and is compressed from them: no
/// n × n matrix is formed, and the cost is O(n m² L) for L levels.
///
/// The fit is zero on inputs orthogonal to F's columns, so it recovers a HODLR matrix only
/// from pairs whose inputs span all n dimensions.
///
/// # Panics
/// If `f` and `u` are not both `[n, m]`, `ridge` is negative or not finite, or LAPACK fails.
pub fn fit_then_compress(
    tree: ClusterTree,
    f: ArrayView2<f64>,
    u: ArrayView2<f64>,
    ridge: f64,
    truncation: Truncation,
) -> Hodlr {
    check(&tree, f, u, ridge);
    let inputs = Inputs::new(tree.to_tree(f).view(), ridge);
    let fit = inputs.ridge_fit(tree.to_tree(u).view());
    let part = |rows: Range<usize>, cols: Range<usize>| LowRank {
        u: fit.u.slice(s![rows, ..]).to_owned(),
        v: fit.v.slice(s![cols, ..]).to_owned(),
    };
    let leaves = tree.leaves().map(|r| part(r.clone(), r).to_dense());
    let leaves = leaves.collect();
    let blocks = (0..tree.levels())
        .map(|l| {
            tree.nodes(l)
                .map(|(c1, c2)| OffDiagonal {
                    upper: part(c1.clone(), c2.clone()).recompress(truncation),
                    lower: part(c2, c1).recompress(truncation),
                })
                .collect()
        })
        .collect();
    Hodlr::from_parts(tree, leaves, blocks)
}

/// The HODLR matrix G fitted to the pairs `f`, `u: [n, m]` (a pair per column, grid order) in
/// its own format: ‖G F − U‖_F² + `ridge` ‖G‖_F² reduced by alternating least squares over
/// the blocks, from G = 0, in `sweeps` passes over them.
///
/// Each step replaces one block by its exact minimiser with the others fixed, the leaves
/// first, then the off-diagonal blocks from the finest level to the coarsest, both factors at
/// once (a ridge regression of rank at most `truncation.max_rank`, in closed form). So the
/// objective never increases at `truncation.rel_tol` 0; a limit is a stationary point, not
/// necessarily the global minimum. The cost is O(n m² L) per sweep for L levels.
///
/// A block is determined only if the inputs on its columns have full rank, so by no fewer
/// pairs than it has columns: n/2 for the root's blocks. Off those inputs' span the block is
/// zero.
///
/// # Panics
/// If `f` and `u` are not both `[n, m]`, `ridge` is negative or not finite, or LAPACK fails.
pub fn fit_in_structure(
    tree: ClusterTree,
    f: ArrayView2<f64>,
    u: ArrayView2<f64>,
    ridge: f64,
    truncation: Truncation,
    sweeps: usize,
) -> Hodlr {
    check(&tree, f, u, ridge);
    let f = tree.to_tree(f);
    // U − G F for the current G, in tree order.
    let mut residual = tree.to_tree(u);
    let inputs = |r: Range<usize>| Inputs::new(f.slice(s![r, ..]), ridge);

    let leaf_inputs: Vec<Inputs> = tree.leaves().map(inputs).collect();
    let mut leaves: Vec<Array2<f64>> = tree
        .leaves()
        .map(|r| Array2::zeros((r.len(), r.len())))
        .collect();
    let child_inputs: Vec<Vec<(Inputs, Inputs)>> = (0..tree.levels())
        .map(|l| {
            tree.nodes(l)
                .map(|(c1, c2)| (inputs(c1), inputs(c2)))
                .collect()
        })
        .collect();
    let mut blocks: Vec<Vec<OffDiagonal>> = (0..tree.levels())
        .map(|l| {
            tree.nodes(l)
                .map(|(c1, c2)| OffDiagonal {
                    upper: zero_block(c1.len(), c2.len()),
                    lower: zero_block(c2.len(), c1.len()),
                })
                .collect()
        })
        .collect();

    for _ in 0..sweeps {
        for ((leaf, r), x) in leaves.iter_mut().zip(tree.leaves()).zip(&leaf_inputs) {
            let fc = f.slice(s![r.clone(), ..]);
            let mut res = residual.slice_mut(s![r, ..]);
            res += &leaf.dot(&fc);
            *leaf = x.ridge_fit(res.view()).to_dense();
            res -= &leaf.dot(&fc);
        }
        for l in (0..tree.levels()).rev() {
            for ((b, (c1, c2)), (x1, x2)) in blocks[l]
                .iter_mut()
                .zip(tree.nodes(l))
                .zip(&child_inputs[l])
            {
                for (block, rows, cols, x) in
                    [(&mut b.upper, &c1, &c2, x2), (&mut b.lower, &c2, &c1, x1)]
                {
                    let fc = f.slice(s![cols.clone(), ..]);
                    let mut res = residual.slice_mut(s![rows.clone(), ..]);
                    res += &block.apply(fc);
                    *block = x.low_rank_fit(res.view(), truncation);
                    res -= &block.apply(fc);
                }
            }
        }
    }
    Hodlr::from_parts(tree, leaves, blocks)
}

/// Panics unless `f` and `u` are `[n, m]` on `tree`'s n points and `ridge` is a finite
/// non-negative number.
fn check(tree: &ClusterTree, f: ArrayView2<f64>, u: ArrayView2<f64>, ridge: f64) {
    let n = tree.len();
    assert!(
        f.nrows() == n && u.dim() == f.dim(),
        "hmatrix fit: f and u must both be [{n}, m], got {:?} and {:?}",
        f.dim(),
        u.dim()
    );
    assert!(
        ridge.is_finite() && ridge >= 0.0,
        "hmatrix fit: ridge must be finite and non-negative, got {ridge}"
    );
}

/// The zero m × n block, of rank 0.
fn zero_block(m: usize, n: usize) -> LowRank {
    LowRank {
        u: Array2::zeros((m, 0)),
        v: Array2::zeros((n, 0)),
    }
}

/// The pairs' inputs F_c `[c, m]` on a cluster, as their thin SVD P S Qᵀ of numerical rank r,
/// with the ridge λ: what fitting a block on those columns to any target needs.
struct Inputs {
    /// P, `[c, r]`.
    p: Array2<f64>,
    /// Q, `[m, r]`.
    q: Array2<f64>,
    /// S, `[r]`.
    s: Array1<f64>,
    /// (S² + λ)^(1/2), `[r]`.
    damped: Array1<f64>,
}

impl Inputs {
    fn new(f: ArrayView2<f64>, ridge: f64) -> Self {
        let (p, sv, qt) = svd(f);
        let tol = f64::EPSILON * f.nrows().max(f.ncols()) as f64;
        let r = kept_rank(&sv, tol, sv.len());
        let s = sv.slice(s![..r]).to_owned();
        Self {
            p: p.slice(s![.., ..r]).to_owned(),
            q: qt.slice(s![..r, ..]).t().to_owned(),
            damped: s.mapv(|s| (s * s + ridge).sqrt()),
            s,
        }
    }

    /// The B minimising ‖B F_c − R‖_F² + λ ‖B‖_F² for `target` R `[b, m]` (the one of least
    /// norm at λ = 0), as the product (R Q S (S² + λ)⁻¹) Pᵀ.
    fn ridge_fit(&self, target: ArrayView2<f64>) -> LowRank {
        LowRank {
            u: target.dot(&self.q) * (&self.s / &self.damped / &self.damped),
            v: self.p.clone(),
        }
    }

    /// The minimiser of the same objective over B of rank at most `truncation.max_rank`.
    ///
    /// With C = B P (S² + λ)^(1/2), the objective is ‖C − R Q S (S² + λ)^(−1/2)‖_F² plus a
    /// constant, so the best C is that matrix's truncated SVD, and B = C (S² + λ)^(−1/2) Pᵀ.
    fn low_rank_fit(&self, target: ArrayView2<f64>, truncation: Truncation) -> LowRank {
        let scaled = target.dot(&self.q) * (&self.s / &self.damped);
        let LowRank { u, v } = LowRank::truncated(scaled.view(), truncation);
        LowRank {
            u,
            v: self.p.dot(&(v / self.damped.view().insert_axis(Axis(1)))),
        }
    }
}
