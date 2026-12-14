//! The HODLR format: dense diagonal leaves and low-rank off-diagonal blocks at every level.

use super::linalg::{kept_rank, lu_solve, svd};
use super::tree::ClusterTree;
use ndarray::{Array2, ArrayView2, Axis, concatenate, s};
use std::ops::Range;

/// A low-rank block U Vᵀ: `u: [m, k]`, `v: [n, k]` for an m × n block of rank at most k.
#[derive(Debug, Clone, PartialEq)]
pub struct LowRank {
    /// The left factor, `[m, k]`.
    pub u: Array2<f64>,
    /// The right factor, `[n, k]`.
    pub v: Array2<f64>,
}

impl LowRank {
    /// k, the number of columns of the factors.
    pub fn rank(&self) -> usize {
        self.u.ncols()
    }

    /// U (Vᵀ x) for `x: [n, c]`, `[m, c]`.
    pub fn apply(&self, x: ArrayView2<f64>) -> Array2<f64> {
        self.u.dot(&self.v.t().dot(&x))
    }

    /// The truncated SVD of `a: [m, n]` under `truncation`, the singular values folded into
    /// U.
    pub fn truncated(a: ArrayView2<f64>, truncation: Truncation) -> Self {
        let (u, sv, vt) = svd(a);
        let r = kept_rank(&sv, truncation.rel_tol, truncation.max_rank);
        Self {
            u: &u.slice(s![.., ..r]) * &sv.slice(s![..r]),
            v: vt.slice(s![..r, ..]).t().to_owned(),
        }
    }
}

/// How a block is compressed: the singular values above `rel_tol` times the block's
/// largest are kept, at most `max_rank` of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truncation {
    /// The largest rank kept.
    pub max_rank: usize,
    /// The relative threshold on the singular values (0 keeps every nonzero one).
    pub rel_tol: f64,
}

/// The two off-diagonal blocks of a node with children c₁, c₂, rows and columns in tree
/// order: `upper` is A[c₁, c₂], `lower` is A[c₂, c₁].
#[derive(Debug, Clone, PartialEq)]
pub struct OffDiagonal {
    /// A[c₁, c₂], `u: [|c₁|, k]`, `v: [|c₂|, k]`.
    pub upper: LowRank,
    /// A[c₂, c₁], `u: [|c₂|, k]`, `v: [|c₁|, k]`.
    pub lower: LowRank,
}

/// A square HODLR matrix on the points of a [`ClusterTree`]: for every non-leaf node, its
/// two off-diagonal blocks in low-rank form; for every leaf, its diagonal block dense.
///
/// The public methods take and return vectors and matrices indexed by grid point
/// (row-major, as the tree's grid); the parts ([`leaves`](Self::leaves),
/// [`blocks`](Self::blocks)) are in tree order.
#[derive(Debug, Clone, PartialEq)]
pub struct Hodlr {
    tree: ClusterTree,
    /// Leaf i's diagonal block, `[|leaf|, |leaf|]`, i < 2^L.
    leaves: Vec<Array2<f64>>,
    /// `blocks[ℓ][i]`: node i of level ℓ < L.
    blocks: Vec<Vec<OffDiagonal>>,
}

impl Hodlr {
    /// The HODLR form of the dense `a: [n, n]` (grid order, n the tree's points): leaves
    /// copied, each off-diagonal block compressed by [`LowRank::truncated`].
    ///
    /// # Panics
    /// If `a` is not n × n, or LAPACK's SVD fails.
    pub fn from_dense(a: ArrayView2<f64>, tree: ClusterTree, truncation: Truncation) -> Self {
        let n = tree.len();
        assert_eq!(a.dim(), (n, n), "Hodlr::from_dense: a must be {n} × {n}");
        let a = a.select(Axis(0), tree.perm()).select(Axis(1), tree.perm());
        let leaves = (0..1 << tree.levels())
            .map(|i| {
                let r = tree.cluster(tree.levels(), i);
                a.slice(s![r.clone(), r]).to_owned()
            })
            .collect();
        let blocks = (0..tree.levels())
            .map(|l| {
                (0..1 << l)
                    .map(|i| {
                        let (c1, c2) = children(&tree, l, i);
                        OffDiagonal {
                            upper: LowRank::truncated(
                                a.slice(s![c1.clone(), c2.clone()]),
                                truncation,
                            ),
                            lower: LowRank::truncated(a.slice(s![c2, c1]), truncation),
                        }
                    })
                    .collect()
            })
            .collect();
        Self {
            tree,
            leaves,
            blocks,
        }
    }

    /// A HODLR matrix from its parts, in tree order: `leaves[i]` leaf i's diagonal block,
    /// `blocks[ℓ][i]` the off-diagonal blocks of node i of level ℓ.
    ///
    /// # Panics
    /// If there are not 2^L leaves and L levels of 2^ℓ blocks, or a part's shape does not
    /// match its cluster, or a block's factors differ in rank.
    pub fn from_parts(
        tree: ClusterTree,
        leaves: Vec<Array2<f64>>,
        blocks: Vec<Vec<OffDiagonal>>,
    ) -> Self {
        let levels = tree.levels();
        assert_eq!(
            leaves.len(),
            1 << levels,
            "Hodlr::from_parts: needs 2^L leaves"
        );
        for (i, leaf) in leaves.iter().enumerate() {
            let m = tree.cluster(levels, i).len();
            assert_eq!(
                leaf.dim(),
                (m, m),
                "Hodlr::from_parts: leaf {i} must be {m} × {m}"
            );
        }
        assert_eq!(
            blocks.len(),
            levels,
            "Hodlr::from_parts: needs L levels of blocks"
        );
        for (l, level) in blocks.iter().enumerate() {
            assert_eq!(
                level.len(),
                1 << l,
                "Hodlr::from_parts: level {l} needs 2^{l} nodes"
            );
            for (i, b) in level.iter().enumerate() {
                let (m1, m2) = {
                    let (c1, c2) = children(&tree, l, i);
                    (c1.len(), c2.len())
                };
                for (lr, rows, cols) in [(&b.upper, m1, m2), (&b.lower, m2, m1)] {
                    assert!(
                        lr.u.nrows() == rows && lr.v.nrows() == cols && lr.v.ncols() == lr.rank(),
                        "Hodlr::from_parts: block ({l}, {i}) has factors {:?}, {:?} for a \
                         {rows} × {cols} block",
                        lr.u.dim(),
                        lr.v.dim()
                    );
                }
            }
        }
        Self {
            tree,
            leaves,
            blocks,
        }
    }

    /// The cluster tree.
    pub fn tree(&self) -> &ClusterTree {
        &self.tree
    }

    /// The leaves' diagonal blocks, in tree order.
    pub fn leaves(&self) -> &[Array2<f64>] {
        &self.leaves
    }

    /// The off-diagonal blocks, `[level][node]`, in tree order.
    pub fn blocks(&self) -> &[Vec<OffDiagonal>] {
        &self.blocks
    }

    /// The largest rank of an off-diagonal block (0 for a single leaf).
    pub fn max_rank(&self) -> usize {
        self.blocks
            .iter()
            .flatten()
            .flat_map(|b| [b.upper.rank(), b.lower.rank()])
            .max()
            .unwrap_or(0)
    }

    /// A x for `x: [n, c]` (grid order), `[n, c]`.
    ///
    /// # Panics
    /// If `x` has not n rows.
    pub fn apply(&self, x: ArrayView2<f64>) -> Array2<f64> {
        assert_eq!(
            x.nrows(),
            self.tree.len(),
            "Hodlr::apply: x must have n rows"
        );
        let xp = x.select(Axis(0), self.tree.perm());
        let mut yp = Array2::zeros(xp.dim());
        let levels = self.tree.levels();
        for (i, leaf) in self.leaves.iter().enumerate() {
            let r = self.tree.cluster(levels, i);
            yp.slice_mut(s![r.clone(), ..])
                .assign(&leaf.dot(&xp.slice(s![r, ..])));
        }
        apply_blocks(&self.tree, &self.blocks, xp.view(), 1.0, &mut yp);
        yp.select(Axis(0), &self.tree.inverse_perm())
    }

    /// A⁻¹ b for `b: [n, c]` (grid order), `[n, c]`, by recursive Woodbury: at each node,
    /// A = diag(A₁, A₂) + U Vᵀ with U = diag(U₁₂, U₂₁) and V the swapped diag(V₁₂, V₂₁);
    /// the children are solved with [b | U] at once, then the (k₁₂ + k₂₁)² capacitance
    /// system I + Vᵀ diag(A₁, A₂)⁻¹ U by LU, the leaves by LU.
    ///
    /// # Panics
    /// If `b` has not n rows, or a leaf or a capacitance matrix is exactly singular.
    pub fn solve(&self, b: ArrayView2<f64>) -> Array2<f64> {
        assert_eq!(
            b.nrows(),
            self.tree.len(),
            "Hodlr::solve: b must have n rows"
        );
        let bp = b.select(Axis(0), self.tree.perm());
        self.solve_node(0, 0, bp)
            .select(Axis(0), &self.tree.inverse_perm())
    }

    /// A_node⁻¹ b for node i of level `level`, `b` in the node's tree order.
    fn solve_node(&self, level: usize, i: usize, b: Array2<f64>) -> Array2<f64> {
        if level == self.tree.levels() {
            return lu_solve(self.leaves[i].view(), b.view());
        }
        let OffDiagonal { upper, lower } = &self.blocks[level][i];
        let (m, n1) = (b.ncols(), children(&self.tree, level, i).0.len());
        let (k1, k2) = (upper.rank(), lower.rank());
        let x1 = self.solve_node(
            level + 1,
            2 * i,
            concatenate![Axis(1), b.slice(s![..n1, ..]), upper.u],
        );
        let x2 = self.solve_node(
            level + 1,
            2 * i + 1,
            concatenate![Axis(1), b.slice(s![n1.., ..]), lower.u],
        );
        let (y1, w1) = x1.view().split_at(Axis(1), m);
        let (y2, w2) = x2.view().split_at(Axis(1), m);
        if k1 + k2 == 0 {
            return concatenate![Axis(0), y1, y2];
        }
        // Vᵀ z = [V₁₂ᵀ z₂; V₂₁ᵀ z₁], so Vᵀ D⁻¹ U = [[0, V₁₂ᵀ W₂], [V₂₁ᵀ W₁, 0]].
        let mut cap = Array2::eye(k1 + k2);
        cap.slice_mut(s![..k1, k1..])
            .scaled_add(1.0, &upper.v.t().dot(&w2));
        cap.slice_mut(s![k1.., ..k1])
            .scaled_add(1.0, &lower.v.t().dot(&w1));
        let rhs = concatenate![Axis(0), upper.v.t().dot(&y2), lower.v.t().dot(&y1)];
        let t = lu_solve(cap.view(), rhs.view());
        concatenate![
            Axis(0),
            &y1 - &w1.dot(&t.slice(s![..k1, ..])),
            &y2 - &w2.dot(&t.slice(s![k1.., ..]))
        ]
    }

    /// The dense matrix, `[n, n]` (grid order).
    pub fn to_dense(&self) -> Array2<f64> {
        let n = self.tree.len();
        let mut a = Array2::zeros((n, n));
        let levels = self.tree.levels();
        for (i, leaf) in self.leaves.iter().enumerate() {
            let r = self.tree.cluster(levels, i);
            a.slice_mut(s![r.clone(), r]).assign(leaf);
        }
        for (l, level) in self.blocks.iter().enumerate() {
            for (i, b) in level.iter().enumerate() {
                let (c1, c2) = children(&self.tree, l, i);
                a.slice_mut(s![c1.clone(), c2.clone()])
                    .assign(&b.upper.u.dot(&b.upper.v.t()));
                a.slice_mut(s![c2, c1])
                    .assign(&b.lower.u.dot(&b.lower.v.t()));
            }
        }
        let inv = self.tree.inverse_perm();
        a.select(Axis(0), &inv).select(Axis(1), &inv)
    }
}

/// The tree positions of the children of node i of level `level`.
pub(super) fn children(tree: &ClusterTree, level: usize, i: usize) -> (Range<usize>, Range<usize>) {
    (
        tree.cluster(level + 1, 2 * i),
        tree.cluster(level + 1, 2 * i + 1),
    )
}

/// y += α (the off-diagonal blocks of `blocks`' levels) x, `x` and `y` `[n, c]` in tree
/// order. `blocks` may hold fewer than L levels (the coarser ones known so far).
pub(super) fn apply_blocks(
    tree: &ClusterTree,
    blocks: &[Vec<OffDiagonal>],
    x: ArrayView2<f64>,
    alpha: f64,
    y: &mut Array2<f64>,
) {
    for (l, level) in blocks.iter().enumerate() {
        for (i, b) in level.iter().enumerate() {
            let (c1, c2) = children(tree, l, i);
            let up = b.upper.apply(x.slice(s![c2.clone(), ..]));
            let low = b.lower.apply(x.slice(s![c1.clone(), ..]));
            y.slice_mut(s![c1, ..]).scaled_add(alpha, &up);
            y.slice_mut(s![c2, ..]).scaled_add(alpha, &low);
        }
    }
}
