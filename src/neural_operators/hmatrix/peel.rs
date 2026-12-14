//! HODLR construction of a symmetric matrix from its products (peeling).

use super::hodlr::{Hodlr, LowRank, OffDiagonal, Truncation, apply_blocks, children};
use super::linalg::{kept_rank, pinv, svd};
use super::tree::ClusterTree;
use ndarray::{Array2, ArrayView2, Axis, s};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

/// The HODLR form of a **symmetric** n × n matrix A known only through `apply`, which
/// returns A x for `x: [n, c]` in grid order (`[n, c]`), by top-down peeling.
///
/// At each level ℓ < L, with r = `truncation.max_rank + oversampling`: one product with r
/// Gaussian columns supported on the first child c₁ of every node of level ℓ, one with r
/// supported on the second children c₂; the known coarser levels are subtracted, leaving
/// S₂ = A₂₁ Ω₁ on the rows of c₂ and S₁ = A₁₂ Ω₂ on those of c₁. Their truncated ranges Q₂,
/// Q₁ give A₂₁ = Q₂ C Q₁ᵀ with C = Q₂ᵀ S₂ (Q₁ᵀ Ω₁)⁺, and A₁₂ = A₂₁ᵀ (symmetry). Then the
/// leaves, by identity columns on every leaf at once. Products: 2r · L + the largest
/// leaf's size, in 2L + 1 calls of `apply`. Gaussians from `ChaCha8Rng::seed_from_u64(seed)`.
///
/// Exact (to rounding) for a symmetric HODLR matrix whose off-diagonal blocks have rank at
/// most `truncation.max_rank`; for another matrix, each block's error is that of a
/// randomized range finder with `oversampling` extra columns.
///
/// # Panics
/// If r is 0, `apply` returns a matrix of the wrong shape, or LAPACK fails.
pub fn peel(
    tree: ClusterTree,
    truncation: Truncation,
    oversampling: usize,
    seed: u64,
    mut apply: impl FnMut(ArrayView2<f64>) -> Array2<f64>,
) -> Hodlr {
    let r = truncation.max_rank + oversampling;
    assert!(r > 0, "peel: max_rank + oversampling must be positive");
    let (n, levels) = (tree.len(), tree.levels());
    let inv = tree.inverse_perm();
    // A − (the known blocks) applied to probes in tree order.
    let mut residual = |x: &Array2<f64>, known: &[Vec<OffDiagonal>]| {
        let y = apply(x.select(Axis(0), &inv).view());
        assert_eq!(y.dim(), x.dim(), "peel: apply must return [n, c]");
        let mut y = y.select(Axis(0), tree.perm());
        apply_blocks(&tree, known, x.view(), -1.0, &mut y);
        y
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut blocks: Vec<Vec<OffDiagonal>> = Vec::with_capacity(levels);
    for l in 0..levels {
        let nodes = 1 << l;
        let mut probe = |second: bool| {
            let mut omega = Array2::zeros((n, r));
            for i in 0..nodes {
                let (c1, c2) = children(&tree, l, i);
                let c = if second { c2 } else { c1 };
                omega
                    .slice_mut(s![c, ..])
                    .mapv_inplace(|_| StandardNormal.sample(&mut rng));
            }
            omega
        };
        let (omega1, omega2) = (probe(false), probe(true));
        let (y1, y2) = (residual(&omega1, &blocks), residual(&omega2, &blocks));
        let level = (0..nodes)
            .map(|i| {
                let (c1, c2) = children(&tree, l, i);
                let s2 = y1.slice(s![c2, ..]);
                let q2 = range(s2, truncation);
                let q1 = range(y2.slice(s![c1.clone(), ..]), truncation);
                let core = q2
                    .t()
                    .dot(&s2)
                    .dot(&pinv(q1.t().dot(&omega1.slice(s![c1, ..])).view()));
                let lower = LowRank {
                    u: q2.dot(&core),
                    v: q1,
                };
                let upper = LowRank {
                    u: lower.v.clone(),
                    v: lower.u.clone(),
                };
                OffDiagonal { upper, lower }
            })
            .collect();
        blocks.push(level);
    }
    let width = tree.max_leaf_size();
    let mut omega = Array2::zeros((n, width));
    for i in 0..1 << levels {
        for (j, p) in tree.cluster(levels, i).enumerate() {
            omega[[p, j]] = 1.0;
        }
    }
    let y = residual(&omega, &blocks);
    let leaves = (0..1 << levels)
        .map(|i| {
            let c = tree.cluster(levels, i);
            let m = c.len();
            y.slice(s![c, ..m]).to_owned()
        })
        .collect();
    Hodlr::from_parts(tree, leaves, blocks)
}

/// An orthonormal basis of the truncated range of `a: [m, c]`, `[m, k]`.
fn range(a: ArrayView2<f64>, truncation: Truncation) -> Array2<f64> {
    let (u, sv, _) = svd(a);
    let k = kept_rank(&sv, truncation.rel_tol, truncation.max_rank);
    u.slice(s![.., ..k]).to_owned()
}
