//! Tests of `Hodlr` and `peel` on planted HODLR matrices, whose dense forms are assembled
//! here entry by entry from the parts, independently of `Hodlr::to_dense`.

use super::linalg::lu_solve;
use super::*;
use ndarray::{Array2, ArrayView2};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

fn gaussian(rows: usize, cols: usize, scale: f64, rng: &mut ChaCha8Rng) -> Array2<f64> {
    Array2::from_shape_simple_fn((rows, cols), || {
        scale * {
            let v: f64 = StandardNormal.sample(&mut *rng);
            v
        }
    })
}

/// A planted HODLR matrix with off-diagonal blocks of rank `k` (factors scaled by
/// 1/√rows, so each block has norm about √k), Gaussian leaves plus `shift` on their
/// diagonals; symmetric if asked. Returns it and its dense form.
fn planted(
    tree: &ClusterTree,
    k: usize,
    shift: f64,
    symmetric: bool,
    seed: u64,
) -> (Hodlr, Array2<f64>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let levels = tree.levels();
    let leaves: Vec<Array2<f64>> = (0..1 << levels)
        .map(|i| {
            let m = tree.cluster(levels, i).len();
            let g = gaussian(m, m, 1.0, &mut rng);
            let g = if symmetric { &g + &g.t() } else { g };
            g + Array2::<f64>::eye(m) * shift
        })
        .collect();
    let blocks: Vec<Vec<OffDiagonal>> = (0..levels)
        .map(|l| {
            tree.nodes(l)
                .map(|(c1, c2)| {
                    let (m1, m2) = (c1.len(), c2.len());
                    let lower = LowRank {
                        u: gaussian(m2, k, 1.0 / (m2 as f64).sqrt(), &mut rng),
                        v: gaussian(m1, k, 1.0 / (m1 as f64).sqrt(), &mut rng),
                    };
                    let upper = if symmetric {
                        lower.transpose()
                    } else {
                        LowRank {
                            u: gaussian(m1, k, 1.0 / (m1 as f64).sqrt(), &mut rng),
                            v: gaussian(m2, k, 1.0 / (m2 as f64).sqrt(), &mut rng),
                        }
                    };
                    OffDiagonal { upper, lower }
                })
                .collect()
        })
        .collect();
    // Entry (p, q) in tree order: the leaf holding both, or the block of the node where
    // p and q part.
    let n = tree.len();
    let perm = tree.perm();
    let mut dense = Array2::zeros((n, n));
    let mut owner = vec![0; n]; // owner[p]: leaf index of tree position p
    for i in 0..1 << levels {
        for p in tree.cluster(levels, i) {
            owner[p] = i;
        }
    }
    for p in 0..n {
        for q in 0..n {
            let (lp, lq) = (owner[p], owner[q]);
            let value = if lp == lq {
                let start = tree.cluster(levels, lp).start;
                leaves[lp][[p - start, q - start]]
            } else {
                // The level where the two leaves' ancestors first differ.
                let depth = levels - (usize::BITS - (lp ^ lq).leading_zeros()) as usize;
                let node = lp >> (levels - depth);
                let (c1, c2) = tree.children(depth, node);
                let b = &blocks[depth][node];
                let (lr, row, col) = if c1.contains(&p) {
                    (&b.upper, p - c1.start, q - c2.start)
                } else {
                    (&b.lower, p - c2.start, q - c1.start)
                };
                lr.u.row(row).dot(&lr.v.row(col))
            };
            dense[[perm[p], perm[q]]] = value;
        }
    }
    (Hodlr::from_parts(tree.clone(), leaves, blocks), dense)
}

/// max |a − b| / max |b|.
fn rel_max_err(a: ArrayView2<f64>, b: ArrayView2<f64>) -> f64 {
    let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    (&a - &b).iter().fold(0.0_f64, |m, v| m.max(v.abs())) / scale
}

const K: usize = 8;

/// Every nonzero singular value, at most `k`.
fn exact(k: usize) -> Truncation {
    Truncation {
        max_rank: k,
        rel_tol: 0.0,
    }
}

/// a⁻¹ b by LAPACK's LU, on a 64 MB stack (`lu_solve`'s note on OpenBLAS).
fn reference_solve(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn_scoped(scope, || lu_solve(a.view(), b.view()))
            .expect("spawn a large-stack thread")
            .join()
            .expect("LU solve")
    })
}

fn tree() -> ClusterTree {
    ClusterTree::new(&[32, 32], 16)
}

#[test]
fn to_dense_of_a_planted_matrix_matches_its_assembly() {
    let (h, dense) = planted(&tree(), K, 0.0, false, 1);
    assert_eq!(h.tree().levels(), 6);
    assert!(rel_max_err(h.to_dense().view(), dense.view()) <= 1e-14);
}

#[test]
fn from_dense_then_to_dense_is_exact_on_a_planted_matrix() {
    let (_, dense) = planted(&tree(), K, 0.0, false, 2);
    let t = exact(K);
    let h = Hodlr::from_dense(dense.view(), tree(), t);
    assert_eq!(h.max_rank(), K);
    let err = rel_max_err(h.to_dense().view(), dense.view());
    assert!(err <= 1e-12, "from_dense → to_dense error {err:e}");
}

#[test]
fn apply_matches_the_dense_product() {
    let (h, dense) = planted(&tree(), K, 0.0, false, 3);
    let x = gaussian(1024, 5, 1.0, &mut ChaCha8Rng::seed_from_u64(30));
    let err = rel_max_err(h.apply(x.view()).view(), dense.dot(&x).view());
    assert!(err <= 1e-12, "apply error {err:e}");
}

#[test]
fn solve_matches_a_lapack_solve() {
    // A shifted diagonal keeps the planted matrix well conditioned.
    let (h, dense) = planted(&tree(), K, 50.0, false, 4);
    let b = gaussian(1024, 3, 1.0, &mut ChaCha8Rng::seed_from_u64(40));
    let x = h.solve(b.view());
    let reference = reference_solve(&dense, &b);
    let err = rel_max_err(x.view(), reference.view());
    assert!(err <= 1e-10, "solve against LU: {err:e}");
    let back = rel_max_err(h.apply(x.view()).view(), b.view());
    assert!(back <= 1e-10, "apply(solve(b)) against b: {back:e}");
}

#[test]
fn apply_and_solve_on_an_odd_grid() {
    // Unequal sibling clusters (15 × 15 points, leaves of at most 8).
    let t = ClusterTree::new(&[15, 15], 8);
    let (h, dense) = planted(&t, 3, 20.0, false, 11);
    let b = gaussian(225, 2, 1.0, &mut ChaCha8Rng::seed_from_u64(110));
    let applied = rel_max_err(h.apply(b.view()).view(), dense.dot(&b).view());
    assert!(applied <= 1e-12, "apply error {applied:e}");
    let solved = rel_max_err(h.solve(b.view()).view(), reference_solve(&dense, &b).view());
    assert!(solved <= 1e-10, "solve error {solved:e}");
}

#[test]
fn solve_of_a_single_leaf_is_the_dense_solve() {
    let t = ClusterTree::new(&[4, 4], 16);
    let (h, dense) = planted(&t, K, 10.0, false, 5);
    let b = gaussian(16, 2, 1.0, &mut ChaCha8Rng::seed_from_u64(50));
    let err = rel_max_err(h.solve(b.view()).view(), reference_solve(&dense, &b).view());
    assert!(err <= 1e-12);
}

#[test]
fn from_dense_compresses_a_smooth_kernel_to_its_tolerance() {
    // exp(−|x − y|) on a 32 × 32 grid of [0, 1]²: not HODLR, but compressible.
    let t = tree();
    let (n, h) = (1024, 1.0 / 31.0);
    let coord = |g: usize| ((g / 32) as f64 * h, (g % 32) as f64 * h);
    let a = Array2::from_shape_fn((n, n), |(p, q)| {
        let ((x1, y1), (x2, y2)) = (coord(p), coord(q));
        (-((x1 - x2).powi(2) + (y1 - y2).powi(2)).sqrt()).exp()
    });
    // Each entry lies in one block, whose 2-norm error is at most rel_tol · σ₁(block)
    // (Eckart–Young), and σ₁(block) ≤ ‖A‖₂ ≤ ‖A‖_∞ (A symmetric), the largest row sum.
    let norm_inf = a.rows().into_iter().map(|r| r.sum()).fold(0.0, f64::max);
    let mut last = f64::INFINITY;
    for rel_tol in [1e-2, 1e-4, 1e-6] {
        let hm = Hodlr::from_dense(
            a.view(),
            t.clone(),
            Truncation {
                max_rank: 512,
                rel_tol,
            },
        );
        let err = (&hm.to_dense() - &a)
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            err <= rel_tol * norm_inf,
            "rel_tol {rel_tol:e}: error {err:e}"
        );
        assert!(err < last);
        assert!(
            hm.max_rank() < 256,
            "rel_tol {rel_tol:e}: rank {}",
            hm.max_rank()
        );
        last = err;
    }
}

#[test]
fn peel_recovers_a_planted_symmetric_matrix_from_its_budget_of_products() {
    let t = tree();
    let (_, dense) = planted(&t, K, 0.0, true, 6);
    let p = 4;
    let mut products = 0;
    let h = peel(t.clone(), exact(K), p, 7, |x| {
        products += x.ncols();
        dense.dot(&x)
    });
    assert_eq!(products, 2 * (K + p) * t.levels() + t.max_leaf_size());
    let err = rel_max_err(h.to_dense().view(), dense.view());
    assert!(err <= 1e-10, "peel error {err:e}");
}

#[test]
fn peel_on_an_odd_grid() {
    // Unequal sibling clusters (15 × 15 points, leaves of at most 8).
    let t = ClusterTree::new(&[15, 15], 8);
    let (_, dense) = planted(&t, 3, 0.0, true, 8);
    let mut products = 0;
    let h = peel(t.clone(), exact(3), 2, 9, |x| {
        products += x.ncols();
        dense.dot(&x)
    });
    assert_eq!(products, 2 * (3 + 2) * t.levels() + t.max_leaf_size());
    let err = rel_max_err(h.to_dense().view(), dense.view());
    assert!(err <= 1e-10, "peel error {err:e}");
}

#[test]
#[should_panic(expected = "leaf 0 must be")]
fn from_parts_checks_shapes() {
    let (h, _) = planted(&tree(), K, 0.0, false, 10);
    let mut leaves = h.leaves().to_vec();
    leaves[0] = Array2::zeros((3, 3));
    Hodlr::from_parts(tree(), leaves, h.blocks().to_vec());
}

#[test]
fn zero_off_diagonal_blocks_have_rank_zero() {
    // Block diagonal: every off-diagonal block is zero, so every factor is [m, 0].
    let t = ClusterTree::new(&[15, 15], 8);
    let (_, dense) = planted(&t, 0, 20.0, true, 12);
    let b = gaussian(225, 2, 1.0, &mut ChaCha8Rng::seed_from_u64(120));
    let peeled = peel(t.clone(), exact(3), 2, 13, |x| dense.dot(&x));
    for h in [Hodlr::from_dense(dense.view(), t, exact(3)), peeled] {
        assert_eq!(h.max_rank(), 0);
        assert!(rel_max_err(h.to_dense().view(), dense.view()) <= 1e-12);
        let back = dense.dot(&h.solve(b.view()));
        assert!(rel_max_err(back.view(), b.view()) <= 1e-10);
    }
}
