//! Tests of `Hodlr`, `peel` and the fits on planted HODLR matrices, whose dense forms are
//! assembled here entry by entry from the parts, independently of `Hodlr::to_dense`.

use super::linalg::lu_solve;
use super::*;
use ndarray::{Array2, ArrayView2, Axis, s};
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

/// The fits' grid: 256 points, 4 levels, leaves of 16; its root blocks have 128 columns.
fn fit_tree() -> ClusterTree {
    ClusterTree::new(&[16, 16], 16)
}

/// The rank of the fits' planted blocks.
const FIT_K: usize = 2;

/// ‖a − b‖_F / ‖b‖_F.
fn rel_frob_err(a: ArrayView2<f64>, b: ArrayView2<f64>) -> f64 {
    frob((&a - &b).view()) / frob(b)
}

fn frob(a: ArrayView2<f64>) -> f64 {
    a.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// A planted matrix on `tree`, its dense form, and `m` Gaussian pairs (F, U = G F).
fn planted_pairs(
    tree: &ClusterTree,
    m: usize,
    seed: u64,
) -> (Hodlr, Array2<f64>, Array2<f64>, Array2<f64>) {
    let (h, dense) = planted(tree, FIT_K, 0.0, false, seed);
    let f = gaussian(
        tree.len(),
        m,
        1.0,
        &mut ChaCha8Rng::seed_from_u64(seed + 1000),
    );
    let u = dense.dot(&f);
    (h, dense, f, u)
}

/// The dense ridge fit U Fᵀ (F Fᵀ + λI)⁻¹, by LU of the normal equations.
fn dense_ridge(f: &Array2<f64>, u: &Array2<f64>, ridge: f64) -> Array2<f64> {
    let gram = f.dot(&f.t()) + Array2::<f64>::eye(f.nrows()) * ridge;
    reference_solve(&gram, &f.dot(&u.t())).t().to_owned()
}

/// `fit`'s errors against the planted matrix on the first m of 256 pairs, for each m.
fn errors_over_pairs(
    pairs: &[usize],
    fit: impl Fn(ArrayView2<f64>, ArrayView2<f64>) -> Hodlr,
) -> Vec<f64> {
    let (_, dense, f, u) = planted_pairs(&fit_tree(), 256, 20);
    pairs
        .iter()
        .map(|&m| {
            let h = fit(f.slice(s![.., ..m]), u.slice(s![.., ..m]));
            assert!(h.max_rank() <= FIT_K);
            rel_frob_err(h.to_dense().view(), dense.view())
        })
        .collect()
}

#[test]
fn fit_then_compress_recovers_a_planted_matrix_and_degrades_with_fewer_pairs() {
    let errs = errors_over_pairs(&[256, 192, 128, 64], |f, u| {
        fit_then_compress(fit_tree(), f, u, 0.0, exact(FIT_K))
    });
    assert!(errs[0] <= 1e-9, "errors {errs:?}");
    assert!(errs[1] > 1e-2, "errors {errs:?}");
    assert!(errs.windows(2).all(|w| w[0] < w[1]), "errors {errs:?}");
}

#[test]
fn fit_in_structure_recovers_a_planted_matrix_from_fewer_pairs_than_points() {
    // The second grid has unequal sibling clusters.
    for tree in [fit_tree(), ClusterTree::new(&[15, 15], 8)] {
        let (_, dense, f, u) = planted_pairs(&tree, 160, 20);
        let h = fit_in_structure(tree, f.view(), u.view(), 0.0, FIT_K, 60);
        let err = rel_frob_err(h.to_dense().view(), dense.view());
        assert!(err <= 1e-9, "{} points: {err:e}", dense.nrows());
    }
}

#[test]
fn fit_in_structure_degrades_with_fewer_pairs() {
    // With a ridge: at 0 the error also peaks where the pairs number a level's columns.
    let errs = errors_over_pairs(&[160, 96, 64, 48, 32, 16], |f, u| {
        fit_in_structure(fit_tree(), f, u, 1.0, FIT_K, 30)
    });
    assert!(errs.windows(2).all(|w| w[0] < w[1]), "errors {errs:?}");
    assert!(errs[5] > 10.0 * errs[0], "errors {errs:?}");
}

#[test]
fn recompress_is_the_truncated_svd_of_the_dense_block() {
    let mut rng = ChaCha8Rng::seed_from_u64(27);
    // More columns than rows, and fewer.
    for (m, n, k) in [(12, 9, 20), (30, 25, 6)] {
        let block = LowRank {
            u: gaussian(m, k, 1.0, &mut rng),
            v: gaussian(n, k, 1.0, &mut rng),
        };
        for (max_rank, rel_tol) in [(4, 0.0), (100, 0.6)] {
            let t = Truncation { max_rank, rel_tol };
            let (a, b) = (
                block.recompress(t),
                LowRank::truncated(block.to_dense().view(), t),
            );
            assert_eq!(a.rank(), b.rank());
            assert!(a.rank() < m.min(n).min(k));
            let err = rel_max_err(a.to_dense().view(), b.to_dense().view());
            assert!(err <= 1e-12, "{m} × {n}, {t:?}: {err:e}");
        }
    }
}

#[test]
fn fit_then_compress_matches_the_compressed_dense_fit() {
    for (tree, m) in [(fit_tree(), 40), (ClusterTree::new(&[15, 15], 8), 30)] {
        let (_, _, f, u) = planted_pairs(&tree, m, 21);
        let ridge = 5.0;
        let dense = dense_ridge(&f, &u, ridge);
        let reference = Hodlr::from_dense(dense.view(), tree.clone(), exact(3));
        let h = fit_then_compress(tree, f.view(), u.view(), ridge, exact(3));
        let err = rel_max_err(h.to_dense().view(), reference.to_dense().view());
        assert!(err <= 1e-10, "{m} pairs: {err:e}");
    }
}

#[test]
fn fit_in_structure_descends_to_a_stationary_point() {
    // A small grid: the descent is linear, and slow to 1e-8.
    let tree = ClusterTree::new(&[8, 8], 8);
    let (_, _, f, u) = planted_pairs(&tree, 40, 22);
    let ridge = 5.0;
    let fit = |sweeps| fit_in_structure(tree.clone(), f.view(), u.view(), ridge, 1, sweeps);
    let objective = |h: &Hodlr| {
        let misfit = frob((&h.apply(f.view()) - &u).view());
        misfit.powi(2) + ridge * frob(h.to_dense().view()).powi(2)
    };
    let values: Vec<f64> = (0..8).map(|sweeps| objective(&fit(sweeps))).collect();
    assert!(
        values.windows(2).all(|w| w[1] <= w[0] * (1.0 + 1e-12)),
        "objective {values:?}"
    );

    // Half the gradient of the objective, (G F − U) Fᵀ + λG, in tree order.
    let h = fit(600);
    let grad = (&h.apply(f.view()) - &u).dot(&f.t()) + h.to_dense() * ridge;
    let grad = grad
        .select(Axis(0), tree.perm())
        .select(Axis(1), tree.perm());
    let scale = frob(u.dot(&f.t()).view());
    let check = |g: Array2<f64>, what: &str| {
        let size = frob(g.view()) / scale;
        assert!(size <= 1e-8, "{what}: {size:e}");
    };
    for r in tree.leaves() {
        check(grad.slice(s![r.clone(), r]).to_owned(), "leaf");
    }
    for (l, level) in h.blocks().iter().enumerate() {
        for (b, (c1, c2)) in level.iter().zip(tree.nodes(l)) {
            for (lr, rows, cols) in [(&b.upper, &c1, &c2), (&b.lower, &c2, &c1)] {
                let g = grad.slice(s![rows.clone(), cols.clone()]);
                let unit = |a: &Array2<f64>| a / frob(a.view());
                check(g.dot(&unit(&lr.v)), "right factor");
                check(g.t().dot(&unit(&lr.u)), "left factor");
            }
        }
    }
}

#[test]
fn fit_in_structure_determines_only_blocks_with_no_more_columns_than_pairs() {
    // 96 pairs: the root's blocks have 128 columns, the finer levels' at most 64.
    let tree = fit_tree();
    let (planted, _, f, u) = planted_pairs(&tree, 96, 20);
    let h = fit_in_structure(tree, f.view(), u.view(), 0.0, FIT_K, 150);
    let misfit = rel_frob_err(h.apply(f.view()).view(), u.view());
    assert!(misfit <= 1e-8, "misfit {misfit:e}");
    for (l, (level, reference)) in h.blocks().iter().zip(planted.blocks()).enumerate() {
        for (b, r) in level.iter().zip(reference) {
            for (b, r) in [(&b.upper, &r.upper), (&b.lower, &r.lower)] {
                let err = rel_frob_err(b.to_dense().view(), r.to_dense().view());
                assert!(
                    if l == 0 { err > 1e-2 } else { err <= 1e-8 },
                    "level {l}: {err:e}"
                );
            }
        }
    }
}

#[test]
fn fits_of_a_single_leaf_are_the_dense_ridge_fit() {
    let tree = ClusterTree::new(&[4, 4], 16);
    let (_, _, f, u) = planted_pairs(&tree, 10, 23);
    let reference = dense_ridge(&f, &u, 0.5);
    for h in [
        fit_then_compress(tree.clone(), f.view(), u.view(), 0.5, exact(1)),
        fit_in_structure(tree.clone(), f.view(), u.view(), 0.5, 1, 1),
    ] {
        assert!(rel_max_err(h.to_dense().view(), reference.view()) <= 1e-12);
    }
}

#[test]
fn fits_of_zero_labels_are_zero() {
    let (_, _, f, _) = planted_pairs(&fit_tree(), 20, 24);
    let u = Array2::zeros(f.dim());
    for h in [
        fit_then_compress(fit_tree(), f.view(), u.view(), 0.0, exact(FIT_K)),
        fit_in_structure(fit_tree(), f.view(), u.view(), 0.0, FIT_K, 2),
    ] {
        assert_eq!(h.max_rank(), 0);
        assert!(h.to_dense().iter().all(|&v| v == 0.0));
    }
}

#[test]
#[should_panic(expected = "must both be [256, m]")]
fn fits_refuse_mismatched_pairs() {
    let (_, _, f, u) = planted_pairs(&fit_tree(), 20, 25);
    fit_then_compress(
        fit_tree(),
        f.view(),
        u.slice(s![.., ..19]),
        0.0,
        exact(FIT_K),
    );
}

#[test]
#[should_panic(expected = "ridge must be")]
fn fits_refuse_a_negative_ridge() {
    let (_, _, f, u) = planted_pairs(&fit_tree(), 20, 26);
    fit_in_structure(fit_tree(), f.view(), u.view(), -1.0, FIT_K, 1);
}
