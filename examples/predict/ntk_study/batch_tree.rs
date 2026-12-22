//! CK0.5: HODLR forms of the whole B-sample matrix, clustered over samples and grid points
//! together, and the ranks they need.

use ndarray::{Array2, ArrayView2, Axis, ShapeBuilder};
use rlst::dense::linalg::lapack::interface::gesvd::{Gesvd, JobU, JobVt};
use sciml_rs::neural_operators::hmatrix::{ClusterTree, Hodlr, Truncation, peel};

use super::LEAF;
use super::linalg::above;

/// In which order the tree splits the index set of `b` samples on the s × s grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Order {
    /// [`ClusterTree::new`] on `[b, s, s]`: the longest axis first, so space before samples.
    Longest,
    /// Samples down to single ones, then each one's grid.
    Samples,
}

impl Order {
    pub const ALL: [Self; 2] = [Self::Longest, Self::Samples];

    pub fn name(self) -> &'static str {
        match self {
            Self::Longest => "longest",
            Self::Samples => "samples",
        }
    }

    /// Tree position → index of the batch matrix, for a power of two `b`.
    fn positions(self, b: usize, s: usize) -> Vec<usize> {
        match self {
            Self::Longest => ClusterTree::new(&[b, s, s], LEAF).perm().to_vec(),
            Self::Samples => {
                let grid = ClusterTree::new(&[s, s], LEAF);
                let of = |i: usize| grid.perm().iter().map(move |p| i * s * s + p);
                (0..b).flat_map(of).collect()
            }
        }
    }

    /// The products of [`peel`] with `r` = k + p, for any `b`: 2r per level and the largest leaf.
    pub fn products(self, b: usize, s: usize, r: usize) -> usize {
        let (levels, leaf) = match self {
            Self::Longest => {
                let tree = ClusterTree::new(&[b, s, s], LEAF);
                (tree.levels(), tree.max_leaf_size())
            }
            // The least depth of leaves of at most LEAF points, reached by a cluster of ⌈b/2ʲ⌉
            // samples whose grids are then split.
            Self::Samples => {
                let grid = ClusterTree::new(&[s, s], LEAF);
                let halvings = b.next_power_of_two().trailing_zeros() as usize;
                (halvings + grid.levels(), grid.max_leaf_size())
            }
        };
        2 * r * levels + leaf
    }
}

/// The tree of `b` samples, `b` and s powers of two: the bisection of one line of positions, in
/// either [`Order`].
pub struct BatchTree {
    /// Position → index of the batch matrix, and its inverse.
    index: Vec<usize>,
    position: Vec<usize>,
    line: ClusterTree,
}

impl BatchTree {
    /// # Panics
    /// If `b` or `s` is not a power of two.
    pub fn new(order: Order, b: usize, s: usize) -> Self {
        assert!(b.is_power_of_two() && s.is_power_of_two());
        let index = order.positions(b, s);
        let mut position = vec![0; index.len()];
        for (p, &i) in index.iter().enumerate() {
            position[i] = p;
        }
        let line = ClusterTree::new(&[index.len()], LEAF);
        Self {
            index,
            position,
            line,
        }
    }

    /// The levels of off-diagonal blocks.
    pub fn levels(&self) -> usize {
        self.line.levels()
    }

    /// [`peel`] at k = p = `rank` of the symmetric matrix `apply` multiplies by, and the products
    /// it took.
    pub fn peel(
        &self,
        rank: usize,
        seed: u64,
        apply: impl Fn(Array2<f64>) -> Array2<f64>,
    ) -> (Hodlr, usize) {
        let mut products = 0;
        let h = peel(self.line.clone(), at_rank(rank), rank, seed, |x| {
            products += x.ncols();
            apply(x.select(Axis(0), &self.position)).select(Axis(0), &self.index)
        });
        (h, products)
    }

    /// The best HODLR approximation of `a` at `rank`: every block's truncated SVD.
    pub fn best(&self, a: ArrayView2<f64>, rank: usize) -> Hodlr {
        let a = a.select(Axis(0), &self.index).select(Axis(1), &self.index);
        Hodlr::from_dense(a.view(), self.line.clone(), at_rank(rank))
    }

    /// Adds the symmetric part of `h`, a matrix on this tree, to `out`, in the batch matrix's order.
    pub fn add_symmetric(&self, h: &Hodlr, out: &mut Array2<f64>) {
        for (leaf, r) in h.leaves().iter().zip(self.line.leaves()) {
            let at = &self.index[r];
            for ((i, j), x) in leaf.indexed_iter() {
                out[[at[i], at[j]]] += (x + leaf[[j, i]]) / 2.0;
            }
        }
        for (l, level) in h.blocks().iter().enumerate() {
            for (block, (c1, c2)) in level.iter().zip(self.line.nodes(l)) {
                let sum = block.lower.to_dense() + block.upper.to_dense().t();
                let (rows, cols) = (&self.index[c2], &self.index[c1]);
                for ((i, j), x) in sum.indexed_iter() {
                    out[[rows[i], cols[j]]] += x / 2.0;
                    out[[cols[j], rows[i]]] += x / 2.0;
                }
            }
        }
    }

    /// Per level, coarsest first, the most singular values of symmetric `k` above each of `cuts`:
    /// of an off-diagonal block (HODLR's rank), then of a child's whole row outside its diagonal block
    /// (the rank of a nested basis, HSS's).
    pub fn ranks(&self, k: ArrayView2<f64>, cuts: &[f64]) -> Vec<[Vec<usize>; 2]> {
        let counts = |rows: &[usize], cols: &[usize]| -> Vec<usize> {
            // The transposed block, the same singular values, `rows` its columns.
            let mut a = Array2::zeros((cols.len(), rows.len()).f());
            for (mut column, &i) in a.columns_mut().into_iter().zip(rows) {
                let row = k.row(i);
                column.iter_mut().zip(cols).for_each(|(x, &j)| *x = row[j]);
            }
            let sv = singular_values(a);
            cuts.iter().map(|&cut| above(&sv, cut)).collect()
        };
        let most = |all: Vec<Vec<usize>>| -> Vec<usize> {
            (0..cuts.len())
                .map(|c| all.iter().map(|ranks| ranks[c]).max().expect("≥ 1 block"))
                .collect()
        };
        let level = |l: usize| {
            let of_node = |(c1, c2): (std::ops::Range<usize>, std::ops::Range<usize>)| {
                counts(&self.index[c2], &self.index[c1])
            };
            let blocks = most(self.line.nodes(l).map(of_node).collect());
            if l == 0 {
                // The two are the same block.
                return [blocks.clone(), blocks];
            }
            let row = |i: usize| {
                let c = self.line.cluster(l + 1, i);
                let outside = [&self.index[..c.start], &self.index[c.end..]].concat();
                counts(&self.index[c], &outside)
            };
            [blocks, most((0..2 << l).map(row).collect())]
        };
        (0..self.line.levels()).map(level).collect()
    }
}

fn at_rank(max_rank: usize) -> Truncation {
    Truncation {
        max_rank,
        rel_tol: 0.0,
    }
}

/// Those of column-major `a`, descending.
fn singular_values(mut a: Array2<f64>) -> Vec<f64> {
    let (m, n) = a.dim();
    let mut sv = vec![0.0; m.min(n)];
    let buffer = a.as_slice_memory_order_mut().expect("column-major");
    f64::gesvd(
        JobU::N,
        JobVt::N,
        m,
        n,
        buffer,
        m,
        &mut sv,
        None,
        m,
        None,
        n,
    )
    .expect("dgesvd failed");
    sv
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{nystrom_factor, rel_error};
    use crate::system::white;

    const B: usize = 4;
    const S: usize = 16;

    fn random(rows: usize, columns: usize, seed: u64) -> Array2<f64> {
        let x = white(rows * columns, seed);
        x.into_shape_with_order((rows, columns)).unwrap()
    }

    /// A symmetric matrix with off-diagonal blocks of rank `rank` on `tree`, in its own order.
    fn planted(tree: &BatchTree, rank: usize) -> Array2<f64> {
        let n = tree.index.len();
        let noise = random(n, n, 1);
        let mut k = Array2::zeros((n, n));
        tree.add_symmetric(&tree.best((&noise + &noise.t()).view(), rank), &mut k);
        k
    }

    #[test]
    fn both_orders_are_their_trees() {
        for order in Order::ALL {
            let tree = BatchTree::new(order, B, S);
            let mut seen = tree.index.clone();
            seen.sort_unstable();
            assert!(seen.into_iter().eq(0..B * S * S));
            assert!((0..B * S * S).all(|i| tree.index[tree.position[i]] == i));
        }
        // The line's clusters are the clusters of the tree on [B, s, s].
        let (own, line) = (
            ClusterTree::new(&[B, S, S], LEAF),
            BatchTree::new(Order::Longest, B, S).line,
        );
        assert_eq!(own.levels(), line.levels());
        assert!(own.leaves().eq(line.leaves()));
        // Split first by samples, a half holds whole samples; by the longest axis, half of each.
        let half = |order| {
            let index = BatchTree::new(order, B, S).index;
            let of_first = index[..B * S * S / 2].iter().filter(|i| **i < S * S);
            of_first.count()
        };
        assert_eq!(half(Order::Samples), S * S);
        assert_eq!(half(Order::Longest), S * S / 2);
    }

    #[test]
    fn peel_recovers_a_planted_matrix_from_the_formula_s_products() {
        for order in Order::ALL {
            let tree = BatchTree::new(order, B, S);
            let k = planted(&tree, 3);
            let (h, products) = tree.peel(3, 0, |x| k.dot(&x));
            assert_eq!(products, order.products(B, S, 6));
            let mut found = Array2::zeros(k.dim());
            tree.add_symmetric(&h, &mut found);
            assert!(rel_error(found.view(), k.view()) < 1e-10);
        }
    }

    /// C6: columns that span a global low-rank part exactly leave a remainder `peel` finds.
    #[test]
    fn low_rank_plus_peel_is_exact_on_its_own_form() {
        let tree = BatchTree::new(Order::Samples, B, S);
        let g = random(B * S * S, 5, 2);
        let f = nystrom_factor(g.dot(&g.t()).view(), 10, 0);
        let k = planted(&tree, 2) + f.dot(&f.t());
        let (h, _) = tree.peel(2, 0, |x| k.dot(&x) - f.dot(&f.t().dot(&x)));
        let mut found = f.dot(&f.t());
        tree.add_symmetric(&h, &mut found);
        assert!(rel_error(found.view(), k.view()) < 1e-10);
    }

    #[test]
    fn ranks_of_a_planted_matrix() {
        let tree = BatchTree::new(Order::Longest, B, S);
        let ranks = tree.ranks(planted(&tree, 3).view(), &[1e-8, 1e9]);
        assert_eq!(ranks.len(), 4);
        for (l, [blocks, rows]) in ranks.iter().enumerate() {
            assert_eq!(blocks[..], [3, 0]);
            // A child's row crosses its own block and its ancestors', 3 each.
            assert_eq!(rows[..], [3 * (l + 1), 0], "level {l}");
        }
    }

    /// The counts of the plan's table, and a batch that is no power of two.
    #[test]
    fn products_at_the_full_batch() {
        assert_eq!(
            [4, 8, 16].map(|b| Order::Longest.products(b, 32, 16)),
            [256, 288, 320]
        );
        for order in Order::ALL {
            assert_eq!(order.products(100, 32, 16), 2 * 16 * 11 + 64);
        }
    }
}
