//! The cluster tree of a tensor grid by bisection.

use ndarray::{Array1, Array2, ArrayView2, Axis, Slice};
use std::ops::Range;

/// A balanced binary cluster tree of the points of a tensor grid, of uniform depth.
///
/// Points are numbered in the grid's row-major order: on an a × b grid, point (i, j) is
/// i·b + j (CONVENTIONS §12's 'ij' storage). Every level bisects every cluster along the
/// same axis, the one whose smallest extent over the level's clusters is largest (ties to
/// the lowest axis), the first half the floor; so a square grid alternates x, y, … The tree
/// orders the points so that every cluster is a contiguous range of tree positions: node i
/// of level ℓ (level 0 the root) has children 2i and 2i + 1 at level ℓ + 1, and the leaves
/// are level [`levels`](Self::levels).
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterTree {
    /// The grid's extents.
    shape: Vec<usize>,
    /// Tree position → grid index, `[len]`.
    perm: Vec<usize>,
    /// Grid index → tree position, `[len]`.
    inverse: Vec<usize>,
    /// The 2^L + 1 leaf boundaries in tree positions (uniform depth: a cluster of level ℓ
    /// spans 2^(L − ℓ) consecutive leaves).
    leaf_bounds: Vec<usize>,
}

/// A box of the grid, a half-open range per axis.
type GridBox = Vec<Range<usize>>;

impl ClusterTree {
    /// The tree of a grid of extents `shape`, with the fewest levels for which every leaf
    /// has at most `leaf_size` points.
    ///
    /// # Panics
    /// If `shape` is empty or has a zero extent, `leaf_size` is 0, or the grid cannot be
    /// bisected that far (a split needed where some cluster has extent 1 along every axis).
    pub fn new(shape: &[usize], leaf_size: usize) -> Self {
        assert!(
            !shape.is_empty() && shape.iter().all(|&e| e > 0),
            "ClusterTree::new: needs a non-empty grid, got {shape:?}"
        );
        assert!(
            leaf_size > 0,
            "ClusterTree::new: leaf_size must be positive"
        );
        let size = |b: &GridBox| b.iter().map(|r| r.len()).product::<usize>();
        let mut boxes: Vec<GridBox> = vec![shape.iter().map(|&e| 0..e).collect()];
        while boxes.iter().map(size).max().expect("non-empty") > leaf_size {
            let min_extent = |a: usize| boxes.iter().map(|b| b[a].len()).min().expect("boxes");
            // max_by_key keeps the last maximum: scan the axes in reverse for the lowest.
            let axis = (0..shape.len())
                .rev()
                .max_by_key(|&a| min_extent(a))
                .expect("rank ≥ 1");
            assert!(
                min_extent(axis) >= 2,
                "ClusterTree::new: cannot bisect {shape:?} to leaves of {leaf_size} points"
            );
            boxes = boxes
                .iter()
                .flat_map(|b| {
                    let mid = b[axis].start + b[axis].len() / 2;
                    let (mut lo, mut hi) = (b.clone(), b.clone());
                    lo[axis].end = mid;
                    hi[axis].start = mid;
                    [lo, hi]
                })
                .collect();
        }
        let grid = Array1::from_iter(0..shape.iter().product())
            .into_shape_with_order(shape)
            .expect("the grid's points");
        let perm: Vec<usize> = boxes
            .iter()
            .flat_map(|b| {
                grid.slice_each_axis(|ax| Slice::from(b[ax.axis.index()].clone()))
                    .into_iter()
                    .copied()
            })
            .collect();
        let leaf_bounds = std::iter::once(0)
            .chain(boxes.iter().scan(0, |acc, b| {
                *acc += size(b);
                Some(*acc)
            }))
            .collect();
        let mut inverse = vec![0; perm.len()];
        for (p, &g) in perm.iter().enumerate() {
            inverse[g] = p;
        }
        Self {
            shape: shape.to_vec(),
            perm,
            inverse,
            leaf_bounds,
        }
    }

    /// The grid's extents.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of points.
    pub fn len(&self) -> usize {
        self.perm.len()
    }

    /// Always false: a grid has at least one point.
    pub fn is_empty(&self) -> bool {
        self.perm.is_empty()
    }

    /// The depth L: the root is level 0, the 2^L leaves level L.
    pub fn levels(&self) -> usize {
        (self.leaf_bounds.len() - 1).trailing_zeros() as usize
    }

    /// Tree position → grid index (row-major), `[len]`.
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Grid index → tree position, `[len]`: the inverse of [`perm`](Self::perm).
    pub fn inverse_perm(&self) -> &[usize] {
        &self.inverse
    }

    /// The rows of `x: [len, c]` (grid order) in tree order, `[len, c]`.
    ///
    /// # Panics
    /// If `x` has not `len` rows.
    pub fn to_tree(&self, x: ArrayView2<f64>) -> Array2<f64> {
        assert_eq!(
            x.nrows(),
            self.len(),
            "ClusterTree::to_tree: x must have len rows"
        );
        x.select(Axis(0), &self.perm)
    }

    /// The rows of `x: [len, c]` (tree order) in grid order, `[len, c]`: the inverse of
    /// [`to_tree`](Self::to_tree).
    ///
    /// # Panics
    /// If `x` has not `len` rows.
    pub fn to_grid(&self, x: ArrayView2<f64>) -> Array2<f64> {
        assert_eq!(
            x.nrows(),
            self.len(),
            "ClusterTree::to_grid: x must have len rows"
        );
        x.select(Axis(0), &self.inverse)
    }

    /// The tree positions of node `i` of level `level`.
    ///
    /// # Panics
    /// If `level` > L or `i` ≥ 2^level.
    pub fn cluster(&self, level: usize, i: usize) -> Range<usize> {
        let levels = self.levels();
        assert!(
            level <= levels && i < 1 << level,
            "ClusterTree::cluster: no node {i} at level {level} of {levels}"
        );
        let span = levels - level;
        self.leaf_bounds[i << span]..self.leaf_bounds[(i + 1) << span]
    }

    /// The tree positions of the two children of node `i` of level `level`.
    ///
    /// # Panics
    /// If `level` ≥ L or `i` ≥ 2^level.
    pub fn children(&self, level: usize, i: usize) -> (Range<usize>, Range<usize>) {
        (
            self.cluster(level + 1, 2 * i),
            self.cluster(level + 1, 2 * i + 1),
        )
    }

    /// The tree positions of every leaf, in tree order.
    pub fn leaves(&self) -> impl Iterator<Item = Range<usize>> {
        self.leaf_bounds.windows(2).map(|w| w[0]..w[1])
    }

    /// The [`children`](Self::children) of every node of level `level`, in tree order.
    ///
    /// # Panics
    /// When iterated, if `level` ≥ L.
    pub fn nodes(&self, level: usize) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
        (0..1 << level).map(move |i| self.children(level, i))
    }

    /// The number of points of the largest leaf.
    pub fn max_leaf_size(&self) -> usize {
        self.leaves().map(|r| r.len()).max().expect("≥ 1 leaf")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every cluster is the disjoint union of its children, and `perm` a permutation.
    fn check_structure(t: &ClusterTree) {
        let mut seen = t.perm().to_vec();
        seen.sort_unstable();
        assert_eq!(seen, (0..t.len()).collect::<Vec<_>>());
        assert_eq!(t.cluster(0, 0), 0..t.len());
        for l in 0..t.levels() {
            for i in 0..1 << l {
                let (c, a, b) = (
                    t.cluster(l, i),
                    t.cluster(l + 1, 2 * i),
                    t.cluster(l + 1, 2 * i + 1),
                );
                assert!(!a.is_empty() && !b.is_empty());
                assert_eq!((a.start, a.end, b.end), (c.start, b.start, c.end));
            }
        }
    }

    #[test]
    fn square_grid_alternates_into_square_leaves() {
        let t = ClusterTree::new(&[64, 64], 64);
        check_structure(&t);
        assert_eq!(t.levels(), 6);
        for i in 0..64 {
            let leaf = &t.perm()[t.cluster(6, i)];
            assert_eq!(leaf.len(), 64);
            // An 8 × 8 box: rows and columns each span 8 consecutive values.
            let (rows, cols): (Vec<_>, Vec<_>) = leaf.iter().map(|g| (g / 64, g % 64)).unzip();
            for v in [rows, cols] {
                let (lo, hi) = (v.iter().min().unwrap(), v.iter().max().unwrap());
                assert_eq!(hi - lo, 7);
            }
        }
        // The first split is along x (rows): the first half is rows 0..32.
        assert!(t.perm()[t.cluster(1, 0)].iter().all(|g| g / 64 < 32));
        // The second along y.
        assert!(
            t.perm()[t.cluster(2, 0)]
                .iter()
                .all(|g| g / 64 < 32 && g % 64 < 32)
        );
    }

    #[test]
    fn odd_grid_has_uniform_depth_and_small_leaves() {
        let t = ClusterTree::new(&[127, 127], 64);
        check_structure(&t);
        assert_eq!(t.levels(), 8);
        assert!(t.max_leaf_size() <= 64);
        assert_eq!(t.max_leaf_size(), 64);
    }

    #[test]
    fn one_dimensional_grid() {
        let t = ClusterTree::new(&[10], 3);
        check_structure(&t);
        assert_eq!(t.levels(), 2);
        assert_eq!(t.perm(), (0..10).collect::<Vec<_>>());
        assert_eq!(t.cluster(2, 3), 7..10);
        let inv = t.inverse_perm();
        assert!(t.perm().iter().enumerate().all(|(p, &g)| inv[g] == p));
    }

    #[test]
    fn single_leaf() {
        let t = ClusterTree::new(&[4, 4], 16);
        assert_eq!((t.levels(), t.max_leaf_size()), (0, 16));
    }

    #[test]
    #[should_panic(expected = "cannot bisect")]
    fn refuses_a_split_into_an_empty_cluster() {
        ClusterTree::new(&[3], 1);
    }
}
