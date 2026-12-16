//! Multigrid patching (library CM1.7d): 2.0.0's `make_patches` and `MultigridPatching2D`
//! (`neuralop/training/patching.py`) and its `MGPatchingDataProcessor`
//! (`neuralop/data/transforms/data_processors.py`).
//!
//! An input `[B, H, W, C]` is cut into n × n patches (n = 2^levels), each grown by a
//! periodic margin, and stacked on the batch axis; each level L = 1..levels adds, as
//! channels, the input subsampled by 2^L and cut into windows of the same size centred on
//! the patches, so a patch sees ever coarser context. Stitching puts the patches back.
//!
//! Tensors are channels-last, as at the model boundary (CONVENTIONS §1); 2.0.0's are
//! channels-first. Every cut is one periodic `select`, which equals torch's circular `pad`
//! followed by `unfold` (2.0.0's two-step pad, when the pad exceeds the extent, is the same
//! periodic extension), so the outputs are 2.0.0's bit for bit
//! (`tests/parity_patching*.rs`).
//!
//! Departures from 2.0.0: no `use_distributed` (one device); the processor has no
//! normalisers (the crate normalises at load and decodes in the trainer, CONVENTIONS §10);
//! `levels = 0` is the identity, where 2.0.0's `unpatch` raises; each axis is unpadded by
//! its own padding, where 2.0.0's returns an empty tensor if one padding is 0 and the other
//! not; a level whose windows do not number n panics, where torch's `reshape(.., -1)`
//! raises, or folds the extra windows into the channels when the sizes divide; a margin wider
//! than the extent wraps periodically, where torch's circular `pad` raises.

use burn::prelude::Device;
use burn::tensor::{Int, Tensor, TensorData};

/// `count` windows of `size` points along `axis` of `x`, window i starting at
/// `i·step − offset`, the axis read periodically; the windows end to end replace the axis.
fn periodic_windows(
    x: Tensor<4>,
    axis: usize,
    count: usize,
    size: usize,
    step: usize,
    offset: i64,
) -> Tensor<4> {
    let len = x.dims()[axis] as i64;
    let idx: Vec<i64> = (0..count)
        .flat_map(|i| (0..size).map(move |k| ((i * step + k) as i64 - offset).rem_euclid(len)))
        .collect();
    let device: Device = x.device();
    let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [count * size]), &device);
    x.select(axis, idx)
}

/// `counts[0] × counts[1]` windows of `x` `[B, H, W, C]` (`periodic_windows` on H, then W)
/// stacked on the batch axis, batch-major as 2.0.0's: `[B · counts[0] · counts[1],
/// sizes[0], sizes[1], C]`.
fn cut(
    x: Tensor<4>,
    counts: [usize; 2],
    sizes: [usize; 2],
    steps: [usize; 2],
    offsets: [i64; 2],
) -> Tensor<4> {
    let [b, _, _, c] = x.dims();
    let x = periodic_windows(x, 1, counts[0], sizes[0], steps[0], offsets[0]);
    let x = periodic_windows(x, 2, counts[1], sizes[1], steps[1], offsets[1]);
    x.reshape([b, counts[0], sizes[0], counts[1], sizes[1], c])
        .permute([0, 1, 3, 2, 4, 5])
        .reshape([b * counts[0] * counts[1], sizes[0], sizes[1], c])
}

/// 2.0.0's `make_patches` in 2D: `x` `[B, H, W, C]` padded circularly by `p` points on
/// each side of H and W, cut into `n[0] × n[1]` equal patches, stacked on the batch axis:
/// `[B · n[0] · n[1], H / n[0] + 2 p[0], W / n[1] + 2 p[1], C]`, patch (b, i, j) at
/// `b · n[0] · n[1] + i · n[1] + j`.
///
/// # Panics
/// If H is not divisible by `n[0]` or W by `n[1]`, or an `n` is 0.
pub fn make_patches(x: Tensor<4>, n: [usize; 2], p: [usize; 2]) -> Tensor<4> {
    let [_, h, w, _] = x.dims();
    assert!(
        n[0] > 0 && n[1] > 0 && h % n[0] == 0 && w % n[1] == 0,
        "make_patches: {h} × {w} into {} × {} patches",
        n[0],
        n[1]
    );
    let patch = [h / n[0], w / n[1]];
    cut(
        x,
        n,
        [patch[0] + 2 * p[0], patch[1] + 2 * p[1]],
        patch,
        [p[0] as i64, p[1] as i64],
    )
}

/// 2.0.0's `MultigridPatching2D`: n × n patches, n = 2^`levels`, of a channels-last
/// `[B, H, W, C]` input, with `levels` subsampled context channels and a periodic margin of
/// `round(H · padding_fraction[0])` and `round(W · padding_fraction[1])` points (ties to
/// even, as Python's `round`). With `stitching` the model's output is stitched back to the
/// whole grid in training too; without, the target is patched instead, and both are stitched
/// only in evaluation. `levels = 0` is the identity.
#[derive(Clone, Debug)]
pub struct MultigridPatching2D {
    levels: u32,
    padding_fraction: [f64; 2],
    stitching: bool,
    /// The margin of the last [`patch`](Self::patch), in points on H and W; `None` before
    /// the first.
    padding: Option<[usize; 2]>,
}

impl MultigridPatching2D {
    /// A patcher; 2.0.0's defaults are `levels` 0, `padding_fraction` 0, `stitching` true.
    ///
    /// # Panics
    /// If 2^`levels` overflows a `usize`, or a padding fraction is negative or not finite.
    pub fn new(levels: u32, padding_fraction: [f64; 2], stitching: bool) -> Self {
        assert!(levels < usize::BITS, "MultigridPatching2D: levels {levels}");
        assert!(
            padding_fraction.iter().all(|f| f.is_finite() && *f >= 0.0),
            "MultigridPatching2D: padding fraction {padding_fraction:?}"
        );
        Self {
            levels,
            padding_fraction,
            stitching,
            padding: None,
        }
    }

    /// The number of patches along each axis, 2^levels.
    pub fn n_patches(&self) -> usize {
        1 << self.levels
    }

    /// Patches the input `x` `[B, H, W, C]` into `[B · n², H / n + 2 p_H, W / n + 2 p_W,
    /// C · (levels + 1)]` (the patch, then levels 1..levels); the target `y` `[B, H, W,
    /// C_y]` is returned whole with stitching and patched without (`[B · n², H / n, W / n,
    /// C_y]`). Records the margin for [`unpatch`](Self::unpatch).
    ///
    /// # Panics
    /// If H or W is not divisible by n (for `y` too, without stitching), or a level's
    /// windows do not number n (its stride `(H / n) / 2^L` is 0, or 1 with an odd overhang).
    pub fn patch(&mut self, x: Tensor<4>, y: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let n = self.n_patches();
        let y = if self.stitching {
            y
        } else {
            make_patches(y, [n, n], [0, 0])
        };
        (self.mg_patches(x), y)
    }

    /// 2.0.0's `_make_mg_patches`.
    fn mg_patches(&mut self, x: Tensor<4>) -> Tensor<4> {
        if self.levels == 0 {
            self.padding = Some([0, 0]);
            return x;
        }
        let n = self.n_patches();
        let [_, h, w, _] = x.dims();
        let extent = [h, w];
        let p = [0, 1]
            .map(|a| (extent[a] as f64 * self.padding_fraction[a]).round_ties_even() as usize);
        self.padding = Some(p);
        let mut channels = vec![make_patches(x.clone(), [n, n], p)];
        let patch = [h / n, w / n];
        let sizes = [patch[0] + 2 * p[0], patch[1] + 2 * p[1]];
        for level in 1..=self.levels {
            let sub = 1usize << level;
            let stride = patch.map(|s| s / sub);
            // x[:, ::sub, ::sub]: windows of one point every `sub`
            let x_sub = [1, 2].into_iter().fold(x.clone(), |t, axis| {
                let len = t.dims()[axis];
                periodic_windows(t, axis, len.div_ceil(sub), 1, sub, 0)
            });
            let sub_extent = [x_sub.dims()[1], x_sub.dims()[2]];
            let offsets = [0, 1].map(|a| {
                // math.ceil((s_patched + (n − 1) · stride − extent) / 2) + padding
                let over = (patch[a] + (n - 1) * stride[a]) as i64 - sub_extent[a] as i64;
                (over + 1).div_euclid(2) + p[a] as i64
            });
            for a in 0..2 {
                // torch's unfold over the padded extent
                let span = sub_extent[a] as i64 + 2 * offsets[a] - sizes[a] as i64;
                let windows = if stride[a] > 0 && span >= 0 {
                    span / stride[a] as i64 + 1
                } else {
                    0
                };
                assert!(
                    windows == n as i64,
                    "MultigridPatching2D: level {level} has stride {} and {windows} windows on axis {}, not {n}",
                    stride[a],
                    a + 1
                );
            }
            channels.push(cut(x_sub, [n, n], sizes, stride, offsets));
        }
        Tensor::cat(channels, 3)
    }

    /// Undoes [`patch`](Self::patch) on the model's output `out` `[B · n², H / n + 2 p_H,
    /// W / n + 2 p_W, C]`: the margin removed, then stitched to `[B, H, W, C]` with stitching
    /// or in `evaluation`; in `evaluation` without stitching the patched target `y` is
    /// stitched too. Returns `(out, y)`.
    ///
    /// # Panics
    /// If no [`patch`](Self::patch) came first, `out` is narrower than its margin, or its
    /// batch is not a multiple of n² where it is stitched.
    pub fn unpatch(
        &self,
        out: Tensor<4>,
        y: Tensor<4>,
        evaluation: bool,
    ) -> (Tensor<4>, Tensor<4>) {
        let padding = self
            .padding
            .expect("MultigridPatching2D: unpatch before patch");
        let mut out = out;
        for (axis, p) in [(1, padding[0]), (2, padding[1])] {
            if p > 0 {
                let len = out.dims()[axis];
                assert!(
                    len >= 2 * p,
                    "unpatch: extent {len} under a margin of 2 · {p}"
                );
                out = out.narrow(axis, p, len - 2 * p);
            }
        }
        if self.stitching || evaluation {
            out = self.stitch(out);
        }
        let y = if evaluation && !self.stitching {
            self.stitch(y)
        } else {
            y
        };
        (out, y)
    }

    /// Stitches n × n patches `[B · n², h, w, C]`, batch-major as [`make_patches`] stacks
    /// them, into `[B, n · h, n · w, C]`; the identity at `levels = 0`.
    ///
    /// # Panics
    /// If the batch is not a multiple of n².
    pub fn stitch(&self, x: Tensor<4>) -> Tensor<4> {
        let n = self.n_patches();
        if n == 1 {
            return x;
        }
        let [bn, h, w, c] = x.dims();
        assert_eq!(bn % (n * n), 0, "stitch: a batch of {bn} is not B · {n}²");
        x.reshape([bn / (n * n), n, n, h, w, c])
            .permute([0, 1, 3, 2, 4, 5])
            .reshape([bn / (n * n), n * h, n * w, c])
    }
}

/// 2.0.0's `MGPatchingDataProcessor` without normalisers or devices: the batch patched
/// before the model and the model's output unpatched after it, by a [`MultigridPatching2D`].
/// 2.0.0's `training` flag is the `evaluation` argument (its negation).
#[derive(Clone, Debug)]
pub struct MGPatchingDataProcessor {
    patcher: MultigridPatching2D,
}

impl MGPatchingDataProcessor {
    /// A processor patching with `levels`, `padding_fraction` and `stitching`
    /// ([`MultigridPatching2D::new`]).
    ///
    /// # Panics
    /// As [`MultigridPatching2D::new`].
    pub fn new(levels: u32, padding_fraction: [f64; 2], stitching: bool) -> Self {
        Self {
            patcher: MultigridPatching2D::new(levels, padding_fraction, stitching),
        }
    }

    /// The input `x` and target `y`, both `[B, H, W, C]`, patched for the model
    /// ([`MultigridPatching2D::patch`]).
    ///
    /// # Panics
    /// As [`MultigridPatching2D::patch`].
    pub fn preprocess(&mut self, x: Tensor<4>, y: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        self.patcher.patch(x, y)
    }

    /// The model's output `out` and the patched target `y` unpatched
    /// ([`MultigridPatching2D::unpatch`]).
    ///
    /// # Panics
    /// As [`MultigridPatching2D::unpatch`].
    pub fn postprocess(
        &self,
        out: Tensor<4>,
        y: Tensor<4>,
        evaluation: bool,
    ) -> (Tensor<4>, Tensor<4>) {
        self.patcher.unpatch(out, y, evaluation)
    }

    /// `model` on the patched `x`, the output and `y` unpatched: 2.0.0's `forward`.
    ///
    /// # Panics
    /// As [`preprocess`](Self::preprocess) and [`postprocess`](Self::postprocess).
    pub fn forward(
        &mut self,
        x: Tensor<4>,
        y: Tensor<4>,
        evaluation: bool,
        model: impl FnOnce(Tensor<4>) -> Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        let (x, y) = self.preprocess(x, y);
        self.postprocess(model(x), y, evaluation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    fn draw(shape: [usize; 4]) -> Tensor<4> {
        Tensor::random(shape, Distribution::Normal(0.0, 1.0), &Device::default())
    }

    fn assert_same(a: Tensor<4>, b: Tensor<4>) {
        assert_eq!(a.dims(), b.dims());
        a.into_data().assert_eq(&b.into_data(), true);
    }

    /// Patching then stitching gives the target back, bit for bit (no margin, no stitching
    /// in training, so `y` takes `make_patches` and `stitch`).
    #[test]
    fn stitch_inverts_make_patches() {
        let y = draw([2, 32, 40, 3]);
        let mut patcher = MultigridPatching2D::new(2, [0.0, 0.0], false);
        let (_, patched) = patcher.patch(draw([2, 32, 40, 1]), y.clone());
        assert_eq!(patched.dims(), [32, 8, 10, 3]);
        let (_, back) = patcher.unpatch(draw([32, 8, 10, 1]), patched, true);
        assert_same(back, y);
    }

    /// 2.0.0's `levels = 0` patches nothing; here `unpatch` is the identity too.
    #[test]
    fn levels_zero_is_the_identity() {
        let (x, y) = (draw([2, 8, 8, 2]), draw([2, 8, 8, 1]));
        let mut patcher = MultigridPatching2D::new(0, [0.25, 0.25], false);
        let (px, py) = patcher.patch(x.clone(), y.clone());
        assert_same(px.clone(), x.clone());
        let (out, yy) = patcher.unpatch(px, py, true);
        assert_same(out, x);
        assert_same(yy, y);
    }

    /// The margin of one axis only is removed on that axis (2.0.0 returns an empty tensor).
    #[test]
    fn one_axis_margin_unpads_that_axis() {
        let x = draw([1, 16, 16, 1]);
        let mut patcher = MultigridPatching2D::new(1, [0.25, 0.0], true);
        let (px, y) = patcher.patch(x.clone(), x.clone());
        assert_eq!(px.dims(), [4, 16, 8, 2]);
        let (out, _) = patcher.unpatch(px.narrow(3, 0, 1), y, false);
        assert_same(out, x);
    }

    /// Python's `round` takes ties to even: 40 · 0.0625 = 2.5 gives a margin of 2, not 3.
    #[test]
    fn margin_rounds_ties_to_even() {
        let x = draw([1, 32, 40, 1]);
        let (px, _) = MultigridPatching2D::new(1, [0.0625, 0.0625], true).patch(x.clone(), x);
        assert_eq!(px.dims(), [4, 16 + 2 * 2, 20 + 2 * 2, 2]);
    }

    /// 2.0.0 raises here too (`padding_height` unset); no margin is guessed.
    #[test]
    #[should_panic(expected = "unpatch before patch")]
    fn unpatch_before_patch_panics() {
        let x = draw([1, 8, 8, 1]);
        MultigridPatching2D::new(1, [0.0, 0.0], true).unpatch(x.clone(), x, true);
    }

    #[test]
    #[should_panic(expected = "make_patches")]
    fn indivisible_extent_panics() {
        make_patches(draw([1, 30, 32, 1]), [4, 4], [0, 0]);
    }

    /// (16 / 4) / 4 = 1 is the level-2 stride, and the overhang 4 + 3 − 4 is odd: torch's
    /// unfold gives 5 windows, not 4.
    #[test]
    #[should_panic(expected = "windows")]
    fn a_fifth_window_panics() {
        let x = draw([1, 16, 16, 1]);
        MultigridPatching2D::new(2, [0.0, 0.0], true).patch(x.clone(), x);
    }

    #[test]
    fn forward_is_preprocess_model_postprocess() {
        let (x, y) = (draw([2, 32, 40, 1]), draw([2, 32, 40, 1]));
        let model = |t: Tensor<4>| t.clone() * t.narrow(3, 1, 1).exp();
        for (stitching, evaluation) in [(true, false), (false, false), (false, true)] {
            let mut by_hand = MGPatchingDataProcessor::new(2, [0.2, 0.2], stitching);
            let (px, py) = by_hand.preprocess(x.clone(), y.clone());
            let (out, yy) = by_hand.postprocess(model(px), py, evaluation);
            let mut processor = MGPatchingDataProcessor::new(2, [0.2, 0.2], stitching);
            let (fout, fy) = processor.forward(x.clone(), y.clone(), evaluation, model);
            assert_same(fout, out);
            assert_same(fy, yy);
        }
    }
}
