//! `neuraloperator`'s `DomainPadding` (`layers/padding.py`) as two functions the models share
//! (library CM2.3b1): the zeros added on both ends of each spatial axis, and what survives of an
//! axis once they are cropped after the layers' scaling.

use std::ops::Range;

use super::resample::scaled;

/// The zeros on each end of each axis of a `[B, C, spatial..]` tensor of extents `dims` (none on
/// the first two): `round(f · s)` for the fraction `f` of a spatial axis, `fractions` giving one
/// per spatial axis (a missing one is 0).
pub(crate) fn domain_pads<const R: usize>(dims: [usize; R], fractions: &[f64]) -> [usize; R] {
    core::array::from_fn(|i| {
        if i < 2 {
            return 0;
        }
        scaled(dims[i], fractions.get(i - 2).copied().unwrap_or(0.0))
    })
}

/// What survives of an axis padded by `pad` on each end, once the layers took it to `extent`
/// with the product `factor` of their scaling: `round(pad · factor)` dropped from each end (half
/// to even, as main's unpad).
///
/// # Panics
/// If the crop leaves nothing.
pub(crate) fn kept(pad: usize, factor: f64, extent: usize) -> Range<usize> {
    let lo = scaled(pad, factor);
    assert!(2 * lo < extent, "domain_padding crops all of an axis");
    lo..extent - lo
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_round_half_to_even_and_skip_the_batch_and_channels() {
        assert_eq!(domain_pads([2, 3, 10, 5], &[0.25, 0.1]), [0, 0, 2, 0]);
        assert_eq!(domain_pads([2, 3, 10, 6], &[0.25]), [0, 0, 2, 0]);
    }

    #[test]
    fn kept_drops_the_scaled_pad_from_each_end() {
        assert_eq!(kept(2, 1.0, 14), 2..12);
        assert_eq!(kept(3, 2.0, 32), 6..26);
    }
}
