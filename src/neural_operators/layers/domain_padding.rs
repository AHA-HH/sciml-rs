//! `neuraloperator`'s `DomainPadding` (`layers/padding.py`) as functions the models share
//! (library CM2.3b1): the zeros added on both ends of each spatial axis, and what survives of the
//! layers' output once they are cropped after the layers' scaling.

use std::ops::Range;

use super::resample::scaled;

/// The zeros on each end of each axis of a `[B, C, spatial..]` tensor of extents `dims` (none on
/// the batch and channel axes): `round(f · s)` for the fraction `f` of each spatial axis.
///
/// # Panics
/// If `fractions` has fewer than `R − 2` entries.
pub(crate) fn domain_pads<const R: usize>(dims: [usize; R], fractions: &[f64]) -> [usize; R] {
    core::array::from_fn(|i| {
        if i < 2 {
            0
        } else {
            scaled(dims[i], fractions[i - 2])
        }
    })
}

/// The product of each spatial axis's factors over the layers' `scaling` (one `D`-vector per
/// layer): `D` entries, each 1 without layers.
pub(crate) fn total_scaling(scaling: &[Vec<f64>], d: usize) -> Vec<f64> {
    (0..d)
        .map(|a| scaling.iter().map(|f| f[a]).product())
        .collect()
}

/// What survives of a `[B, C, spatial..]` output of extents `extents` once the domain padding
/// `pads` ([`domain_pads`]) of the layers' input is cropped: `round(pad · factor)` from each end
/// of each spatial axis, `factor` its [`total_scaling`] (half to even, as main's unpad); the batch
/// and channel axes whole.
///
/// # Panics
/// If the crop leaves nothing of an axis.
pub(crate) fn crop_ranges<const R: usize>(
    extents: [usize; R],
    pads: [usize; R],
    factors: &[f64],
) -> [Range<usize>; R] {
    core::array::from_fn(|i| {
        if i < 2 {
            return 0..extents[i];
        }
        let lo = scaled(pads[i], factors[i - 2]);
        assert!(2 * lo < extents[i], "domain_padding crops all of axis {i}");
        lo..extents[i] - lo
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_round_half_to_even_and_skip_the_batch_and_channels() {
        assert_eq!(domain_pads([2, 3, 10, 5], &[0.25, 0.1]), [0, 0, 2, 0]);
    }

    #[test]
    fn total_scaling_multiplies_per_axis() {
        assert_eq!(
            total_scaling(&[vec![2.0, 0.5], vec![1.5, 2.0]], 2),
            [3.0, 1.0]
        );
        assert_eq!(total_scaling(&[], 2), [1.0, 1.0]);
    }

    #[test]
    fn crop_drops_the_scaled_pad_from_each_end() {
        assert_eq!(
            crop_ranges([2, 3, 14, 32], [0, 0, 2, 3], &[1.0, 2.0]),
            [0..2, 0..3, 2..12, 6..26]
        );
    }

    #[test]
    #[should_panic(expected = "domain_padding crops all of axis 2")]
    fn crop_of_everything_panics() {
        crop_ranges([1, 1, 4], [0, 0, 2], &[1.0]);
    }
}
