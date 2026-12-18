//! The layout permutes between the models' channels-last interface and their channels-first
//! layers (CONVENTIONS §1; shared by the FNO, the UNO and the LocalNO since library CM2.3b1).

use burn::Tensor;

/// `[B, s.., C] -> [B, C, s..]` (CONVENTIONS §1).
pub(crate) fn to_channels_first<const R: usize>(x: Tensor<R>) -> Tensor<R> {
    x.permute(core::array::from_fn::<usize, R, _>(|i| match i {
        0 => 0,
        1 => R - 1,
        i => i - 1,
    }))
}

/// `[B, C, s..] -> [B, s.., C]` (CONVENTIONS §1), the inverse of [`to_channels_first`].
pub(crate) fn to_channels_last<const R: usize>(x: Tensor<R>) -> Tensor<R> {
    x.permute(core::array::from_fn::<usize, R, _>(|i| match i {
        0 => 0,
        i if i == R - 1 => 1,
        i => i + 1,
    }))
}
