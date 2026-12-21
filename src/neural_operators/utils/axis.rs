//! Maps along one axis of a tensor: a host matrix uploaded for a contraction, and the
//! contraction (`FourierContinuation::extend`, `MatrixDiff`; library CM2.4b; `resample_separable`,
//! CM2.2f).

use burn::{Tensor, prelude::Device, tensor::TensorData};
use ndarray::Array2;

/// `m`'s transpose `[cols, rows]` on `device`, for [`contract_axis`].
pub(crate) fn upload_transposed(m: &Array2<f64>, device: &Device) -> Tensor<2> {
    let (rows, cols) = m.dim();
    Tensor::from_data(
        TensorData::new(m.t().iter().copied().collect(), [cols, rows]),
        device,
    )
}

/// `u` with axis `dim` (n points) mapped by the matrix M whose transpose is `m_t` (`[n, m]`):
/// `out[.., i, ..] = Σⱼ M[i, j] u[.., j, ..]`, the axis then of m points. A contraction over
/// the last axis after moving `dim` there, and back.
pub(crate) fn contract_axis<const R: usize>(
    u: Tensor<R>,
    dim: usize,
    m_t: &Tensor<2>,
) -> Tensor<R> {
    let [n, m] = m_t.dims();
    let moved = u.swap_dims(dim, R - 1);
    let mut shape = moved.dims();
    shape[R - 1] = m;
    let rows: Tensor<2> = moved.reshape([-1, n as i32]);
    rows.matmul(m_t.clone())
        .reshape(shape)
        .swap_dims(dim, R - 1)
}
