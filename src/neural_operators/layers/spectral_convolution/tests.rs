//! The spectral layer's tests: corners, the PyTorch and NumPy references, gradients, the mode
//! limits, `with_modes` and separable weights (the FFTs' own are in `utils/fft.rs`).

use super::*;
use crate::neural_operators::training::mixed_precision::half_forward_model;
use burn::tensor::Distribution;

#[test]
fn with_bc_prepends_and_panics_on_wrong_rank() {
    assert_eq!(with_bc::<usize, 4>(1, 2, &[3, 4]), [1, 2, 3, 4]);
    let bad = std::panic::catch_unwind(|| with_bc::<usize, 4>(1, 2, &[3]));
    assert!(bad.is_err());
}

#[test]
fn corner_ranges_2d_matches_manual_indices() {
    let modes = vec![4, 3];
    let full_dims = vec![16, 9];

    // Last axis is always the low block — rfft leaves it non-negative only.
    assert_eq!(
        SpectralConv::<4>::corner_ranges(0, &modes, &full_dims),
        vec![0..4, 0..3],
    );
    assert_eq!(
        SpectralConv::<4>::corner_ranges(1, &modes, &full_dims),
        vec![12..16, 0..3],
    );
}

#[test]
fn corner_ranges_3d_covers_all_four_combinations() {
    let modes = vec![4, 3, 2];
    let full_dims = vec![16, 12, 5];
    let expected = [
        vec![0..4, 0..3, 0..2],
        vec![12..16, 0..3, 0..2],
        vec![0..4, 9..12, 0..2],
        vec![12..16, 9..12, 0..2],
    ];
    for (corner, expected) in expected.iter().enumerate() {
        assert_eq!(
            &SpectralConv::<5>::corner_ranges(corner, &modes, &full_dims),
            expected,
            "corner {corner} mismatch",
        );
    }
}

#[test]
fn complex_multiplication_matches_python_einsum() {
    let device = Device::default();

    let x_re = Tensor::<3>::from_data([[[1.0f32, 2.0], [3.0, 4.0]]], &device);
    let x_im = Tensor::<3>::from_data([[[0.5f32, 1.5], [2.5, 3.5]]], &device);
    let w_re = Tensor::<3>::from_data(
        [[[1.0f32, 0.5], [0.5, 1.0]], [[0.5, 1.5], [1.5, 0.5]]],
        &device,
    );
    let w_im = Tensor::<3>::from_data(
        [[[0.1f32, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]],
        &device,
    );

    let (out_re, out_im) = SpectralConv::<3>::complex_multiplication(x_re, x_im, w_re, w_im);

    let re_vec = out_re.into_data().try_to_vec::<f32>().unwrap();
    let im_vec = out_im.into_data().try_to_vec::<f32>().unwrap();

    let expected_re = [1.2f32, 4.6, 3.1, 0.6];
    let expected_im = [3.35f32, 8.8, 6.4, 7.25];

    for (i, (r, e)) in re_vec.iter().zip(expected_re.iter()).enumerate() {
        assert!((r - e).abs() < 1e-4, "re[{i}]: got {r}, expected {e}");
    }
    for (i, (r, e)) in im_vec.iter().zip(expected_im.iter()).enumerate() {
        assert!((r - e).abs() < 1e-4, "im[{i}]: got {r}, expected {e}");
    }
}

#[test]
fn forward_2d_matches_pytorch_reference() {
    let device = Device::default();
    let modes = vec![1, 1];

    // corner 0 = low-H (Python's weights1), corner 1 = high-H (weights2).
    let mut conv = SpectralConv::<4>::new(&device, 1, 1, &modes);
    conv.weights_re[0] = Param::from_tensor(Tensor::<4>::from_data([[[[0.1]]]], &device));
    conv.weights_im[0] = Param::from_tensor(Tensor::<4>::from_data([[[[0.2]]]], &device));
    conv.weights_re[1] = Param::from_tensor(Tensor::<4>::from_data([[[[0.3]]]], &device));
    conv.weights_im[1] = Param::from_tensor(Tensor::<4>::from_data([[[[0.4]]]], &device));

    let x = Tensor::<4>::from_data(
        [[[
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]]],
        &device,
    );

    let out_vals = conv.forward(x).into_data().try_to_vec::<f32>().unwrap();

    // Pinned against SpectralConv2d.forward, weights1 = 0.1+0.2i, weights2 = 0.3+0.4i.
    let expected = [
        1.05, 1.05, 1.05, 1.05, -0.55, -0.55, -0.55, -0.55, 0.65, 0.65, 0.65, 0.65, 2.25, 2.25,
        2.25, 2.25,
    ];

    for (i, (a, e)) in out_vals.iter().zip(expected.iter()).enumerate() {
        assert!((a - e).abs() < 1e-4, "mismatch at index {i}: {a} vs {e}");
    }
}

#[test]
fn forward_3d_matches_numpy_reference() {
    let device = Device::default();
    let modes = vec![1, 1, 1];

    // corner 0 = (low H1, low H2), 1 = (high H1, low H2),
    // 2 = (low H1, high H2), 3 = (high, high).
    let mut conv = SpectralConv::<5>::new(&device, 1, 1, &modes);
    let pairs = [(0.1, 0.2), (0.3, 0.4), (0.5, 0.6), (0.7, 0.8)];
    for (i, (re, im)) in pairs.iter().enumerate() {
        conv.weights_re[i] = Param::from_tensor(Tensor::<5>::from_data([[[[[*re]]]]], &device));
        conv.weights_im[i] = Param::from_tensor(Tensor::<5>::from_data([[[[[*im]]]]], &device));
    }

    let x = Tensor::<5>::from_data(
        [[[
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0, 12.0],
                [13.0, 14.0, 15.0, 16.0],
            ],
            [
                [17.0, 18.0, 19.0, 20.0],
                [21.0, 22.0, 23.0, 24.0],
                [25.0, 26.0, 27.0, 28.0],
                [29.0, 30.0, 31.0, 32.0],
            ],
            [
                [33.0, 34.0, 35.0, 36.0],
                [37.0, 38.0, 39.0, 40.0],
                [41.0, 42.0, 43.0, 44.0],
                [45.0, 46.0, 47.0, 48.0],
            ],
            [
                [49.0, 50.0, 51.0, 52.0],
                [53.0, 54.0, 55.0, 56.0],
                [57.0, 58.0, 59.0, 60.0],
                [61.0, 62.0, 63.0, 64.0],
            ],
        ]]],
        &device,
    );

    let out_vals = conv.forward(x).into_data().try_to_vec::<f32>().unwrap();

    let expected = [
        4.25, 4.25, 4.25, 4.25, 1.85, 1.85, 1.85, 1.85, 3.85, 3.85, 3.85, 3.85, 6.25, 6.25, 6.25,
        6.25, -2.15, -2.15, -2.15, -2.15, -4.55, -4.55, -4.55, -4.55, -2.55, -2.55, -2.55, -2.55,
        -0.15, -0.15, -0.15, -0.15, 2.65, 2.65, 2.65, 2.65, 0.25, 0.25, 0.25, 0.25, 2.25, 2.25,
        2.25, 2.25, 4.65, 4.65, 4.65, 4.65, 9.05, 9.05, 9.05, 9.05, 6.65, 6.65, 6.65, 6.65, 8.65,
        8.65, 8.65, 8.65, 11.05, 11.05, 11.05, 11.05,
    ];

    for (i, (a, e)) in out_vals.iter().zip(expected.iter()).enumerate() {
        assert!((a - e).abs() < 1e-4, "mismatch at index {i}: {a} vs {e}");
    }
}

fn gradient_flow_check<const R: usize>(modes: Vec<usize>, x_shape: [usize; R]) {
    let device = Device::default().autodiff();
    let channels = x_shape[1];

    let conv = SpectralConv::<R>::new(&device, channels, channels, &modes);
    let x = Tensor::<R>::random(x_shape, Distribution::Normal(0.0, 1.0), &device).require_grad();

    let out = conv.forward(x.clone());
    let grads = out.powf_scalar(2.0).sum().backward();

    assert!(
        x.grad(&grads).is_some(),
        "gradients did not flow through SpectralConv<{R}>"
    );

    for (idx, w) in conv.weights_re.iter().enumerate() {
        let g = w
            .grad(&grads)
            .unwrap_or_else(|| panic!("weights_re[{idx}] got no gradient"));
        let sum: f32 = g.abs().sum().into_scalar();
        assert!(sum > 1e-9, "weights_re[{idx}] gradient is effectively zero");
    }
    for (idx, w) in conv.weights_im.iter().enumerate() {
        let g = w
            .grad(&grads)
            .unwrap_or_else(|| panic!("weights_im[{idx}] got no gradient"));
        let sum: f32 = g.abs().sum().into_scalar();
        assert!(sum > 1e-9, "weights_im[{idx}] gradient is effectively zero");
    }
}

#[test]
fn gradients_flow_1d() {
    gradient_flow_check::<3>(vec![4], [2, 4, 16]);
}

#[test]
fn gradients_flow_2d() {
    gradient_flow_check::<4>(vec![2, 2], [1, 1, 4, 4]);
}

#[test]
fn gradients_flow_3d() {
    gradient_flow_check::<5>(vec![2, 2, 2], [1, 1, 4, 4, 4]);
}

// --- regression: modes must fit the grid (merge `04ec800`) ---

fn modes_fit(modes: &[usize], spatial: &[usize]) -> bool {
    std::panic::catch_unwind(|| SpectralConv::<4>::check_modes_fit(modes, spatial)).is_ok()
}

#[test]
fn check_modes_fit_limits_odd_and_even() {
    // Non-last axis: m <= n/2, so the low and high blocks are disjoint.
    assert!(modes_fit(&[4, 1], &[8, 8]));
    assert!(!modes_fit(&[5, 1], &[8, 8]));
    assert!(modes_fit(&[3, 1], &[7, 8]));
    assert!(!modes_fit(&[4, 1], &[7, 8]));
    // Last axis: m <= n/2 + 1 rfft bins.
    assert!(modes_fit(&[1, 5], &[8, 8]));
    assert!(!modes_fit(&[1, 6], &[8, 8]));
    assert!(modes_fit(&[1, 4], &[8, 7]));
    assert!(!modes_fit(&[1, 5], &[8, 7]));
}

fn forward_with_modes<const R: usize>(modes: Vec<usize>, x_shape: [usize; R]) -> Tensor<R> {
    let device = Device::default();
    let conv = SpectralConv::<R>::new(&device, 1, 1, &modes);
    conv.forward(Tensor::<R>::random(
        x_shape,
        Distribution::Normal(0.0, 1.0),
        &device,
    ))
}

#[test]
#[should_panic(expected = "modes[0] = 5 exceeds 4 for spatial extent 8")]
fn forward_rejects_overlapping_modes() {
    // Previously ran silently: low 0..5 and high 3..8 overlap on rows 3..5.
    let _ = forward_with_modes::<4>(vec![5, 2], [1, 1, 8, 8]);
}

#[test]
#[should_panic(expected = "modes[1] = 6 exceeds 5 for spatial extent 8")]
fn forward_rejects_modes_beyond_rfft_bins() {
    // Previously an opaque out-of-range slice panic inside Burn.
    let _ = forward_with_modes::<4>(vec![2, 6], [1, 1, 8, 8]);
}

#[test]
#[should_panic(expected = "modes[0] = 5 exceeds 2 for spatial extent 4")]
fn forward_rejects_modes_larger_than_axis() {
    // Previously `n - m` underflowed usize in corner_ranges.
    let _ = forward_with_modes::<4>(vec![5, 2], [1, 1, 4, 8]);
}

/// With I = O = 1, unit weights on every corner and modes at the limit on
/// every axis, each frequency bin is kept exactly once, so the layer is
/// the identity. Requires an even extent on non-last axes (an odd extent
/// drops the middle frequency).
fn identity_at_mode_limit<const R: usize>(modes: Vec<usize>, x_shape: [usize; R]) {
    let device = Device::default();
    let mut conv = SpectralConv::<R>::new(&device, 1, 1, &modes);
    let mut w_shape = [1usize; R];
    w_shape[2..].copy_from_slice(&modes);
    for c in 0..conv.weights_re.len() {
        conv.weights_re[c] = Param::from_tensor(Tensor::<R>::ones(w_shape, &device));
        conv.weights_im[c] = Param::from_tensor(Tensor::<R>::zeros(w_shape, &device));
    }

    let x = Tensor::<R>::random(x_shape, Distribution::Normal(0.0, 1.0), &device);
    let out = conv.forward(x.clone());
    assert_eq!(out.dims(), x_shape);

    let x_vec = x.into_data().try_to_vec::<f32>().unwrap();
    let out_vec = out.into_data().try_to_vec::<f32>().unwrap();
    for (i, (a, e)) in out_vec.iter().zip(&x_vec).enumerate() {
        assert!((a - e).abs() < 1e-4, "mismatch at index {i}: {a} vs {e}");
    }
}

#[test]
fn forward_at_mode_limit_is_identity_1d_even() {
    identity_at_mode_limit::<3>(vec![9], [1, 1, 16]);
}

#[test]
fn forward_at_mode_limit_is_identity_2d_odd_last_axis() {
    identity_at_mode_limit::<4>(vec![4, 4], [1, 1, 8, 7]);
}

// --- regression: output must carry out_channels, not in_channels ---

#[test]
fn forward_shape_with_asymmetric_channels() {
    let device = Device::default();
    let (in_channels, out_channels) = (2, 3);
    let modes = vec![2, 2, 2];
    let (batch, h1, h2, m) = (1, 8, 8, 8);

    let conv = SpectralConv::<5>::new(&device, in_channels, out_channels, &modes);
    let x = Tensor::<5>::random(
        [batch, in_channels, h1, h2, m],
        Distribution::Uniform(0.0, 1.0),
        &device,
    );

    assert_eq!(
        conv.forward(x).dims(),
        [batch, out_channels, h1, h2, m],
        "output shape should carry out_channels — regression test for the zeros-shape bug"
    );
}

// --- weight initialisation (issue #8) ---
//
// The distribution and bit-for-bit parity tests live in
// `tests/spectral_init.rs`: they reseed Flex's process-wide RNG, so they
// need their own test binary.

/// `forward_to` at the input's extents is `forward`, bit for bit; elsewhere its output has
/// the requested extents.
#[test]
fn forward_to_at_the_input_size_is_forward() {
    let device = Device::default();
    let conv = SpectralConv::<4>::new(&device, 2, 3, &[3, 2]);
    let x = Tensor::<4>::random([2, 2, 8, 6], Distribution::Default, &device);
    assert_eq!(
        bits(conv.forward_to(x.clone(), &[8, 6])),
        bits(conv.forward(x.clone()))
    );
    assert_eq!(conv.forward_to(x, &[11, 5]).dims(), [2, 3, 11, 5]);
}

#[test]
fn init_default_is_li_uniform() {
    assert_eq!(SpectralInit::default(), SpectralInit::LiUniform);
}

// --- truncation below the stored modes and separable weights (library CM1.2) ---

fn bits<const R: usize>(t: Tensor<R>) -> Vec<u32> {
    let v = t.into_data().try_to_vec::<f32>().unwrap();
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn with_modes_matches_layer_built_at_smaller_modes() {
    let device = Device::default();
    let (stored, active) = ([4, 3], [2, 2]);
    let conv = SpectralConv::<4>::new(&device, 2, 3, &stored);
    // The smaller layer holds each corner's retained block of the stored weights.
    let mut small = SpectralConv::<4>::new(&device, 2, 3, &active);
    for c in 0..conv.weights_re.len() {
        let ranges: [Range<usize>; 4] = with_bc(
            0..2,
            0..3,
            &SpectralConv::<4>::corner_ranges(c, &active, &stored),
        );
        small.weights_re[c] = Param::from_tensor(conv.weights_re[c].val().slice(ranges.clone()));
        small.weights_im[c] = Param::from_tensor(conv.weights_im[c].val().slice(ranges));
    }
    let x = Tensor::<4>::random([2, 2, 12, 9], Distribution::Normal(0.0, 1.0), &device);
    let truncated = conv.with_modes(&active).forward(x.clone());
    assert_eq!(bits(truncated), bits(small.forward(x)));
}

#[test]
fn with_modes_at_stored_modes_changes_nothing() {
    let device = Device::default();
    let conv = SpectralConv::<5>::new(&device, 2, 2, &[3, 2, 2]);
    let x = Tensor::<5>::random([1, 2, 8, 6, 5], Distribution::Normal(0.0, 1.0), &device);
    let before = conv.forward(x.clone());
    assert_eq!(bits(conv.with_modes(&[3, 2, 2]).forward(x)), bits(before));
}

#[test]
#[should_panic(expected = "modes[1] = 4 exceeds the stored 3")]
fn with_modes_rejects_more_than_stored() {
    let _ = SpectralConv::<4>::new(&Device::default(), 1, 1, &[4, 3]).with_modes(&[2, 4]);
}

#[test]
#[should_panic(expected = "one entry per spatial axis")]
fn with_modes_rejects_wrong_length() {
    let _ = SpectralConv::<4>::new(&Device::default(), 1, 1, &[4, 3]).with_modes(&[2]);
}

/// Truncation applies to separable weights as to dense ones.
#[test]
fn with_modes_truncates_separable_weights() {
    let device = Device::default();
    let (stored, active) = ([4, 3], [3, 2]);
    let conv = SpectralConv::<4>::new_separable(&device, 2, &stored, SpectralInit::Normal);
    let mut small = SpectralConv::<4>::new_separable(&device, 2, &active, SpectralInit::Normal);
    for c in 0..conv.weights_re.len() {
        let ranges: [Range<usize>; 4] = with_bc(
            0..1,
            0..2,
            &SpectralConv::<4>::corner_ranges(c, &active, &stored),
        );
        small.weights_re[c] = Param::from_tensor(conv.weights_re[c].val().slice(ranges.clone()));
        small.weights_im[c] = Param::from_tensor(conv.weights_im[c].val().slice(ranges));
    }
    let x = Tensor::<4>::random([2, 2, 12, 9], Distribution::Normal(0.0, 1.0), &device);
    let (a, e) = (
        conv.with_modes(&active).forward(x.clone()),
        small.forward(x),
    );
    // Bit for bit on Flex; Metal's fused element-wise kernel rounds a strided slice
    // differently (a few ulps), while a wrong mode selection would be O(1).
    let scale: f32 = e.clone().abs().max().into_scalar();
    let err: f32 = (a - e).abs().max().into_scalar();
    assert!(
        err <= 1e-6 * scale,
        "truncated separable: {err:e} of {scale:e}"
    );
}

/// A separable layer is the dense layer whose channel map is diagonal at every mode.
#[test]
fn separable_equals_dense_with_diagonal_weights() {
    let device = Device::default();
    let (c, modes) = (3, [3, 2]);
    let sep = SpectralConv::<4>::new_separable(&device, c, &modes, SpectralInit::Normal);
    let mut dense = SpectralConv::<4>::new(&device, c, c, &modes);
    let eye = Tensor::<2>::eye(c, &device).reshape([c, c, 1, 1]);
    for k in 0..sep.weights_re.len() {
        // [C, C, 1, 1] * [1, C, m..]: entry (i, o) is δ_io w[o].
        dense.weights_re[k] = Param::from_tensor(eye.clone() * sep.weights_re[k].val());
        dense.weights_im[k] = Param::from_tensor(eye.clone() * sep.weights_im[k].val());
    }
    let x = Tensor::<4>::random([2, c, 10, 7], Distribution::Normal(0.0, 1.0), &device);
    let (a, e) = (sep.forward(x.clone()), dense.forward(x));
    let scale: f32 = e.clone().abs().max().into_scalar();
    let err: f32 = (a - e).abs().max().into_scalar();
    assert!(
        err <= 1e-6 * scale,
        "separable vs dense: {err:e} of {scale:e}"
    );
}

// --- block precision, 2.0.0's `fno_block_precision` (library CM1.7g) ---

/// D3's metric: max |a − e| / max |e|.
fn rel_max_error<const R: usize>(a: Tensor<R>, e: Tensor<R>) -> f64 {
    let scale = e.clone().abs().max().into_scalar::<f64>();
    (a - e).abs().max().into_scalar::<f64>() / scale
}

/// A `precision` layer against the same weights in f32: an f32 output, not equal to f32's
/// (the option reaches the layer) and within the signed-off 2e-3 (the spike: 4–9e-4).
fn precision_close_to_f32<const R: usize>(
    precision: BlockPrecision,
    modes: &[usize],
    x_shape: [usize; R],
    separable: bool,
) {
    let device = Device::default();
    let c = x_shape[1];
    let full = if separable {
        SpectralConv::<R>::new_separable(&device, c, modes, SpectralInit::Normal)
    } else {
        SpectralConv::<R>::new_with_init(&device, c, c, modes, SpectralInit::Normal)
    };
    let low = full.clone().with_precision(Some(precision.clone()));
    let x = Tensor::<R>::random(x_shape, Distribution::Normal(0.0, 1.0), &device);
    let a = low.forward(x.clone());
    assert_eq!(a.dtype(), DType::F32, "{precision:?}: output dtype");
    let err = rel_max_error(a, full.forward(x));
    println!("{precision:?} {modes:?} separable {separable}: {err:.2e} from f32");
    assert!(err > 0.0, "{precision:?}: the option changed nothing");
    assert!(err <= 2e-3, "{precision:?}: {err:.2e} from f32");
}

#[test]
fn half_1d_is_close_to_f32() {
    precision_close_to_f32::<3>(BlockPrecision::Half, &[16], [2, 8, 64], false);
}

#[test]
fn mixed_1d_is_close_to_f32() {
    precision_close_to_f32::<3>(BlockPrecision::Mixed, &[16], [2, 8, 64], false);
}

#[test]
fn half_2d_is_close_to_f32() {
    precision_close_to_f32::<4>(BlockPrecision::Half, &[4, 5], [2, 4, 16, 16], false);
}

#[test]
fn mixed_2d_separable_is_close_to_f32() {
    precision_close_to_f32::<4>(BlockPrecision::Mixed, &[4, 5], [2, 4, 16, 16], true);
}

/// Half precision through each factorised layer (library CM2.1b): the reconstruction in f32,
/// then the dense path's f16 rounding, within CM1.7g's 2e-3 of the same weights in f32
/// (CM1.7h's probe: Tucker 1.5e-3, CP 8.1e-4, TT 1.2e-3).
#[test]
fn half_factorised_2d_is_close_to_f32() {
    let device = Device::default();
    for f in [Factorization::Tucker, Factorization::Cp, Factorization::Tt] {
        let full = SpectralConv::<4>::new_factorized(&device, 4, 4, &[4, 5], f, 0.5);
        let half = full.clone().with_precision(Some(BlockPrecision::Half));
        let x = Tensor::<4>::random([2, 4, 16, 16], Distribution::Normal(0.0, 1.0), &device);
        let a = half.forward(x.clone());
        assert_eq!(a.dtype(), DType::F32, "{f:?}: output dtype");
        let err = rel_max_error(a, full.forward(x));
        println!("{f:?} half: {err:.2e} from f32");
        assert!(err > 0.0, "{f:?}: the option changed nothing");
        assert!(err <= 2e-3, "{f:?}: {err:.2e} from f32");
    }
}

/// On a 256² grid (N = 65,536, above f16's largest finite value) the unnormalised spectrum of
/// a field with mean 1 would overflow f16; 2.0.0 rounds the spectrum after its forward norm
/// (÷ N), and so does the layer: finite, and as close to f32 as on a small grid.
///
/// Fixed weights and input (CM1.9b2): drawn, 1 draw in 200 put the error over 2e-3, those
/// whose f32 output has a small peak (f16's absolute error is ~9e-4 in every draw).
#[test]
fn precision_spectrum_is_normalised_on_large_grids() {
    use crate::neural_operators::optim::gauss_newton::{TINY_WEIGHT_PHASE, deterministic_weights};
    let device = Device::default();
    let full = deterministic_weights(
        SpectralConv::<4>::new_with_init(&device, 4, 4, &[8, 8], SpectralInit::Normal),
        0.3,
        TINY_WEIGHT_PHASE,
        &device,
    );
    // Mean 1, as the draw N(1, 0.5) it replaces: each channel sums to ~65536 > f16's 65504.
    let shape = [1, 4, 256, 256];
    let values: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|i| 1.0 + 0.5 * (1.3 * i as f32 + 0.5).sin())
        .collect();
    let x = Tensor::<4>::from_data(burn::tensor::TensorData::new(values, shape), &device);
    let e = full.clone().forward(x.clone());
    for precision in [BlockPrecision::Half, BlockPrecision::Mixed] {
        let a = full
            .clone()
            .with_precision(Some(precision.clone()))
            .forward(x.clone());
        let v = a.clone().into_data().try_to_vec::<f32>().unwrap();
        assert!(v.iter().all(|v| v.is_finite()), "{precision:?}: not finite");
        let err = rel_max_error(a, e.clone());
        println!("{precision:?} on 256²: {err:e} from f32");
        assert!(err <= 2e-3, "{precision:?}: {err:.2e} from f32");
    }
}

/// The four-product contraction in f16 on values f16 holds exactly: the einsum test's
/// inputs, its expected products within f16's rounding.
#[test]
fn complex_multiplication_in_f16_is_the_direct_product() {
    let device = Device::default();
    let t = |v: [[[f32; 2]; 2]; 1]| Tensor::<3>::from_data(v, &device).cast(DType::F16);
    let (x_re, x_im) = (t([[[1.0, 2.0], [3.0, 4.0]]]), t([[[0.5, 1.5], [2.5, 3.5]]]));
    let w = |v: [[[f32; 2]; 2]; 2]| Tensor::<3>::from_data(v, &device).cast(DType::F16);
    let w_re = w([[[1.0, 0.5], [0.5, 1.0]], [[0.5, 1.5], [1.5, 0.5]]]);
    let w_im = w([[[0.125, 0.25], [0.375, 0.5]], [[0.5, 0.625], [0.75, 0.875]]]);
    let (re, im) = SpectralConv::<3>::complex_multiplication(x_re, x_im, w_re, w_im);
    assert_eq!(re.dtype(), DType::F16);
    let v = |t: Tensor<3>| t.cast(DType::F32).into_data().try_to_vec::<f32>().unwrap();
    // Every input, product and sum is a multiple of 1/64 below 16: exact in f16.
    assert_eq!(v(re), [1.1875, 4.4375, 2.9375, 0.1875]);
    assert_eq!(v(im), [3.375, 9.0, 6.625, 7.75]);
}

/// A backward through a `half` or `mixed` layer reaches every f32 master weight with a
/// finite, nonzero f32 gradient.
#[test]
fn half_gradients_reach_f32_weights() {
    gradients_reach_f32_weights(BlockPrecision::Half);
}

#[test]
fn mixed_gradients_reach_f32_weights() {
    gradients_reach_f32_weights(BlockPrecision::Mixed);
}

fn gradients_reach_f32_weights(precision: BlockPrecision) {
    let device = Device::default().autodiff();
    let conv = SpectralConv::<4>::new_with_init(&device, 3, 3, &[3, 3], SpectralInit::Normal)
        .with_precision(Some(precision));
    let x =
        Tensor::<4>::random([2, 3, 8, 8], Distribution::Normal(0.0, 1.0), &device).require_grad();
    let grads = conv.forward(x.clone()).powf_scalar(2.0).sum().backward();
    assert!(x.grad(&grads).is_some(), "no input gradient");
    for (k, (re, im)) in conv.corner_weights().into_iter().enumerate() {
        for (part, w) in [("re", re), ("im", im)] {
            let g = w
                .grad(&grads)
                .unwrap_or_else(|| panic!("corner {k} {part}: no gradient"));
            assert_eq!(g.dtype(), DType::F32, "corner {k} {part}: dtype");
            let v = g.into_data().try_to_vec::<f32>().unwrap();
            assert!(
                v.iter().all(|g| g.is_finite()),
                "corner {k} {part}: not finite"
            );
            assert!(v.iter().any(|&g| g != 0.0), "corner {k} {part}: all zero");
        }
    }
}

/// An f16 input through f16 weights (mixed-precision training, library CM1.7h): the FFTs
/// in f32 (Burn's GPU FFTs take no f16), the output f16, finite on a 256² grid (the
/// spectrum ÷ N before its f16 rounding), and within 1e-2 of the f32 layer (the spike's
/// whole FNO in f16: 4.3e-3).
#[test]
fn f16_input_is_close_to_f32() {
    let device = Device::default().autodiff();
    let full = SpectralConv::<4>::new_with_init(&device, 4, 4, &[8, 8], SpectralInit::Normal);
    let half = half_forward_model(&full);
    for n in [16, 256] {
        let x = Tensor::<4>::random([1, 4, n, n], Distribution::Normal(1.0, 0.5), &device);
        let a = half.forward(x.clone().cast(DType::F16));
        assert_eq!(a.dtype(), DType::F16, "{n}²: output dtype");
        let a = a.cast(DType::F32);
        let v = a.clone().into_data().try_to_vec::<f32>().unwrap();
        assert!(v.iter().all(|v| v.is_finite()), "{n}²: not finite");
        let err = rel_max_error(a, full.forward(x));
        println!("f16 input, {n}²: {err:.2e} from f32");
        assert!(err > 0.0 && err <= 1e-2, "{n}²: {err:.2e} from f32");
    }
}

/// Library CM2.1a: a factorised layer's corners are its reconstruction's halves along each
/// non-last mode axis, and its forward maps the shapes as the dense layer's.
#[test]
fn factorized_layer_corners_are_the_reconstructions_halves() {
    let device = Device::default();
    for f in [Factorization::Tucker, Factorization::Cp, Factorization::Tt] {
        let conv = SpectralConv::<4>::new_factorized(&device, 3, 5, &[4, 3], f, 0.5);
        assert_eq!(conv.stored_modes(), vec![4, 3]);
        let ComplexTensor { re, im } = conv.factorized.as_ref().unwrap().reconstruct();
        assert_eq!(re.dims(), [3, 5, 8, 3]);
        let corners = conv.corner_weights();
        assert_eq!(corners.len(), 2);
        let half = |t: Tensor<4>, rows: Range<usize>| t.slice([0..3, 0..5, rows, 0..3]);
        for (c, rows) in [(0, 0..4), (1, 4..8)] {
            let (cr, ci) = corners[c].clone();
            cr.into_data()
                .assert_eq(&half(re.clone(), rows.clone()).into_data(), true);
            ci.into_data()
                .assert_eq(&half(im.clone(), rows).into_data(), true);
        }
        let y = conv.with_modes(&[2, 2]).forward(Tensor::random(
            [2, 3, 16, 12],
            Distribution::Default,
            &device,
        ));
        assert_eq!(y.dims(), [2, 5, 16, 12]);
    }
}

#[test]
#[should_panic(expected = "odd non-last mode extent")]
fn a_factorized_weight_with_an_odd_mode_extent_panics() {
    let device = Device::default();
    let weight = FactorizedWeight::<4>::new(&device, Factorization::Cp, [2, 2, 5, 3], 1.0, 0.1);
    let _ = SpectralConv::from_factorized(weight);
}
