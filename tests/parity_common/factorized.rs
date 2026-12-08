//! Library CM2.1a: 2.0.0's factorised `SpectralConv` (`tools/parity/generate_factorized.py`)
//! against `SpectralConv::from_factorized`, output and gradients. 2.0.0's factors are
//! centred along each non-last mode axis; their rows are put in corner order at load
//! ([`to_corners`], D5), and the crate's gradients back in centred order to compare
//! ([`to_centred`]), so the zero row padding an odd count has no counterpart to compare.

use burn::{module::Param, prelude::*};
use ndarray::{ArrayD, Axis, Slice, concatenate};
use sciml_rs::neural_operators::layers::spectral_convolution::{
    ComplexParam, Factorization, FactorizedWeight, SpectralConv,
};

use crate::parity_common::{Fixture, Precision, Take, take};

/// One fixture: its stem, decomposition and spatial rank, and the modes retained when below
/// the stored ones (2.0.0's `n_modes` under `max_n_modes`).
pub struct Case {
    /// `tests/fixtures/parity/<stem>_{f32,f64}.npz`.
    pub stem: &'static str,
    /// The fixture's decomposition.
    pub factorization: Factorization,
    /// `with_modes`, if any.
    pub modes: Option<&'static [usize]>,
}

/// The parameters of a fixture's factorisation, by 2.0.0 name, with the axis of each that
/// runs over a non-last mode axis of the weight (rows of a factor, the middle of a TT core).
fn params(f: Factorization, r: usize) -> Vec<(String, Option<usize>)> {
    let mode = |k: usize, axis| (2..r - 1).contains(&k).then_some(axis);
    let factors = (0..r).map(move |k| (format!("weight.factors.factor_{k}"), mode(k, 0)));
    let factors_tt = (0..r).map(move |k| (format!("weight.factors.factor_{k}"), mode(k, 1)));
    match f {
        Factorization::Tucker => [("weight.core".into(), None)]
            .into_iter()
            .chain(factors)
            .collect(),
        Factorization::Cp => [("weight.weights".into(), None)]
            .into_iter()
            .chain(factors)
            .collect(),
        Factorization::Tt => factors_tt.collect(),
    }
}

/// `a`'s `axis` (centred, `K` entries: index `i` is frequency `i − K/2`) in corner order:
/// frequencies `0..m`, then `−m..−1`, with `m = K − K/2` and a zero row for odd `K`.
pub fn to_corners(a: &ArrayD<f64>, axis: usize) -> ArrayD<f64> {
    let k = a.shape()[axis];
    let half = k / 2;
    let mut zero = a.shape().to_vec();
    zero[axis] = k - 2 * half;
    let zero = ArrayD::zeros(zero);
    let low = a.slice_axis(Axis(axis), Slice::from(half..k));
    let high = a.slice_axis(Axis(axis), Slice::from(0..half));
    concatenate(Axis(axis), &[low, zero.view(), high]).unwrap()
}

/// The inverse of [`to_corners`] for a centred count `k`: the padded row dropped.
pub fn to_centred(a: &ArrayD<f64>, axis: usize, k: usize) -> ArrayD<f64> {
    let (half, m) = (k / 2, k - k / 2);
    let low = a.slice_axis(Axis(axis), Slice::from(0..m));
    let high = a.slice_axis(Axis(axis), Slice::from(2 * m - half..2 * m));
    concatenate(Axis(axis), &[high, low]).unwrap()
}

fn tensor<const D: usize>(a: &ArrayD<f64>, precision: Precision, device: &Device) -> Tensor<D> {
    let shape = a.shape().to_vec();
    let data = match precision {
        Precision::F32 => TensorData::new(a.iter().map(|&v| v as f32).collect(), shape),
        Precision::F64 => TensorData::new(a.iter().copied().collect(), shape),
    };
    Tensor::from_data(data, device)
}

fn host<const D: usize>(t: Tensor<D>) -> ArrayD<f64> {
    let shape = t.dims().to_vec();
    let v = t
        .into_data()
        .convert::<f64>()
        .try_into_vec::<f64>()
        .unwrap();
    ArrayD::from_shape_vec(shape, v).unwrap()
}

/// max |a − e| / max |e|, D3's measure, on host arrays.
fn rel_max(a: &ArrayD<f64>, e: &ArrayD<f64>) -> f64 {
    assert_eq!(a.shape(), e.shape(), "shape");
    assert!(a.iter().all(|v| v.is_finite()), "non-finite value");
    let scale = e.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let err = a
        .iter()
        .zip(e)
        .fold(0.0_f64, |m, (a, e)| m.max((a - e).abs()));
    err / scale
}

/// One complex fixture parameter in corner order, as a [`ComplexParam`] on `device`.
fn complex<const D: usize>(
    a: &ArrayD<f64>,
    mode: Option<usize>,
    p: Precision,
    device: &Device,
) -> ComplexParam<D> {
    let a = mode.map_or_else(|| a.clone(), |axis| to_corners(a, axis));
    ComplexParam {
        re: Param::from_tensor(tensor(&take(a.clone(), Take::Re), p, device)),
        im: Param::from_tensor(tensor(&take(a, Take::Im), p, device)),
    }
}

/// The crate's gradient of a [`ComplexParam`] in 2.0.0's layout: (re, im) as a trailing axis,
/// the mode axis back in centred order with `k` entries.
fn grad<const D: usize>(
    c: &ComplexParam<D>,
    grads: &burn::tensor::Gradients,
    mode: Option<(usize, usize)>,
) -> ArrayD<f64> {
    let part =
        |p: &Param<Tensor<D>>| host(p.val().grad(grads).expect("no gradient")).insert_axis(Axis(D));
    let a = concatenate(Axis(D), &[part(&c.re).view(), part(&c.im).view()]).unwrap();
    mode.map_or(a.clone(), |(axis, k)| to_centred(&a, axis, k))
}

/// Asserts `case` in `precision` within D3: the output, and the gradient of
/// `Σ probe · output` for every parameter (bias included); prints and returns the largest
/// gradient error. `device` is the plain device; the test runs on its autodiff device.
///
/// # Panics
/// If an error exceeds D3's bound for `precision`.
pub fn check<const R: usize>(case: &Case, precision: Precision, device: &Device) -> f64 {
    let device = device.clone().autodiff();
    let mut fx = Fixture::open_as(case.stem, precision);
    let names = params(case.factorization, R);
    let raw: Vec<ArrayD<f64>> = names
        .iter()
        .map(|(n, _)| fx.array(&format!("param.{n}")))
        .collect();
    // A mode axis's centred count, for the gradients' way back.
    let counts: Vec<Option<(usize, usize)>> = (names.iter().zip(&raw))
        .map(|((_, m), a)| m.map(|axis| (axis, a.shape()[axis])))
        .collect();
    let p = precision;
    let weight = match case.factorization {
        Factorization::Tucker => FactorizedWeight::Tucker {
            core: complex(&raw[0], None, p, &device),
            factors: (1..=R)
                .map(|i| complex(&raw[i], names[i].1, p, &device))
                .collect(),
        },
        Factorization::Cp => FactorizedWeight::Cp {
            weights: complex(&raw[0], None, p, &device),
            factors: (1..=R)
                .map(|i| complex(&raw[i], names[i].1, p, &device))
                .collect(),
        },
        Factorization::Tt => FactorizedWeight::Tt {
            cores: (0..R)
                .map(|i| complex(&raw[i], names[i].1, p, &device))
                .collect(),
        },
    };
    // A clone shares the parameters' autodiff nodes, so `weight` reads the gradients below.
    let mut conv = SpectralConv::<R>::from_factorized(weight.clone());
    if let Some(m) = case.modes {
        conv = conv.with_modes(m);
    }
    let bias_shape: [usize; R] = core::array::from_fn(|i| if i == 1 { 0 } else { 1 });
    let bias_arr = fx.array("param.bias");
    let out_ch = bias_arr.shape()[0];
    let bias = Param::from_tensor(tensor::<1>(
        &bias_arr
            .clone()
            .into_shape_with_order(out_ch)
            .unwrap()
            .into_dyn(),
        p,
        &device,
    ));
    let bias_shape = bias_shape.map(|n| if n == 0 { out_ch } else { n });

    let x: Tensor<R> = fx.input(&device);
    let y = conv.forward(x) + bias.val().reshape(bias_shape);
    let d3 = p.d3();
    let name = format!("{}_{}", case.stem, p.suffix());
    let out_err = rel_max(&host(y.clone()), &fx.output());
    assert!(
        out_err <= d3,
        "{name} output: relative max error {out_err:.3e} > {d3:.0e}"
    );

    let probe: Tensor<R> = fx.tensor("probe", &device);
    let grads = (y * probe).sum().backward();
    let mut worst = 0.0_f64;
    let mut compare = |key: &str, actual: ArrayD<f64>| {
        let expected = fx.array(&format!("grad.{key}"));
        let err = rel_max(&actual, &expected);
        assert!(
            err <= d3,
            "{name} grad.{key}: relative max error {err:.3e} > {d3:.0e}"
        );
        worst = worst.max(err);
    };
    let key = |i: usize| names[i].0.as_str();
    match &weight {
        FactorizedWeight::Tucker { core, factors } => {
            compare(key(0), grad(core, &grads, None));
            for (i, f) in factors.iter().enumerate() {
                compare(key(i + 1), grad(f, &grads, counts[i + 1]));
            }
        }
        FactorizedWeight::Cp { weights, factors } => {
            compare(key(0), grad(weights, &grads, None));
            for (i, f) in factors.iter().enumerate() {
                compare(key(i + 1), grad(f, &grads, counts[i + 1]));
            }
        }
        FactorizedWeight::Tt { cores } => {
            for (i, g) in cores.iter().enumerate() {
                compare(key(i), grad(g, &grads, counts[i]));
            }
        }
    }
    compare(
        "bias",
        host(bias.val().grad(&grads).unwrap())
            .into_shape_with_order(bias_arr.shape())
            .unwrap(),
    );
    println!("{name}: output {out_err:.3e}, gradients ≤ {worst:.3e}");
    worst
}
