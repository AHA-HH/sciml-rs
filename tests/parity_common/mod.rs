//! The parity harness (library CM0.5): loads a `neuraloperator` 2.0.0 fixture
//! (`tests/fixtures/parity/`, written by `tools/parity/generate.py`) into a Burn module by a
//! hand-written parameter-name map, and compares tensors against the fixture's within D3.
//!
//! A fixture's `.npz` holds `input`, `output` and every tensor of the 2.0.0 model's
//! `state_dict` as `param.<2.0.0 name>`; a complex tensor is stored as a trailing axis of 2,
//! (real, imaginary). Each map entry names one such array, the Burn path it goes to (as
//! `ModuleSnapshot::collect` names it) and which part of it to take.
//!
//! A parameter whose layout differs from the crate's is converted for one load: the caller
//! passes [`load_into`] the [`Conversion`]s, the fixture itself is never changed (2.0.0's
//! centred spectral weights: CM1.2's `centred_conv.rs`, D5).
//!
//! The reference layers beside this file (`biased_conv.rs`, `legacy_conv.rs`,
//! `centred_conv.rs`) are included only by the test binaries that use them, with `#[path]`,
//! so no binary compiles dead code; the FNO family's shared map pieces are `fno_map.rs`,
//! included the same way (library CM1.5a).
//! 2.0.0's centred spectral weights as corners (`centred_to_corners`) are here.

use std::{collections::BTreeMap, path::Path};

use burn::{
    prelude::*,
    store::{ModuleSnapshot, PathFilter, bridge},
    tensor::TensorData,
};
use ndarray::{ArrayD, Axis, Slice, concatenate};
use sciml_rs::neural_operators::{
    data::io::readers::npz::NpzFileReader, layers::spectral_convolution::Factorization,
};

/// D3's bound in f32: relative max error ≤ 1e-5 (roadmap, signed off 2026-11-25).
pub const D3_F32: f64 = 1e-5;
/// D3's bound in f64: relative max error ≤ 1e-12.
pub const D3_F64: f64 = 1e-12;

/// The prefix of a parameter array's name in a fixture.
const PARAM_PREFIX: &str = "param.";

/// Which part of a fixture array a map entry takes.
#[derive(Clone, Copy, Debug)]
#[allow(
    dead_code,
    reason = "every parity binary includes this harness; each maps with only some variants"
)]
pub enum Take {
    /// The array as stored.
    Whole,
    /// The real half of a complex array (index 0 of its trailing axis of 2).
    Re,
    /// The imaginary half (index 1 of its trailing axis of 2).
    Im,
    /// A matrix transposed: torch's `Linear` weight `[out, in]` to Burn's `[in, out]`; also a
    /// pointwise convolution's weight `[out, in, 1]` (2.0.0's `ChannelMLP`) to a `Linear`'s.
    Transposed,
}

/// One map entry: the 2.0.0 parameter name (without `param.`), the Burn path, the part.
pub type MapEntry = (&'static str, &'static str, Take);

/// The floating-point type a fixture was written in, from its name's `_f32` / `_f64`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Precision {
    /// `f32`, bound [`D3_F32`].
    F32,
    /// `f64`, bound [`D3_F64`].
    F64,
}

impl Precision {
    /// D3's bound for this precision.
    pub fn d3(self) -> f64 {
        match self {
            Precision::F32 => D3_F32,
            Precision::F64 => D3_F64,
        }
    }

    /// The fixture name's suffix, `f32` or `f64`.
    pub fn suffix(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
            Precision::F64 => "f64",
        }
    }
}

/// A fixture parameter converted for one load (D5).
pub struct Conversion {
    /// Its 2.0.0 name, without `param.`.
    pub from: String,
    /// The parts that replace it, each a name the map can take (no other parameter's) and
    /// its array.
    pub parts: Vec<(String, ArrayD<f64>)>,
}

impl Conversion {
    /// `from` replaced by one array under its own name (a layout change, no split).
    #[allow(
        dead_code,
        reason = "every parity binary includes this harness; only layouts converted at load use it"
    )]
    pub fn whole(from: &str, array: ArrayD<f64>) -> Self {
        Self {
            from: from.to_owned(),
            parts: vec![(from.to_owned(), array)],
        }
    }
}

/// An open fixture.
pub struct Fixture {
    /// The fixture's file stem, `<config>_<dtype>`.
    name: String,
    reader: NpzFileReader,
    /// The 2.0.0 parameter names, `param.` stripped.
    params: Vec<String>,
    /// The fixture's precision.
    pub precision: Precision,
}

impl Fixture {
    /// Opens `tests/fixtures/parity/<name>.npz`.
    ///
    /// # Panics
    /// If the file is missing or unreadable, or `name` does not end in `_f32` or `_f64`.
    pub fn open(name: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/parity")
            .join(format!("{name}.npz"));
        Self::open_path(&path)
    }

    /// Opens `<stem>_f32` or `<stem>_f64`, by `precision`.
    ///
    /// # Panics
    /// As [`open`](Self::open).
    #[allow(
        dead_code,
        reason = "every parity binary includes this harness; some open fixtures by full name"
    )]
    pub fn open_as(stem: &str, precision: Precision) -> Self {
        Self::open(&format!("{stem}_{}", precision.suffix()))
    }

    /// Opens the fixture at `path`; its precision comes from the file stem's suffix.
    ///
    /// # Panics
    /// As [`open`](Self::open).
    fn open_path(path: &Path) -> Self {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let precision = if name.ends_with("_f32") {
            Precision::F32
        } else if name.ends_with("_f64") {
            Precision::F64
        } else {
            panic!("fixture {name}: name must end in _f32 or _f64");
        };
        let reader = NpzFileReader::new(path).unwrap_or_else(|e| panic!("fixture {name}: {e}"));
        let params = reader
            .names()
            .iter()
            .filter_map(|n| n.strip_prefix(PARAM_PREFIX).map(str::to_owned))
            .collect();
        Self {
            name,
            reader,
            params,
            precision,
        }
    }

    /// The array `key` (`input`, `output`, `param.…`), cast up to f64 (exact from f32).
    ///
    /// # Panics
    /// If the fixture has no such array.
    pub fn array(&mut self, key: &str) -> ArrayD<f64> {
        self.reader
            .read_field(key)
            .unwrap_or_else(|e| panic!("fixture {}: {e}", self.name))
    }

    /// The fixture's input, `(batch, channels, *grid)`, as a tensor on `device` in the
    /// fixture's precision.
    pub fn input<const R: usize>(&mut self, device: &Device) -> Tensor<R> {
        self.tensor("input", device)
    }

    /// The fixture's output, `(batch, channels, *grid)`, on the host.
    pub fn output(&mut self) -> ArrayD<f64> {
        self.array("output")
    }

    /// The array `key` as a rank-`R` tensor on `device`, in the fixture's precision.
    ///
    /// # Panics
    /// If the fixture has no such array, or it is not of rank `R`.
    pub fn tensor<const R: usize>(&mut self, key: &str, device: &Device) -> Tensor<R> {
        let a = self.array(key);
        assert_eq!(
            a.ndim(),
            R,
            "fixture {}: rank {} ≠ {R}",
            self.name,
            a.ndim()
        );
        Tensor::from_data(self.data(&a), device)
    }

    /// The complex array `key` (a trailing (re, im) axis of 2) as its real and imaginary
    /// parts, rank-`R` tensors on `device` in the fixture's precision.
    ///
    /// # Panics
    /// As [`take`], or if the parts are not of rank `R`.
    #[allow(
        dead_code,
        reason = "every parity binary includes this harness; only the GaLore ones read complex arrays"
    )]
    pub fn complex_tensor<const R: usize>(
        &mut self,
        key: &str,
        device: &Device,
    ) -> (Tensor<R>, Tensor<R>) {
        let a = self.array(key);
        let part = |t| {
            let p = take(a.clone(), t);
            assert_eq!(
                p.ndim(),
                R,
                "fixture {}: {key} rank {} ≠ {R}",
                self.name,
                p.ndim()
            );
            Tensor::from_data(self.data(&p), device)
        };
        (part(Take::Re), part(Take::Im))
    }

    /// `a` as tensor data in the fixture's precision.
    pub fn data(&self, a: &ArrayD<f64>) -> TensorData {
        let shape = a.shape().to_vec();
        let values = a.iter().copied();
        match self.precision {
            Precision::F32 => TensorData::new(values.map(|v| v as f32).collect(), shape),
            Precision::F64 => TensorData::new(values.collect(), shape),
        }
    }
}

/// The `take` part of `a`: `a` itself, its transpose, or one half of its trailing (re, im)
/// axis.
///
/// # Panics
/// For `Transposed`, if `a` is neither a matrix nor `[out, in, 1]`; for `Re` / `Im`, if the
/// trailing axis is not of length 2.
pub fn take(a: ArrayD<f64>, take: Take) -> ArrayD<f64> {
    let part = match take {
        Take::Whole => return a,
        Take::Transposed => {
            let a = match a.shape() {
                &[o, i, 1] => a.into_shape_with_order((o, i)).unwrap().into_dyn(),
                _ => a,
            };
            assert_eq!(a.ndim(), 2, "Transposed needs a matrix or [out, in, 1]");
            return a.reversed_axes().as_standard_layout().to_owned();
        }
        Take::Re => 0,
        Take::Im => 1,
    };
    let last = a.ndim() - 1;
    assert_eq!(
        a.shape()[last],
        2,
        "{take:?} needs a trailing (re, im) axis of 2"
    );
    a.index_axis(Axis(last), part).to_owned()
}

/// Loads `fixture`'s parameters into `module` through `map`, each parameter `converted`
/// names replaced by its parts for this load.
///
/// # Panics
/// Unless the load is complete in both directions: every fixture parameter (after
/// conversion) is taken by the map (a complex one by its `Re` and `Im` both, any other
/// once, `Whole` or `Transposed`), every map entry names such a parameter and is applied
/// without error (shapes included), and no module parameter is left out; or if a
/// conversion names a parameter the fixture lacks or gives a part another parameter's name.
#[allow(
    dead_code,
    reason = "every parity binary includes this harness; some load only part of a module"
)]
pub fn load_into<M: ModuleSnapshot>(
    module: &mut M,
    fixture: &mut Fixture,
    map: &[MapEntry],
    converted: &[Conversion],
) {
    load_into_part(module, fixture, map, converted, None);
}

/// As [`load_into`], but only the module parameters `filter` selects must be loaded (all of
/// them when `None`): for a fixture of part of a module (library CM1.3b, the FNO's Fourier
/// layers without its lifting and projection).
///
/// # Panics
/// As [`load_into`], for the selected parameters.
pub fn load_into_part<M: ModuleSnapshot>(
    module: &mut M,
    fixture: &mut Fixture,
    map: &[MapEntry],
    converted: &[Conversion],
    filter: Option<PathFilter>,
) {
    let name = fixture.name.clone();
    let mut params = fixture.params.clone();
    let mut arrays: BTreeMap<&str, &ArrayD<f64>> = BTreeMap::new();
    for Conversion { from, parts } in converted {
        let i = params
            .iter()
            .position(|p| p == from)
            .unwrap_or_else(|| panic!("fixture {name}: no parameter `{from}` to convert"));
        params.remove(i);
        for (part, a) in parts {
            assert!(
                !params.contains(part),
                "fixture {name}: conversion part `{part}` shadows a parameter"
            );
            arrays.insert(part, a);
            params.push(part.clone());
        }
    }

    let mut parts: BTreeMap<&str, Vec<Take>> = BTreeMap::new();
    for &(from, _, part) in map {
        parts.entry(from).or_default().push(part);
    }
    let unmapped: Vec<&str> = params
        .iter()
        .map(String::as_str)
        .filter(|p| !parts.contains_key(p))
        .collect();
    assert!(
        unmapped.is_empty(),
        "fixture {name}: parameters the map leaves out: {unmapped:?}"
    );
    let unknown: Vec<&str> = parts
        .keys()
        .copied()
        .filter(|from| !params.iter().any(|p| p == from))
        .collect();
    assert!(
        unknown.is_empty(),
        "fixture {name}: map names that are not fixture parameters: {unknown:?}"
    );
    for (from, parts) in &parts {
        let complete = matches!(
            parts.as_slice(),
            [Take::Whole] | [Take::Transposed] | [Take::Re, Take::Im] | [Take::Im, Take::Re]
        );
        assert!(
            complete,
            "fixture {name}: `{from}` must be mapped once (Whole or Transposed) or once each \
             Re and Im, got {parts:?}"
        );
    }

    let tensors: Vec<_> = map
        .iter()
        .map(|&(from, to, part)| {
            let a = match arrays.get(from) {
                Some(&a) => a.clone(),
                None => fixture.array(&format!("{PARAM_PREFIX}{from}")),
            };
            let a = take(a, part);
            bridge::from_data(fixture.data(&a), to.to_owned(), None)
        })
        .collect();
    let result = module.apply(tensors, filter, None, false);
    assert!(
        result.errors.is_empty()
            && result.missing.is_empty()
            && result.unused.is_empty()
            && result.applied.len() == map.len(),
        "fixture {name}: incomplete load: {} applied of {}; errors {:?}; module parameters \
         not loaded {:?}; map paths not in the module {:?}",
        result.applied.len(),
        map.len(),
        result.errors,
        result.missing,
        result.unused
    );
}

/// max |a − e| / max |e| over every element: D3's relative max error, relative to the
/// reference's scale so that elements near zero do not dominate.
///
/// # Panics
/// If the shapes differ, either side has a NaN or infinity, or `expected` is all zeros.
pub fn rel_max_error<const R: usize>(actual: Tensor<R>, expected: &ArrayD<f64>) -> f64 {
    let shape = actual.dims().to_vec();
    let actual = actual
        .into_data()
        .convert::<f64>()
        .try_into_vec::<f64>()
        .unwrap();
    rel_max_error_host(&ArrayD::from_shape_vec(shape, actual).unwrap(), expected)
}

/// [`rel_max_error`] on host arrays (a gradient brought back to 2.0.0's layout).
///
/// # Panics
/// As [`rel_max_error`].
pub fn rel_max_error_host(actual: &ArrayD<f64>, expected: &ArrayD<f64>) -> f64 {
    assert_eq!(actual.shape(), expected.shape(), "shape");
    // f64::max skips NaN, so a non-finite value would otherwise pass unseen.
    let finite = |v: &ArrayD<f64>| v.iter().all(|x| x.is_finite());
    assert!(finite(actual), "the output has a non-finite value");
    assert!(finite(expected), "the reference has a non-finite value");
    let scale = expected.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
    assert!(scale > 0.0, "the reference is all zeros");
    let err = actual
        .iter()
        .zip(expected.iter())
        .fold(0.0_f64, |m, (a, e)| m.max((a - e).abs()));
    err / scale
}

/// Asserts `actual` is within `tol` of `expected` by [`rel_max_error`]; returns the error.
/// For outputs now; for gradients when a fixture carries them.
///
/// # Panics
/// If the error exceeds `tol`, or as [`rel_max_error`].
pub fn assert_parity<const R: usize>(
    actual: Tensor<R>,
    expected: &ArrayD<f64>,
    tol: f64,
    what: &str,
) -> f64 {
    let err = rel_max_error(actual, expected);
    assert!(
        err <= tol,
        "{what}: relative max error {err:.3e} > {tol:.0e}"
    );
    err
}

/// Asserts `actual` within D3 of `fixture`'s output for its precision, prints the error for
/// the record and returns it.
///
/// # Panics
/// As [`assert_parity`].
#[allow(
    dead_code,
    reason = "every parity binary includes this harness; some compare parts of an output"
)]
pub fn check_d3<const R: usize>(actual: Tensor<R>, fixture: &mut Fixture) -> f64 {
    let name = fixture.name.clone();
    let err = assert_parity(actual, &fixture.output(), fixture.precision.d3(), &name);
    println!("{name}: relative max error {err:.3e}");
    err
}

/// 2.0.0's centred spectral weight `a`, `(lead.., K_0, .., K_{d−1}, 2)` with a trailing
/// (re, im) axis, as the crate's `2^(d−1)` mode corners, in corner order (bit `j` of the
/// index is axis `j`, CONVENTIONS §5), each `(lead.., m_0, .., m_{d−2}, K_{d−1}, 2)`
/// (library CM1.2, D5).
///
/// On a non-last axis 2.0.0 keeps `K` modes around frequency 0 after `fftshift`: index `i`
/// is frequency `i − K/2` (integer division), so `K/2` negative and `K − K/2` non-negative
/// frequencies. Each corner gets `m = K − K/2`: the low corner indices `K/2..K` (frequencies
/// `0..m`), the high corner indices `K/2 − m..K/2` (frequencies `−m..−1`); for odd `K` that
/// starts one before 0, and the row is zero, a frequency 2.0.0 does not keep. The last axis
/// (the real FFT's, frequencies `0..K`) is taken whole.
///
/// The corners reproduce 2.0.0 only where the grid's extent is even on every non-last
/// axis: on an odd extent 2.0.0 applies `fftshift` (not `ifftshift`) again before the
/// inverse, which moves its output spectrum by one bin.
///
/// # Panics
/// If `a` has fewer than `d + 1` axes or no trailing axis of 2.
#[allow(
    dead_code,
    reason = "every parity binary includes this harness; only the centred layer's use it"
)]
pub fn centred_to_corners(a: ArrayD<f64>, d: usize) -> Vec<ArrayD<f64>> {
    assert!(
        a.ndim() > d,
        "centred_to_corners: {} axes for d = {d}",
        a.ndim()
    );
    assert_eq!(a.shape()[a.ndim() - 1], 2, "no trailing (re, im) axis");
    let lead = a.ndim() - 1 - d;
    (0..1usize << (d - 1))
        .map(|corner| {
            let mut c = a.clone();
            for j in 0..d - 1 {
                let axis = lead + j;
                let k = c.shape()[axis];
                let m = k - k / 2;
                let rows = if corner >> j & 1 == 0 { 0..m } else { m..2 * m };
                c = to_corners(&c, axis)
                    .slice_axis(Axis(axis), Slice::from(rows))
                    .to_owned();
            }
            c
        })
        .collect()
}

/// `a`'s `axis` (centred, `K` entries: index `i` is frequency `i − K/2`) in corner order:
/// frequencies `0..m`, then `−m..−1`, with `m = K − K/2` and a zero row for odd `K`, the
/// frequency 2.0.0 does not keep ([`centred_to_corners`] takes each corner's half of it;
/// library CM2.1a's factors are rolled whole).
#[allow(
    dead_code,
    reason = "every parity binary includes this harness; only the centred layer's use it"
)]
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
#[allow(
    dead_code,
    reason = "every parity binary includes this harness; only the factorised ones use it"
)]
pub fn to_centred(a: &ArrayD<f64>, axis: usize, k: usize) -> ArrayD<f64> {
    let (half, m) = (k / 2, k - k / 2);
    let low = a.slice_axis(Axis(axis), Slice::from(0..m));
    let high = a.slice_axis(Axis(axis), Slice::from(2 * m - half..2 * m));
    concatenate(Axis(axis), &[high, low]).unwrap()
}

/// One parameter of a factorised spectral weight (library CM2.1a–b), as the parity tests
/// load it: 2.0.0's name under the layer (`weight.…`), the crate's Burn path under the
/// layer's `factorized` (Burn names an enum module's parameters after the variant), and the
/// axis of it that runs over a non-last mode axis of the weight, if any (centred in 2.0.0,
/// in corner order in the crate, D5: rolled by [`to_corners`], back by [`to_centred`]).
#[allow(dead_code, reason = "only the factorised parity binaries use it")]
pub struct FactorParam {
    /// 2.0.0's name under the layer.
    pub name: String,
    /// The Burn path under the layer's `factorized`.
    pub path: String,
    /// The axis over a non-last mode axis, if any.
    pub mode_axis: Option<usize>,
}

/// The parameters of a rank-`r` weight factorised as `f`, in 2.0.0's order: Tucker's core
/// then one factor `(n_k, r_k)` per axis, CP's weights then its factors, TT's cores
/// `(r_k, n_k, r_{k+1})`.
#[allow(dead_code, reason = "only the factorised parity binaries use it")]
pub fn factorized_params(f: Factorization, r: usize) -> Vec<FactorParam> {
    let param = |name: String, path: String, mode_axis| FactorParam {
        name,
        path,
        mode_axis,
    };
    let factor = |k: usize, variant: &str, field: &str, axis| {
        let mode_axis = (2..r - 1).contains(&k).then_some(axis);
        param(
            format!("weight.factors.factor_{k}"),
            format!("{variant}.{field}.{k}"),
            mode_axis,
        )
    };
    let (variant, head, field, axis) = match f {
        Factorization::Tucker => ("Tucker", Some(("weight.core", "core")), "factors", 0),
        Factorization::Cp => ("Cp", Some(("weight.weights", "weights")), "factors", 0),
        Factorization::Tt => ("Tt", None, "cores", 1),
    };
    head.map(|(name, path)| param(name.into(), format!("{variant}.{path}"), None))
        .into_iter()
        .chain((0..r).map(|k| factor(k, variant, field, axis)))
        .collect()
}

/// A complex parameter's gradient, its real and imaginary parts, in 2.0.0's layout: (re, im)
/// as a trailing axis, and `mode` (`(axis, k)`, a mode axis of `k` centred entries) back in
/// centred order.
#[allow(dead_code, reason = "only the factorised parity binaries use it")]
pub fn complex_to_fixture(
    re: ArrayD<f64>,
    im: ArrayD<f64>,
    mode: Option<(usize, usize)>,
) -> ArrayD<f64> {
    let last = Axis(re.ndim());
    let (re, im) = (re.insert_axis(last), im.insert_axis(last));
    let a = concatenate(last, &[re.view(), im.view()]).unwrap();
    match mode {
        Some((axis, k)) => to_centred(&a, axis, k),
        None => a,
    }
}
