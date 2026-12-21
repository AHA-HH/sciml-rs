//! Library CM1.5a: 2.0.0's `FNO`, end to end, against the crate's `FNO` built from
//! `FNOConfig`'s options: the grid embedding, the lifting, each layer's centred spectral
//! convolution (converted to corners at load, D5) with its bias, the block parts, and the
//! projection, through one map built from the configuration.

use std::collections::BTreeMap;

use burn::{
    module::{Module, ModuleVisitor, Param},
    prelude::*,
    tensor::Gradients,
};
use ndarray::{ArrayD, Axis};
use sciml_rs::neural_operators::models::fno::{FNO, FNOConfig};

use crate::{
    fno_map::{block_parts, leak, lift_project, to_channels_first, to_channels_last},
    parity_common::{
        Conversion, Fixture, MapEntry, Precision, Take, centred_to_corners, check_d3,
        complex_to_fixture, factorized_params, load_into, rel_max_error, rel_max_error_host,
        to_corners,
    },
};

/// A fixture's configuration, as `generate.py`'s `CONFIGS`.
pub struct Case {
    /// The fixture's name without `_f32` / `_f64`.
    pub stem: &'static str,
    /// 2.0.0's `in_channels`, `out_channels`, `hidden_channels`, `n_layers`.
    pub data: usize,
    pub out: usize,
    pub hidden: usize,
    pub n_layers: usize,
    /// 2.0.0's `n_modes` (both signs on a non-last axis; the last halved by 2.0.0).
    pub n_modes: &'static [usize],
    /// 2.0.0's `max_n_modes` (the last axis as stored, not halved), if set.
    pub max_n_modes: Option<&'static [usize]>,
    /// The options on top of 2.0.0's defaults ([`defaults`]); the map follows them.
    pub options: fn(FNOConfig) -> FNOConfig,
    /// 2.0.0's `forward(x, output_shape=…)`.
    pub output_shape: OutputShape,
}

/// 2.0.0's `output_shape` argument of `FNO.forward`.
#[derive(Clone, Copy)]
pub enum OutputShape {
    /// `None`: every layer on its own extents.
    Own,
    /// A tuple: the last layer's shape (library CM1.5b).
    Last(&'static [usize]),
    /// A list: one shape or `None` per layer (library CM1.9b3).
    PerLayer(&'static [Option<&'static [usize]>]),
}

/// 2.0.0's `FNO` defaults: the crate's preset, [`FNOConfig::with_neuralop_defaults`], so
/// every fixture of the family checks the preset itself (library CM1.8a).
pub fn defaults(c: FNOConfig) -> FNOConfig {
    c.with_neuralop_defaults()
}

/// 2.0.0's defaults, `FNO(n_modes=(8,), in=1, out=1, hidden=8)` on (2, 1, 64): Burgers-shaped.
pub const FNO1D: Case = Case {
    stem: "fno1d",
    data: 1,
    out: 1,
    hidden: 8,
    n_layers: 4,
    n_modes: &[8],
    max_n_modes: None,
    options: |c| c,
    output_shape: OutputShape::Own,
};

/// 2.0.0's defaults, `FNO(n_modes=(4, 4), in=1, out=1, hidden=8)` on (2, 1, 32, 32):
/// Darcy-shaped.
pub const FNO2D: Case = Case {
    stem: "fno2d",
    n_modes: &[4, 4],
    ..FNO1D
};

/// 2.0.0's `TFNO(n_modes=(8, 8), in=1, out=1, hidden=8, n_layers=2)` on (2, 1, 32, 32): its
/// `FNO` with Tucker spectral weights of rank 0.1, as [`FNOConfig::with_tfno_defaults`]
/// (library CM2.1b; `tools/parity/generate_factorized.py`).
pub const TFNO2D: Case = Case {
    stem: "tfno2d",
    n_layers: 2,
    n_modes: &[8, 8],
    options: FNOConfig::with_tfno_defaults,
    ..FNO2D
};

/// [`TFNO2D`] under `max_n_modes=(9, 12)` with `n_modes=(8, 9)`: an odd stored count on the
/// centred axis, an odd kept count (5) on the last, so every layer slices its stored
/// factors (`with_modes`; library CM1.9b3, `tfno2d_max_modes`).
pub const TFNO2D_MAX_MODES: Case = Case {
    stem: "tfno2d_max_modes",
    n_modes: &[8, 9],
    max_n_modes: Some(&[9, 12]),
    ..TFNO2D
};

/// [`TFNO2D_MAX_MODES`] with an odd centred count, `n_modes=(7, 9)`: 2.0.0 keeps
/// frequencies −3..3 of the stored 9, the crate's corners of 4 keep −4..3, and the stored
/// −4 row is a weight (without `max_n_modes` it is the conversion's zero row), so the crate
/// cannot load it (library CM1.9b3, `tfno2d_odd`: a limit of D5's corners).
pub const TFNO2D_ODD: Case = Case {
    stem: "tfno2d_odd",
    n_modes: &[7, 9],
    ..TFNO2D_MAX_MODES
};

impl Case {
    /// The crate's configuration: 2.0.0's counts per corner (CM1.2), `K − K/2` on a
    /// non-last axis; on the last `n // 2 + 1` used, and `max_n_modes` as stored.
    pub fn config(&self) -> FNOConfig {
        let config = FNOConfig::new(used_modes(self.n_modes), self.data, self.out)
            .with_hidden_channels(self.hidden)
            .with_n_layers(self.n_layers)
            .with_max_modes(self.max_n_modes.map(|m| corners(m, |k| k)));
        (self.options)(defaults(config))
    }
}

/// 2.0.0's `n_modes` as the crate's modes per corner, the last axis `n // 2 + 1`.
pub fn used_modes(n_modes: &[usize]) -> Vec<usize> {
    corners(n_modes, |k| k / 2 + 1)
}

/// 2.0.0's `counts` per corner, `K − K/2` on a non-last axis; `last` of the last one.
fn corners(counts: &[usize], last: fn(usize) -> usize) -> Vec<usize> {
    let (rest, &[k]) = counts.split_at(counts.len() - 1) else {
        unreachable!("split_at(len - 1) leaves one count")
    };
    rest.iter().map(|k| k - k / 2).chain([last(k)]).collect()
}

/// The conversions of the opened fixture for its load: each layer's centred weight to
/// corners (`fno_blocks.convs.<l>.weight.corner<c>`; separable with a leading axis of 1), or
/// a factorised weight's mode rows to corner order (library CM2.1b), and its bias
/// `(W, 1, …)` to `[W]`. `blocks` is the 2.0.0 name of the `FNOBlocks`, `"fno_blocks"` in an
/// `FNO`.
pub fn convert(
    fixture: &mut Fixture,
    config: &FNOConfig,
    d: usize,
    blocks: &str,
) -> Vec<Conversion> {
    let mut converted = Vec::new();
    for l in 0..config.n_layers {
        if let Some(f) = config.factorization {
            for p in factorized_params(f, d + 2) {
                if let Some(axis) = p.mode_axis {
                    let name = format!("{blocks}.convs.{l}.{}", p.name);
                    let a = fixture.array(&format!("param.{name}"));
                    converted.push(Conversion::whole(&name, to_corners(&a, axis)));
                }
            }
        } else {
            let name = format!("{blocks}.convs.{l}.weight.tensor");
            let mut weight = fixture.array(&format!("param.{name}"));
            if config.separable == Some(true) {
                weight = weight.insert_axis(Axis(0));
            }
            let parts = centred_to_corners(weight, d)
                .into_iter()
                .enumerate()
                .map(|(c, a)| (format!("{blocks}.convs.{l}.weight.corner{c}"), a))
                .collect();
            converted.push(Conversion { from: name, parts });
        }
        let name = format!("{blocks}.convs.{l}.bias");
        let bias = fixture.array(&format!("param.{name}"));
        let bias: ArrayD<f64> = bias.flatten().to_owned().into_dyn();
        converted.push(Conversion::whole(&name, bias));
    }
    converted
}

/// The whole map, from 2.0.0's `FNO` names to the crate's `FNO` paths, for `config`: a
/// factorised layer's parameters under Burn's variant name (library CM2.1b).
fn map(config: &FNOConfig, d: usize) -> Vec<MapEntry> {
    let mut m = lift_project(config, "");
    m.extend(layers(config, d));
    m
}

/// [`map`]'s Fourier layers: the convolutions with their biases, then the block parts.
pub fn layers(config: &FNOConfig, d: usize) -> Vec<MapEntry> {
    let mut m = Vec::new();
    let complex = |m: &mut Vec<MapEntry>, from: String, to: String| {
        let from = leak(from);
        m.push((from, leak(format!("{to}.re")), Take::Re));
        m.push((from, leak(format!("{to}.im")), Take::Im));
    };
    for l in 0..config.n_layers {
        if let Some(f) = config.factorization {
            for p in factorized_params(f, d + 2) {
                complex(
                    &mut m,
                    format!("fno_blocks.convs.{l}.{}", p.name),
                    format!("conv.{l}.factorized.{}", p.path),
                );
            }
        } else {
            for c in 0..1 << (d - 1) {
                let from = leak(format!("fno_blocks.convs.{l}.weight.corner{c}"));
                m.push((from, leak(format!("conv.{l}.weights_re.{c}")), Take::Re));
                m.push((from, leak(format!("conv.{l}.weights_im.{c}")), Take::Im));
            }
        }
        // 2.0.0's convolutions always have a bias here (`defaults`).
        let from = leak(format!("fno_blocks.convs.{l}.bias"));
        m.push((from, leak(format!("conv_biases.{l}")), Take::Whole));
    }
    m.extend(block_parts(config, ""));
    m
}

/// A load of a fixture into the crate's `FNO`, not yet applied: a control corrupts its
/// `map` or `converted` before [`Load::run`].
pub struct Load<const R: usize> {
    /// 2.0.0's names to the `FNO`'s paths.
    pub map: Vec<MapEntry>,
    /// The fixture's parameters converted for this load (the centred weights and biases).
    pub converted: Vec<Conversion>,
    fno: FNO<R>,
    fixture: Fixture,
    output_shape: OutputShape,
    device: Device,
}

/// `case`'s fixture in `precision`, opened and converted, with its map and an `FNO` of its
/// configuration on `device`.
pub fn load<const R: usize>(case: &Case, precision: Precision, device: &Device) -> Load<R> {
    let d = R - 2;
    let config = case.config();
    let mut fixture = Fixture::open_as(case.stem, precision);
    Load {
        map: map(&config, d),
        converted: convert(&mut fixture, &config, d, "fno_blocks"),
        fno: config.init::<R>(device),
        fixture,
        output_shape: case.output_shape,
        device: device.clone(),
    }
}

impl<const R: usize> Load<R> {
    /// Loads the fixture into the `FNO` and runs it on the fixture's input: the output,
    /// channels first, and the open fixture.
    ///
    /// # Panics
    /// If the load is incomplete (`load_into`).
    pub fn run(self) -> (Tensor<R>, Fixture) {
        let (y, fixture, _) = self.run_with_model();
        (y, fixture)
    }

    /// As [`Load::run`], also returning the loaded `FNO`.
    pub fn run_with_model(mut self) -> (Tensor<R>, Fixture, FNO<R>) {
        load_into(&mut self.fno, &mut self.fixture, &self.map, &self.converted);
        let x = to_channels_last(self.fixture.input::<R>(&self.device));
        let y = match self.output_shape {
            OutputShape::Own => self.fno.forward(x),
            OutputShape::Last(shape) => self.fno.forward_with_output_shape(x, shape),
            OutputShape::PerLayer(shapes) => self.fno.forward_with_layer_output_shapes(x, shapes),
        };
        (to_channels_first(y), self.fixture, self.fno)
    }
}

/// Every float parameter's gradient by its Burn path.
struct GradsByPath<'a> {
    grads: &'a Gradients,
    path: Vec<String>,
    found: BTreeMap<String, ArrayD<f64>>,
}

impl ModuleVisitor for GradsByPath<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(g) = param.val().grad(self.grads) {
            let shape = g.dims().to_vec();
            let v = g
                .into_data()
                .convert::<f64>()
                .try_into_vec::<f64>()
                .unwrap();
            let a = ArrayD::from_shape_vec(shape, v).unwrap();
            self.found.insert(self.path.join("."), a);
        }
    }
}

/// Asserts a factorised `case` (library CM2.1b) in `precision` within D3: the output, and
/// every parameter's gradient ([`check_gradients`]). Returns the largest gradient error.
/// `device` is the plain device; the test runs on its autodiff device.
///
/// # Panics
/// If the case is not factorised, or as [`check_gradients`].
pub fn check_with_gradients<const R: usize>(
    case: &Case,
    precision: Precision,
    device: &Device,
) -> f64 {
    let config = case.config();
    let modes = factor_modes(&config, R, "fno_blocks");
    let load = load::<R>(case, precision, &device.clone().autodiff());
    let map = load.map.clone();
    let (y, mut fixture, fno) = load.run_with_model();
    let name = format!("{}_{}", case.stem, precision.suffix());
    check_gradients(&name, precision, &fno, y, &mut fixture, &map, &modes)
}

/// The mode axis of each converted factor of a factorised `config`, by its 2.0.0 name under
/// `blocks`.
///
/// # Panics
/// If `config` is not factorised.
pub fn factor_modes(config: &FNOConfig, r: usize, blocks: &str) -> BTreeMap<String, usize> {
    let factorization = config.factorization.expect("not factorised");
    (0..config.n_layers)
        .flat_map(|l| {
            factorized_params(factorization, r)
                .into_iter()
                .filter_map(move |p| Some((format!("{blocks}.convs.{l}.{}", p.name), p.mode_axis?)))
        })
        .collect()
}

/// Asserts within D3 the output `y` of `model` and the gradient of `Σ probe · y` with respect
/// to every 2.0.0 parameter, taken from the crate's parameter of the `map` back to 2.0.0's
/// layout (a complex one from its two parts, a transposed one transposed back, a factor's mode
/// rows, `modes`, back to centred order). Prints and returns the largest gradient error.
///
/// # Panics
/// If a parameter has no gradient, or an error exceeds D3.
pub fn check_gradients<const R: usize, M: Module>(
    name: &str,
    precision: Precision,
    model: &M,
    y: Tensor<R>,
    fixture: &mut Fixture,
    map: &[MapEntry],
    modes: &BTreeMap<String, usize>,
) -> f64 {
    let output_err = rel_max_error(y.clone(), &fixture.output());
    let d3 = precision.d3();
    assert!(
        output_err <= d3,
        "{name} output: {output_err:.3e} > {d3:.0e}"
    );

    let probe: Tensor<R> = fixture.tensor("probe", &y.device());
    let grads = (y * probe).sum().backward();
    let mut by_path = GradsByPath {
        grads: &grads,
        path: Vec::new(),
        found: BTreeMap::new(),
    };
    model.visit(&mut by_path);
    let grad = |to: &str| -> ArrayD<f64> {
        by_path
            .found
            .get(to)
            .unwrap_or_else(|| panic!("{name}: no gradient at `{to}`"))
            .clone()
    };
    let mut parts: BTreeMap<&str, Vec<(&str, Take)>> = BTreeMap::new();
    for &(from, to, take) in map {
        parts.entry(from).or_default().push((to, take));
    }
    let mut worst = 0.0_f64;
    for (from, parts) in parts {
        let expected = fixture.array(&format!("grad.{from}"));
        let actual = match parts.as_slice() {
            [(to, Take::Whole)] => grad(to),
            [(to, Take::Transposed)] => grad(to).reversed_axes().as_standard_layout().to_owned(),
            [(re, Take::Re), (im, Take::Im)] => {
                let mode = modes.get(from).map(|&axis| (axis, expected.shape()[axis]));
                complex_to_fixture(grad(re), grad(im), mode)
            }
            other => panic!("{name}: `{from}` mapped as {other:?}"),
        };
        let actual = actual
            .as_standard_layout()
            .into_owned()
            .into_shape_with_order(expected.shape())
            .unwrap_or_else(|e| panic!("{name} grad.{from}: {e}"));
        let err = rel_max_error_host(&actual, &expected);
        assert!(err <= d3, "{name} grad.{from}: {err:.3e} > {d3:.0e}");
        worst = worst.max(err);
    }
    println!("{name}: output {output_err:.3e}, gradients ≤ {worst:.3e}");
    worst
}

/// Asserts `case`'s fixture in `precision` within D3 through the crate's `FNO`; prints and
/// returns the relative max error.
///
/// # Panics
/// If the load is incomplete or the error exceeds D3's bound for `precision`.
pub fn check<const R: usize>(case: &Case, precision: Precision, device: &Device) -> f64 {
    let (y, mut fixture) = load::<R>(case, precision, device).run();
    check_d3(y, &mut fixture)
}
