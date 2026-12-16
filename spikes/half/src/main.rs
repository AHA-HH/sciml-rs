//! Library CM1.7e: Burn 0.23.0-pre.2's f16 and bf16 on the FNO's operations, each against
//! the same operation in f32 on the same inputs, on whichever device the features select
//! (`Device::default()`: cuda > metal > flex). Prints Markdown tables; the error is D3's
//! max |a − e| / max |e| over the tensor. F32 as the "half" dtype is the harness's control.
//! Three parts (see `../REPORT.md`): operations cast on an f32 device; 2.0.0's spectral
//! layer in 1D written out; the whole FNO in a child process whose device's default float
//! dtype is the half one (`Device::configure` works once per process).

use std::{
    panic::{self, AssertUnwindSafe},
    path::Path,
};

use burn::{
    module::{ModuleMapper, ModuleVisitor, Param},
    optim::{GradientsParams, SgdConfig},
    prelude::*,
    tensor::{DType, Distribution, FloatDType, signal},
};
use sciml_rs::neural_operators::{
    layers::spectral_convolution::SpectralConv,
    models::fno::{FNO, FNOConfig},
};

/// Casts every float parameter.
struct Cast(FloatDType);
impl ModuleMapper for Cast {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let dt = self.0;
        p.map(|t| t.cast(dt))
    }
}

/// Every float parameter's values, in visiting order, and their dtype (the last one's; one
/// dtype for every parameter here).
struct Values(Vec<Vec<f64>>, Option<DType>);
impl ModuleVisitor for Values {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        self.1 = Some(p.val().dtype());
        self.0.push(host(p.val()));
    }
}

/// Every float parameter's gradient (empty if it has none), in visiting order.
struct Grads<'a>(&'a GradientsParams, Vec<Vec<f64>>);
impl ModuleVisitor for Grads<'_> {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        self.1
            .push(self.0.get::<D>(p.id).map(host).unwrap_or_default());
    }
}

/// Registers the next stored gradient, uploaded in f32 and divided by `scale`, under each
/// visited parameter's id.
struct Register<'a>(
    &'a mut GradientsParams,
    std::vec::IntoIter<Vec<f64>>,
    Device,
    f64,
);
impl ModuleVisitor for Register<'_> {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        let g = self.1.next().expect("a gradient");
        let t = upload(g, p.val().dims(), &self.2);
        self.0.register(p.id, t.div_scalar(self.3));
    }
}

/// Replaces every float parameter, in visiting order, by the next stored vector in `dt`, as
/// a fresh leaf (tracked on an autodiff device).
struct Load<'a>(std::slice::Iter<'a, Vec<f64>>, FloatDType, Device);
impl ModuleMapper for Load<'_> {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (v, dt) = (self.0.next().expect("a stored parameter").clone(), self.1);
        p.map(|t| upload(v, t.dims(), &self.2).cast(dt).require_grad())
    }
}

fn host<const D: usize>(t: Tensor<D>) -> Vec<f64> {
    t.cast(FloatDType::F32).into_data().iter::<f64>().collect()
}

/// `v` as an f32 tensor, whatever the device's default float dtype.
fn upload<const D: usize>(v: Vec<f64>, shape: [usize; D], dev: &Device) -> Tensor<D> {
    let v: Vec<f32> = v.into_iter().map(|x| x as f32).collect();
    Tensor::from_data(TensorData::new(v, shape), (dev, DType::F32))
}

/// D3's error: max |a − e| / max |e|; NaN if a holds a NaN, inf if the lengths differ.
fn d3(a: &[f64], e: &[f64]) -> f64 {
    if a.len() != e.len() {
        return f64::INFINITY;
    }
    if a.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let num = a
        .iter()
        .zip(e)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    num / e.iter().map(|y| y.abs()).fold(0.0, f64::max)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Per parameter, the half gradients `g` against f32's `e`: how many are at least 50 %
/// wrong, and the worst (a NaN error counted worst), with its size and its largest values.
fn per_parameter(g: &[Vec<f64>], e: &[Vec<f64>]) -> String {
    let errs: Vec<f64> = g.iter().zip(e).map(|(a, e)| d3(a, e)).collect();
    let rank = |e: f64| if e.is_nan() { f64::INFINITY } else { e };
    let wrong = errs.iter().filter(|&&x| rank(x) >= 0.5).count();
    let (i, err) = errs
        .iter()
        .enumerate()
        .max_by(|a, b| rank(*a.1).total_cmp(&rank(*b.1)))
        .unwrap();
    format!(
        "; {wrong} of {} parameters ≥ 50 % wrong; worst {i} ({} values, max abs gradient f32 {:.1e}, half {:.1e}): {err:.2e}",
        e.len(),
        e[i].len(),
        max_abs(&e[i]),
        max_abs(&g[i]),
    )
}

/// A probe's result: the half tensor `h` against the f32 one `e`, and `h`'s dtype.
fn score<const D: usize>(h: Tensor<D>, e: Tensor<D>) -> (f64, DType) {
    let out = h.dtype();
    (d3(&host(h), &host(e)), out)
}

/// [`score`] of a complex pair `(re, im)`.
fn score_pair<const D: usize>(
    h: (Tensor<D>, Tensor<D>),
    e: (Tensor<D>, Tensor<D>),
) -> (f64, DType) {
    let out = h.0.dtype();
    let flat = |(re, im): (Tensor<D>, Tensor<D>)| [host(re), host(im)].concat();
    (d3(&flat(h), &flat(e)), out)
}

/// Runs one probe and prints its row: the error and the result's dtype, or the panic (the
/// panic hook silenced for the probe only, so the harness's own panics still print).
fn probe(name: &str, dt: FloatDType, f: impl FnOnce() -> (f64, DType)) {
    probe_noted(name, dt, || {
        let (e, out) = f();
        (e, out, String::new())
    });
}

/// [`probe`] whose closure also returns a note, appended to the row's name.
fn probe_noted(name: &str, dt: FloatDType, f: impl FnOnce() -> (f64, DType, String)) {
    let hook = panic::take_hook();
    panic::set_hook(Box::new(|_| {}));
    let result = panic::catch_unwind(AssertUnwindSafe(f));
    panic::set_hook(hook);
    let (cell, note) = match result {
        Ok((e, out, note)) => (format!("{e:.2e} | {out:?}"), note),
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            let msg: String = msg.lines().next().unwrap_or("").chars().take(200).collect();
            (
                format!("panic: {} | –", msg.replace('|', "/")),
                String::new(),
            )
        }
    };
    println!("| {name}{note} | {dt:?} | {cell} |");
}

fn normal<const D: usize>(shape: [usize; D], dev: &Device) -> Tensor<D> {
    Tensor::random(shape, Distribution::Normal(0.0, 1.0), dev)
}

fn fno_config() -> FNOConfig {
    FNOConfig::new(vec![8, 8], 1, 1)
        .with_hidden_channels(16)
        .with_n_layers(4)
}

fn ops(dt: FloatDType, dev: &Device) {
    probe("matmul 64×96·96×48", dt, || {
        let (a, b) = (normal([64, 96], dev), normal([96, 48], dev));
        score(a.clone().cast(dt).matmul(b.clone().cast(dt)), a.matmul(b))
    });
    for n in [64, 65] {
        probe(&format!("rfft n={n}"), dt, || {
            let x = normal([4, 8, n], dev);
            let h = signal::rfft(x.clone().cast(dt), 2, Some(n));
            score_pair(h, signal::rfft(x, 2, Some(n)))
        });
        probe(&format!("irfft n={n}"), dt, || {
            let (re, im) = signal::rfft(normal([4, 8, n], dev), 2, Some(n));
            let h = signal::irfft(re.clone().cast(dt), im.clone().cast(dt), 2, Some(n));
            score(h, signal::irfft(re, im, 2, Some(n)))
        });
        probe(&format!("cfft n={n}"), dt, || {
            let (re, im) = (normal([4, 8, n], dev), normal([4, 8, n], dev));
            let h = signal::cfft(re.clone().cast(dt), im.clone().cast(dt), 2, Some(n));
            score_pair(h, signal::cfft(re, im, 2, Some(n)))
        });
    }
    probe("SpectralConv 2D 8→8, modes 6×6, 32²", dt, || {
        let sc = SpectralConv::<4>::new(dev, 8, 8, &[6, 6]);
        let x = normal([2, 8, 32, 32], dev);
        let e = sc.forward(x.clone());
        score(sc.map(&mut Cast(dt)).forward(x.cast(dt)), e)
    });
    for s in [32, 64] {
        probe(
            &format!("FNO 2D forward (16 ch, 4 layers, 8×8 modes), {s}²"),
            dt,
            || {
                let m: FNO<4> = fno_config().init(dev);
                let x = normal([4, s, s, 1], dev);
                let e = m.forward(x.clone());
                score(m.map(&mut Cast(dt)).forward(x.cast(dt)), e)
            },
        );
    }
}

/// Where a 1D spectral layer runs in `dt`: 2.0.0's `half` (everything), its `mixed` (all
/// but the rfft), and both FFTs in f32 with the contraction in `dt` (what Burn's GPU
/// backends allow: their FFT kernels take f32 and f64 only).
const BLOCKS: [(&str, bool, bool); 3] = [
    ("2.0.0 `half` (all half)", true, true),
    ("2.0.0 `mixed` (rfft f32, rest half)", false, true),
    ("FFTs f32, contraction half", false, false),
];
const SHAPE_1D: [usize; 3] = [4, 8, 64];
const K1: usize = 16;

/// 2.0.0's `SpectralConv.forward` in 1D, written out, on `x` `[b, c, n]` with the weights
/// `[c, c, k]` (f32, cast inside, as autocast's master weights); the rfft and the irfft in
/// `dt` or f32 as asked, the spectrum's contraction in `dt`; the output in f32.
fn block_1d(
    x: Tensor<3>,
    wr: Tensor<3>,
    wi: Tensor<3>,
    dt: FloatDType,
    rfft_half: bool,
    irfft_half: bool,
) -> Tensor<3> {
    let [b, c, n] = x.dims();
    let k = wr.dims()[2];
    let (xr, xi) = if rfft_half {
        signal::rfft(x.cast(dt), 2, Some(n))
    } else {
        let (r, i) = signal::rfft(x, 2, Some(n));
        (r.cast(dt), i.cast(dt))
    };
    let (xr, xi) = (
        xr.slice([0..b, 0..c, 0..k]).unsqueeze_dim::<4>(2),
        xi.slice([0..b, 0..c, 0..k]).unsqueeze_dim::<4>(2),
    );
    let (wr, wi) = (
        wr.cast(dt).unsqueeze_dim::<4>(0),
        wi.cast(dt).unsqueeze_dim::<4>(0),
    );
    let or = (xr.clone() * wr.clone() - xi.clone() * wi.clone()).sum_dim(1);
    let oi = (xr * wi + xi * wr).sum_dim(1);
    let pad = Tensor::<3>::zeros([b, c, n / 2 + 1 - k], &or.device()).cast(dt);
    let or = Tensor::cat(vec![or.squeeze_dim::<3>(1), pad.clone()], 2);
    let oi = Tensor::cat(vec![oi.squeeze_dim::<3>(1), pad], 2);
    if irfft_half {
        signal::irfft(or, oi, 2, Some(n)).cast(FloatDType::F32)
    } else {
        let f32 = FloatDType::F32;
        signal::irfft(or.cast(f32), oi.cast(f32), 2, Some(n))
    }
}

/// [`BLOCKS`]: the forward against the crate's f32 `SpectralConv` with the same weights,
/// and the weights' gradients of Σ out² against [`block_1d`]'s in f32.
fn blocks_1d(dt: FloatDType, dev: &Device) {
    let [b, c, n] = SHAPE_1D;
    let sc = SpectralConv::<3>::new(dev, c, c, &[K1]);
    let mut w = Values(Vec::new(), None);
    sc.visit(&mut w); // weights_re[0], weights_im[0]: [in, out, k]
    let (w_re, w_im) = (&w.0[0], &w.0[1]);
    let x = normal([b, c, n], dev);
    let e = sc.forward(x.clone());
    let ad = dev.clone().autodiff();
    let grads = |dt, rh, ih| {
        let leaf = |v: &Vec<f64>| upload(v.clone(), [c, c, K1], &ad).require_grad();
        let (wr, wi) = (leaf(w_re), leaf(w_im));
        let x = upload(host(x.clone()), SHAPE_1D, &ad);
        let g = block_1d(x, wr.clone(), wi.clone(), dt, rh, ih)
            .square()
            .sum()
            .backward();
        [host(wr.grad(&g).unwrap()), host(wi.grad(&g).unwrap())].concat()
    };
    for (name, rh, ih) in BLOCKS {
        probe(&format!("{name}: SpectralConv 1D forward"), dt, || {
            let w = |v: &Vec<f64>| upload(v.clone(), [c, c, K1], dev);
            score(block_1d(x.clone(), w(w_re), w(w_im), dt, rh, ih), e.clone())
        });
        probe(
            &format!("{name}: SpectralConv 1D weight gradients"),
            dt,
            || {
                let ge = grads(FloatDType::F32, false, false);
                (d3(&grads(dt, rh, ih), &ge), DType::F32)
            },
        );
    }
}

/// The gradients of `scale` × the loss of `m` on `(x, y)`, and the same as Burn's optimiser
/// takes them.
fn gradients(
    m: &FNO<4>,
    x: Tensor<4>,
    y: Tensor<4>,
    scale: f64,
) -> (Vec<Vec<f64>>, GradientsParams) {
    let loss = (m.forward(x) - y).square().mean().mul_scalar(scale);
    let gp = GradientsParams::from_grads(loss.backward(), m);
    let mut g = Grads(&gp, Vec::new());
    m.visit(&mut g);
    (g.1, gp)
}

fn values(m: &FNO<4>) -> Values {
    let mut v = Values(Vec::new(), None);
    m.visit(&mut v);
    v
}

/// The training loss of `m` on `(x, y)`.
fn loss(m: &FNO<4>, x: Tensor<4>, y: Tensor<4>) -> f64 {
    host((m.forward(x) - y).square().mean())[0]
}

/// The FNO with the weights `w` in `dt` on the autodiff device `ad`.
fn load(dt: FloatDType, w: &[Vec<f64>], ad: &Device) -> FNO<4> {
    let m: FNO<4> = fno_config().init(ad);
    m.map(&mut Load(w.iter(), dt, ad.clone()))
}

/// θ₁ − θ₀ over every parameter, concatenated.
fn update(before: &[Vec<f64>], after: &[Vec<f64>]) -> Vec<f64> {
    let (b, a) = (before.concat(), after.concat());
    b.iter().zip(&a).map(|(b, a)| a - b).collect()
}

/// Little-endian: the vector count, then each vector's length and values.
fn save(path: &Path, vecs: &[Vec<f64>]) {
    let mut b = (vecs.len() as u64).to_le_bytes().to_vec();
    for v in vecs {
        b.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| b.extend(x.to_le_bytes()));
    }
    std::fs::write(path, b).expect("write the vectors");
}

fn read(path: &Path) -> Vec<Vec<f64>> {
    let b = std::fs::read(path).expect("read the vectors");
    let mut at = 0;
    let mut word = || {
        at += 8;
        u64::from_le_bytes(b[at - 8..at].try_into().unwrap())
    };
    let n = word();
    (0..n)
        .map(|_| (0..word()).map(|_| f64::from_bits(word())).collect())
        .collect()
}

/// Plain SGD (θ − lr·g, linear in the gradient, so its step shows the gradient's error;
/// Adam's first step is close to lr·sign(g) and would hide it).
const LR: f64 = 0.1;
const S: [usize; 4] = [4, 32, 32, 1];
const S64: [usize; 4] = [4, 64, 64, 1];
/// The training-step arms: name, and the loss scale of the autocast arms (`None`: the
/// weights in half). 2.0.0's `Trainer(mixed_precision=True)` is autocast without a scale;
/// 2^10 is a static scale in the manner of torch's `GradScaler`.
const ARMS: [(&str, Option<f64>); 3] = [
    ("all half (weights half)", None),
    ("autocast (half fwd/bwd, f32 master)", Some(1.0)),
    ("autocast, loss scale 2^10", Some(1024.0)),
];
const DTYPES: [(&str, FloatDType); 3] = [
    ("f32", FloatDType::F32),
    ("f16", FloatDType::F16),
    ("bf16", FloatDType::BF16),
];

/// What the f32 parent computes and its half children compare against.
struct Reference {
    weights: Vec<Vec<f64>>,
    grads: Vec<Vec<f64>>,
    /// x, y, out, x64, out64.
    data: [Vec<f64>; 5],
}

impl Reference {
    fn compute(ad: &Device) -> Self {
        let m: FNO<4> = fno_config().init(ad);
        let (x, y, x64) = (normal(S, ad), normal(S, ad), normal(S64, ad));
        let out = host(m.forward(x.clone()));
        let out64 = host(m.forward(x64.clone()));
        let (grads, _) = gradients(&m, x.clone(), y.clone(), 1.0);
        let data = [host(x), host(y), out, host(x64), out64];
        Self {
            weights: values(&m).0,
            grads,
            data,
        }
    }

    fn save(&self, path: &Path) {
        let mut v = self.data.to_vec();
        v.extend(self.weights.iter().cloned());
        v.extend(self.grads.iter().cloned());
        save(path, &v);
    }

    fn read(path: &Path) -> Self {
        let mut v = read(path);
        let p = (v.len() - 5) / 2;
        let grads = v.split_off(5 + p);
        let weights = v.split_off(5);
        Self {
            weights,
            grads,
            data: v.try_into().unwrap(),
        }
    }
}

/// Whole-model probes in a process whose device's default float dtype is `dt`, so every
/// tensor the crate creates (the spectral layer's zeros) is in `dt` too. Each training arm's
/// θ₁ is written to `<path>.<arm>` for the parent to evaluate in f32.
fn whole_model(dt: FloatDType, path: &Path, dev: &Device) {
    let r = Reference::read(path);
    let ad = dev.clone().autodiff();
    let input = |v: &Vec<f64>, s| upload(v.clone(), s, &ad).cast(dt);
    let [x, y, out, x64, out64] = &r.data;
    for (name, x, s, e) in [("32²", x, S, out), ("64²", x64, S64, out64)] {
        probe(&format!("FNO 2D forward, {name}"), dt, || {
            let h = load(dt, &r.weights, &ad).forward(input(x, s));
            let out = h.dtype();
            (d3(&host(h), e), out)
        });
    }
    let (x, y) = (input(x, S), input(y, S));
    probe_noted("FNO backward: every gradient", dt, || {
        let (g, _) = gradients(&load(dt, &r.weights, &ad), x.clone(), y.clone(), 1.0);
        let missing = g.iter().filter(|g| g.is_empty()).count();
        assert!(missing == 0, "{missing} parameters without a gradient");
        let note = per_parameter(&g, &r.grads);
        (d3(&g.concat(), &r.grads.concat()), dt.into(), note)
    });
    for (k, (name, scale)) in ARMS.into_iter().enumerate() {
        probe_noted(
            &format!("one SGD step, {name}: θ₁ − θ₀ vs f32's"),
            dt,
            || {
                let h = load(dt, &r.weights, &ad);
                let scale_ = scale.unwrap_or(1.0);
                let (g, gp) = gradients(&h, x.clone(), y.clone(), scale_);
                let unscaled: Vec<Vec<f64>> = g
                    .iter()
                    .map(|g| g.iter().map(|v| v / scale_).collect())
                    .collect();
                let note = per_parameter(&unscaled, &r.grads);
                // θ₀: the arm's own (half weights, or the f32 master).
                let (theta0, theta1, out) = match scale {
                    None => {
                        let h0 = values(&h).0;
                        let v = values(&SgdConfig::new().init().step(LR, h, gp));
                        (h0, v.0, v.1.unwrap())
                    }
                    Some(scale) => {
                        let master = load(FloatDType::F32, &r.weights, &ad);
                        let m0 = values(&master);
                        assert!(
                            d3(&m0.0.concat(), &r.weights.concat()) == 0.0,
                            "the master weights are not f32's"
                        );
                        let mut gp = GradientsParams::new();
                        let reg = &mut Register(&mut gp, g.into_iter(), dev.clone(), scale);
                        master.visit(reg);
                        let v = values(&SgdConfig::new().init().step(LR, master, gp));
                        (r.weights.clone(), v.0, v.1.unwrap())
                    }
                };
                let bad = theta1.iter().flatten().filter(|v| !v.is_finite()).count();
                assert!(bad == 0, "{bad} non-finite parameters after the step");
                save(&path.with_extension(k.to_string()), &theta1);
                let e: Vec<f64> = r.grads.concat().iter().map(|g| -LR * g).collect();
                (d3(&update(&theta0, &theta1), &e), out, note)
            },
        );
    }
}

/// The parent's rows for one child: each arm's one-step loss decrease, evaluated in f32,
/// against f32's own step from the loss `l0`.
fn steps(dt: &str, path: &Path, r: &Reference, ad: &Device, l0: f64, f32_decrease: f64) {
    let [x, y, ..] = &r.data;
    let (x, y) = (upload(x.clone(), S, ad), upload(y.clone(), S, ad));
    for (k, (name, _)) in ARMS.into_iter().enumerate() {
        let file = path.with_extension(k.to_string());
        if let Ok(true) = file.try_exists() {
            let l1 = loss(
                &load(FloatDType::F32, &read(&file), ad),
                x.clone(),
                y.clone(),
            );
            let err = ((l0 - l1 - f32_decrease) / f32_decrease).abs();
            println!("| one SGD step, {name}: loss decrease (f32 eval) | {dt} | {err:.2e} | – |");
            let _ = std::fs::remove_file(file);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dev = Device::default();
    if let [_, flag, dt, path] = &args[..] {
        assert_eq!(flag, "--child");
        let (_, dt) = DTYPES
            .into_iter()
            .find(|(name, _)| name == dt)
            .unwrap_or_else(|| panic!("unknown dtype {dt}"));
        dev.configure(dt).expect("a half default float dtype");
        whole_model(dt, path.as_ref(), &dev);
        return;
    }
    dev.seed(7);
    println!("device: {dev:?}\n");
    println!("Operations, inputs and parameters cast on an f32 device:\n");
    println!("| probe | dtype | D3 error vs f32 | result dtype |");
    println!("|---|---|---|---|");
    for (_, dt) in DTYPES {
        ops(dt, &dev);
        blocks_1d(dt, &dev);
    }
    let ad = dev.clone().autodiff();
    let r = Reference::compute(&ad);
    let path = std::env::temp_dir().join(format!("half_spike_{}.ref", std::process::id()));
    r.save(&path);
    // f32's own step, the yardstick of every arm.
    let [x, y, ..] = &r.data;
    let (x, y) = (upload(x.clone(), S, &ad), upload(y.clone(), S, &ad));
    let m = load(FloatDType::F32, &r.weights, &ad);
    let (_, gp) = gradients(&m, x.clone(), y.clone(), 1.0);
    let l0 = loss(&m, x.clone(), y.clone());
    let f32_decrease = l0 - loss(&SgdConfig::new().init().step(LR, m, gp), x, y);
    println!("\nThe whole FNO on a device whose default float dtype is the half one");
    println!("(f32's one-step loss decrease: {f32_decrease:.3e} from {l0:.4}, SGD lr {LR}):\n");
    println!("| probe | dtype | D3 error vs f32 | result dtype |");
    println!("|---|---|---|---|");
    for (dt, _) in DTYPES {
        let exe = std::env::current_exe().expect("this binary");
        let status = std::process::Command::new(exe)
            .args(["--child", dt, path.to_str().unwrap()])
            .status()
            .expect("run the child");
        if !status.success() {
            println!("| child {dt} | – | exited {status} | – |");
        }
        steps(dt, &path, &r, &ad, l0, f32_decrease);
    }
    let _ = std::fs::remove_file(&path);
}
