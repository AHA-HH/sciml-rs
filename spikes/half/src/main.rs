//! Library CM1.7e: Burn 0.23.0-pre.2's f16 and bf16 on the FNO's operations, each against
//! the same operation in f32 on the same inputs, on whichever device the features select
//! (`Device::default()`: cuda > metal > flex). The "half" side casts the f32 inputs and
//! parameters (`Tensor::cast`) on an f32 device, as a precision option of the FNO's blocks
//! would. Prints a Markdown table; the error is D3's max |a − e| / max |e| over the tensor.
//! F32 as the "half" dtype is the harness's control (every error 0). See `../REPORT.md`.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
};

use burn::{
    module::{ModuleMapper, ModuleVisitor, Param, ParamId},
    optim::{AdamConfig, GradientsParams},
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

/// Every float parameter's values, in visiting order, and its id.
struct Values(Vec<(ParamId, Vec<f64>)>);
impl ModuleVisitor for Values {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        self.0.push((p.id, host(p.val())));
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

fn host<const D: usize>(t: Tensor<D>) -> Vec<f64> {
    t.cast(FloatDType::F32).into_data().iter::<f64>().collect()
}

/// D3's error: max |a − e| / max |e|; NaN if a holds a NaN, inf if the lengths differ.
fn d3(a: &[f64], e: &[f64]) -> f64 {
    if a.len() != e.len() {
        return f64::INFINITY;
    }
    let num = a
        .iter()
        .zip(e)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    if a.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    num / e.iter().map(|y| y.abs()).fold(0.0, f64::max)
}

fn cat(a: Vec<f64>, b: Vec<f64>) -> Vec<f64> {
    [a, b].concat()
}

/// Runs one probe and prints its row: the error and the result's dtype, or the panic.
fn probe(name: &str, dt: FloatDType, f: impl FnOnce() -> (f64, DType)) {
    let cell = match catch_unwind(AssertUnwindSafe(f)) {
        Ok((e, out)) => format!("{e:.2e} | {out:?}"),
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            let msg: String = msg.lines().next().unwrap_or("").chars().take(200).collect();
            format!("panic: {} | –", msg.replace('|', "/"))
        }
    };
    println!("| {name} | {dt:?} | {cell} |");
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
        let e = a.clone().matmul(b.clone());
        let h = a.cast(dt).matmul(b.cast(dt));
        {
            let out = h.dtype();
            (d3(&host(h), &host(e)), out)
        }
    });
    for n in [64, 65] {
        probe(&format!("rfft n={n}"), dt, || {
            let x = normal([4, 8, n], dev);
            let (er, ei) = signal::rfft(x.clone(), 2, Some(n));
            let (hr, hi) = signal::rfft(x.cast(dt), 2, Some(n));
            let out = hr.dtype();
            (d3(&cat(host(hr), host(hi)), &cat(host(er), host(ei))), out)
        });
        probe(&format!("irfft n={n}"), dt, || {
            let (re, im) = signal::rfft(normal([4, 8, n], dev), 2, Some(n));
            let e = signal::irfft(re.clone(), im.clone(), 2, Some(n));
            let h = signal::irfft(re.cast(dt), im.cast(dt), 2, Some(n));
            {
                let out = h.dtype();
                (d3(&host(h), &host(e)), out)
            }
        });
        probe(&format!("cfft n={n}"), dt, || {
            let (re, im) = (normal([4, 8, n], dev), normal([4, 8, n], dev));
            let (er, ei) = signal::cfft(re.clone(), im.clone(), 2, Some(n));
            let (hr, hi) = signal::cfft(re.cast(dt), im.cast(dt), 2, Some(n));
            let out = hr.dtype();
            (d3(&cat(host(hr), host(hi)), &cat(host(er), host(ei))), out)
        });
    }
    probe("SpectralConv 2D 8→8, modes 6×6, 32²", dt, || {
        let sc = SpectralConv::<4>::new(dev, 8, 8, &[6, 6]);
        let x = normal([2, 8, 32, 32], dev);
        let e = sc.forward(x.clone());
        let h = sc.map(&mut Cast(dt)).forward(x.cast(dt));
        {
            let out = h.dtype();
            (d3(&host(h), &host(e)), out)
        }
    });
    probe(
        "FNO 2D forward (16 ch, 4 layers, 8×8 modes, 32²)",
        dt,
        || {
            let m: FNO<4> = fno_config().init(dev);
            let x = normal([4, 32, 32, 1], dev);
            let e = m.forward(x.clone());
            let h = m.map(&mut Cast(dt)).forward(x.cast(dt));
            {
                let out = h.dtype();
                (d3(&host(h), &host(e)), out)
            }
        },
    );
    probe("FNO 2D forward at 64² (n=65: s=64)", dt, || {
        let m: FNO<4> = fno_config().init(dev);
        let x = normal([4, 64, 64, 1], dev);
        let e = m.forward(x.clone());
        let h = m.map(&mut Cast(dt)).forward(x.cast(dt));
        {
            let out = h.dtype();
            (d3(&host(h), &host(e)), out)
        }
    });
}

/// Where a 1D spectral layer runs in `dt`: 2.0.0's `half` (everything), its `mixed` (all
/// but the rfft), and both FFTs in f32 with the contraction in `dt` (what Burn's GPU
/// backends allow: their FFT kernels take f32 and f64 only).
const BLOCKS: [(&str, bool, bool); 3] = [
    ("2.0.0 `half` (all half)", true, true),
    ("2.0.0 `mixed` (rfft f32, rest half)", false, true),
    ("FFTs f32, contraction half", false, false),
];
const B1: [usize; 3] = [4, 8, 64];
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
        signal::irfft(
            or.cast(FloatDType::F32),
            oi.cast(FloatDType::F32),
            2,
            Some(n),
        )
    }
}

/// [`BLOCKS`]: the forward against the crate's f32 `SpectralConv` with the same weights,
/// and the weights' gradients of Σ out² against [`block_1d`]'s in f32.
fn blocks_1d(dt: FloatDType, dev: &Device) {
    let [b, c, n] = B1;
    let sc = SpectralConv::<3>::new(dev, c, c, &[K1]);
    let mut w = Values(Vec::new());
    sc.visit(&mut w); // weights_re[0], weights_im[0]: [in, out, k]
    let x = normal([b, c, n], dev);
    let e = host(sc.forward(x.clone()));
    let ad = dev.clone().autodiff();
    let leaf = |v: &Vec<f64>| upload(v.clone(), [c, c, K1], &ad).require_grad();
    let grads = |dt, rh, ih| {
        let (wr, wi) = (leaf(&w.0[0].1), leaf(&w.0[1].1));
        let x = upload(host(x.clone()), B1, &ad);
        let g = block_1d(x, wr.clone(), wi.clone(), dt, rh, ih)
            .square()
            .sum()
            .backward();
        cat(host(wr.grad(&g).unwrap()), host(wi.grad(&g).unwrap()))
    };
    for (name, rh, ih) in BLOCKS {
        probe(&format!("{name}: SpectralConv 1D forward"), dt, || {
            let (wr, wi) = (
                upload(w.0[0].1.clone(), [c, c, K1], dev),
                upload(w.0[1].1.clone(), [c, c, K1], dev),
            );
            let h = block_1d(x.clone(), wr, wi, dt, rh, ih);
            let out = h.dtype();
            (d3(&host(h), &e), out)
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

fn values(m: &FNO<4>) -> Vec<Vec<f64>> {
    let mut v = Values(Vec::new());
    m.visit(&mut v);
    v.0.into_iter().map(|(_, v)| v).collect()
}

/// The training loss of `m` on `(x, y)`.
fn loss(m: &FNO<4>, x: Tensor<4>, y: Tensor<4>) -> f64 {
    host((m.forward(x) - y).square().mean())[0]
}

/// Replaces every float parameter, in visiting order, by the next stored vector in `dt`, on
/// the (autodiff) device.
struct Load<'a>(std::slice::Iter<'a, Vec<f64>>, FloatDType, Device);
impl ModuleMapper for Load<'_> {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (v, dt) = (self.0.next().expect("a stored parameter").clone(), self.1);
        // A fresh leaf: tracked by autodiff on an autodiff device.
        p.map(|t| upload(v, t.dims(), &self.2).cast(dt).require_grad())
    }
}

/// The FNO with the weights `w` in `dt` on the autodiff device `ad`.
fn load(dt: FloatDType, w: &[Vec<f64>], ad: &Device) -> FNO<4> {
    let m: FNO<4> = fno_config().init(ad);
    m.map(&mut Load(w.iter(), dt, ad.clone()))
}

fn upload<const D: usize>(v: Vec<f64>, shape: [usize; D], dev: &Device) -> Tensor<D> {
    let v: Vec<f32> = v.into_iter().map(|x| x as f32).collect();
    Tensor::from_data(TensorData::new(v, shape), dev)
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

const LR: f64 = 1e-3;
const S: [usize; 4] = [4, 32, 32, 1];
const S64: [usize; 4] = [4, 64, 64, 1];
/// The training-step arms: name, and the loss scale of the autocast arms (`None`: weights
/// and Adam's moments in half). 2.0.0's `Trainer(mixed_precision=True)` is autocast without
/// a scale; 2^10 is a static scale in the manner of torch's `GradScaler`.
const ARMS: [(&str, Option<f64>); 3] = [
    ("all half (weights and moments half)", None),
    ("autocast (half fwd/bwd, f32 master)", Some(1.0)),
    ("autocast, loss scale 2^10", Some(1024.0)),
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
            weights: values(&m),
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
    probe("FNO backward: every gradient", dt, || {
        let (g, _) = gradients(&load(dt, &r.weights, &ad), x.clone(), y.clone(), 1.0);
        let missing = g.iter().filter(|g| g.is_empty()).count();
        assert!(missing == 0, "{missing} parameters without a gradient");
        (d3(&g.concat(), &r.grads.concat()), dt.into())
    });
    let worst = std::cell::Cell::new(None);
    probe("FNO backward: worst parameter", dt, || {
        let (g, _) = gradients(&load(dt, &r.weights, &ad), x.clone(), y.clone(), 1.0);
        let (i, e) = g
            .iter()
            .zip(&r.grads)
            .map(|(a, e)| d3(a, e))
            .enumerate()
            .fold((0, 0.0), |m, (i, e)| if e > m.1 { (i, e) } else { m });
        worst.set(Some(i));
        (e, dt.into())
    });
    if let Some(i) = worst.get() {
        let g = &r.grads[i];
        let max = g.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        println!(
            "| (its index {i} of {}, {} values, f32 max abs gradient {max:.1e}) | {dt:?} | – | – |",
            r.grads.len(),
            g.len()
        );
    }
    for (k, (name, scale)) in ARMS.into_iter().enumerate() {
        probe(&format!("one Adam step, {name}: runs"), dt, || {
            let h = load(dt, &r.weights, &ad);
            let theta1 = match scale {
                None => {
                    let (_, gp) = gradients(&h, x.clone(), y.clone(), 1.0);
                    values(&AdamConfig::new().init().step(LR, h, gp))
                }
                Some(scale) => {
                    let (g, _) = gradients(&h, x.clone(), y.clone(), scale);
                    let master = load(FloatDType::F32, &r.weights, &ad);
                    // The half gradients, unscaled in f32, on the master's parameter ids.
                    struct Reg<'a>(
                        &'a mut GradientsParams,
                        std::vec::IntoIter<Vec<f64>>,
                        Device,
                        f64,
                    );
                    impl ModuleVisitor for Reg<'_> {
                        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
                            let g = self.1.next().expect("a gradient");
                            let t = upload(g, p.val().dims(), &self.2).cast(FloatDType::F32);
                            self.0.register(p.id, t.div_scalar(self.3));
                        }
                    }
                    let mut gp = GradientsParams::new();
                    master.visit(&mut Reg(&mut gp, g.into_iter(), dev.clone(), scale));
                    values(&AdamConfig::new().init().step(LR, master, gp))
                }
            };
            let nan = theta1.iter().flatten().filter(|v| !v.is_finite()).count();
            save(&path.with_extension(k.to_string()), &theta1);
            (
                nan as f64,
                if scale.is_some() {
                    DType::F32
                } else {
                    dt.into()
                },
            )
        });
    }
}

/// The parent's rows for one child: each arm's one-step loss decrease, evaluated in f32,
/// against f32's own step.
fn steps(dt: &str, path: &Path, r: &Reference, ad: &Device, f32_decrease: f64) {
    let [x, y, ..] = &r.data;
    let (x, y) = (upload(x.clone(), S, ad), upload(y.clone(), S, ad));
    let l0 = loss(&load(FloatDType::F32, &r.weights, ad), x.clone(), y.clone());
    for (k, (name, _)) in ARMS.into_iter().enumerate() {
        let file = path.with_extension(k.to_string());
        if let Ok(true) = file.try_exists() {
            let l1 = loss(
                &load(FloatDType::F32, &read(&file), ad),
                x.clone(),
                y.clone(),
            );
            let err = ((l0 - l1 - f32_decrease) / f32_decrease).abs();
            println!("| one Adam step, {name}: loss decrease (f32 eval) | {dt} | {err:.2e} | – |");
            let _ = std::fs::remove_file(file);
        }
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let args: Vec<String> = std::env::args().collect();
    let mut dev = Device::default();
    if let [_, flag, dt, path] = &args[..] {
        assert_eq!(flag, "--child");
        let dt = match dt.as_str() {
            "f16" => FloatDType::F16,
            "bf16" => FloatDType::BF16,
            _ => FloatDType::F32,
        };
        dev.configure(dt).expect("a half default float dtype");
        whole_model(dt, path.as_ref(), &dev);
        return;
    }
    dev.seed(7);
    println!("device: {dev:?}\n");
    println!("Operations, inputs and parameters cast on an f32 device:\n");
    println!("| probe | dtype | D3 error vs f32 | result dtype |");
    println!("|---|---|---|---|");
    for dt in [FloatDType::F32, FloatDType::F16, FloatDType::BF16] {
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
    let f32_decrease = l0 - loss(&AdamConfig::new().init().step(LR, m, gp), x, y);
    println!("\nThe whole FNO on a device whose default float dtype is the half one");
    println!("(f32's one-step loss decrease: {f32_decrease:.3e} from {l0:.4}; a \"runs\" row's");
    println!("value is the count of non-finite parameters after the step):\n");
    println!("| probe | dtype | D3 error vs f32 | result dtype |");
    println!("|---|---|---|---|");
    for dt in ["f32", "f16", "bf16"] {
        let exe = std::env::current_exe().expect("this binary");
        let status = std::process::Command::new(exe)
            .args(["--child", dt, path.to_str().unwrap()])
            .status()
            .expect("run the child");
        if !status.success() {
            println!("| child {dt} | – | exited {status} | – |");
        }
        steps(dt, &path, &r, &ad, f32_decrease);
    }
    let _ = std::fs::remove_file(&path);
}
