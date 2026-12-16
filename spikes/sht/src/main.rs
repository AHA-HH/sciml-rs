//! Library CM3.1: prints the report's tables on `Device::default()` (cuda > metal > flex).
//!
//! `sht-spike <dir>`: accuracy against torch_harmonics' files in `<dir>`, written by
//! `tools/parity/probe_sht.py`; exits non-zero above D3's bounds. `sht-spike --time`: cost.
//! `sht-spike --quadrature`: the orthonormality of the tables (host f64, no reference).

use std::{path::Path, process::ExitCode, time::Instant};

use burn::{
    prelude::*,
    tensor::{DType, Distribution, signal},
};
use ndarray::{ArrayD, Axis, Ix1};
use sciml_rs::neural_operators::{
    data::io::readers::npz::NpzFileReader,
    layers::spectral_convolution::{SpectralConv, SpectralInit},
};
use sht_spike::{Grid, InverseRealSht, RealSht, gram_error, legendre_table};

/// The timed inputs' batch and channels; `probe_sht.py` times the same.
const BATCH: usize = 4;
const CHANNELS: usize = 32;

/// D3's bounds on max |a − e| / max |e|.
const TOL_F64: f64 = 1e-12;
const TOL_F32: f64 = 1e-5;

/// (nlat, nlon), (lmax, mmax); `probe_sht.py`'s `TIMINGS`.
const TIMINGS: [((usize, usize), (usize, usize)); 5] = [
    ((32, 64), (32, 16)),
    ((64, 128), (64, 32)),
    ((128, 256), (128, 64)),
    ((256, 512), (64, 32)),
    ((256, 512), (256, 128)),
];

/// D3's error: max |a − e| / max |e|.
fn d3<'a>(a: impl IntoIterator<Item = &'a f64>, e: &ArrayD<f64>) -> f64 {
    let a: Vec<f64> = a.into_iter().copied().collect();
    assert_eq!(a.len(), e.len());
    let diff = a.iter().zip(e).fold(0.0, |m: f64, (a, e)| {
        assert!(a.is_finite());
        m.max((a - e).abs())
    });
    diff / e.iter().fold(0.0, |m: f64, e| m.max(e.abs()))
}

fn host(t: Tensor<4>) -> Vec<f64> {
    t.into_data().convert::<f64>().try_to_vec().unwrap()
}

fn tensor(a: &ArrayD<f64>, device: &Device, dtype: DType) -> Tensor<4> {
    let shape: [usize; 4] = a.shape().try_into().unwrap();
    let data = TensorData::new(a.iter().copied().collect::<Vec<_>>(), shape);
    Tensor::from_data(data.convert_dtype(dtype), (device, dtype))
}

/// One case's row; returns whether it is within D3.
fn accuracy(path: &Path, device: &Device) -> bool {
    let mut npz = NpzFileReader::new(path).unwrap();
    let mut read = |name: &str| npz.read_field(name).unwrap();
    let sizes: Vec<usize> = read("sizes").iter().map(|&v| v as usize).collect();
    let [nlat, nlon, gl, lmax, mmax, out_lat, out_lon, out_gl] = sizes[..] else {
        panic!("sizes: {sizes:?}")
    };
    let grid = |gl| [Grid::Equiangular, Grid::LegendreGauss][gl];
    let modes = (lmax, mmax);

    let (x, w) = grid(gl).rule(nlat);
    let rule = d3(&x, &read("cost")).max(d3(&w, &read("w")));
    let weighted = legendre_table(modes, &x) * &ndarray::Array1::from(w);
    let pct = legendre_table(modes, &grid(out_gl).rule(out_lat).0);
    let table = d3(&weighted, &read("weighted")).max(d3(&pct, &read("pct")));

    let names = ["x", "c_re", "c_im", "coef_re", "coef_im", "y", "grad"];
    let [x, c_re, c_im, coef_re, coef_im, y, grad] = names.map(&mut read);
    let coef = ndarray::concatenate![Axis(1), coef_re, coef_im];
    let errors = |dtype: DType| {
        let dev = device.clone().autodiff();
        let sht = RealSht::new((nlat, nlon), modes, grid(gl), &dev, dtype);
        let isht = InverseRealSht::new((out_lat, out_lon), modes, grid(out_gl), &dev, dtype);
        let (re, im) = sht.forward(tensor(&x, &dev, dtype));
        let got = host(Tensor::cat(vec![re, im], 1));
        let back = host(isht.forward(tensor(&c_re, &dev, dtype), tensor(&c_im, &dev, dtype)));
        let leaf = tensor(&x, &dev, dtype).require_grad();
        let (re, im) = sht.forward(leaf.clone());
        let loss = isht.forward(re, im).square().sum() * 0.5;
        let g = leaf.grad(&loss.backward()).unwrap();
        [d3(&got, &coef), d3(&back, &y), d3(&host(g), &grad)]
    };
    let ours = errors(DType::F32);
    let torch = read("torch_f32").into_dimensionality::<Ix1>().unwrap();
    let f64_col = if cfg!(any(feature = "metal", feature = "cuda")) {
        "–".to_string()
    } else {
        format!("{:.1e}", errors(DType::F64).into_iter().fold(0.0, f64::max))
    };
    println!(
        "| {} | {rule:.1e} | {table:.1e} | {:.1e} ({:.1e}) | {:.1e} ({:.1e}) | {:.1e} ({:.1e}) | {f64_col} |",
        path.file_stem().unwrap().to_string_lossy(),
        ours[0],
        torch[0],
        ours[1],
        torch[1],
        ours[2],
        torch[2],
    );
    rule.max(table) <= TOL_F64 && ours.iter().all(|&e| e <= TOL_F32)
}

/// The fastest of 20 calls after 3, in ms, the device synced around each.
fn best_ms<T>(device: &Device, mut f: impl FnMut() -> T) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..23 {
        device.sync().unwrap();
        let t = Instant::now();
        let out = f();
        device.sync().unwrap();
        let ms = 1e3 * t.elapsed().as_secs_f64();
        drop(out);
        if i >= 3 {
            best = best.min(ms);
        }
    }
    best
}

fn timings(device: &Device) {
    println!(
        "| grid | l × m | tables MB | set-up ms | sht ms | isht ms | rfft ms | axes in ms | matmul ms | irfft ms | both, forward + backward ms | FFT layer forward ms |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (size, modes) in TIMINGS {
        let dev = device.clone().autodiff();
        let build = |d: &Device| {
            (
                RealSht::new(size, modes, Grid::Equiangular, d, DType::F32),
                InverseRealSht::new(size, modes, Grid::Equiangular, d, DType::F32),
            )
        };
        let t = Instant::now();
        let (sht, isht) = build(device);
        device.sync().unwrap();
        let setup = 1e3 * t.elapsed().as_secs_f64();
        let normal = Distribution::Normal(0.0, 1.0);
        let x = Tensor::<4>::random([BATCH, CHANNELS, size.0, size.1], normal, device);
        let (re, im) = sht.forward(x.clone());
        let forward = best_ms(device, || sht.forward(x.clone()));
        let inverse = best_ms(device, || isht.forward(re.clone(), im.clone()));
        // the parts of the transforms, each alone on contiguous inputs of its shapes
        let (l, m) = modes;
        let table = Tensor::<3>::random([m, l, size.0], normal, device);
        let orders = Tensor::<3>::random([m, size.0, 2 * BATCH * CHANNELS], normal, device);
        let matmul = best_ms(device, || table.clone().matmul(orders.clone()));
        let rfft = best_ms(device, || signal::rfft(x.clone(), 3, None));
        let parts = Tensor::<4>::random([BATCH, 2 * CHANNELS, size.0, m], normal, device);
        let axes = best_ms(device, || {
            let t = parts.clone().permute([3, 2, 0, 1]);
            t.reshape([m, size.0, 2 * BATCH * CHANNELS])
        });
        // + 0.0 copies the view, so irfft reads contiguous memory
        let half = parts.clone().narrow(1, 0, CHANNELS) + 0.0;
        let irfft = best_ms(device, || {
            signal::irfft(half.clone(), half.clone(), 3, Some(size.1))
        });
        let (sht, isht) = build(&dev);
        let leaf = Tensor::<4>::from_inner(x.clone()).require_grad();
        let backward = best_ms(device, || {
            let (re, im) = sht.forward(leaf.clone());
            let loss = isht.forward(re, im).sum();
            leaf.grad(&loss.backward())
        });
        // one multiply per coefficient between the 2D FFT and its inverse: the FFTs' cost
        let conv = SpectralConv::<4>::new_separable(
            device,
            CHANNELS,
            &[modes.0 / 2, modes.1],
            SpectralInit::LiUniform,
        );
        let fft = best_ms(device, || conv.forward(x.clone()));
        let mb = 2.0 * 4.0 * (modes.0 * modes.1 * size.0) as f64 / 1e6;
        println!(
            "| {}×{} | {}×{} | {mb:.1} | {setup:.0} | {forward:.2} | {inverse:.2} | {rfft:.2} | {axes:.2} | {matmul:.2} | {irfft:.2} | {backward:.2} | {fft:.2} |",
            size.0, size.1, modes.0, modes.1
        );
    }
}

fn quadrature() {
    println!("| grid | nlat | lmax | orders m | max abs(2π Σ w P P − I) |");
    println!("|---|---|---|---|---|");
    let row = |grid, nlat, lmax, orders: &[usize], label: &str| {
        let worst = orders
            .iter()
            .map(|&m| gram_error(m, lmax, grid, nlat))
            .fold(0.0, f64::max);
        println!("| {grid:?} | {nlat} | {lmax} | {label} | {worst:.1e} |");
    };
    for (nlat, lmax) in [
        (64, 32),
        (64, 33),
        (64, 48),
        (64, 64),
        (65, 33),
        (65, 34),
        (65, 65),
    ] {
        let all: Vec<_> = (0..lmax).collect();
        for grid in [Grid::Equiangular, Grid::LegendreGauss] {
            row(grid, nlat, lmax, &all, "all");
        }
    }
    for l in [1024, 1800, 1900, 2048, 3072] {
        let orders = [
            0,
            l / 4,
            (l as f64 / std::f64::consts::E) as usize,
            l / 2,
            l - 1,
        ];
        row(Grid::LegendreGauss, l, l, &orders, &format!("{orders:?}"));
    }
}

fn main() -> ExitCode {
    let arg = std::env::args()
        .nth(1)
        .expect("usage: sht-spike <dir> | --time | --quadrature");
    let device = Device::default();
    println!("{device:?}\n");
    match arg.as_str() {
        "--time" => timings(&device),
        "--quadrature" => quadrature(),
        dir => {
            let mut files: Vec<_> = std::fs::read_dir(dir)
                .expect("the directory probe_sht.py wrote")
                .map(|e| e.unwrap().path())
                .filter(|p| p.extension().is_some_and(|e| e == "npz"))
                .collect();
            files.sort();
            assert!(!files.is_empty(), "no .npz in {dir}");
            println!(
                "| case | nodes and weights, f64 | tables, f64 | sht, f32 (torch's) | isht, f32 (torch's) | gradient, f32 (torch's) | worst of the three, f64 |"
            );
            println!("|---|---|---|---|---|---|---|");
            // every case runs, so the table is whole before the verdict
            let failed = files.iter().filter(|f| !accuracy(f, &device)).count();
            if failed > 0 {
                eprintln!("{failed} cases above D3's bounds");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}
