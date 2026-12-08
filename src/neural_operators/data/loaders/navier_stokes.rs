//! 2D Navier–Stokes vorticity data (Li et al.'s ν = 1e-3 files) as the space-time problem of
//! Li et al.'s `fourier_3d.py` (replication CP4.3).
//!
//! The file's field `u` is `[N, S, S, T]`: N trajectories of the vorticity on an S × S grid
//! at T time steps. A sample maps the first `t_in` steps to the next `t_out`: the input
//! steps become channels, repeated along the `t_out` output times, so the model sees a 3D
//! (x, y, t) domain. As `fourier_3d.py` (commit `fd7b0ded5370`, 2021-08-16): training
//! samples from the start of the file, test samples from its end; the inputs encoded
//! pointwise with a normaliser fitted on the training inputs, the targets' normaliser fitted
//! on the training targets. Targets stay physical (CONVENTIONS §10): decoding the prediction
//! before the loss gives `fourier_3d.py`'s loss on decoded outputs and targets.
//!
//! Only `u` is read, so the layout of `ns_V1e-3_N1200_T50.mat` (only `u`) and of
//! `NavierStokes_V1e-3_N5000_T50.mat` (also `a` and `t`) is the same; their test sets differ.
//! `MatFileReader` reads MAT v5 files only: the N5000 file's `u` (4.1 GB) is likely v7.3
//! (HDF5), unread and untested until CP4.1 (CP4.3's plan, open question 2).

// Burn's `#[derive(Config)]` writes `field: field` in the `new` it generates, in an
// impl block outside the struct's attributes (burn-derive `config/analyzer_struct.rs`).
#![allow(clippy::redundant_field_names)]

use crate::neural_operators::data::{
    dataset::OperatorDataset,
    host_float::HostFloat,
    io::{errors::LoadError, readers::mat::MatFileReader},
    loaders::{
        base_dataset::DatasetConfig,
        common::{Normalizers, check_n_train},
    },
    transforms::normalizers::UnitGaussianNormalizer,
};
use burn::config::Config;
use ndarray::{ArrayD, Axis, Ix4, s};
use std::path::Path;

/// The Navier–Stokes split: sample counts, the file and the time windows.
#[derive(Config, Debug)]
pub struct NavierStokesConfig {
    /// Sample counts: train from the start of the file, test from its end.
    pub base: DatasetConfig,
    /// The data file's name under `datasets/` (`catalogue::NavierStokesFiles`), recorded so
    /// a run names the file, and so the test set, it was scored on.
    pub file: String,
    /// Input time steps, the model's data channels (`fourier_3d.py`'s `T_in`).
    #[config(default = 10)]
    pub t_in: usize,
    /// Output time steps, the model's third spatial axis (`fourier_3d.py`'s `T`).
    #[config(default = 40)]
    pub t_out: usize,
}

/// Loads the Navier–Stokes field `u` from a `.mat` file into train and test datasets, with
/// the normalisers fitted on the training split.
///
/// Inputs are `[n, S, S, t_out, t_in]` (steps `..t_in`, encoded, repeated along the output
/// times), targets `[n, S, S, t_out]` (steps `t_in..t_in + t_out`, physical). The
/// normalisers' `x` is fitted on the training inputs `[n_train, S, S, t_in]` before the
/// repeat, `y` on the training targets.
///
/// # Errors
/// [`LoadError::Invalid`] if `n_train < 2` (checked before reading), if `u` is not
/// `[N, S, S, T]`, holds fewer than `n_train + n_test` samples or fewer than `t_in + t_out`
/// steps; [`LoadError::Reader`] if the file cannot be read or has no `u`.
pub fn load_navier_stokes<T: HostFloat>(
    path: impl AsRef<Path>,
    config: &NavierStokesConfig,
) -> Result<(OperatorDataset<T>, OperatorDataset<T>, Normalizers), LoadError> {
    check_n_train(config.base.n_train)?;
    let u = MatFileReader::new(path.as_ref())?.read_field("u")?;
    navier_stokes_from_field(u, config)
}

/// The rest of [`load_navier_stokes`] on the field already read, so it tests without a file.
fn navier_stokes_from_field<T: HostFloat>(
    u: ArrayD<f64>,
    config: &NavierStokesConfig,
) -> Result<(OperatorDataset<T>, OperatorDataset<T>, Normalizers), LoadError> {
    check_n_train(config.base.n_train)?;
    let shape = u.shape().to_vec();
    let u = u.into_dimensionality::<Ix4>().map_err(|_| {
        LoadError::Invalid(format!(
            "field 'u' must be [samples, x, y, time], got shape {shape:?}"
        ))
    })?;
    let (n_total, n_steps) = (shape[0], shape[3]);
    let (n_train, n_test) = (config.base.n_train, config.base.n_test);
    let (t_in, t_out) = (config.t_in, config.t_out);
    if n_train + n_test > n_total {
        return Err(LoadError::Invalid(format!(
            "n_train ({n_train}) + n_test ({n_test}) exceeds the {n_total} samples in 'u'"
        )));
    }
    if t_in == 0 || t_out == 0 || t_in + t_out > n_steps {
        return Err(LoadError::Invalid(format!(
            "t_in ({t_in}) and t_out ({t_out}) must be positive and fit the {n_steps} steps \
             of 'u'"
        )));
    }

    let window = |rows: std::ops::Range<usize>, steps: std::ops::Range<usize>| {
        u.slice(s![rows, .., .., steps]).to_owned().into_dyn()
    };
    let (train_rows, test_rows) = (0..n_train, n_total - n_test..n_total);
    let (inputs, outputs) = (0..t_in, t_in..t_in + t_out);
    let (x_train, y_train) = (
        window(train_rows.clone(), inputs.clone()),
        window(train_rows, outputs.clone()),
    );
    let (x_test, y_test) = (
        window(test_rows.clone(), inputs),
        window(test_rows, outputs),
    );
    drop(u);

    let normalizers = Normalizers {
        x: UnitGaussianNormalizer::fit(&x_train),
        y: UnitGaussianNormalizer::fit(&y_train),
    };
    let split = |x: ArrayD<f64>, y: ArrayD<f64>| {
        OperatorDataset::new(
            repeat_in_time::<T>(normalizers.x.encode(x), t_out),
            y.mapv(T::from_f64),
        )
    };
    let train = split(x_train, y_train);
    let test = split(x_test, y_test);
    Ok((train, test, normalizers))
}

/// `[n, S, S, t_in]` → `[n, S, S, t_out, t_in]`, the input steps constant along the output
/// times (`fourier_3d.py`'s `reshape(n, S, S, 1, T_in).repeat([1, 1, 1, T, 1])`), cast to `T`
/// before the repeat so no f64 copy of the repeated array is made.
fn repeat_in_time<T: HostFloat>(x: ArrayD<f64>, t_out: usize) -> ArrayD<T> {
    let x = x.mapv(T::from_f64).insert_axis(Axis(3));
    let mut shape = x.shape().to_vec();
    shape[3] = t_out;
    x.broadcast(shape)
        .expect("a length-1 axis broadcasts")
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_operators::data::io::errors::ReaderError;
    use ndarray::IxDyn;

    const S: usize = 3;
    const STEPS: usize = 7;

    /// `u[i, a, b, t]` encodes its own index, so every value tells where it came from.
    fn field(n: usize) -> ArrayD<f64> {
        ArrayD::from_shape_fn(IxDyn(&[n, S, S, STEPS]), |i| {
            (((i[0] * S + i[1]) * S + i[2]) * STEPS + i[3]) as f64
        })
    }

    fn cfg(n_train: usize, n_test: usize, t_in: usize, t_out: usize) -> NavierStokesConfig {
        NavierStokesConfig::new(DatasetConfig { n_train, n_test }, "test.mat".into())
            .with_t_in(t_in)
            .with_t_out(t_out)
    }

    #[test]
    fn splits_windows_repeat_and_normalise_as_fourier_3d() {
        // n = 6: train samples 0..3, test 4..6, sample 3 in neither; steps 0..2 in, 2..6 out
        let (n, t_in, t_out) = (6, 2, 4);
        let u = field(n);
        let (train, test, norm) =
            navier_stokes_from_field::<f64>(u.clone(), &cfg(3, 2, t_in, t_out)).unwrap();

        assert_eq!(train.inputs().shape(), [3, S, S, t_out, t_in]);
        assert_eq!(test.inputs().shape(), [2, S, S, t_out, t_in]);
        assert_eq!(train.targets().shape(), [3, S, S, t_out]);
        assert_eq!(test.targets().shape(), [2, S, S, t_out]);

        // the normalisers are the ones fitted on the training windows
        let x_train = u.slice(s![0..3, .., .., 0..t_in]).to_owned().into_dyn();
        let y_train = u
            .slice(s![0..3, .., .., t_in..t_in + t_out])
            .to_owned()
            .into_dyn();
        let (x_fit, y_fit) = (
            UnitGaussianNormalizer::fit(&x_train),
            UnitGaussianNormalizer::fit(&y_train),
        );
        assert_eq!(norm.x.mean(), x_fit.mean());
        assert_eq!(norm.x.std(), x_fit.std());
        assert_eq!(norm.y.mean(), y_fit.mean());
        assert_eq!(norm.y.std(), y_fit.std());

        for (ds, first) in [(&train, 0), (&test, 4)] {
            let raw = u.slice(s![first..first + ds.len(), .., .., ..]);
            let x_enc = norm
                .x
                .encode(raw.slice(s![.., .., .., 0..t_in]).to_owned().into_dyn());
            for i in 0..ds.len() {
                for (a, b) in (0..S).flat_map(|a| (0..S).map(move |b| (a, b))) {
                    for t in 0..t_out {
                        // targets physical: step t_in + t of the same sample
                        assert_eq!(ds.targets()[[i, a, b, t]], raw[[i, a, b, t_in + t]]);
                        // inputs: the encoded input steps, the same at every output time
                        for c in 0..t_in {
                            assert_eq!(ds.inputs()[[i, a, b, t, c]], x_enc[[i, a, b, c]]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn f32_storage_rounds_the_f64_values_once() {
        let u = field(4);
        let (f64s, _, _) = navier_stokes_from_field::<f64>(u.clone(), &cfg(2, 1, 2, 3)).unwrap();
        let (f32s, _, _) = navier_stokes_from_field::<f32>(u, &cfg(2, 1, 2, 3)).unwrap();
        assert_eq!(f32s.inputs(), &f64s.inputs().mapv(|v| v as f32));
        assert_eq!(f32s.targets(), &f64s.targets().mapv(|v| v as f32));
    }

    #[test]
    fn rejects_what_does_not_fit() {
        let invalid =
            |u: ArrayD<f64>, c: NavierStokesConfig| match navier_stokes_from_field::<f32>(u, &c) {
                Err(LoadError::Invalid(msg)) => msg,
                Err(e) => panic!("expected Invalid, got {e:?}"),
                Ok(_) => panic!("expected an error"),
            };
        assert!(invalid(field(4), cfg(1, 1, 2, 3)).contains("n_train"));
        assert!(invalid(field(4), cfg(3, 2, 2, 3)).contains("exceeds"));
        assert!(invalid(field(4), cfg(2, 1, 3, 5)).contains("t_in"));
        assert!(invalid(field(4), cfg(2, 1, 0, 3)).contains("t_in"));
        let rank3 = ArrayD::zeros(IxDyn(&[4, S, S]));
        assert!(invalid(rank3, cfg(2, 1, 2, 3)).contains("[samples, x, y, time]"));
    }

    #[test]
    fn missing_file_is_a_reader_error() {
        let err = load_navier_stokes::<f32>("/definitely/not/here/ns.mat", &cfg(2, 1, 2, 3))
            .err()
            .expect("loading should fail");
        assert!(
            matches!(err, LoadError::Reader(ReaderError::FileNotFound(_))),
            "{err:?}"
        );
    }

    /// The N1200 file against scipy's `loadmat` read of it in f64 (2026-12-08): values of
    /// `u` and the fitted normalisers (NumPy `mean(0)`, `std(0, ddof=1)`) at fourier_3d.py's
    /// setting. Needs `datasets/ns_V1e-3_N1200_T50.mat`:
    /// `cargo test --release --lib navier_stokes -- --ignored`.
    #[test]
    #[ignore = "needs datasets/ns_V1e-3_N1200_T50.mat (983 MB)"]
    fn reads_the_n1200_file() {
        use crate::neural_operators::data::catalogue::NavierStokesFiles;
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("datasets")
            .join(NavierStokesFiles::V1E3_N1200);
        let raw = MatFileReader::new(&path).unwrap().read_field("u").unwrap();
        assert_eq!(raw.shape(), [1200, 64, 64, 50]);
        let first: Vec<f64> = (0..3).map(|t| raw[[0, 0, 0, t]]).collect();
        assert_eq!(
            first,
            [
                -0.0032632946968078613,
                0.1518576741218567,
                0.28700029850006104
            ]
        );

        let c = NavierStokesConfig::new(
            DatasetConfig {
                n_train: 1000,
                n_test: 200,
            },
            NavierStokesFiles::V1E3_N1200.into(),
        );
        let (train, test, norm) = navier_stokes_from_field::<f32>(raw, &c).unwrap();
        assert_eq!(train.inputs().shape(), [1000, 64, 64, 40, 10]);
        assert_eq!(test.targets().shape(), [200, 64, 64, 40]);
        // u[-1, 5, 7, 49] is the last test sample's last target step
        assert_eq!(test.targets()[[199, 5, 7, 39]], 1.694_664_4);
        let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} vs {b}");
        close(norm.x.mean()[[5, 7, 3]], 0.44122449611872433);
        close(norm.x.std()[[5, 7, 3]], 0.1965186590560671);
        close(norm.y.mean()[[5, 7, 39]], 0.8947640121784061);
        close(norm.y.std()[[5, 7, 39]], 0.632372331000027);
    }
}
