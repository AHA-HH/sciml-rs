//! Library CM2.1a: 2.0.0's factorised `SpectralConv` (Tucker, CP, TT; both
//! `implementation`s) against `SpectralConv::from_factorized`, output and gradients, in f32
//! within D3. The f64 fixtures are `tests/parity_factorized_f64.rs`.

#[path = "parity_common/factorized.rs"]
pub mod factorized;
pub mod parity_common;

use burn::prelude::*;
use factorized::{Case, check};
use parity_common::Precision::F32;
use sciml_rs::neural_operators::{
    data::io::readers::npz::NpzFileReader,
    layers::spectral_convolution::{
        Factorization::{Cp, Tt, Tucker},
        cp_rank, tt_ranks, tucker_ranks,
    },
};

/// Every fixture of `tools/parity/generate_factorized.py` with two spatial axes and an even
/// shifted extent.
const CASES_2D: &[Case] = &[
    Case {
        stem: "factorized_tucker2d",
        factorization: Tucker,
        modes: None,
    },
    Case {
        stem: "factorized_tucker2d_reconstructed",
        factorization: Tucker,
        modes: None,
    },
    Case {
        stem: "factorized_cp2d",
        factorization: Cp,
        modes: None,
    },
    Case {
        stem: "factorized_cp2d_reconstructed",
        factorization: Cp,
        modes: None,
    },
    Case {
        stem: "factorized_tt2d",
        factorization: Tt,
        modes: None,
    },
    Case {
        stem: "factorized_tt2d_reconstructed",
        factorization: Tt,
        modes: None,
    },
    Case {
        stem: "factorized_tucker2d_odd",
        factorization: Tucker,
        modes: None,
    },
    // 2.0.0's n_modes (6, 6) under max_n_modes (10, 8): 3 per corner, 6 // 2 + 1 on the last.
    Case {
        stem: "factorized_cp2d_max_modes",
        factorization: Cp,
        modes: Some(&[3, 4]),
    },
];

const CASE_3D: Case = Case {
    stem: "factorized_tucker3d",
    factorization: Tucker,
    modes: None,
};

#[test]
fn factorized_2d_f32_matches_2_0_0() {
    for case in CASES_2D {
        check::<4>(case, F32, &Device::default());
    }
}

/// An odd extent (23) on the shifted axis, where main dropped 2.0.0's one-bin shift (#688;
/// library CM2.0c).
#[test]
fn factorized_tucker2d_odd_extent_f32_matches_main() {
    let case = Case {
        stem: "factorized_tucker2d_odd_extent",
        factorization: Tucker,
        modes: None,
    };
    check::<4>(&case, F32, &Device::default());
}

#[test]
fn factorized_tucker3d_f32_matches_2_0_0() {
    check::<5>(&CASE_3D, F32, &Device::default());
}

/// tensorly 0.9.0's ranks (`factorized_ranks_f64.npz`) for every shape and rank fraction of
/// the generator's table: Tucker, CP and TT, exactly.
#[test]
fn ranks_match_tensorly() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/parity/factorized_ranks_f64.npz");
    let mut table = NpzFileReader::new(&path).unwrap();
    let entries = table.names().len() / 5;
    assert!(entries > 0, "empty rank table");
    let mut read =
        |key: String| -> Vec<f64> { table.read_field(&key).unwrap().iter().copied().collect() };
    let usizes = |v: Vec<f64>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };
    for i in 0..entries {
        let shape = usizes(read(format!("{i}.shape")));
        let rank = read(format!("{i}.rank"))[0];
        let at = format!("{shape:?} at {rank}");
        assert_eq!(
            tucker_ranks(&shape, rank),
            usizes(read(format!("{i}.tucker"))),
            "Tucker {at}"
        );
        // tensorly rounds a small CP fraction to 0, an empty weight in 2.0.0; the crate
        // panics there (`cp_rank`'s unit test).
        let cp = usizes(read(format!("{i}.cp")));
        if cp != [0] {
            assert_eq!(vec![cp_rank(&shape, rank)], cp, "CP {at}");
        }
        assert_eq!(
            tt_ranks(&shape, rank),
            usizes(read(format!("{i}.tt"))),
            "TT {at}"
        );
    }
}
