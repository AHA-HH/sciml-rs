//! Library CM2.1a in f64: the `factorized_*_f64` fixtures. Its own test binary because it
//! configures Flex's process-wide float dtype to f64.
//!
//! `#[ignore]`d as `tests/parity_spectral_conv_f64.rs` (D3 as amended 2026-11-25): 2.0.0's
//! centred `forward` allocates its spectrum as `cfloat`, and Flex's f64 `rfft` uses f32
//! twiddles. The measured errors are in `docs/operators/tasks/CM2.1.md`.
//!
//! `cargo test --test parity_factorized_f64 -- --ignored --nocapture`

#[cfg(feature = "flex")]
#[path = "parity_common/factorized.rs"]
pub mod factorized;
#[cfg(feature = "flex")]
pub mod flex_f64;
pub mod parity_common;

#[cfg(feature = "flex")]
use factorized::{Case, check};
#[cfg(feature = "flex")]
use flex_f64::flex_f64;
#[cfg(feature = "flex")]
use parity_common::Precision::F64;
#[cfg(feature = "flex")]
use sciml_rs::neural_operators::layers::spectral_convolution::Factorization::{Cp, Tt, Tucker};

#[cfg(feature = "flex")]
#[test]
#[ignore = "2.0.0's centred spectrum is cfloat, and flex's f64 rfft uses f32 twiddles"]
fn factorized_f64_matches_2_0_0() {
    for case in [
        Case {
            stem: "factorized_tucker2d",
            factorization: Tucker,
            modes: None,
        },
        Case {
            stem: "factorized_cp2d",
            factorization: Cp,
            modes: None,
        },
        Case {
            stem: "factorized_tt2d",
            factorization: Tt,
            modes: None,
        },
    ] {
        check::<4>(&case, F64, &flex_f64());
    }
}
