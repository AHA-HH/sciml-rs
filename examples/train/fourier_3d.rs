//! Li et al.'s `fourier_3d.py` space-time FNO (commit `fd7b0ded5370`) as an `FNO<5>`
//! configuration (replication CP4.3): no example, but `mod fourier_3d;` of
//! `train_navier_stokes` and `#[path]`-included by `tests/navier_stokes_fno.rs`, so the
//! parameter-count test checks the model that trains.

use sciml_rs::neural_operators::models::fno::{Activation, FNOConfig};

/// `fourier_3d.py`'s `FNO3d(8, 8, 8, 20)` on `t_in` input steps: modes 8 on each of
/// (x, y, t), width 20, 4 layers, GELU, one output channel. The `t_in` steps are channels;
/// the model appends the 3 grid channels (fc0 `t_in + 3` → 20).
pub fn fourier_3d(t_in: usize) -> FNOConfig {
    FNOConfig::new(vec![8, 8, 8], t_in, 1)
        .with_hidden_channels(20)
        .with_n_layers(4)
        .with_activation(Some(Activation::Gelu))
        // fourier_3d.py pads 6 zeros at the end of time only; 3 at each end is the same
        // function (every layer is shift-equivariant on the padded grid, CONVENTIONS §3),
        // and round(0.075 · 40) = 3. CONVENTIONS §3's `padding` would pad every axis.
        .with_domain_padding(Some(vec![0.0, 0.0, 0.075]))
}
