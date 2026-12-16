//! The FNO's spectral layers as the incremental mode schedule reaches them (library CM1.7f;
//! moved off the generic [`Operator`] in CM0.8, the M0 gate's F5): a model with such layers
//! returns itself from [`Operator::spectral_layers_mut`].

use burn::tensor::Tensor;
use ndarray::{ArrayD, IxDyn};

use super::FNO;
#[cfg(doc)]
use super::FNOConfig;
#[cfg(doc)]
use crate::neural_operators::{
    layers::spectral_convolution::SpectralConv, models::operator::Operator,
};

/// Spectral layers whose retained modes can change and whose weights can be read, the hooks
/// of 2.0.0's incremental training (`training::incremental`).
pub trait SpectralLayers {
    /// Sets spectral layer `layer` to keep `modes` per spatial axis (counted as
    /// [`FNOConfig::modes`]), the weights unchanged.
    ///
    /// # Panics
    /// As the implementation, e.g. [`FNO::with_layer_modes`].
    fn set_layer_modes(&mut self, layer: usize, modes: &[usize]);

    /// Spectral layer `layer`'s weight on the host, for the incremental gradient criterion:
    /// each corner's real part, then each imaginary part, `[in, out, stored..]` in f32.
    /// `None` for a layer without that layout (the FNO's separable one).
    ///
    /// # Panics
    /// As the implementation, e.g. if there is no layer `layer`.
    fn layer_spectral_weights(&self, layer: usize) -> Option<Vec<ArrayD<f32>>>;
}

impl<const R: usize> FNO<R> {
    /// The model with Fourier layer `layer`'s retained modes set to `modes`
    /// ([`SpectralConv::with_modes`], counted as [`FNOConfig::modes`]): 2.0.0's `n_modes`
    /// setter of one `SpectralConv`, which its incremental training uses on layer 0 (library
    /// CM1.7c, `training::incremental`). The weights are kept.
    ///
    /// # Panics
    /// If `layer` is not below [`FNOConfig::n_layers`], or as [`SpectralConv::with_modes`]:
    /// `modes` not `R - 2` long, or a count above the stored one ([`FNOConfig::max_modes`]).
    pub fn with_layer_modes(mut self, layer: usize, modes: &[usize]) -> Self {
        self.set_layer_modes(layer, modes);
        self
    }
}

impl<const R: usize> SpectralLayers for FNO<R> {
    /// [`FNO::with_layer_modes`] in place.
    ///
    /// # Panics
    /// As [`FNO::with_layer_modes`].
    fn set_layer_modes(&mut self, layer: usize, modes: &[usize]) {
        assert!(layer < self.conv.len(), "no Fourier layer {layer}");
        self.conv[layer] = self.conv[layer].clone().with_modes(modes);
    }

    /// Layer `layer`'s corners; `None` for a separable layer.
    ///
    /// # Panics
    /// If there is no Fourier layer `layer`.
    fn layer_spectral_weights(&self, layer: usize) -> Option<Vec<ArrayD<f32>>> {
        let conv = self.layer(layer);
        if conv.is_separable() {
            return None;
        }
        let host = |t: &Tensor<R>| {
            ArrayD::from_shape_vec(IxDyn(&t.dims()), t.to_data().iter::<f32>().collect())
                .expect("a tensor's values fill its shape")
        };
        let corners = conv.corner_weights();
        Some(
            corners
                .iter()
                .map(|(re, _)| host(re))
                .chain(corners.iter().map(|(_, im)| host(im)))
                .collect(),
        )
    }
}
