//! A complex tensor as its real and imaginary parts, for the layers and the optimisers
//! (Burn has no complex dtype): GaLore's complex gradients and factors (library CM3.6b) and
//! the factorised spectral weights (CM2.1a). Moved here from `optim/galore.rs` in CM2.1b.

use burn::Tensor;

/// A complex tensor by its real and imaginary parts, of the same shape.
#[derive(Clone, Debug)]
pub struct ComplexTensor<const D: usize> {
    /// The real part.
    pub re: Tensor<D>,
    /// The imaginary part.
    pub im: Tensor<D>,
}

impl<const D: usize> ComplexTensor<D> {
    /// `re` + i `im`.
    ///
    /// # Panics
    /// If the shapes differ.
    pub fn new(re: Tensor<D>, im: Tensor<D>) -> Self {
        assert_eq!(re.dims(), im.dims(), "real and imaginary parts' shapes");
        Self { re, im }
    }

    /// The shape of either part.
    pub fn dims(&self) -> [usize; D] {
        self.re.dims()
    }

    /// The matrix product over the last two axes, by four real products.
    pub fn matmul(self, other: Self) -> Self {
        let (a, b, c, d) = (self.re, self.im, other.re, other.im);
        Self::new(
            a.clone().matmul(c.clone()) - b.clone().matmul(d.clone()),
            a.matmul(d) + b.matmul(c),
        )
    }

    /// Both parts reshaped to `shape`.
    ///
    /// # Panics
    /// As [`Tensor::reshape`].
    pub fn reshape<const E: usize>(self, shape: [usize; E]) -> ComplexTensor<E> {
        ComplexTensor {
            re: self.re.reshape(shape),
            im: self.im.reshape(shape),
        }
    }

    /// Both parts with axes `a` and `b` swapped.
    pub fn swap_dims(self, a: usize, b: usize) -> Self {
        Self {
            re: self.re.swap_dims(a, b),
            im: self.im.swap_dims(a, b),
        }
    }

    /// The transpose of the last two axes (not conjugated).
    pub fn transpose(self) -> Self {
        Self {
            re: self.re.transpose(),
            im: self.im.transpose(),
        }
    }
}

/// `(a + bi)(c + di)` elementwise, with broadcasting.
impl<const D: usize> std::ops::Mul for ComplexTensor<D> {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let (a, b, c, d) = (self.re, self.im, other.re, other.im);
        Self {
            re: a.clone() * c.clone() - b.clone() * d.clone(),
            im: a * d + b * c,
        }
    }
}

impl<const D: usize> std::ops::Sub for ComplexTensor<D> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }
}
