//! Boundary data for Δu = 0 on [−1, 1]³, u = g on ∂Ω (3D proposal §3.4, D7), and its exact
//! harmonic extension.
//!
//! g is a 2D sine series on each of the six faces, in the face's two coordinates, e.g. on
//! z = 1, g = Σ_{k,l=1}^K c_kl φ_k(x) φ_l(y), φ_k(x) = sin(kπ(x + 1)/2). Each face is an
//! independent draw of the 2D GRF of [`grf`](super::grf) (τ = 3, α = 2, unit expected mean
//! square), so g vanishes on every edge and the six faces' data are compatible. Each term
//! has the harmonic extension φ_k(x) φ_l(y) sinh(κ(z + 1)) / sinh(2κ), κ = (π/2)√(k² + l²)
//! = √μ_kl, and u is the sum of the six faces' extensions, evaluated exactly at given
//! nodes ([`extension`]). The draw of the face coefficients from a seed is part of the
//! dataset format: see [`draw_xi`].

use super::grf::{K_MAX, forcing_coeffs, lambda, mu, sine_basis};
use ndarray::{Array2, Array3, ArrayView1, ArrayView3, Axis};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

/// The number of faces of the cube. Face f has the normal axis f / 2 (x, y, z) and lies at
/// −1 for even f and +1 for odd f: x = −1, x = +1, y = −1, y = +1, z = −1, z = +1. Its two
/// coordinates are the other two axes in ascending order ((x, y) on z = ±1), the first
/// indexed by k.
pub const FACES: usize = 6;

/// The ChaCha8 stream of the face draws ([`draw_xi`]): the 2D draws and the Phase 7 subsets
/// use stream 0, the 3D Poisson draws stream 3, so a Laplace seed never repeats their
/// normals (D7).
pub const STREAM: u64 = 4;

/// The RNG behind [`draw_xi`], as recorded in Laplace dataset sidecars. The versions follow
/// [`grf::RNG`](super::grf::RNG)'s pins.
pub const RNG: &str = "rand_chacha 0.10.0 ChaCha8Rng::seed_from_u64, set_stream(4), \
                          rand_distr 0.6.0 StandardNormal";

/// T_∞ = Σ_{k,l ≥ 1} λ_kl m(κ_kl), the expected energy of the untruncated extension per
/// face, up to a constant factor ([`eps_k_u`]): the sums over k, l ≤ 1000 and 2000 with their
/// K⁻³ tail extrapolated (λ m ~ r⁻⁵; the tail beyond 2000 is 1.0e-9 relative).
/// `eps_k_table` recomputes it.
pub const T_INF: f64 = 1.260883664990e-3;

/// The standard normals of the six faces of the sample with this seed, shape
/// `[FACES, K_MAX, K_MAX]`, index `[face, k − 1, l − 1]` (3D proposal §3.4, D7).
///
/// One ChaCha8 stream, [`STREAM`] ([`RNG`]), fills the block in row-major order: the faces
/// one after another, each face's K_MAX² draws as [`grf::draw_xi`](super::grf::draw_xi)'s,
/// so ξ_kl of face f is draw number (f·K_MAX + (k − 1))·K_MAX + (l − 1), and a truncation K
/// uses each face's leading K × K block (nested draws).
pub fn draw_xi(seed: u64) -> Array3<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(STREAM);
    Array3::from_shape_simple_fn((FACES, K_MAX, K_MAX), || StandardNormal.sample(&mut rng))
}

/// The face coefficients c_kl = ξ_kl λ_kl^½ / √S_K of the truncation K, the 2D GRF's on each
/// face ([`grf::forcing_coeffs`](super::grf::forcing_coeffs)), shape `[FACES, K, K]`, index
/// `[face, k − 1, l − 1]`.
///
/// `xi: [FACES, K_MAX, K_MAX]` is a draw from [`draw_xi`]; only each face's leading K × K
/// block is read.
///
/// # Panics
/// If `k` is 0 or above [`K_MAX`], or `xi` is not `[FACES, K_MAX, K_MAX]`.
pub fn face_coeffs(xi: ArrayView3<f64>, k: usize) -> Array3<f64> {
    assert_eq!(
        xi.dim(),
        (FACES, K_MAX, K_MAX),
        "face_coeffs: xi must be [FACES, K_MAX, K_MAX]"
    );
    let mut c = Array3::zeros((FACES, k, k));
    for (xf, mut cf) in xi.outer_iter().zip(c.outer_iter_mut()) {
        cf.assign(&forcing_coeffs(xf, k));
    }
    c
}

/// Evaluates the harmonic extension u of the face data with coefficients
/// `c: [FACES, K, K]` (index `[face, k − 1, l − 1]`) on the tensor grid `xs × ys × zs`
/// (3D proposal §3.4).
///
/// Face f's term φ_k(p) φ_l(q) h_kl(r), (p, q) the face's coordinates and r its normal one,
/// h_kl = sinh(κ_kl t) / sinh(2κ_kl) with t = 1 + r on a face at +1 and 1 − r at −1, is
/// evaluated as e^{κ(t − 2)} (1 − e^{−2κt}) / (1 − e^{−4κ}): no overflow at any K, 1 on the
/// face and 0 on the opposite one exactly. For each normal node, S_p (C ∘ H) S_qᵀ.
///
/// `xs: [n_x]`, `ys: [n_y]`, `zs: [n_z]` are points in [−1, 1], normally the CGL nodes.
/// Returns `[n_x, n_y, n_z]`, stored 'ijk' (CONVENTIONS §12). Costs O(K² n² + K n³) per face
/// for n_x = n_y = n_z = n. On face f, u equals that face's 2D series up to rounding: the
/// other faces' terms vanish there up to sin(kπ).
///
/// # Panics
/// If `c` is not `[FACES, K, K]`.
pub fn extension(
    c: ArrayView3<f64>,
    xs: ArrayView1<f64>,
    ys: ArrayView1<f64>,
    zs: ArrayView1<f64>,
) -> Array3<f64> {
    let k = c.dim().1;
    assert_eq!(c.dim(), (FACES, k, k), "extension: c must be [FACES, K, K]");
    let axes = [xs, ys, zs];
    let kappas = Array2::from_shape_fn((k, k), |(i, j)| kappa(i + 1, j + 1));
    let mut u = Array3::zeros((xs.len(), ys.len(), zs.len()));
    for (f, cf) in c.outer_iter().enumerate() {
        let (normal, at_plus, [p, q]) = face(f);
        let (sp, sq) = (sine_basis(axes[p], k), sine_basis(axes[q], k));
        for (r, &rv) in axes[normal].iter().enumerate() {
            let t = if at_plus { 1.0 + rv } else { 1.0 - rv };
            let ch =
                Array2::from_shape_fn((k, k), |(i, j)| cf[[i, j]] * profile(kappas[[i, j]], t));
            // grf::evaluate(ch, ..) with the sine bases built once per face; the slab at r
            // keeps the axes p < q in order
            let mut slab = u.index_axis_mut(Axis(normal), r);
            slab += &sp.dot(&ch).dot(&sq.t());
        }
    }
    u
}

/// D6's input: the linear blend of the six faces' data along their normals (3D proposal
/// §3.4), b = Σ_f g_f(p, q) w_f(r), with w_f(r) = (1 − r)/2 on a face at −1 and (1 + r)/2 at
/// +1, r the face's normal coordinate.
///
/// `g: [n_x, n_y, n_z]` on the tensor grid `xs × ys × zs`, stored 'ijk' (CONVENTIONS §12),
/// whose endpoints are −1 and +1 (normally the CGL nodes); only its six faces are read.
/// Returns `[n_x, n_y, n_z]`. b equals g on ∂Ω when g vanishes on every edge, as the face
/// data of [`extension`] do (up to sin(kπ)).
///
/// # Panics
/// If `g`'s shape is not `[xs.len(), ys.len(), zs.len()]`.
pub fn blend(
    g: ArrayView3<f64>,
    xs: ArrayView1<f64>,
    ys: ArrayView1<f64>,
    zs: ArrayView1<f64>,
) -> Array3<f64> {
    let axes = [xs, ys, zs];
    assert_eq!(
        g.dim(),
        (xs.len(), ys.len(), zs.len()),
        "blend: g must be [xs.len(), ys.len(), zs.len()]"
    );
    let mut b = Array3::zeros(g.raw_dim());
    for f in 0..FACES {
        let (normal, at_plus, _) = face(f);
        let nodes = axes[normal];
        let gf = g.index_axis(Axis(normal), if at_plus { nodes.len() - 1 } else { 0 });
        for (r, &rv) in nodes.iter().enumerate() {
            let w = if at_plus {
                (1.0 + rv) / 2.0
            } else {
                (1.0 - rv) / 2.0
            };
            b.index_axis_mut(Axis(normal), r).scaled_add(w, &gf);
        }
    }
    b
}

/// Face f's normal axis, whether it lies at +1, and its two coordinates in ascending order
/// (the layout of [`FACES`]).
fn face(f: usize) -> (usize, bool, [usize; 2]) {
    let normal = f / 2;
    let tangents = match normal {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    };
    (normal, f % 2 == 1, tangents)
}

/// κ_kl = (π/2)√(k² + l²) = √μ_kl, the decay rate of the face term φ_k φ_l along the normal.
fn kappa(k: usize, l: usize) -> f64 {
    mu(k, l).sqrt()
}

/// h = sinh(κt) / sinh(2κ) for t in [0, 2], as e^{κ(t − 2)} (1 − e^{−2κt}) / (1 − e^{−4κ}).
fn profile(kappa: f64, t: f64) -> f64 {
    (kappa * (t - 2.0)).exp() * (-2.0 * kappa * t).exp_m1() / (-4.0 * kappa).exp_m1()
}

/// ε_K of the extension u, 1 − T_K / [`T_INF`], with T_K = Σ_{k,l=1}^K λ_kl m(κ_kl) and m(κ)
/// the mean square of h over the normal direction: the expected fraction of u's energy in
/// L²(Ω) outside the truncation K (the faces are independent and each face's modes
/// orthogonal). ε_K of g itself is the 2D [`grf::eps_k`](super::grf::eps_k), each face being
/// a 2D draw.
pub fn eps_k_u(k: usize) -> f64 {
    1.0 - t_k(k) / T_INF
}

/// T_K = Σ_{k,l=1}^K λ_kl m(κ_kl).
fn t_k(k: usize) -> f64 {
    let mut acc = 0.0;
    for i in 1..=k {
        for j in 1..=k {
            acc += lambda(i, j) * profile_mean_square(kappa(i, j));
        }
    }
    acc
}

/// m(κ) = ½ ∫_0^2 h(t)² dt, h = sinh(κt) / sinh(2κ): the mean square of a face term's
/// normal profile over [−1, 1].
fn profile_mean_square(kappa: f64) -> f64 {
    // (sinh 4κ / 4κ − 1) / (2 sinh² 2κ), times e^{−4κ} above and below
    let (e4, e8) = ((-4.0 * kappa).exp(), (-8.0 * kappa).exp());
    ((1.0 - e8) / (4.0 * kappa) - 2.0 * e4) / (1.0 - e4).powi(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_operators::chebyshev::{apply_nd, diff2_matrix, nodes};
    use crate::neural_operators::pde::poisson::{grf, grf3d};
    use ndarray::{Array1, s};
    use std::f64::consts::PI;

    /// The one-dimensional sine values sin(kπ(x + 1)/2), k = 1..K, at one point.
    fn sines_at(x: f64, k: usize) -> Array1<f64> {
        Array1::from_shape_fn(k, |j| ((j + 1) as f64 * PI * (x + 1.0) / 2.0).sin())
    }

    /// Max |v| over all entries.
    fn max_abs<'a>(a: impl IntoIterator<Item = &'a f64>) -> f64 {
        a.into_iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// The extension at one point by the plain formula, sinh(κt) / sinh(2κ) (small K only).
    fn direct(c: ArrayView3<f64>, p: [f64; 3]) -> f64 {
        let k = c.dim().1;
        let mut acc = 0.0;
        for f in 0..FACES {
            let (normal, side) = (f / 2, f % 2);
            let tangent: Vec<usize> = (0..3).filter(|&a| a != normal).collect();
            let (sp, sq) = (sines_at(p[tangent[0]], k), sines_at(p[tangent[1]], k));
            let t = if side == 1 {
                1.0 + p[normal]
            } else {
                1.0 - p[normal]
            };
            for i in 0..k {
                for j in 0..k {
                    let kappa = mu(i + 1, j + 1).sqrt();
                    acc += c[[f, i, j]] * sp[i] * sq[j] * (kappa * t).sinh() / (2.0 * kappa).sinh();
                }
            }
        }
        acc
    }

    /// A field on the CGL grid of n nodes that is `v(i, j, k)` everywhere.
    fn grid_field(n: usize, v: impl Fn(usize, usize, usize) -> f64) -> Array3<f64> {
        Array3::from_shape_fn((n, n, n), |(i, j, k)| v(i, j, k))
    }

    #[test]
    fn blend_equals_g_on_the_faces() {
        let (n, k) = (33, 16);
        let x = nodes(n);
        let g = extension(
            face_coeffs(draw_xi(3).view(), k).view(),
            x.view(),
            x.view(),
            x.view(),
        );
        let b = blend(g.view(), x.view(), x.view(), x.view());
        let scale = max_abs(&g);
        for f in 0..FACES {
            let (normal, at_plus, _) = face(f);
            let r = if at_plus { n - 1 } else { 0 };
            let (bf, gf) = (b.index_axis(Axis(normal), r), g.index_axis(Axis(normal), r));
            let err = max_abs(&(&bf - &gf)) / scale;
            println!("face {f}: max |b − g| / max |g| = {err:.1e}");
            assert!(err <= 1e-15, "face {f}: {err:e}");
        }
    }

    #[test]
    fn blend_is_linear_along_the_normal() {
        let n = 9;
        let x = nodes(n);
        for f in 0..FACES {
            let (normal, at_plus, [p, q]) = face(f);
            let r_face = if at_plus { n - 1 } else { 0 };
            let on_face_interior = |idx: [usize; 3]| {
                idx[normal] == r_face
                    && (1..n - 1).contains(&idx[p])
                    && (1..n - 1).contains(&idx[q])
            };
            // g on face f vanishes on its edges, zero on the other faces; the interior holds
            // values the blend must ignore
            let value = |i, j, k| ((7 * i + 3 * j + 5 * k) % 11) as f64 - 4.5;
            let interior = |idx: [usize; 3]| idx.iter().all(|&a| (1..n - 1).contains(&a));
            let g = grid_field(n, |i, j, k| {
                let idx = [i, j, k];
                if on_face_interior(idx) || interior(idx) {
                    value(i, j, k)
                } else {
                    0.0
                }
            });
            let b = blend(g.view(), x.view(), x.view(), x.view());
            let expected = grid_field(n, |i, j, k| {
                let mut idx = [i, j, k];
                let rv = x[idx[normal]];
                let w = if at_plus {
                    (1.0 + rv) / 2.0
                } else {
                    (1.0 - rv) / 2.0
                };
                idx[normal] = r_face;
                w * g[idx]
            });
            assert_eq!(b, expected, "face {f}");
        }
    }

    #[test]
    fn extension_matches_direct_sum() {
        let k = 4;
        let c = face_coeffs(draw_xi(5).view(), k);
        let (x, y, z) = (nodes(9), nodes(7), nodes(5));
        let fast = extension(c.view(), x.view(), y.view(), z.view());
        assert_eq!(fast.dim(), (9, 7, 5));
        let slow =
            Array3::from_shape_fn((9, 7, 5), |(i, j, l)| direct(c.view(), [x[i], y[j], z[l]]));
        let (scale, err) = (max_abs(&slow), max_abs(&(&fast - &slow)));
        println!("extension against the direct sum: max |diff| {err:.1e}, scale {scale:.2}");
        assert!(err <= 1e-14 * scale, "{err:e} against scale {scale:e}");
    }

    #[test]
    fn extension_equals_g_on_boundary() {
        let (n, k) = (33, 16);
        let x = nodes(n);
        let c = face_coeffs(draw_xi(7).view(), k);
        let u = extension(c.view(), x.view(), x.view(), x.view());
        let mut worst = 0.0_f64;
        for f in 0..FACES {
            let (normal, side) = (f / 2, f % 2);
            let on_face = u.index_axis(Axis(normal), if side == 1 { n - 1 } else { 0 });
            // the face's coordinates are the other two axes in ascending order
            let g = grf::evaluate(c.index_axis(Axis(0), f), x.view(), x.view());
            let (scale, err) = (max_abs(&g), max_abs(&(&on_face - &g)));
            println!("face {f}: max |u − g| {err:.1e}, max |g| {scale:.2}");
            assert!(err <= 1e-14 * scale, "face {f}: {err:e} against {scale:e}");
            worst = worst.max(err / scale);
        }
        println!("u = g on ∂Ω: worst relative {worst:.1e}");
    }

    #[test]
    fn extension_is_harmonic() {
        // Δu by the CGL second-derivative matrix along each axis, at the interior nodes. K = 4
        // keeps κ ≤ 8.9, resolved on n = 33; the scale is Σ |c| κ², the bound on each term's
        // second derivatives.
        let (n, k) = (33, 4);
        let x = nodes(n);
        let c = face_coeffs(draw_xi(2).view(), k);
        let u = extension(c.view(), x.view(), x.view(), x.view());
        let (d2, id) = (diff2_matrix(n), Array2::eye(n));
        let mut lap = Array3::zeros((n, n, n));
        for axis in 0..3 {
            let mut ts = [id.view(), id.view(), id.view()];
            ts[axis] = d2.view();
            lap += &apply_nd(&ts, u.view());
        }
        let interior = lap.slice(s![1..n - 1, 1..n - 1, 1..n - 1]);
        let scale: f64 = c
            .indexed_iter()
            .map(|((_, i, j), v)| v.abs() * mu(i + 1, j + 1))
            .sum();
        let err = max_abs(interior);
        println!("Δu by D² at the interior nodes: {err:.1e} against Σ|c|κ² {scale:.1}");
        // measured 1.9e-13 relative (n = 33, seed 2)
        assert!(err <= 2e-12 * scale, "{err:e} against {scale:e}");
    }

    #[test]
    fn extension_solves_laplace_by_stencil() {
        // The 7-point stencil at interior points, O(h²): independent of D².
        let c = face_coeffs(draw_xi(9).view(), 8);
        let h = 1e-3;
        let mut worst = 0.0_f64;
        for p in [[0.1, -0.3, 0.55], [-0.7, 0.2, 0.0], [0.45, 0.8, -0.6]] {
            let axis = |v: f64| Array1::from(vec![v - h, v, v + h]);
            let (x, y, z) = (axis(p[0]), axis(p[1]), axis(p[2]));
            let uu = extension(c.view(), x.view(), y.view(), z.view());
            let lap = (uu[[0, 1, 1]]
                + uu[[2, 1, 1]]
                + uu[[1, 0, 1]]
                + uu[[1, 2, 1]]
                + uu[[1, 1, 0]]
                + uu[[1, 1, 2]]
                - 6.0 * uu[[1, 1, 1]])
                / (h * h);
            worst = worst.max(lap.abs());
        }
        let scale: f64 = c
            .indexed_iter()
            .map(|((_, i, j), v)| v.abs() * mu(i + 1, j + 1))
            .sum();
        println!("Δu by the stencil: {worst:.1e} against Σ|c|κ² {scale:.1}");
        // measured 2.0e-8 relative; the O(h²) bound h² max κ² / 12 is 2.6e-5
        assert!(worst <= 1e-6 * scale, "{worst:e} against {scale:e}");
    }

    #[test]
    fn face_coeffs_are_the_2d_draws() {
        let xi = draw_xi(11);
        let c = face_coeffs(xi.view(), 8);
        assert_eq!(c.dim(), (FACES, 8, 8));
        for f in 0..FACES {
            assert_eq!(
                c.index_axis(Axis(0), f),
                grf::forcing_coeffs(xi.index_axis(Axis(0), f), 8)
            );
        }
        // nested: the leading block of K = 16 is K = 8's up to √(S_16 / S_8)
        let c16 = face_coeffs(xi.view(), 16);
        let lead = c16.slice(s![.., ..8, ..8]).to_owned() * (grf::s_k(16) / grf::s_k(8)).sqrt();
        assert!(max_abs(&(&lead - &c)) <= 1e-14 * max_abs(&c));
    }

    #[test]
    fn draw_order_is_face_major() {
        let xi = draw_xi(4);
        assert_eq!(xi.dim(), (FACES, K_MAX, K_MAX));
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        rng.set_stream(STREAM);
        let draws: Vec<f64> = (0..FACES * K_MAX * K_MAX)
            .map(|_| StandardNormal.sample(&mut rng))
            .collect();
        assert_eq!(xi.iter().copied().collect::<Vec<_>>(), draws);
        assert_eq!(xi[[1, 0, 1]], draws[K_MAX * K_MAX + 1]);
        assert_eq!(xi, draw_xi(4));
    }

    #[test]
    fn stream_differs_from_2d_and_3d() {
        let xi = draw_xi(0);
        let first: Vec<f64> = xi.iter().take(K_MAX * K_MAX).copied().collect();
        for other in [
            grf::draw_xi(0).iter().copied().collect::<Vec<_>>(),
            grf3d::draw_xi(0)
                .iter()
                .take(K_MAX * K_MAX)
                .copied()
                .collect(),
        ] {
            assert!(first.iter().zip(&other).all(|(a, b)| a != b));
        }
        for pin in ["rand_chacha 0.10.0", "rand_distr 0.6.0 StandardNormal"] {
            assert!(grf::RNG.contains(pin) && RNG.contains(pin), "{pin}");
        }
    }

    #[test]
    fn profile_mean_square_matches_quadrature() {
        // ½ ∫_0^2 h(t)² dt by composite Simpson on 20,000 panels, h = sinh(κt) / sinh(2κ).
        for kappa in [mu(1, 1).sqrt(), 5.0, mu(8, 3).sqrt()] {
            let m = 20_000;
            let dt = 2.0 / m as f64;
            let h2 = |t: f64| ((kappa * t).sinh() / (2.0 * kappa).sinh()).powi(2);
            let simpson: f64 = (0..m)
                .map(|i| {
                    let t = i as f64 * dt;
                    dt / 6.0 * (h2(t) + 4.0 * h2(t + dt / 2.0) + h2(t + dt))
                })
                .sum::<f64>()
                / 2.0;
            let closed = profile_mean_square(kappa);
            println!("κ = {kappa:.3}: m(κ) {closed:.12e}, Simpson {simpson:.12e}");
            assert!((closed - simpson).abs() <= 1e-10 * closed);
        }
    }

    #[test]
    fn eps_k_table() {
        // T_∞ from the sums to 1000 and 2000 with their K⁻³ tail extrapolated (the tail beyond
        // 2000 is then (T_2000 − T_1000) / 7).
        let (t1000, t2000) = (t_k(1000), t_k(2000));
        let t_inf = t2000 + (t2000 - t1000) / 7.0;
        let (tail, rel) = ((t_inf - t2000) / t_inf, (t_inf - T_INF).abs() / T_INF);
        println!("T_∞ {t_inf:.12e} (tail beyond 2000 {tail:.1e}), relative to T_INF {rel:.1e}");
        assert!(tail <= 1e-8, "T sum not converged: {tail:e}");
        assert!(rel <= 1e-10, "T_∞ recomputed {t_inf:e}, constant {T_INF:e}");

        println!("| K | n | ε_K of g (2D) | ε_K of u |");
        let mut last = 1.0;
        for k in [8, 16, 32, 64] {
            let (eg, eu) = (grf::eps_k(k), eps_k_u(k));
            println!("| {k} | {} | {eg:.2e} | {eu:.2e} |", 2 * k + 1);
            assert!(eu < eg && eu < last, "K = {k}: ε of u {eu:e}, of g {eg:e}");
            last = eu;
        }
    }

    #[test]
    #[should_panic(expected = "K must be in 1..=64")]
    fn k_above_k_max_panics() {
        face_coeffs(draw_xi(0).view(), K_MAX + 1);
    }
}
