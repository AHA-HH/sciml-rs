//! −Δu = f on [−1, 1]² (design §4) and on [−1, 1]³ (3D proposal §3.1), with u = 0 on the
//! boundary.
//!
//! [`collocation`] is solver A, the source of every training label, and A3, its 3D form.
//! `sparse` (test-only) is solver C, the validation oracle that checks A; it never produces
//! labels. [`grf`] samples the GRF forcings of design §3.3, and [`dataset`] turns them into
//! labelled, checked splits (design §5.1). [`grf3d`] samples the 3D forcings (3D proposal
//! §3.3), and [`dataset3d`] the 3D splits (3D proposal §6). [`laplace3d`] draws the face
//! boundary data of Δu = 0 on [−1, 1]³ and gives their exact harmonic extension (3D
//! proposal §3.4), and [`laplace_dataset3d`] the 3D Laplace splits (D6).

pub mod collocation;
pub mod dataset;
pub mod dataset3d;
pub mod grf;
pub mod grf3d;
pub mod laplace3d;
pub mod laplace_dataset3d;
#[cfg(test)]
mod manufactured;
#[cfg(test)]
mod sparse;
