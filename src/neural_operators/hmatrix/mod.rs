//! Hierarchical matrices in the HODLR format (hierarchically off-diagonal low rank), on
//! the host in f64: NTK preconditioning's CK0.2 (`docs/design/ntk-preconditioning.md` §6,
//! decision D6), shared with the fitted residual preconditioner, which adds a fit from data
//! pairs (`docs/design/fitted-residual-preconditioner.md` §5.2).
//!
//! A [`ClusterTree`] bisects a tensor grid's points; a [`Hodlr`] matrix on it keeps every
//! leaf's diagonal block dense and every off-diagonal block of every level as U Vᵀ. It is
//! built from a dense matrix ([`Hodlr::from_dense`]), from its parts ([`Hodlr::from_parts`],
//! for a fit that updates the factors), or from products with a symmetric matrix
//! ([`peel`]), or fitted to data pairs ([`fit_then_compress`], [`fit_in_structure`]); it is
//! applied, solved (recursive Woodbury) and densified.
//!
//! Behind `datagen` (LAPACK through RLST: `gesvd` and `getrf`/`getrs`). Imports nothing from
//! `models/`, `training/` or `optim/`.

mod fit;
mod hodlr;
mod linalg;
mod peel;
mod tree;

pub use fit::{fit_in_structure, fit_then_compress};
pub use hodlr::{Hodlr, LowRank, OffDiagonal, Truncation};
pub use peel::peel;
pub use tree::ClusterTree;

#[cfg(test)]
mod tests;
