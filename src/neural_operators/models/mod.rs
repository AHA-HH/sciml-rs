//! Models
//!
//! Full operator networks assembled from the layer primitives (`fno`, `uno`), the trait every
//! operator implements for the training stack (`operator`), the registry of operators by
//! kind (`registry`), and batched inference to the host (`predict`).

pub mod fno;
pub mod local_no;
pub mod operator;
pub mod predict;
pub mod registry;
pub mod uno;
