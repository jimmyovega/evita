//! Core types for Evita: linear-light image buffers, color conversion, and the
//! non-destructive edit graph (parameters only, never pixel deltas).
#![forbid(unsafe_code)]

pub mod color;
pub mod edit;
pub mod image;

pub use edit::{EditGraph, EditOp, EffectId};
pub use image::ImageF32;
