//! Core types for Evita: linear-light image buffers, color conversion, and the
//! non-destructive edit graph (parameters only, never pixel deltas), and the
//! project / preset file formats.
#![forbid(unsafe_code)]

pub mod color;
pub mod edit;
pub mod image;
pub mod project;

pub use edit::{EditGraph, EditOp, EffectId};
pub use image::ImageF32;
pub use project::{Autosave, Preset, Project, ProjectError, ProjectImage, Recovered};
