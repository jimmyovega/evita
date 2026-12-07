//! Inference backends (ONNX Runtime from M1) and the pinned model manifest.

pub mod manifest;
pub mod store;

pub use manifest::{Manifest, ModelEntry, ModelStatus};
pub use store::{ModelError, ModelStore, VerifiedModel};
