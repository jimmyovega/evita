//! Inference backends (ONNX Runtime from M1) and the pinned model manifest.

pub mod manifest;

pub use manifest::{Manifest, ModelEntry, ModelStatus};
