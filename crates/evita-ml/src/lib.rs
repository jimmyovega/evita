//! Inference backends behind one trait, plus the pinned model manifest.
//!
//! Flow: [`ModelStore::load`] verifies a model's SHA-256 and returns its bytes;
//! an [`InferenceBackend`] (chosen with `EVITA_BACKEND`, CPU by default) turns
//! those bytes into a [`Session`]; dropping the session unloads the model.

pub mod backend;
pub mod manifest;
mod ort_backend;
pub mod store;
pub mod testmodel;

pub use backend::{
    BackendKind, FailureKind, InferError, InferenceBackend, Session, Tensor, TensorSpec,
    classify_failure,
};
pub use manifest::{Hosting, Manifest, ModelEntry, ModelStatus};
pub use store::{ModelError, ModelStore, VerifiedModel, shared_models_dir};
