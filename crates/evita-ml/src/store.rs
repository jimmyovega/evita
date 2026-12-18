//! Verified model loading (docs/security.md T3, issue #36).
//!
//! Native model parsers (ONNX Runtime, ncnn) are large C++ code bases and must only
//! ever see bytes whose SHA-256 matches the manifest pin. To avoid a
//! check-then-load race (file swapped between hashing and opening), the store reads
//! the file into memory once, hashes those bytes, and hands the *same bytes* to the
//! backend. Backends load from memory, never from a path.

use crate::manifest::{Manifest, ModelEntry, ModelStatus};
use sha2::{Digest, Sha256};
use std::{
    fmt, fs, io,
    path::{Path, PathBuf},
};
use thiserror::Error;

const FIX: &str = "run `cargo xtask fetch-models`";

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("model `{0}` is not in models/manifest.toml")]
    Unknown(String),
    #[error("model `{0}` is still planned (no published file or checksum yet)")]
    NotReady(String),
    // What to do comes first: the app shortens long reasons, and the path is
    // the part that can go (v0.3.0-explore cut off everything after it).
    #[error("model `{name}` is not installed; {FIX} (expected at {path})")]
    Missing { name: String, path: PathBuf },
    #[error("reading model `{name}` at {path}")]
    Io {
        name: String,
        path: PathBuf,
        source: io::Error,
    },
    #[error(
        "model `{name}` failed its integrity check (sha256 {got}, expected {want}); \
         the file is corrupt, truncated or tampered with. Delete {path} and {FIX}"
    )]
    Mismatch {
        name: String,
        path: PathBuf,
        got: String,
        want: String,
    },
}

/// Model bytes whose SHA-256 matched the manifest. Only obtainable through
/// [`ModelStore::load`], so a backend taking `&VerifiedModel` cannot be handed
/// unverified data.
pub struct VerifiedModel {
    name: String,
    sha256: String,
    bytes: Vec<u8>,
}

impl VerifiedModel {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl fmt::Debug for VerifiedModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VerifiedModel")
            .field("name", &self.name)
            .field("sha256", &self.sha256)
            .field("len", &self.bytes.len())
            .finish()
    }
}

/// The manifest plus the local cache directory (normally `models/cache/`).
#[derive(Debug)]
pub struct ModelStore {
    manifest: Manifest,
    cache: PathBuf,
}

impl ModelStore {
    pub fn new(manifest: Manifest, cache: impl Into<PathBuf>) -> Self {
        Self {
            manifest,
            cache: cache.into(),
        }
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache
    }

    fn entry(&self, name: &str) -> Result<&ModelEntry, ModelError> {
        let e = self
            .manifest
            .models
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| ModelError::Unknown(name.into()))?;
        match (&e.status, &e.sha256) {
            (ModelStatus::Ready, Some(_)) => Ok(e),
            _ => Err(ModelError::NotReady(name.into())),
        }
    }

    /// The pinned SHA-256 of a ready model, without reading the file. Analysis
    /// cache keys use it, so a cache hit never loads the model (#100).
    pub fn sha256_of(&self, name: &str) -> Result<String, ModelError> {
        Ok(self
            .entry(name)?
            .sha256
            .as_deref()
            .unwrap_or_default()
            .to_ascii_lowercase())
    }

    /// Where the cached file for `name` lives (it may not exist yet).
    pub fn path_of(&self, name: &str) -> Result<PathBuf, ModelError> {
        Ok(self.cache.join(self.entry(name)?.file_name()))
    }

    /// Read and verify a model. The returned bytes are exactly the ones hashed.
    pub fn load(&self, name: &str) -> Result<VerifiedModel, ModelError> {
        let e = self.entry(name)?;
        let want = e.sha256.as_deref().unwrap_or_default().to_ascii_lowercase();
        let path = self.cache.join(e.file_name());
        let bytes = fs::read(&path).map_err(|source| {
            if source.kind() == io::ErrorKind::NotFound {
                ModelError::Missing {
                    name: name.into(),
                    path: path.clone(),
                }
            } else {
                ModelError::Io {
                    name: name.into(),
                    path: path.clone(),
                    source,
                }
            }
        })?;
        let got = format!("{:x}", Sha256::digest(&bytes));
        if got != want {
            return Err(ModelError::Mismatch {
                name: name.into(),
                path,
                got,
                want,
            });
        }
        Ok(VerifiedModel {
            name: name.into(),
            sha256: got,
            bytes,
        })
    }
}
