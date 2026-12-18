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

const FIX: &str = "run evita-models (or `cargo xtask fetch-models` in a source checkout)";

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

/// The shared per-user models folder every Evita install reads, so models are
/// downloaded once whichever release is run (`evita-models` installs there):
/// `EVITA_MODELS_DIR`, else `%LOCALAPPDATA%\Evita\models` on Windows and
/// `$XDG_DATA_HOME/evita/models` (`~/.local/share/evita/models`) elsewhere.
pub fn shared_models_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("EVITA_MODELS_DIR").filter(|d| !d.is_empty()) {
        return Some(d.into());
    }
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Evita").join("models"))
    } else if let Some(d) = std::env::var_os("XDG_DATA_HOME").filter(|d| !d.is_empty()) {
        Some(PathBuf::from(d).join("evita").join("models"))
    } else {
        std::env::var_os("HOME").map(|d| PathBuf::from(d).join(".local/share/evita/models"))
    }
}

/// The manifest plus where model files are looked for: the local cache
/// directory (`models/cache/` next to the manifest) first, then the shared
/// per-user folder (see [`shared_models_dir`]) if one is set.
#[derive(Debug)]
pub struct ModelStore {
    manifest: Manifest,
    cache: PathBuf,
    shared: Option<PathBuf>,
}

impl ModelStore {
    /// Local cache only (tests, `cargo xtask`).
    pub fn new(manifest: Manifest, cache: impl Into<PathBuf>) -> Self {
        Self {
            manifest,
            cache: cache.into(),
            shared: None,
        }
    }

    /// The local cache, then the shared per-user folder: what the editor and
    /// the CLI use, so any release finds models installed by `evita-models`.
    pub fn with_shared(manifest: Manifest, cache: impl Into<PathBuf>) -> Self {
        Self {
            shared: shared_models_dir(),
            ..Self::new(manifest, cache)
        }
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache
    }

    pub fn shared_dir(&self) -> Option<&Path> {
        self.shared.as_deref()
    }

    /// Candidate files for a model, in search order.
    fn candidates(&self, e: &ModelEntry) -> Vec<PathBuf> {
        let mut v = vec![self.cache.join(e.file_name())];
        if let Some(s) = &self.shared {
            v.push(e.shared_path(s));
        }
        v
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

    /// The file for `name`: the first that exists in search order, else where
    /// it would be installed (the shared folder if set, else the local cache).
    pub fn path_of(&self, name: &str) -> Result<PathBuf, ModelError> {
        let c = self.candidates(self.entry(name)?);
        Ok(c.iter()
            .find(|p| p.is_file())
            .or_else(|| c.last())
            .cloned()
            .expect("at least the local cache"))
    }

    /// Read and verify a model. The returned bytes are exactly the ones hashed.
    pub fn load(&self, name: &str) -> Result<VerifiedModel, ModelError> {
        let e = self.entry(name)?;
        let want = e.sha256.as_deref().unwrap_or_default().to_ascii_lowercase();
        let path = self.path_of(name)?;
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
