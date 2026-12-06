//! `models/manifest.toml`: every model the app may load, pinned by SHA-256.
//! Weights live outside git (GitHub Release assets) and are cached locally.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ManifestError {
    // The underlying error is exposed as `source()`, not repeated in the
    // message, so error reporters (anyhow) print it exactly once.
    #[error("reading {path}")]
    Io { path: PathBuf, source: io::Error },
    #[error("invalid manifest TOML")]
    Parse(#[from] toml::de::Error),
    #[error("duplicate model name `{0}`")]
    Duplicate(String),
    #[error("model `{0}` is marked ready but has no url or sha256")]
    Incomplete(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelStatus {
    /// Chosen but not yet exported/uploaded.
    Planned,
    /// URL and checksum are pinned; fetchable.
    Ready,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    pub task: String,
    pub milestone: String,
    pub source: String,
    pub license: String,
    pub status: ModelStatus,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub file: Option<String>,
}

impl ModelEntry {
    /// Local cache file name.
    pub fn file_name(&self) -> String {
        self.file
            .clone()
            .unwrap_or_else(|| format!("{}.onnx", self.name))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    #[serde(rename = "model", default)]
    pub models: Vec<ModelEntry>,
}

impl Manifest {
    pub fn parse(text: &str) -> Result<Self, ManifestError> {
        let m: Manifest = toml::from_str(text)?;
        let mut seen = std::collections::HashSet::new();
        for e in &m.models {
            if !seen.insert(e.name.as_str()) {
                return Err(ManifestError::Duplicate(e.name.clone()));
            }
            if e.status == ModelStatus::Ready && (e.url.is_none() || e.sha256.is_none()) {
                return Err(ManifestError::Incomplete(e.name.clone()));
            }
        }
        Ok(m)
    }

    pub fn load(path: &Path) -> Result<Self, ManifestError> {
        let text = fs::read_to_string(path).map_err(|source| ManifestError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::parse(&text)
    }

    pub fn ready(&self) -> impl Iterator<Item = &ModelEntry> {
        self.models
            .iter()
            .filter(|m| m.status == ModelStatus::Ready)
    }
}

/// Lowercase hex SHA-256 of a file, streamed.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    io::copy(&mut f, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
[[model]]
name = "a"
task = "face-detect"
milestone = "M3"
source = "x"
license = "MIT"
status = "planned"

[[model]]
name = "b"
task = "matting"
milestone = "M7"
source = "y"
license = "MIT"
status = "ready"
url = "https://example.invalid/b.onnx"
sha256 = "00"
"#;

    #[test]
    fn parses_and_filters_ready() {
        let m = Manifest::parse(SAMPLE).unwrap();
        assert_eq!(m.models.len(), 2);
        assert_eq!(
            m.ready().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            ["b"]
        );
        assert_eq!(m.models[0].file_name(), "a.onnx");
    }

    #[test]
    fn rejects_duplicates() {
        let dup = format!(
            "{SAMPLE}\n[[model]]\nname=\"a\"\ntask=\"t\"\nmilestone=\"M3\"\nsource=\"s\"\nlicense=\"l\"\nstatus=\"planned\"\n"
        );
        assert!(matches!(Manifest::parse(&dup), Err(ManifestError::Duplicate(n)) if n == "a"));
    }

    #[test]
    fn rejects_ready_without_checksum() {
        let bad = "[[model]]\nname=\"c\"\ntask=\"t\"\nmilestone=\"M3\"\nsource=\"s\"\nlicense=\"l\"\nstatus=\"ready\"\nurl=\"u\"\n";
        assert!(matches!(
            Manifest::parse(bad),
            Err(ManifestError::Incomplete(_))
        ));
    }

    #[test]
    fn repo_manifest_is_valid() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/manifest.toml");
        Manifest::load(&path).expect("models/manifest.toml must parse");
    }

    #[test]
    fn hashes_file() {
        let dir = std::env::temp_dir().join(format!("evita-sha-{}", std::process::id()));
        fs::write(&dir, b"abc").unwrap();
        let got = sha256_file(&dir).unwrap();
        fs::remove_file(&dir).ok();
        assert_eq!(
            got,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
