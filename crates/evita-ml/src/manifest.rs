//! `models/manifest.toml`: every model the app may load, pinned by SHA-256.
//! Weights live outside git and are cached locally. Where they come from is
//! decided per model by its licence (ADR-0004): the repo is public, so only
//! models whose licence allows redistribution may be published as our own
//! Release assets; everything else is fetched from its upstream publisher or
//! converted locally from the upstream file.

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
    #[error("model `{0}`: sha256 must be 64 hex characters")]
    BadChecksum(String),
    #[error("model `{0}`: `file` must be a plain file name inside the model cache")]
    BadFileName(String),
    #[error("model `{name}`: {reason} (ADR-0004)")]
    Hosting { name: String, reason: &'static str },
}

/// Where our published model files live. Only `hosting = "release"` entries may
/// point here, and only if their licence allows redistribution.
pub const RELEASE_PREFIX: &str = "https://github.com/jimmyovega/evita/releases/download/models-v1/";

/// How a model reaches `models/cache/` (ADR-0004).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Hosting {
    /// Our own conversion, published as a `models-v1` Release asset. Requires
    /// `redistribute = true`.
    Release,
    /// Downloaded from the original publisher's URL, pinned by SHA-256. We
    /// never re-publish the file.
    Upstream,
    /// The upstream file (`url`, pinned by `upstream_sha256`) is downloaded and
    /// converted to ONNX on the user's machine; `sha256` pins the converted file.
    /// For weights that may not be redistributed and are not published as ONNX.
    Convert,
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
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    pub name: String,
    pub task: String,
    pub milestone: String,
    pub source: String,
    pub license: String,
    /// May we publish this model's weights (or a conversion of them) ourselves?
    /// Decided from the weights' licence *and* their training data's terms.
    pub redistribute: bool,
    pub hosting: Hosting,
    pub status: ModelStatus,
    /// What `cargo xtask fetch-models` downloads.
    #[serde(default)]
    pub url: Option<String>,
    /// SHA-256 of the file the app loads.
    #[serde(default)]
    pub sha256: Option<String>,
    /// `hosting = "convert"` only: SHA-256 of the downloaded upstream file.
    #[serde(default)]
    pub upstream_sha256: Option<String>,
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

    /// Where this model lives in the shared per-user models folder:
    /// `<dir>/<name>/<first 16 hex of sha256>/<file>`. Keyed by the pin, so
    /// releases that pin different versions of a model can share the folder.
    pub fn shared_path(&self, dir: &Path) -> PathBuf {
        let sha = self.sha256.as_deref().unwrap_or("unpinned");
        let short: String = sha
            .chars()
            .take(16)
            .collect::<String>()
            .to_ascii_lowercase();
        dir.join(&self.name).join(short).join(self.file_name())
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
            for h in [&e.sha256, &e.upstream_sha256].into_iter().flatten() {
                if !(h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())) {
                    return Err(ManifestError::BadChecksum(e.name.clone()));
                }
            }
            check_hosting(e)?;
            // `name` doubles as the default file stem, so it is checked too.
            if !is_plain_file_name(&e.file_name()) {
                return Err(ManifestError::BadFileName(e.name.clone()));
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

fn check_hosting(e: &ModelEntry) -> Result<(), ManifestError> {
    let fail = |reason| {
        Err(ManifestError::Hosting {
            name: e.name.clone(),
            reason,
        })
    };
    if e.hosting == Hosting::Release && !e.redistribute {
        return fail("hosting = \"release\" needs redistribute = true");
    }
    if let Some(url) = &e.url {
        if !url.starts_with("https://") {
            return fail("url must be https");
        }
        let ours = url.starts_with(RELEASE_PREFIX);
        if ours && e.hosting != Hosting::Release {
            return fail("only hosting = \"release\" models may point at our Release assets");
        }
        if !ours && e.hosting == Hosting::Release {
            return fail("hosting = \"release\" models must point at the models-v1 Release");
        }
    }
    let convert = e.hosting == Hosting::Convert;
    if !convert && e.upstream_sha256.is_some() {
        return fail("upstream_sha256 is only for hosting = \"convert\"");
    }
    if convert && e.status == ModelStatus::Ready && e.upstream_sha256.is_none() {
        return fail("ready convert models need upstream_sha256");
    }
    Ok(())
}

/// A single path component: no separators, no `..`, no drive prefix, not hidden.
/// Keeps every cached model confined to the cache directory (T2/T3).
fn is_plain_file_name(f: &str) -> bool {
    !f.is_empty() && !f.starts_with('.') && !f.contains(['/', '\\', ':', '\0'])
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
redistribute = true
hosting = "upstream"
status = "planned"

[[model]]
name = "b"
task = "matting"
milestone = "M7"
source = "y"
license = "MIT"
redistribute = true
hosting = "upstream"
status = "ready"
url = "https://example.invalid/b.onnx"
sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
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
            "{SAMPLE}\n[[model]]\nname=\"a\"\ntask=\"t\"\nmilestone=\"M3\"\nsource=\"s\"\nlicense=\"l\"\nredistribute=false\nhosting=\"upstream\"\nstatus=\"planned\"\n"
        );
        assert!(matches!(Manifest::parse(&dup), Err(ManifestError::Duplicate(n)) if n == "a"));
    }

    #[test]
    fn rejects_ready_without_checksum() {
        let bad = one("status=\"ready\"\nurl=\"https://example.invalid/c\"");
        assert!(matches!(
            Manifest::parse(&bad),
            Err(ManifestError::Incomplete(_))
        ));
    }

    fn one(extra: &str) -> String {
        format!(
            "[[model]]\nname=\"c\"\ntask=\"t\"\nmilestone=\"M3\"\nsource=\"s\"\nlicense=\"l\"\nredistribute=false\nhosting=\"upstream\"\n{extra}\n"
        )
    }

    #[test]
    fn rejects_malformed_checksum() {
        let bad = one("status=\"ready\"\nurl=\"https://e.invalid/u\"\nsha256=\"abc\"");
        assert!(matches!(
            Manifest::parse(&bad),
            Err(ManifestError::BadChecksum(_))
        ));
    }

    #[test]
    fn rejects_file_names_that_escape_the_cache() {
        for f in [
            "../x.onnx",
            "a/b.onnx",
            r"a\b.onnx",
            "C:x.onnx",
            "..",
            ".hidden",
            "",
        ] {
            let bad = one(&format!("status=\"planned\"\nfile={f:?}"));
            assert!(
                matches!(Manifest::parse(&bad), Err(ManifestError::BadFileName(_))),
                "{f:?} must be rejected"
            );
        }
        assert!(Manifest::parse(&one("status=\"planned\"\nfile=\"ok.onnx\"")).is_ok());
    }

    /// `one()` but with its own redistribute/hosting lines.
    fn entry(fields: &str) -> String {
        format!(
            "[[model]]\nname=\"c\"\ntask=\"t\"\nmilestone=\"M3\"\nsource=\"s\"\nlicense=\"l\"\n{fields}\n"
        )
    }

    fn hosting_err(fields: &str) -> bool {
        matches!(
            Manifest::parse(&entry(fields)),
            Err(ManifestError::Hosting { .. })
        )
    }

    const SHA: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn hosting_rules() {
        let ours = format!("url=\"{RELEASE_PREFIX}c.onnx\"");
        // Non-redistributable weights can never be our Release asset.
        assert!(hosting_err(
            "redistribute=false\nhosting=\"release\"\nstatus=\"planned\""
        ));
        assert!(hosting_err(&format!(
            "redistribute=false\nhosting=\"upstream\"\nstatus=\"planned\"\n{ours}"
        )));
        assert!(hosting_err(&format!(
            "redistribute=true\nhosting=\"convert\"\nstatus=\"planned\"\n{ours}"
        )));
        // Release entries point at the models-v1 Release, and only https.
        assert!(hosting_err(
            "redistribute=true\nhosting=\"release\"\nstatus=\"planned\"\nurl=\"https://elsewhere.invalid/c\""
        ));
        assert!(hosting_err(
            "redistribute=true\nhosting=\"upstream\"\nstatus=\"planned\"\nurl=\"http://e.invalid/c\""
        ));
        // upstream_sha256 belongs to convert entries, which need it when ready.
        assert!(hosting_err(&format!(
            "redistribute=true\nhosting=\"upstream\"\nstatus=\"planned\"\nupstream_sha256=\"{SHA}\""
        )));
        assert!(hosting_err(&format!(
            "redistribute=false\nhosting=\"convert\"\nstatus=\"ready\"\nurl=\"https://e.invalid/c.pth\"\nsha256=\"{SHA}\""
        )));
        // Valid combinations.
        for ok in [
            format!(
                "redistribute=true\nhosting=\"release\"\nstatus=\"ready\"\n{ours}\nsha256=\"{SHA}\""
            ),
            format!(
                "redistribute=false\nhosting=\"upstream\"\nstatus=\"ready\"\nurl=\"https://e.invalid/c.onnx\"\nsha256=\"{SHA}\""
            ),
            format!(
                "redistribute=false\nhosting=\"convert\"\nstatus=\"ready\"\nurl=\"https://e.invalid/c.pth\"\nsha256=\"{SHA}\"\nupstream_sha256=\"{SHA}\""
            ),
        ] {
            Manifest::parse(&entry(&ok)).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
    }

    #[test]
    fn hosting_and_redistribute_are_required_and_fields_strict() {
        assert!(matches!(
            Manifest::parse(&entry("hosting=\"upstream\"\nstatus=\"planned\"")),
            Err(ManifestError::Parse(_))
        ));
        assert!(matches!(
            Manifest::parse(&entry("redistribute=true\nstatus=\"planned\"")),
            Err(ManifestError::Parse(_))
        ));
        // A misspelt field is an error, not silently ignored.
        assert!(matches!(
            Manifest::parse(&entry(
                "redistribute=true\nhosting=\"upstream\"\nstatus=\"planned\"\nredistibute=false"
            )),
            Err(ManifestError::Parse(_))
        ));
    }

    /// The repo manifest: every non-redistributable model stays off our Release.
    #[test]
    fn repo_manifest_never_rehosts_restricted_weights() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/manifest.toml");
        let m = Manifest::load(&path).unwrap();
        for e in &m.models {
            if !e.redistribute {
                assert_ne!(e.hosting, Hosting::Release, "{}", e.name);
            }
        }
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
