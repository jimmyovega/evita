//! Project and preset files, and project autosave (docs/security.md T2).
//!
//! Both are JSON with a `version` field. Files are untrusted input (a project
//! may come from another machine or be corrupted), so:
//! - the version is read first; a newer or unknown version is refused with a
//!   message that says so, instead of a confusing field error;
//! - the schema is strict (unknown fields are errors) and sizes are capped;
//! - every path read from a project is resolved through [`confine`], which
//!   refuses `..`, absolute paths outside the allowed roots, and symlinks that
//!   lead out of them.
//!
//! Autosave keeps the previous good save: if the latest is corrupt, loading
//! falls back to it.

use crate::edit::EditOp;
use serde::{Deserialize, Serialize};
use std::{
    fs, io,
    path::{Component, Path, PathBuf},
};
use thiserror::Error;

/// The project-file version this build writes and reads.
pub const PROJECT_VERSION: u32 = 1;
/// The preset-file version this build writes and reads.
pub const PRESET_VERSION: u32 = 1;

/// Largest project or preset file accepted. Real ones are a few KB per photo.
pub const MAX_FILE_BYTES: u64 = 64 << 20;
/// Most photos in one project.
pub const MAX_IMAGES: usize = 100_000;
/// Most edit ops on one photo or in one preset.
pub const MAX_OPS: usize = 1_000;
/// Longest string (path, name, effect id, parameter name), in bytes.
pub const MAX_STRING: usize = 4_096;

#[derive(Debug, Error)]
pub enum ProjectError {
    #[error(
        "{what} is version {found}; this build of Evita reads version {supported}. Update Evita to open it"
    )]
    TooNew {
        what: &'static str,
        found: u32,
        supported: u32,
    },
    #[error("{what} has unsupported version {found} (this build reads version {supported})")]
    BadVersion {
        what: &'static str,
        found: u32,
        supported: u32,
    },
    #[error("not a valid {1}: {0}")]
    Parse(serde_json::Error, &'static str),
    #[error("{what} is too large: {detail}")]
    TooLarge { what: &'static str, detail: String },
    #[error("path {path:?} in the project is not allowed: {reason}")]
    Path { path: String, reason: &'static str },
    #[error("{action} {path}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("no usable autosave in {dir}: latest: {latest}; previous: {previous}")]
    NoAutosave {
        dir: PathBuf,
        latest: String,
        previous: String,
    },
}

/// One photo in a project: where it is and its edits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectImage {
    /// Relative to the project folder (forward slashes), or absolute inside an
    /// import root. Resolve with [`Project::resolve_source`], never directly.
    pub source: String,
    #[serde(default)]
    pub ops: Vec<EditOp>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub version: u32,
    #[serde(default)]
    pub images: Vec<ProjectImage>,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            version: PROJECT_VERSION,
            images: Vec::new(),
        }
    }
}

/// A named, reusable edit list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preset {
    pub version: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub ops: Vec<EditOp>,
}

impl Preset {
    pub fn new(name: &str, ops: Vec<EditOp>) -> Self {
        Self {
            version: PRESET_VERSION,
            name: name.to_owned(),
            ops,
        }
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self, ProjectError> {
        let p: Self = parse_versioned(bytes, "preset", PRESET_VERSION)?;
        check_str("preset", &p.name)?;
        check_ops("preset", &p.ops)?;
        Ok(p)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("plain data serialises")
    }

    pub fn load(path: &Path) -> Result<Self, ProjectError> {
        Self::from_json(&read_capped(path)?)
    }
}

impl Project {
    pub fn from_json(bytes: &[u8]) -> Result<Self, ProjectError> {
        let p: Self = parse_versioned(bytes, "project", PROJECT_VERSION)?;
        if p.images.len() > MAX_IMAGES {
            return Err(ProjectError::TooLarge {
                what: "project",
                detail: format!("{} photos (limit {MAX_IMAGES})", p.images.len()),
            });
        }
        for img in &p.images {
            check_str("project", &img.source)?;
            check_ops("project", &img.ops)?;
        }
        Ok(p)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("plain data serialises")
    }

    pub fn load(path: &Path) -> Result<Self, ProjectError> {
        Self::from_json(&read_capped(path)?)
    }

    /// Write atomically (temp file + rename).
    pub fn save(&self, path: &Path) -> Result<(), ProjectError> {
        write_atomic(path, self.to_json().as_bytes())
    }

    /// Resolve photo `index`'s source path; see [`confine`].
    pub fn resolve_source(
        &self,
        index: usize,
        project_dir: &Path,
        import_roots: &[PathBuf],
    ) -> Result<PathBuf, ProjectError> {
        confine(&self.images[index].source, project_dir, import_roots)
    }
}

/// Resolve a path read from a project file, refusing anything that could
/// reach outside the places the user chose:
/// - relative paths are joined to `project_dir` and may not contain `..`;
/// - absolute paths are allowed only inside one of `import_roots`;
/// - after resolution, the deepest existing part of the path (symlinks
///   followed) must still be inside `project_dir` or an import root.
///
/// The file itself need not exist (a moved photo is "missing", not an attack).
pub fn confine(
    raw: &str,
    project_dir: &Path,
    import_roots: &[PathBuf],
) -> Result<PathBuf, ProjectError> {
    let bad = |reason| ProjectError::Path {
        path: raw.to_owned(),
        reason,
    };
    if raw.is_empty() {
        return Err(bad("empty"));
    }
    if raw.contains('\0') {
        return Err(bad("contains a NUL byte"));
    }
    // Treat `\` as a separator everywhere, so a project written on Windows
    // can't smuggle `..\` past a Unix check (and vice versa).
    let normalised = raw.replace('\\', "/");
    let p = Path::new(&normalised);
    let absolute = p.is_absolute() || p.has_root() || looks_like_drive(&normalised);
    for c in p.components() {
        match c {
            Component::ParentDir => return Err(bad("contains `..`")),
            Component::Prefix(_) | Component::RootDir if !absolute => {
                return Err(bad("rooted but not absolute"));
            }
            _ => {}
        }
    }
    let joined = if absolute {
        if import_roots.is_empty() {
            return Err(bad("absolute paths need an import folder"));
        }
        PathBuf::from(&normalised)
    } else {
        project_dir.join(p)
    };
    let mut allowed: Vec<PathBuf> = Vec::new();
    if !absolute {
        allowed.push(project_dir.to_path_buf());
    }
    allowed.extend(import_roots.iter().cloned());
    let allowed: Vec<PathBuf> = allowed
        .iter()
        .map(|r| fs::canonicalize(r).unwrap_or_else(|_| r.clone()))
        .collect();
    let real = canonical_prefix(&joined);
    if allowed.iter().any(|r| real.starts_with(r)) {
        Ok(joined)
    } else if absolute {
        Err(bad("outside the import folders"))
    } else {
        Err(bad("leads outside the project folder (symlink?)"))
    }
}

/// `C:foo`, `C:/foo`: drive-relative/absolute on Windows. Refused or treated as
/// absolute everywhere, so behaviour doesn't depend on the host OS.
fn looks_like_drive(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

/// Canonicalise the deepest existing ancestor of `p` and re-append the rest.
fn canonical_prefix(p: &Path) -> PathBuf {
    let mut tail = Vec::new();
    let mut cur = p.to_path_buf();
    loop {
        if let Ok(c) = fs::canonicalize(&cur) {
            return tail.iter().rev().fold(c, |acc: PathBuf, t| acc.join(t));
        }
        match (cur.file_name().map(|f| f.to_owned()), cur.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name);
                cur = parent.to_path_buf();
            }
            _ => return p.to_path_buf(),
        }
    }
}

#[derive(Deserialize)]
struct VersionOnly {
    version: Option<u32>,
}

fn parse_versioned<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
    what: &'static str,
    supported: u32,
) -> Result<T, ProjectError> {
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(ProjectError::TooLarge {
            what,
            detail: format!("{} bytes (limit {MAX_FILE_BYTES})", bytes.len()),
        });
    }
    // A UTF-8 byte order mark is not JSON, but Windows tools write one (#61).
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    // serde also accepts structs written as JSON arrays; files must be objects.
    if bytes.trim_ascii_start().first() != Some(&b'{') {
        return Err(ProjectError::Parse(
            serde::de::Error::custom("expected a JSON object"),
            what,
        ));
    }
    // Version first, ignoring other fields, so a newer file gets a clear message.
    let v: VersionOnly = serde_json::from_slice(bytes).map_err(|e| ProjectError::Parse(e, what))?;
    match v.version {
        Some(found) if found > supported => {
            return Err(ProjectError::TooNew {
                what,
                found,
                supported,
            });
        }
        Some(found) if found != supported => {
            return Err(ProjectError::BadVersion {
                what,
                found,
                supported,
            });
        }
        Some(_) => {}
        None => {
            return Err(ProjectError::BadVersion {
                what,
                found: 0,
                supported,
            });
        }
    }
    serde_json::from_slice(bytes).map_err(|e| ProjectError::Parse(e, what))
}

fn check_str(what: &'static str, s: &str) -> Result<(), ProjectError> {
    if s.len() > MAX_STRING {
        return Err(ProjectError::TooLarge {
            what,
            detail: format!("a {}-byte string (limit {MAX_STRING})", s.len()),
        });
    }
    Ok(())
}

fn check_ops(what: &'static str, ops: &[EditOp]) -> Result<(), ProjectError> {
    if ops.len() > MAX_OPS {
        return Err(ProjectError::TooLarge {
            what,
            detail: format!("{} edits on one photo (limit {MAX_OPS})", ops.len()),
        });
    }
    for op in ops {
        check_str(what, &op.effect.0)?;
        for k in op.params.keys() {
            check_str(what, k)?;
        }
    }
    Ok(())
}

fn read_capped(path: &Path) -> Result<Vec<u8>, ProjectError> {
    let io_err = |source| ProjectError::Io {
        action: "reading",
        path: path.to_owned(),
        source,
    };
    let len = fs::metadata(path).map_err(io_err)?.len();
    if len > MAX_FILE_BYTES {
        return Err(ProjectError::TooLarge {
            what: "file",
            detail: format!("{} is {len} bytes (limit {MAX_FILE_BYTES})", path.display()),
        });
    }
    fs::read(path).map_err(io_err)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), ProjectError> {
    let io_err = |source| ProjectError::Io {
        action: "writing",
        path: path.to_owned(),
        source,
    };
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".part");
    let tmp = PathBuf::from(tmp);
    let result = (|| {
        use io::Write;
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result.map_err(io_err)
}

/// Which autosave [`Autosave::load`] used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Recovered {
    Latest,
    /// The latest autosave was unreadable; this is the one before it.
    Previous {
        latest_error: String,
    },
}

/// Rolling autosave for a project: `<stem>.autosave.json` plus the previous
/// good one, `<stem>.autosave.prev.json`.
#[derive(Debug, Clone)]
pub struct Autosave {
    latest: PathBuf,
    previous: PathBuf,
}

impl Autosave {
    pub fn new(dir: &Path, stem: &str) -> Self {
        Self {
            latest: dir.join(format!("{stem}.autosave.json")),
            previous: dir.join(format!("{stem}.autosave.prev.json")),
        }
    }

    /// Save. The current latest becomes the previous only if it is itself
    /// readable, so a corrupt latest never replaces a good previous.
    pub fn save(&self, p: &Project) -> Result<(), ProjectError> {
        if Project::load(&self.latest).is_ok() {
            fs::rename(&self.latest, &self.previous).map_err(|source| ProjectError::Io {
                action: "rotating",
                path: self.latest.clone(),
                source,
            })?;
        }
        p.save(&self.latest)
    }

    /// Load the latest autosave, or the previous one if the latest is corrupt
    /// or missing.
    pub fn load(&self) -> Result<(Project, Recovered), ProjectError> {
        let latest_error = match Project::load(&self.latest) {
            Ok(p) => return Ok((p, Recovered::Latest)),
            Err(e) => e.to_string(),
        };
        match Project::load(&self.previous) {
            Ok(p) => Ok((p, Recovered::Previous { latest_error })),
            Err(e) => Err(ProjectError::NoAutosave {
                dir: self.latest.parent().unwrap_or(Path::new("")).to_owned(),
                latest: latest_error,
                previous: e.to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("evita-project-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn sample() -> Project {
        Project {
            version: PROJECT_VERSION,
            images: vec![ProjectImage {
                source: "shoot/a.jpg".into(),
                ops: vec![EditOp::new("exposure").with("ev", 0.5)],
            }],
        }
    }

    #[test]
    fn round_trip() {
        let p = sample();
        assert_eq!(Project::from_json(p.to_json().as_bytes()).unwrap(), p);
        let pr = Preset::new("warm", vec![EditOp::new("exposure").with("ev", 1.0)]);
        assert_eq!(Preset::from_json(pr.to_json().as_bytes()).unwrap(), pr);
    }

    /// Fuzz finding (#74): `1e40` overflowed f32 to infinity, which saved as
    /// `null` and made the project unreadable. Such files are now refused.
    #[test]
    fn out_of_range_numbers_are_refused_not_saved_as_null() {
        let huge = br#"{"version":1,"images":[{"source":"a.jpg","ops":[{"effect":"exposure","params":{"ev":6666666666666666666666666666666666666666666666}}]}]}"#;
        let e = Project::from_json(huge).unwrap_err().to_string();
        assert!(e.contains("not a finite number"), "{e}");
        let e = Preset::from_json(
            br#"{"version":1,"name":"x","ops":[{"effect":"exposure","params":{"ev":-1e39}}]}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("not a finite number"), "{e}");
        // The largest f32 is still fine and round-trips.
        let ok = br#"{"version":1,"images":[{"source":"a.jpg","ops":[{"effect":"exposure","params":{"ev":3.4028235e38}}]}]}"#;
        let p = Project::from_json(ok).unwrap();
        assert_eq!(Project::from_json(p.to_json().as_bytes()).unwrap(), p);
    }

    #[test]
    fn utf8_bom_is_ignored() {
        // #61: Windows PowerShell 5.1 `Set-Content -Encoding utf8` writes a BOM.
        let pr = Preset::new("warm", vec![EditOp::new("exposure").with("ev", 1.0)]);
        let with_bom = [&b"\xEF\xBB\xBF"[..], pr.to_json().as_bytes()].concat();
        assert_eq!(Preset::from_json(&with_bom).unwrap(), pr);
        let p = sample();
        let with_bom = [&b"\xEF\xBB\xBF"[..], p.to_json().as_bytes()].concat();
        assert_eq!(Project::from_json(&with_bom).unwrap(), p);
        // Only one BOM, and only at the start.
        assert!(Preset::from_json(b"\xEF\xBB\xBF\xEF\xBB\xBF{\"version\":1}").is_err());
    }

    #[test]
    fn versions_are_checked_first() {
        // Newer file with fields this build doesn't know: the message is about
        // the version, not the field.
        let newer = br#"{"version": 2, "images": [], "layers": {}}"#;
        let e = Project::from_json(newer).unwrap_err().to_string();
        assert!(e.contains("version 2") && e.contains("Update Evita"), "{e}");
        for bad in [&br#"{"version": 0}"#[..], br#"{"images": []}"#] {
            let e = Project::from_json(bad).unwrap_err().to_string();
            assert!(e.contains("unsupported version"), "{e}");
        }
        let e = Preset::from_json(br#"{"version": 9, "ops": []}"#)
            .unwrap_err()
            .to_string();
        assert!(e.contains("preset is version 9"), "{e}");
    }

    #[test]
    fn schema_is_strict() {
        for bad in [
            &br#"{"version": 1, "imagez": []}"#[..],
            br#"{"version": 1, "images": [{"source": "a.jpg", "opz": []}]}"#,
            br#"{"version": 1, "images": [{"source": "a.jpg", "ops": [{"effect": "x", "prams": {}}]}]}"#,
            br#"{"version": 1, "images": [{"ops": []}]}"#,
            br#"{"version": "1"}"#,
            br#"[1]"#,
            b"",
        ] {
            assert!(Project::from_json(bad).is_err(), "{}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn size_limits() {
        let ops = vec![EditOp::new("exposure"); MAX_OPS + 1];
        let pr = Preset::new("big", ops);
        assert!(matches!(
            Preset::from_json(pr.to_json().as_bytes()),
            Err(ProjectError::TooLarge { .. })
        ));
        let long = Preset::new(&"x".repeat(MAX_STRING + 1), vec![]);
        assert!(matches!(
            Preset::from_json(long.to_json().as_bytes()),
            Err(ProjectError::TooLarge { .. })
        ));
        // Deep nesting hits serde_json's recursion limit, not the stack.
        let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
        assert!(Project::from_json(deep.as_bytes()).is_err());
    }

    #[test]
    fn confine_accepts_plain_relative_paths() {
        let d = temp("ok");
        for raw in [
            "a.jpg",
            "shoot/a.jpg",
            "shoot\\a.jpg",
            "./a.jpg",
            "missing/b.png",
        ] {
            let p = confine(raw, &d, &[]).unwrap_or_else(|e| panic!("{raw}: {e}"));
            assert!(p.starts_with(&d), "{raw} -> {}", p.display());
        }
    }

    #[test]
    fn confine_refuses_escapes() {
        let d = temp("escape");
        for raw in [
            "",
            "../a.jpg",
            "shoot/../../a.jpg",
            "..\\a.jpg",
            "shoot\\..\\..\\a.jpg",
            "/etc/passwd",
            "\\Windows\\win.ini",
            "C:\\Windows\\win.ini",
            "C:/Windows/win.ini",
            "C:a.jpg",
            "\\\\server\\share\\a.jpg",
            "a\0.jpg",
        ] {
            assert!(
                matches!(confine(raw, &d, &[]), Err(ProjectError::Path { .. })),
                "{raw:?} was accepted"
            );
        }
    }

    #[test]
    fn absolute_paths_only_inside_import_roots() {
        let (proj, roots) = (temp("abs-proj"), temp("abs-root"));
        let inside = roots.join("2026/a.jpg");
        let raw = inside.to_str().unwrap();
        assert!(confine(raw, &proj, &[]).is_err());
        assert_eq!(
            confine(raw, &proj, std::slice::from_ref(&roots)).unwrap(),
            inside
        );
        let outside = temp("abs-other").join("a.jpg");
        assert!(confine(outside.to_str().unwrap(), &proj, &[roots]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_out_of_the_project_is_refused() {
        let (proj, other) = (temp("link-proj"), temp("link-other"));
        fs::write(other.join("secret.jpg"), b"x").unwrap();
        std::os::unix::fs::symlink(&other, proj.join("shoot")).unwrap();
        let e = confine("shoot/secret.jpg", &proj, &[])
            .unwrap_err()
            .to_string();
        assert!(e.contains("outside the project"), "{e}");
        // Also when the target file doesn't exist yet.
        assert!(confine("shoot/new.jpg", &proj, &[]).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn junction_out_of_the_project_is_refused() {
        // Directory junctions need no privileges (symlinks need Developer Mode).
        let (proj, other) = (temp("link-proj"), temp("link-other"));
        fs::write(other.join("secret.jpg"), b"x").unwrap();
        let st = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(proj.join("shoot"))
            .arg(&other)
            .output()
            .unwrap();
        assert!(
            st.status.success(),
            "{}",
            String::from_utf8_lossy(&st.stderr)
        );
        let e = confine("shoot/secret.jpg", &proj, &[])
            .unwrap_err()
            .to_string();
        assert!(e.contains("outside the project"), "{e}");
        assert!(confine("shoot/new.jpg", &proj, &[]).is_err());
    }

    #[test]
    fn autosave_falls_back_to_previous_good_save() {
        let d = temp("autosave");
        let a = Autosave::new(&d, "trip");
        assert!(matches!(a.load(), Err(ProjectError::NoAutosave { .. })));

        let first = sample();
        a.save(&first).unwrap();
        let mut second = sample();
        second.images[0].source = "shoot/b.jpg".into();
        a.save(&second).unwrap();
        assert_eq!(a.load().unwrap(), (second.clone(), Recovered::Latest));

        // Crash mid-write: latest is truncated. The previous save is used.
        let latest = d.join("trip.autosave.json");
        let bytes = fs::read(&latest).unwrap();
        fs::write(&latest, &bytes[..bytes.len() / 2]).unwrap();
        let (p, how) = a.load().unwrap();
        assert_eq!(p, first);
        assert!(matches!(how, Recovered::Previous { .. }));

        // Saving over a corrupt latest must not push it over the good previous.
        let mut third = sample();
        third.images[0].source = "shoot/c.jpg".into();
        a.save(&third).unwrap();
        fs::write(&latest, b"garbage").unwrap();
        assert_eq!(a.load().unwrap().0, first);
        fs::remove_dir_all(&d).ok();
    }
}
