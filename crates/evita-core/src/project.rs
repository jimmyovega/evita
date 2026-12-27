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
//!
//! ## Versions
//! - **1** (M1–M2): a photo's edits are one list of ops, each with an optional
//!   brush mask.
//! - **2** (M3, #91): whole-image ops plus local layers ([`crate::layer`]).
//!   Version 1 files are migrated on load: unmasked ops stay whole-image ops,
//!   and each masked op (in M2, skin smoothing with its painted mask) becomes
//!   one layer holding that op with the mask as its brush source.
//! - **3** (M3, #133, #139): the Face AI source, and whole-image skin
//!   smoothing applies to detected skin unless its `everywhere` parameter is 1.
//!   Older files are migrated on load: their whole-image skin smoothing
//!   gets `everywhere` = 1, so it renders as it did.
//! - **4** (M4, #152): face-part AI sources (brows, eyes, lips, mouth, hair)
//!   replace Face. A `"face"` source loads as Skin + Brows + Eyes + Lips +
//!   Mouth with its combine mode and edge settings ([`crate::LEGACY_FACE`]);
//!   it renders as before except that it now takes in the neck. A version
//!   bump so that older builds say "update Evita" instead of a field error.
//!   Also new in 4: a photo's healed and cloned spots (#151).
//! - **5** (M4, #151): spots belong to a blemish layer ([`Layer::spots`]). A
//!   version 4 photo's spots move into a layer of their own on load.
//!
//! Files are always written as the current version.

use crate::edit::{EditOp, EffectId};
use crate::layer::{EditStack, Layer, LayerId, MaskSpec};
use crate::mask::Mask;
use crate::replace::rename_over;
use crate::spot::{Spot, validate_spots};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::{
    fs, io,
    path::{Component, Path, PathBuf},
};
use thiserror::Error;

/// The project-file version this build writes and reads.
pub const PROJECT_VERSION: u32 = 5;
/// The preset-file version this build writes and reads.
pub const PRESET_VERSION: u32 = 5;
/// The oldest project and preset version this build still reads (migrated).
pub const OLDEST_VERSION: u32 = 1;

/// Largest project or preset file accepted. Real ones are a few KB per photo.
pub const MAX_FILE_BYTES: u64 = 64 << 20;
/// Most photos in one project.
pub const MAX_IMAGES: usize = 100_000;
/// Most edit ops on one photo or in one preset, layers included.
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
    #[error(
        "{what} has unsupported version {found} (this build reads versions {OLDEST_VERSION} to {supported})"
    )]
    BadVersion {
        what: &'static str,
        found: u32,
        supported: u32,
    },
    #[error("not a valid {1}: {0}")]
    Parse(serde_json::Error, &'static str),
    #[error("{what} has bad layers: {0}", what = .1)]
    Layers(crate::layer::LayerError, &'static str),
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
    /// Whole-image ops.
    #[serde(default)]
    pub ops: Vec<EditOp>,
    /// Local adjustment layers, after the whole-image ops.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<Layer>,
    /// A version 4 file's spots, moved into a layer when read. Never written.
    #[serde(default, skip_serializing)]
    spots: Vec<Spot>,
}

impl ProjectImage {
    pub fn new(source: impl Into<String>, edits: EditStack) -> Self {
        Self {
            source: source.into(),
            ops: edits.ops,
            layers: edits.layers,
            spots: Vec::new(),
        }
    }

    /// The photo's edits.
    pub fn edits(&self) -> EditStack {
        EditStack {
            ops: self.ops.clone(),
            layers: self.layers.clone(),
        }
    }

    /// Version 4 kept spots beside the layers: move them into a blemish layer
    /// under the others.
    fn spots_to_layer(&mut self) {
        let spots = std::mem::take(&mut self.spots);
        if spots.is_empty() {
            return;
        }
        if self.layers.len() >= crate::layer::MAX_LAYERS {
            // No room for one more: the lowest visible layer holds them.
            let i = self.layers.iter().position(|l| l.visible).unwrap_or(0);
            self.layers[i].spots = Some(spots);
            return;
        }
        let id = self.edits().next_id();
        let mut l = Layer::new(id, "Blemishes");
        l.spots = Some(spots);
        self.layers.insert(0, l);
    }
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

/// A named, reusable set of edits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preset {
    pub version: u32,
    #[serde(default)]
    pub name: String,
    /// Whole-image ops.
    #[serde(default)]
    pub ops: Vec<EditOp>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<Layer>,
}

impl Preset {
    pub fn new(name: &str, ops: Vec<EditOp>) -> Self {
        Self {
            version: PRESET_VERSION,
            name: name.to_owned(),
            ops,
            layers: Vec::new(),
        }
    }

    /// The preset's edits.
    pub fn edits(&self) -> EditStack {
        EditStack {
            ops: self.ops.clone(),
            layers: self.layers.clone(),
        }
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self, ProjectError> {
        let (version, bytes) = parse_versioned(bytes, "preset", PRESET_VERSION)?;
        let mut p: Self = match (version, bytes) {
            (1, bytes) => {
                let v1: PresetV1 = parse(bytes, "preset")?;
                let e = migrate_ops(v1.ops);
                Preset {
                    version: PRESET_VERSION,
                    name: v1.name,
                    ops: e.ops,
                    layers: e.layers,
                }
            }
            (_, bytes) => parse(bytes, "preset")?,
        };
        check_str("preset", &p.name)?;
        check_edits("preset", &p.ops, &p.layers)?;
        if let Some(l) = p.layers.iter().find(|l| l.spots.is_some()) {
            let e = crate::layer::LayerError::SpotsInPreset { id: l.id.0 };
            return Err(ProjectError::Layers(e, "preset"));
        }
        if version < 3 {
            smooth_everywhere(&mut p.ops);
        }
        // Saved again, it is a current file (and must not be migrated twice).
        p.version = PRESET_VERSION;
        // One of each AI source per mask (#140), for files written before.
        crate::layer::dedup_mask_sources(&mut p.layers);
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
        let (version, bytes) = parse_versioned(bytes, "project", PROJECT_VERSION)?;
        let mut p: Self = match (version, bytes) {
            (1, bytes) => {
                let v1: ProjectV1 = parse(bytes, "project")?;
                Project {
                    version: PROJECT_VERSION,
                    images: v1
                        .images
                        .into_iter()
                        .map(|i| ProjectImage::new(i.source, migrate_ops(i.ops)))
                        .collect(),
                }
            }
            (_, bytes) => parse(bytes, "project")?,
        };
        if p.images.len() > MAX_IMAGES {
            return Err(ProjectError::TooLarge {
                what: "project",
                detail: format!("{} photos (limit {MAX_IMAGES})", p.images.len()),
            });
        }
        for img in &p.images {
            check_str("project", &img.source)?;
            check_edits("project", &img.ops, &img.layers)?;
            validate_spots(&img.spots).map_err(|e| ProjectError::Layers(e.into(), "project"))?;
        }
        // One of each AI source per mask (#140), for files written before.
        for img in &mut p.images {
            crate::layer::dedup_mask_sources(&mut img.layers);
            img.spots_to_layer();
            if version < 3 {
                smooth_everywhere(&mut img.ops);
            }
        }
        p.version = PROJECT_VERSION;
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

/// Files before version 3 smoothed the whole photo with whole-image skin
/// smoothing; keep it that way (#139).
fn smooth_everywhere(ops: &mut [EditOp]) {
    for op in ops
        .iter_mut()
        .filter(|o| o.effect.0 == crate::layer::SKIN_SMOOTH)
    {
        op.params
            .entry(crate::layer::EVERYWHERE.to_owned())
            .or_insert(1.0);
    }
}

// ---- version 1 (M1–M2): each op may carry a brush mask --------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EditOpV1 {
    effect: EffectId,
    #[serde(default, deserialize_with = "crate::edit::finite_params")]
    params: BTreeMap<String, f32>,
    #[serde(default = "enabled_v1")]
    enabled: bool,
    #[serde(default)]
    mask: Option<Mask>,
}

fn enabled_v1() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectImageV1 {
    source: String,
    #[serde(default)]
    ops: Vec<EditOpV1>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectV1 {
    #[allow(dead_code)]
    version: u32,
    #[serde(default)]
    images: Vec<ProjectImageV1>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PresetV1 {
    #[allow(dead_code)]
    version: u32,
    #[serde(default)]
    name: String,
    #[serde(default)]
    ops: Vec<EditOpV1>,
}

/// Name for a layer migrated from a masked op.
fn layer_name(effect: &str) -> String {
    match effect {
        "skin.smooth" => "Skin smoothing".into(),
        "exposure" => "Exposure".into(),
        other => other.into(),
    }
}

/// Version 1 → 2: unmasked ops stay whole-image ops (in order); each masked
/// op becomes a layer of its own (in order), its mask the layer's brush.
///
/// Version 1 rendered ops strictly in list order. Global ops now render
/// before layers, so a v1 list with a masked op *before* an unmasked one
/// would change order; the M2 editor always wrote exposure (unmasked) before
/// skin smoothing (masked), so its projects render the same.
fn migrate_ops(v1: Vec<EditOpV1>) -> EditStack {
    let mut out = EditStack::default();
    for o in v1 {
        let op = EditOp {
            effect: o.effect,
            params: o.params,
            enabled: o.enabled,
        };
        match o.mask {
            None => out.ops.push(op),
            Some(mask) => {
                let id = out.next_id();
                let mut layer = Layer::new(id, layer_name(&op.effect.0));
                layer.mask = MaskSpec::from_brush(mask);
                layer.ops.push(op);
                out.layers.push(layer);
            }
        }
    }
    debug_assert!(out.layers.iter().all(|l| l.id != LayerId(0)));
    out
}

// ---- parsing -----------------------------------------------------------

#[derive(Deserialize)]
struct VersionOnly {
    version: Option<u32>,
}

fn parse<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
    what: &'static str,
) -> Result<T, ProjectError> {
    serde_json::from_slice(bytes).map_err(|e| ProjectError::Parse(e, what))
}

/// Check the size, framing and version of a file. Returns the version and
/// the JSON bytes (BOM removed) for the caller to parse with that version's
/// schema.
fn parse_versioned<'a>(
    bytes: &'a [u8],
    what: &'static str,
    supported: u32,
) -> Result<(u32, &'a [u8]), ProjectError> {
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
        Some(found) if found > supported => Err(ProjectError::TooNew {
            what,
            found,
            supported,
        }),
        Some(found) if found >= OLDEST_VERSION => Ok((found, bytes)),
        found => Err(ProjectError::BadVersion {
            what,
            found: found.unwrap_or(0),
            supported,
        }),
    }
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

fn check_edits(what: &'static str, ops: &[EditOp], layers: &[Layer]) -> Result<(), ProjectError> {
    let n = ops.len() + layers.iter().map(|l| l.ops.len()).sum::<usize>();
    if n > MAX_OPS {
        return Err(ProjectError::TooLarge {
            what,
            detail: format!("{n} edits on one photo (limit {MAX_OPS})"),
        });
    }
    crate::layer::validate_layers(layers).map_err(|e| ProjectError::Layers(e, what))?;
    for op in ops.iter().chain(layers.iter().flat_map(|l| &l.ops)) {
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
        rename_over(&tmp, path)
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
            rename_over(&self.latest, &self.previous).map_err(|source| ProjectError::Io {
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
                layers: Vec::new(),
                spots: Vec::new(),
            }],
        }
    }

    /// A project as the M2 editor saved it: exposure on the whole image,
    /// skin smoothing limited to a painted mask.
    const M2_PROJECT: &str = r#"{
  "version": 1,
  "images": [
    {
      "source": "shoot/a.jpg",
      "ops": [
        { "effect": "exposure", "params": { "ev": 0.35 }, "enabled": true },
        {
          "effect": "skin.smooth",
          "params": { "amount": 0.7, "size": 24.0, "texture": 0.8 },
          "enabled": true,
          "mask": { "strokes": [
            { "erase": false, "radius": 0.03, "hardness": 0.5, "opacity": 1.0,
              "points": [[0.4, 0.3], [0.45, 0.32]] },
            { "erase": true, "radius": 0.01, "hardness": 0.5, "opacity": 0.6,
              "points": [[0.42, 0.31]] }
          ] }
        }
      ]
    },
    { "source": "shoot/b.jpg" }
  ]
}"#;

    #[test]
    fn m2_project_migrates_to_layers_and_round_trips() {
        let p = Project::from_json(M2_PROJECT.as_bytes()).unwrap();
        assert_eq!(p.version, PROJECT_VERSION);
        let a = &p.images[0];
        assert_eq!(a.ops, vec![EditOp::new("exposure").with("ev", 0.35)]);
        assert_eq!(a.layers.len(), 1, "the masked skin op became one layer");
        let l = &a.layers[0];
        assert_eq!(
            (l.id, l.name.as_str(), l.visible),
            (LayerId(1), "Skin smoothing", true)
        );
        assert_eq!(l.ops.len(), 1);
        assert_eq!(l.ops[0].effect.0, "skin.smooth");
        assert_eq!(l.ops[0].params["amount"], 0.7);
        let brush = l.mask.brush().expect("brush source");
        assert_eq!(brush.strokes.len(), 2);
        assert!(brush.strokes[1].erase);
        assert_eq!(l.mask.sources.len(), 1);
        assert!(!l.mask.invert);
        assert!(p.images[1].ops.is_empty() && p.images[1].layers.is_empty());
        // Saved as the current version, and reads back identically.
        let json = p.to_json();
        assert!(
            json.contains(&format!("\"version\": {PROJECT_VERSION}")),
            "{json}"
        );
        assert_eq!(Project::from_json(json.as_bytes()).unwrap(), p);
    }

    #[test]
    fn v1_masked_ops_each_become_a_layer_in_order() {
        let v1 = br#"{"version":1,"name":"p","ops":[
            {"effect":"exposure","params":{"ev":1},"mask":{"strokes":[]}},
            {"effect":"blur.box","params":{"radius":2}},
            {"effect":"skin.smooth","enabled":false,"mask":{"strokes":[]}}]}"#;
        let p = Preset::from_json(v1).unwrap();
        assert_eq!(p.version, PRESET_VERSION);
        assert_eq!(p.ops.len(), 1);
        assert_eq!(p.ops[0].effect.0, "blur.box");
        let names: Vec<_> = p.layers.iter().map(|l| (l.id.0, l.name.as_str())).collect();
        assert_eq!(names, [(1, "Exposure"), (2, "Skin smoothing")]);
        assert!(!p.layers[1].ops[0].enabled, "disabled stays disabled");
        assert_eq!(Preset::from_json(p.to_json().as_bytes()).unwrap(), p);
    }

    #[test]
    fn v2_layers_round_trip_and_are_validated() {
        use crate::layer::{AiSource, Combine, MaskItem, MaskSource};
        let mut l = Layer::new(LayerId(4), "Background");
        l.mask.sources.push(MaskItem {
            combine: Combine::Add,
            source: MaskSource::Ai(AiSource::Background),
            edge: Default::default(),
        });
        l.mask.invert = true;
        l.ops.push(EditOp::new("exposure").with("ev", -0.5));
        let mut p = sample();
        p.images[0].layers.push(l.clone());
        let back = Project::from_json(p.to_json().as_bytes()).unwrap();
        assert_eq!(back, p);
        // Duplicate ids are refused.
        p.images[0].layers.push(l);
        let e = Project::from_json(p.to_json().as_bytes())
            .unwrap_err()
            .to_string();
        assert!(e.contains("used twice"), "{e}");
        // So are masks on version 2 ops, and layers in a version 1 file.
        for bad in [
            &br#"{"version":2,"images":[{"source":"a.jpg","ops":[{"effect":"x","mask":{"strokes":[]}}]}]}"#[..],
            br#"{"version":1,"images":[{"source":"a.jpg","layers":[]}]}"#,
        ] {
            assert!(Project::from_json(bad).is_err(), "{}", String::from_utf8_lossy(bad));
        }
        // Layer ops count towards the per-photo cap.
        let mut big = Layer::new(LayerId(1), "big");
        big.ops = vec![EditOp::new("exposure"); MAX_OPS];
        let mut p = sample();
        p.images[0].layers = vec![big];
        assert!(matches!(
            Project::from_json(p.to_json().as_bytes()),
            Err(ProjectError::TooLarge { .. })
        ));
    }

    /// #139: files before version 3 smoothed the whole photo; they still do.
    /// A current file keeps its choice, and a migrated file saved again is
    /// not migrated twice.
    #[test]
    fn older_whole_image_smoothing_stays_everywhere() {
        use crate::layer::EVERYWHERE;
        let v2 = br#"{"version":2,"images":[{"source":"a.jpg",
            "ops":[{"effect":"skin.smooth","params":{"amount":0.5}}],
            "layers":[{"id":1,"ops":[{"effect":"skin.smooth"}]}]}]}"#;
        let p = Project::from_json(v2).unwrap();
        assert_eq!(p.version, PROJECT_VERSION);
        assert_eq!(p.images[0].ops[0].params[EVERYWHERE], 1.0);
        assert!(
            !p.images[0].layers[0].ops[0].params.contains_key(EVERYWHERE),
            "a layer's mask limits it already"
        );
        let pr = Preset::from_json(br#"{"version":2,"name":"s","ops":[{"effect":"skin.smooth"}]}"#)
            .unwrap();
        assert_eq!(pr.ops[0].params[EVERYWHERE], 1.0);
        // Current files: no parameter means detected skin, and stays so.
        let mut cur = p.clone();
        cur.images[0].ops[0].params.remove(EVERYWHERE);
        let back = Project::from_json(cur.to_json().as_bytes()).unwrap();
        assert_eq!(back, cur);
        assert!(crate::layer::smooths_detected_skin(&back.images[0].ops[0]));
    }

    fn a_spot() -> Spot {
        Spot {
            at: [0.3, 0.2],
            radius: 0.01,
            offset: [0.0, 0.04],
            mode: crate::spot::SpotMode::Clone,
        }
    }

    /// #151: spots round-trip with their layer; bad ones are refused; presets
    /// never hold them.
    #[test]
    fn spots_round_trip_and_are_checked() {
        let mut p = sample();
        let mut l = Layer::new(LayerId(77), "Blemishes");
        l.spots = Some(vec![a_spot()]);
        p.images[0].layers.push(l.clone());
        let json = p.to_json();
        assert!(json.contains("\"spots\""), "{json}");
        assert_eq!(Project::from_json(json.as_bytes()).unwrap(), p);
        assert_eq!(p.images[0].edits().visible_spots(), [a_spot()]);
        let bad = json.replace("0.01", "0.9");
        let e = Project::from_json(bad.as_bytes()).unwrap_err().to_string();
        assert!(e.contains("spot 0") && e.contains("radius"), "{e}");
        assert!(!sample().to_json().contains("spots"), "none: not written");
        // An empty blemish layer stays one.
        p.images[0].layers.last_mut().unwrap().spots = Some(Vec::new());
        assert_eq!(Project::from_json(p.to_json().as_bytes()).unwrap(), p);
        let pr = Preset::from_json(br#"{"version":4,"spots":[]}"#);
        assert!(pr.is_err(), "presets have no spots");
        let mut pr = Preset::new("x", vec![]);
        pr.layers = vec![l];
        let e = Preset::from_json(pr.to_json().as_bytes()).unwrap_err();
        assert!(e.to_string().contains("layer 77"), "{e}");
    }

    /// #151: a version 4 file's spots get a layer of their own, under the
    /// others; hiding that layer hides them.
    #[test]
    fn version_4_spots_move_into_a_blemish_layer() {
        let v4 = br#"{"version":4,"images":[{"source":"a.jpg","ops":[],
            "layers":[{"id":3,"name":"Mask 3"}],
            "spots":[{"at":[0.3,0.2],"radius":0.01,"offset":[0.0,0.04],"mode":"clone"}]}]}"#;
        let p = Project::from_json(v4).unwrap();
        assert_eq!(p.version, PROJECT_VERSION);
        let mut e = p.images[0].edits();
        assert_eq!(e.layers.len(), 2);
        assert_eq!(e.layers[0].name, "Blemishes");
        assert_eq!(e.layers[0].spots.as_deref(), Some(&[a_spot()][..]));
        assert_eq!(e.layers[1].id, LayerId(3));
        assert_eq!(e.visible_spots(), [a_spot()]);
        e.layers[0].visible = false;
        assert!(e.visible_spots().is_empty());
        // Saved and read again: the same, not moved twice.
        assert_eq!(Project::from_json(p.to_json().as_bytes()).unwrap(), p);
    }

    /// #152: face-part sources round-trip; a version 3 file's Face source
    /// loads as Skin + parts, and the file is then current.
    #[test]
    fn face_parts_round_trip_and_old_face_sources_migrate() {
        use crate::layer::{AiSource, Combine, LEGACY_FACE, MaskSource};
        let mut l = Layer::new(LayerId(1), "Parts");
        for a in AiSource::FACE_PARTS {
            assert!(l.mask.add_ai(a, Combine::Add));
        }
        let mut p = sample();
        p.images[0].layers.push(l);
        let json = p.to_json();
        assert!(
            json.contains("\"mouth\"") && json.contains("\"hair\""),
            "{json}"
        );
        assert_eq!(Project::from_json(json.as_bytes()).unwrap(), p);

        let v3 = br#"{"version":3,"images":[{"source":"a.jpg",
            "layers":[{"id":1,"mask":{"sources":[
                {"source":{"ai":"skin"}},
                {"combine":"add","source":{"ai":"face"}}]}}]}]}"#;
        let p = Project::from_json(v3).unwrap();
        assert_eq!(p.version, PROJECT_VERSION);
        let got: Vec<_> = p.images[0].layers[0]
            .mask
            .sources
            .iter()
            .map(|s| s.source.clone())
            .collect();
        // Skin was there already: one of each source (#140).
        let want: Vec<_> = LEGACY_FACE.iter().map(|&a| MaskSource::Ai(a)).collect();
        assert_eq!(got, want);
        assert!(!p.to_json().contains("\"face\""));
        // Presets migrate the same way.
        let pr = Preset::from_json(
            br#"{"version":3,"name":"f","layers":[{"id":1,"mask":{"sources":[{"source":{"ai":"face"}}]}}]}"#,
        )
        .unwrap();
        assert_eq!(pr.layers[0].mask.sources.len(), 5);
    }

    /// #131: edge settings round-trip, are left out of the file when unset,
    /// and are refused out of range.
    #[test]
    fn mask_edge_settings_round_trip_and_are_checked() {
        use crate::layer::{AiSource, Combine};
        let mut l = Layer::new(LayerId(1), "Subject");
        l.mask.add_ai(AiSource::Subject, Combine::Add);
        let mut p = sample();
        p.images[0].layers.push(l);
        assert!(!p.to_json().contains("\"edge\""), "unset: not written");
        p.images[0].layers[0].mask.sources[0].edge = crate::Edge {
            grow: -0.01,
            feather: 0.02,
            threshold: 0.3,
            people_only: true,
        };
        let json = p.to_json();
        assert!(json.contains("\"people_only\": true"), "{json}");
        assert_eq!(Project::from_json(json.as_bytes()).unwrap(), p);
        let bad = json.replace("\"threshold\": 0.3", "\"threshold\": 2.0");
        let e = Project::from_json(bad.as_bytes()).unwrap_err().to_string();
        assert!(e.contains("edge settings"), "{e}");
    }

    #[test]
    fn duplicate_ai_sources_load_once() {
        use crate::layer::{AiSource, Combine, MaskItem, MaskSource};
        let item = |c| MaskItem {
            combine: c,
            source: MaskSource::Ai(AiSource::Background),
            edge: Default::default(),
        };
        let mut l = Layer::new(LayerId(1), "bg");
        l.mask.sources = vec![
            item(Combine::Subtract),
            item(Combine::Add),
            item(Combine::Add),
        ];
        let mut p = sample();
        p.images[0].layers.push(l);
        let back = Project::from_json(p.to_json().as_bytes()).unwrap();
        assert_eq!(
            back.images[0].layers[0].mask.sources,
            [item(Combine::Subtract)]
        );
        assert_eq!(Project::from_json(back.to_json().as_bytes()).unwrap(), back);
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
        let newer = br#"{"version": 99, "images": [], "groups": {}}"#;
        let e = Project::from_json(newer).unwrap_err().to_string();
        assert!(
            e.contains("version 99") && e.contains("Update Evita"),
            "{e}"
        );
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

    /// A virus scanner or indexer holding a save open for a moment (without
    /// delete sharing) must not fail the next save.
    #[cfg(windows)]
    #[test]
    fn saves_wait_for_a_brief_hold() {
        use std::{os::windows::fs::OpenOptionsExt, time::Duration};
        const FILE_SHARE_READ: u32 = 1;
        let d = temp("held");
        let hold_briefly = |path: &Path| {
            let f = fs::OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ)
                .open(path)
                .unwrap();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(100));
                drop(f);
            })
        };

        let path = d.join("p.json");
        sample().save(&path).unwrap();
        let held = hold_briefly(&path);
        let saved = sample().save(&path);
        held.join().unwrap();
        saved.expect("project save");

        // Autosave moves the latest over the previous, so either can be held.
        let a = Autosave::new(&d, "trip");
        a.save(&sample()).unwrap();
        a.save(&sample()).unwrap();
        for file in [&a.latest, &a.previous] {
            let held = hold_briefly(file);
            let saved = a.save(&sample());
            held.join().unwrap();
            saved.unwrap_or_else(|e| panic!("{}: {e:?}", file.display()));
        }
        assert_eq!(fs::read_dir(&d).unwrap().count(), 3, "no .part files left");
        fs::remove_dir_all(&d).ok();
    }
}
