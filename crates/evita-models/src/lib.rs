//! Installs Evita's AI models into a `models/cache` folder: downloads each
//! `ready` model in `models/manifest.toml`, converts the ones that may only be
//! converted locally (ADR-0004 `hosting = "convert"`), and checks every file
//! against its pinned SHA-256 before it appears where the app loads from.
//!
//! Used by the `evita-models` program shipped next to the editor and by
//! `cargo xtask fetch-models`. This crate is the only shipped code with
//! network access: `cargo xtask check-offline` keeps it out of the app and CLI
//! (#41, docs/security.md T7). It sends no credentials to any host.
#![forbid(unsafe_code)]

use anyhow::{Context, Result, bail};
use evita_ml::{Hosting, Manifest, ModelEntry, manifest::sha256_file};
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

/// Python packages for the local conversions, pinned: the converted file must
/// hash to the manifest's `sha256`, and other versions export other bytes.
/// Keep in step with the instructions at the top of each converter.
pub const TORCH: &str = "torch==2.5.1";
pub const TORCH_INDEX: &str = "https://download.pytorch.org/whl/cpu";
pub const CONVERT_PACKAGES: &[&str] = &["onnx==1.16.2", "onnxruntime==1.20.1", "numpy"];
/// Python versions torch 2.5.1 publishes CPU wheels for on Windows and Linux.
const PYTHONS: std::ops::RangeInclusive<u32> = 9..=12;

const ATTEMPTS: u32 = 3;
const UA: &str = concat!("evita-models/", env!("CARGO_PKG_VERSION"));

/// Where models are installed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// The shared per-user folder every release reads
    /// ([`evita_ml::shared_models_dir`]), one subfolder per model and pin.
    Shared(PathBuf),
    /// A flat `models/cache` folder (a source checkout: `cargo xtask`).
    Flat(PathBuf),
}

impl Target {
    pub fn dir(&self) -> &Path {
        match self {
            Self::Shared(d) | Self::Flat(d) => d,
        }
    }
    fn path(&self, e: &ModelEntry) -> PathBuf {
        match self {
            Self::Shared(d) => e.shared_path(d),
            Self::Flat(d) => d.join(e.file_name()),
        }
    }
    /// Downloads to convert, and the conversion environment.
    fn work_dir(&self) -> PathBuf {
        match self {
            Self::Shared(d) => d.join("_convert"),
            Self::Flat(d) => d.join("upstream"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Convert `hosting = "convert"` models (needs Python 3.9–3.12). Off: skip them.
    pub convert: bool,
    /// Keep the conversion's Python environment (about 1 GB) for the next run.
    pub keep_venv: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            convert: true,
            keep_venv: false,
        }
    }
}

/// What happened to one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    AlreadyInstalled,
    Downloaded,
    Converted,
    Skipped(String),
    Failed(String),
}

impl Outcome {
    pub fn is_installed(&self) -> bool {
        matches!(
            self,
            Self::AlreadyInstalled | Self::Downloaded | Self::Converted
        )
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub models: Vec<(String, Outcome)>,
}

impl Report {
    pub fn failed(&self) -> usize {
        self.models
            .iter()
            .filter(|(_, o)| matches!(o, Outcome::Failed(_)))
            .count()
    }
    pub fn installed(&self) -> usize {
        self.models.iter().filter(|(_, o)| o.is_installed()).count()
    }
}

/// `models/manifest.toml` next to the program, in the current folder, or in
/// one of their parents (a source build runs from `target/release`).
pub fn find_manifest() -> Option<PathBuf> {
    let exe = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf));
    let cwd = std::env::current_dir().ok();
    [exe, cwd]
        .into_iter()
        .flatten()
        .flat_map(|d| d.ancestors().map(Path::to_path_buf).collect::<Vec<_>>())
        .map(|d| d.join("models").join("manifest.toml"))
        .find(|p| p.is_file())
}

/// Install every `ready` model of `manifest` into `target`. `convert_dir`
/// holds the converters (`models/convert`). One model failing doesn't stop
/// the rest.
pub fn install(
    manifest: &Manifest,
    target: &Target,
    convert_dir: &Path,
    opts: Options,
    out: &mut dyn Write,
) -> Result<Report> {
    let dir = target.dir();
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let mut report = Report::default();
    let mut python: Option<Result<Python, String>> = None;
    for e in manifest.ready() {
        let outcome = match install_one(e, target, convert_dir, opts, &mut python, out) {
            Ok(o) => o,
            Err(err) => Outcome::Failed(format!("{err:#}")),
        };
        let line = match &outcome {
            Outcome::AlreadyInstalled => "ok (already installed)".to_owned(),
            Outcome::Downloaded => "installed".to_owned(),
            Outcome::Converted => "installed (converted on this computer)".to_owned(),
            Outcome::Skipped(why) => format!("skipped: {why}"),
            Outcome::Failed(why) => format!("FAILED: {why}"),
        };
        writeln!(out, "  {:<28} {line}", e.name)?;
        report.models.push((e.name.clone(), outcome));
    }
    if let Some(Ok(py)) = &python
        && !opts.keep_venv
    {
        let _ = fs::remove_dir_all(&py.venv);
    }
    Ok(report)
}

fn install_one(
    e: &ModelEntry,
    target: &Target,
    convert_dir: &Path,
    opts: Options,
    python: &mut Option<Result<Python, String>>,
    out: &mut dyn Write,
) -> Result<Outcome> {
    let dest = target.path(e);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let want = e.sha256.as_deref().unwrap_or_default().to_ascii_lowercase();
    if dest.is_file() && sha256_file(&dest)? == want {
        return Ok(Outcome::AlreadyInstalled);
    }
    let url = e.url.as_deref().context("no url in the manifest")?;
    if e.hosting != Hosting::Convert {
        download(&e.name, url, &want, &dest, out)?;
        return Ok(Outcome::Downloaded);
    }
    if !opts.convert {
        return Ok(Outcome::Skipped("needs a local conversion".into()));
    }
    // Weights that may not be redistributed: download the authors' file and
    // convert it here (ADR-0004).
    let converter = convert_dir.join(format!("{}.py", e.name));
    if !converter.is_file() {
        bail!("converter {} not found", converter.display());
    }
    let src_dir = target.work_dir();
    fs::create_dir_all(&src_dir)?;
    let src = src_dir.join(format!("{}.src", e.name));
    let src_want = e
        .upstream_sha256
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !(src.is_file() && sha256_file(&src)? == src_want) {
        download(&format!("{} (source)", e.name), url, &src_want, &src, out)?;
    }
    let py = match python
        .get_or_insert_with(|| Python::prepare(&src_dir, out).map_err(|e| format!("{e:#}")))
    {
        Ok(p) => p,
        Err(why) => bail!("{why}"),
    };
    writeln!(out, "convert {} (a minute or two)", e.name)?;
    let tmp = dest.with_extension("part");
    let _ = fs::remove_file(&tmp);
    run(
        Command::new(&py.exe)
            .arg("-I")
            .arg(&converter)
            .arg(&src)
            .arg(&tmp),
        "the converter",
    )?;
    let got = sha256_file(&tmp).context("the converter wrote no file")?;
    if got != want {
        let _ = fs::remove_file(&tmp);
        bail!(
            "the converted file doesn't match the manifest (sha256 {got}, expected {want}); \
             other Python package versions export other bytes"
        );
    }
    fs::rename(&tmp, &dest)?;
    // The source is only needed to convert; a later version re-downloads it.
    let _ = fs::remove_file(&src);
    Ok(Outcome::Converted)
}

/// A Python environment with the conversion packages.
struct Python {
    venv: PathBuf,
    exe: PathBuf,
}

impl Python {
    fn prepare(work: &Path, out: &mut dyn Write) -> Result<Self> {
        let base = find_python().context(
            "a local conversion needs Python 3.9–3.12 (python.org), which wasn't found; \
             install it and run evita-models again",
        )?;
        let venv = work.join("convert-env");
        let exe = if cfg!(windows) {
            venv.join("Scripts").join("python.exe")
        } else {
            venv.join("bin").join("python")
        };
        if !exe.is_file() {
            writeln!(out, "python  creating a conversion environment")?;
            run(
                Command::new(&base[0])
                    .args(&base[1..])
                    .args(["-m", "venv"])
                    .arg(&venv),
                "python -m venv",
            )?;
        }
        writeln!(
            out,
            "python  installing {TORCH} (CPU) and {} (about 1 GB, once)",
            CONVERT_PACKAGES.join(" ")
        )?;
        let pip = |args: &[&str]| {
            let mut c = Command::new(&exe);
            c.args(["-m", "pip", "install", "--disable-pip-version-check", "-q"])
                .args(args);
            c
        };
        run(
            &mut pip(&[TORCH, "--index-url", TORCH_INDEX]),
            "pip install torch",
        )?;
        run(&mut pip(CONVERT_PACKAGES), "pip install onnx")?;
        Ok(Self { venv, exe })
    }
}

/// A Python 3.9–3.12 command line, e.g. `["py", "-3.12"]`.
fn find_python() -> Option<Vec<String>> {
    let mut candidates: Vec<Vec<String>> = Vec::new();
    if cfg!(windows) {
        for v in PYTHONS.rev() {
            candidates.push(vec!["py".into(), format!("-3.{v}")]);
        }
        // Not `python3`: on Windows that is often the Microsoft Store stub.
        candidates.push(vec!["python".into()]);
    } else {
        for v in PYTHONS.rev() {
            candidates.push(vec![format!("python3.{v}")]);
        }
        candidates.push(vec!["python3".into()]);
        candidates.push(vec!["python".into()]);
    }
    candidates.into_iter().find(|c| {
        Command::new(&c[0])
            .args(&c[1..])
            .args([
                "-c",
                "import sys; print(sys.version_info[1] if sys.version_info[0] == 3 else 0)",
            ])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .trim()
                    .parse::<u32>()
                    .ok()
            })
            .is_some_and(|minor| PYTHONS.contains(&minor))
    })
}

fn run(cmd: &mut Command, what: &str) -> Result<()> {
    let o = cmd.output().with_context(|| format!("starting {what}"))?;
    if !o.status.success() {
        let err = String::from_utf8_lossy(&o.stderr);
        let tail: Vec<&str> = err.lines().rev().take(6).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        bail!("{what} failed ({}):\n{}", o.status, tail.join("\n"));
    }
    Ok(())
}

/// Download `url` to `dest`, verifying `want` before the file appears at
/// `dest`: it streams into `<file>.part`, is hashed, then renamed, so a
/// partial or tampered download never sits where the app loads from (#36).
/// No credentials are sent (ADR-0004). Retries connection failures and 5xx.
pub fn download(name: &str, url: &str, want: &str, dest: &Path, out: &mut dyn Write) -> Result<()> {
    let host = url.split('/').nth(2).unwrap_or(url);
    writeln!(out, "fetch   {name} from {host}")?;
    let tmp = dest.with_extension("part");
    let mut last = None;
    for attempt in 1..=ATTEMPTS {
        if attempt > 1 {
            writeln!(out, "        retrying ({attempt}/{ATTEMPTS})")?;
            std::thread::sleep(Duration::from_secs(u64::from(attempt) * 3));
        }
        match fetch_to(url, &tmp, out) {
            Ok(()) => {
                last = None;
                break;
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                let retry = e.downcast_ref::<ureq::Error>().is_some_and(|u| match u {
                    ureq::Error::Status(code, _) => *code >= 500 || *code == 429,
                    ureq::Error::Transport(_) => true,
                }) || e.downcast_ref::<io::Error>().is_some();
                last = Some(e);
                if !retry {
                    break;
                }
            }
        }
    }
    if let Some(e) = last {
        return Err(e).with_context(|| format!("downloading {name}"));
    }
    let got = sha256_file(&tmp)?;
    if got != want {
        fs::remove_file(&tmp).ok();
        bail!("{name}: the download doesn't match its pinned sha256 (got {got}, want {want})");
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}

fn fetch_to(url: &str, tmp: &Path, out: &mut dyn Write) -> Result<()> {
    let resp = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .user_agent(UA)
        .build()
        .get(url)
        .set("Accept", "application/octet-stream")
        .call()?;
    let total: Option<u64> = resp.header("Content-Length").and_then(|v| v.parse().ok());
    let mut reader = resp.into_reader();
    let mut file = fs::File::create(tmp)?;
    let mut buf = vec![0u8; 1 << 16];
    let (mut done, mut shown) = (0u64, 0u64);
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
        // A line per 25 % of a file over 10 MB.
        if let Some(t) = total.filter(|t| *t > 10 << 20) {
            let pct = done * 100 / t;
            if pct >= shown + 25 && pct < 100 {
                shown = pct - pct % 25;
                writeln!(out, "        {shown}% of {} MB", t >> 20)?;
            }
        }
    }
    file.sync_all()?;
    Ok(())
}

/// Re-hash the installed models. Returns the names that are missing or wrong.
pub fn verify(manifest: &Manifest, target: &Target, out: &mut dyn Write) -> Result<Vec<String>> {
    let mut bad = Vec::new();
    for e in manifest.ready() {
        let p = target.path(e);
        let status = match sha256_file(&p) {
            Ok(h) if Some(h.as_str()) == e.sha256.as_deref() => "ok",
            Ok(_) => "MISMATCH",
            Err(_) => "missing",
        };
        if status != "ok" {
            bad.push(e.name.clone());
        }
        writeln!(out, "{status:<9} {}", e.name)?;
    }
    Ok(bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// The pins here and the converter's own instructions must agree, or a
    /// hand conversion and an `evita-models` one export different bytes.
    #[test]
    fn converter_pins_match_the_instructions() {
        let doc =
            fs::read_to_string(repo().join("models/convert/bisenet_face_parsing.py")).unwrap();
        for pin in [TORCH, TORCH_INDEX].iter().chain(CONVERT_PACKAGES) {
            assert!(
                doc.contains(pin),
                "bisenet_face_parsing.py doesn't mention {pin}"
            );
        }
    }

    /// Every `convert` model has a converter where `install` looks for it.
    #[test]
    fn every_convert_model_has_a_converter() {
        let m = Manifest::load(&repo().join("models/manifest.toml")).unwrap();
        for e in m.ready().filter(|e| e.hosting == Hosting::Convert) {
            let c = repo().join("models/convert").join(format!("{}.py", e.name));
            assert!(
                c.is_file(),
                "{} has no converter at {}",
                e.name,
                c.display()
            );
            assert!(
                e.upstream_sha256.is_some(),
                "{} has no upstream_sha256",
                e.name
            );
        }
    }

    /// Without conversion, `convert` models are skipped and the rest are
    /// reported; installed files are recognised by hash, not by name.
    #[test]
    fn installed_models_are_recognised_and_convert_ones_skipped() {
        let m = Manifest::parse(
            r#"
[[model]]
name = "tiny"
task = "t"
milestone = "M3"
source = "s"
license = "MIT"
redistribute = true
hosting = "upstream"
url = "https://example.invalid/tiny.onnx"
sha256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
status = "ready"

[[model]]
name = "conv"
task = "t"
milestone = "M3"
source = "s"
license = "MIT"
redistribute = false
hosting = "convert"
url = "https://example.invalid/conv.pth"
upstream_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
status = "ready"
"#,
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!("evita-models-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let no_convert = Options {
            convert: false,
            keep_venv: false,
        };
        let mut out = Vec::new();
        for target in [
            Target::Flat(dir.join("flat")),
            Target::Shared(dir.join("shared")),
        ] {
            // sha256("hello"), placed where this target keeps it.
            let tiny = target.path(&m.models[0]);
            fs::create_dir_all(tiny.parent().unwrap()).unwrap();
            fs::write(&tiny, b"hello").unwrap();
            let r = install(&m, &target, &dir, no_convert, &mut out).unwrap();
            assert_eq!(r.models[0], ("tiny".into(), Outcome::AlreadyInstalled));
            assert!(matches!(r.models[1].1, Outcome::Skipped(_)));
            assert_eq!((r.installed(), r.failed()), (1, 0));
            assert_eq!(verify(&m, &target, &mut out).unwrap(), ["conv"]);
        }
        // The shared layout keys each file by its pin, so two releases that
        // pin different versions of a model don't overwrite each other.
        assert!(
            Target::Shared(dir.clone())
                .path(&m.models[0])
                .ends_with("tiny/2cf24dba5fb0a30e/tiny.onnx")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// A download that fails never leaves a file behind (nothing at the
    /// destination, no `.part`), and the failure names the model.
    #[test]
    fn failed_download_leaves_nothing() {
        let dir = std::env::temp_dir().join(format!("evita-models-dl-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("x.onnx");
        let mut out = Vec::new();
        // `.invalid` never resolves (RFC 6761), so this fails without traffic.
        let e = download("x", "https://example.invalid/x.onnx", "00", &dest, &mut out).unwrap_err();
        assert!(format!("{e:#}").contains("downloading x"), "{e:#}");
        assert!(!dest.exists() && !dest.with_extension("part").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
