//! `cargo xtask gate-smoke`: the real-photo part of an exploratory gate, in one
//! command (docs/test-plan.md, "Added after M1").
//!
//! Runs a release `evita apply --exposure 0` over every file in
//! `tests/fixtures/cache/` and `tests/fixtures/private/`, once on the default
//! (GPU) path and once with `--cpu`, then prints an aggregate Markdown table to
//! paste into the charter's session notes.
//!
//! Then `evita analyze` (scene analysis, #106) over the same files, on the GPU
//! backend (`EVITA_BACKEND`, else DirectML on Windows; set
//! `EVITA_BACKEND=webgpu` on Linux, which builds with the `webgpu` feature)
//! and on the CPU, and a second table: time per photo, model loading, failed
//! stages and peak RAM, against the M3 targets (#106).
//!
//! Privacy: outputs go to the system temp folder and are deleted at the end
//! (pass `--keep` to keep them for viewing). The table holds only file types,
//! sizes, timings and pass/fail. File names appear only in the "local only"
//! failure list, which must not be pasted anywhere. This never runs in CI.

use anyhow::{Context, Result, bail};
use evita_core::{ImageF32, color::linear_to_srgb};
use evita_io::{ColorHandling, DecodeLimits, decode_file};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Default)]
struct Group {
    files: usize,
    bytes: u64,
    megapixels: Vec<f64>,
    gpu_s: Vec<f64>,
    cpu_s: Vec<f64>,
    gpu_labels: BTreeMap<String, usize>,
    colour: BTreeMap<String, usize>,
    failed: usize,
    bad_output: usize,
    max_diff: f32,
}

struct Run {
    label: String,
    seconds: f64,
}

pub fn run(root: &Path, args: &[String]) -> Result<()> {
    let keep = args.iter().any(|a| a == "--keep");
    let gpu_backend = std::env::var("EVITA_BACKEND")
        .ok()
        .filter(|b| !b.is_empty() && !b.eq_ignore_ascii_case("cpu"))
        .or_else(|| cfg!(windows).then(|| "directml".to_owned()));
    let exe = build(root, gpu_backend.as_deref() == Some("webgpu"))?;
    let info = Command::new(&exe).arg("info").output()?;
    let adapter = String::from_utf8_lossy(&info.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("gpu: ").map(str::to_owned))
        .unwrap_or_else(|| "none".into());

    let inputs = inputs(root)?;
    if inputs.is_empty() {
        bail!(
            "no files in tests/fixtures/cache or tests/fixtures/private; run `cargo xtask fetch-fixtures`"
        );
    }
    let work = std::env::temp_dir().join(format!("evita-gate-smoke-{}", std::process::id()));
    fs::create_dir_all(&work)?;
    eprintln!(
        "gate-smoke: {} files, outputs in {}",
        inputs.len(),
        work.display()
    );

    let mut groups: BTreeMap<String, Group> = BTreeMap::new();
    let mut failures: Vec<(PathBuf, String)> = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        let ext = input
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_else(|| "(none)".into());
        let g = groups.entry(ext).or_default();
        g.files += 1;
        g.bytes += fs::metadata(input)?.len();
        eprint!("\r  {}/{}", i + 1, inputs.len());

        match decode_file(input, &DecodeLimits::default()) {
            Ok(d) => {
                g.megapixels
                    .push(f64::from(d.image.width()) * f64::from(d.image.height()) / 1e6);
                *g.colour.entry(colour_name(&d.color)).or_default() += 1;
            }
            Err(e) => {
                g.failed += 1;
                failures.push((input.clone(), e.to_string()));
                continue;
            }
        }
        let gpu = apply(&exe, input, &work.join("gpu"), &[]);
        let cpu = apply(&exe, input, &work.join("cpu"), &["--cpu"]);
        let (gpu, cpu) = match (gpu, cpu) {
            (Ok(g), Ok(c)) => (g, c),
            (Err(e), _) | (_, Err(e)) => {
                g.failed += 1;
                failures.push((input.clone(), e));
                continue;
            }
        };
        g.gpu_s.push(gpu.seconds);
        g.cpu_s.push(cpu.seconds);
        *g.gpu_labels.entry(gpu.label).or_default() += 1;

        let name = output_name(input);
        let (go, co) = (work.join("gpu").join(&name), work.join("cpu").join(&name));
        match (check_jpeg(&go), check_jpeg(&co)) {
            (Ok(()), Ok(())) => {}
            (Err(e), _) | (_, Err(e)) => {
                g.bad_output += 1;
                failures.push((input.clone(), format!("output: {e}")));
                continue;
            }
        }
        let (a, b) = (load(&go)?, load(&co)?);
        g.max_diff = g.max_diff.max(max_display_diff(&a, &b));
        if !keep {
            let _ = fs::remove_file(go);
            let _ = fs::remove_file(co);
        }
    }
    eprintln!();
    if !keep {
        let _ = fs::remove_dir_all(&work);
    }

    print_table(&adapter, &groups);

    eprintln!("gate-smoke: scene analysis …");
    let decodable: Vec<PathBuf> = inputs
        .iter()
        .filter(|p| !failures.iter().any(|(f, _)| f == *p))
        .cloned()
        .collect();
    let mut rows = Vec::new();
    for backend in gpu_backend.iter().map(String::as_str).chain(["cpu"]) {
        match analyze(&exe, root, &decodable, backend) {
            Ok(r) => rows.push(r),
            Err(e) => failures.push((PathBuf::from("(analysis)"), format!("{backend}: {e}"))),
        }
    }
    print_analysis(gpu_backend.as_deref(), &rows);
    if !failures.is_empty() {
        println!("\nFailures by message:");
        let mut by_msg: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, m) in &failures {
            *by_msg.entry(m.as_str()).or_default() += 1;
        }
        for (m, n) in by_msg {
            println!("- {n} × {m}");
        }
        eprintln!("\nLocal only, don't paste (file names):");
        for (p, m) in &failures {
            let shown = p.strip_prefix(root).unwrap_or(p);
            eprintln!("  {}: {m}", shown.display());
        }
    }
    if keep {
        eprintln!("\noutputs kept in {}", work.display());
    }
    Ok(())
}

fn build(root: &Path, webgpu: bool) -> Result<PathBuf> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut args = vec!["build", "--release", "-p", "evita-cli"];
    if webgpu {
        args.extend(["--features", "webgpu"]);
    }
    let ok = Command::new(cargo)
        .args(&args)
        .current_dir(root)
        .status()?
        .success();
    if !ok {
        bail!("building evita-cli failed");
    }
    let exe = root
        .join("target/release")
        .join(format!("evita{}", std::env::consts::EXE_SUFFIX));
    exe.is_file()
        .then_some(exe.clone())
        .with_context(|| format!("{} not found after build", exe.display()))
}

fn inputs(root: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for dir in ["tests/fixtures/cache", "tests/fixtures/private"] {
        let Ok(rd) = fs::read_dir(root.join(dir)) else {
            continue;
        };
        for e in rd {
            let p = e?.path();
            let hidden = p
                .file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with('.'));
            if p.is_file() && !hidden {
                files.push(p);
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Run one `apply` and parse its `(label, 1.23s)` summary.
fn apply(exe: &Path, input: &Path, out: &Path, extra: &[&str]) -> Result<Run, String> {
    let o = Command::new(exe)
        .arg("apply")
        .arg(input)
        .args(["--exposure", "0", "--overwrite", "-o"])
        .arg(out)
        .args(extra)
        .output()
        .map_err(|e| e.to_string())?;
    let stdout = String::from_utf8_lossy(&o.stdout);
    if !o.status.success() {
        // "error: <path>: message" → just the message, so names stay out of the table.
        let err = String::from_utf8_lossy(&o.stderr);
        let line = err
            .lines()
            .find(|l| l.starts_with("error:"))
            .unwrap_or("failed");
        let msg = line.rsplit_once(": ").map_or(line, |(_, m)| m);
        return Err(msg.to_owned());
    }
    let summary = stdout
        .lines()
        .last()
        .and_then(|l| l.rsplit_once(" ("))
        .map(|(_, s)| s.trim_end_matches(')'))
        .ok_or("no summary line")?;
    let (label, secs) = summary.rsplit_once(", ").ok_or("unparsed summary")?;
    let label = label.split(", ").next().unwrap_or(label).to_owned();
    let seconds = secs
        .trim_end_matches('s')
        .parse()
        .map_err(|_| format!("unparsed time {secs}"))?;
    Ok(Run { label, seconds })
}

fn output_name(input: &Path) -> String {
    format!(
        "{}.jpg",
        input.file_stem().unwrap_or_default().to_string_lossy()
    )
}

/// The default export is JPEG: check SOI and an embedded ICC profile.
fn check_jpeg(path: &Path) -> Result<(), String> {
    let b = fs::read(path).map_err(|e| format!("not written ({e})"))?;
    if b.get(..2) != Some(&[0xFF, 0xD8][..]) {
        return Err("not a JPEG".into());
    }
    if !b.windows(12).any(|w| w == b"ICC_PROFILE\0") {
        return Err("no ICC profile".into());
    }
    Ok(())
}

fn load(path: &Path) -> Result<ImageF32> {
    Ok(decode_file(path, &DecodeLimits::default())
        .with_context(|| format!("re-reading {}", path.display()))?
        .image)
}

fn max_display_diff(a: &ImageF32, b: &ImageF32) -> f32 {
    if (a.width(), a.height()) != (b.width(), b.height()) {
        return f32::INFINITY;
    }
    a.pixels()
        .iter()
        .zip(b.pixels())
        .enumerate()
        .filter(|(i, _)| i % 4 != 3)
        .map(|(_, (x, y))| (linear_to_srgb(*x) - linear_to_srgb(*y)).abs())
        .fold(0.0, f32::max)
}

fn colour_name(c: &ColorHandling) -> String {
    match c {
        ColorHandling::AssumedSrgb => "untagged",
        ColorHandling::SrgbTagged => "sRGB",
        ColorHandling::Converted => "converted",
        ColorHandling::ProfileIgnored { .. } => "profile ignored",
        ColorHandling::RawDeveloped => "RAW",
    }
    .into()
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NAN, f64::max)
}

fn counts(m: &BTreeMap<String, usize>) -> String {
    if m.is_empty() {
        return "—".into();
    }
    m.iter()
        .map(|(k, n)| format!("{k} {n}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_table(adapter: &str, groups: &BTreeMap<String, Group>) {
    println!("\ngate-smoke, adapter: {adapter}\n");
    println!(
        "| Type | Files | MB | MP (max) | Colour | GPU path | GPU s (median / max) | CPU s (median / max) | GPU vs CPU max /255 | Failed | Bad output |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for (ext, g) in groups {
        let diff = if g.gpu_s.is_empty() {
            "—".into()
        } else {
            format!("{:.1}", g.max_diff * 255.0)
        };
        let times = |v: &[f64]| {
            if v.is_empty() {
                "—".into()
            } else {
                format!("{:.2} / {:.2}", median(v), max(v))
            }
        };
        let mp = if g.megapixels.is_empty() {
            "—".into()
        } else {
            format!("{:.1}", max(&g.megapixels))
        };
        println!(
            "| {ext} | {} | {:.1} | {mp} | {} | {} | {} | {} | {diff} | {} | {} |",
            g.files,
            g.bytes as f64 / 1e6,
            counts(&g.colour),
            counts(&g.gpu_labels),
            times(&g.gpu_s),
            times(&g.cpu_s),
            g.failed,
            g.bad_output,
        );
    }
}

/// One `evita analyze` run over every photo.
struct Analysis {
    backend: String,
    /// (megapixels, seconds) per analysed photo.
    photos: Vec<(f64, f64)>,
    load_s: f64,
    /// Backends that created sessions, with counts (shows CPU fallbacks).
    sessions: BTreeMap<String, usize>,
    failed_stages: BTreeMap<String, usize>,
    peak_ram_mb: Option<f64>,
    /// Failure reasons from stderr (no file names).
    reasons: Vec<String>,
}

fn analyze(exe: &Path, root: &Path, inputs: &[PathBuf], backend: &str) -> Result<Analysis> {
    let o = Command::new(exe)
        .arg("analyze")
        .args(inputs)
        .args(["--backend", backend])
        .current_dir(root)
        .output()?;
    if !o.status.success() {
        let err = String::from_utf8_lossy(&o.stderr);
        bail!(
            "evita analyze failed: {}",
            err.lines().last().unwrap_or("").trim()
        );
    }
    let mut a = Analysis {
        backend: backend.to_owned(),
        photos: Vec::new(),
        load_s: 0.0,
        sessions: BTreeMap::new(),
        failed_stages: BTreeMap::new(),
        peak_ram_mb: None,
        reasons: String::from_utf8_lossy(&o.stderr)
            .lines()
            .map(str::to_owned)
            .collect(),
    };
    for line in String::from_utf8_lossy(&o.stdout).lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f.as_slice() {
            ["photo", _, mp, s, _, _, failed] => {
                if *failed == "decode" {
                    continue;
                }
                a.photos.push((mp.parse()?, s.parse()?));
                for st in failed.split(',').filter(|x| *x != "-") {
                    *a.failed_stages.entry(st.to_owned()).or_default() += 1;
                }
            }
            ["load", _, s, backends] => {
                a.load_s += s.parse::<f64>()?;
                for b in backends.split(',').filter(|b| !b.is_empty()) {
                    *a.sessions.entry(b.to_owned()).or_default() += 1;
                }
            }
            ["peak_ram_mb", mb] => a.peak_ram_mb = mb.parse().ok(),
            _ => {}
        }
    }
    Ok(a)
}

/// The 24 MP speed verdict. A run where any stage failed is not judged:
/// failed stages cost nothing, so their times would pass any target (M3
/// gate, 2026-12-18: models missing, every stage failed, "met").
fn verdict(big: &[f64], failed: &BTreeMap<String, usize>, target: f64, backend: &str) -> String {
    if !failed.is_empty() {
        format!("not judged ({} failed; see below)", counts(failed))
    } else if big.is_empty() {
        "no 20+ MP photos to judge it".to_owned()
    } else if max(big) <= target {
        format!("met (max {:.2} s on {backend})", max(big))
    } else {
        format!("NOT met (max {:.2} s on {backend})", max(big))
    }
}

fn p95(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v.get(((v.len() as f64 * 0.95).ceil() as usize).saturating_sub(1))
        .copied()
        .unwrap_or(f64::NAN)
}

fn print_analysis(gpu: Option<&str>, rows: &[Analysis]) {
    println!(
        "
Scene analysis (faces, landmarks, parsing, matte, pose), per photo, model loading excluded:\n"
    );
    println!(
        "| Backend | Photos | MP median (max) | s per photo (median / p95 / max) | 20+ MP photos: s (median / max) | Model loading s (sessions) | Failed stages | Peak RAM MB |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for a in rows {
        let mp: Vec<f64> = a.photos.iter().map(|p| p.0).collect();
        let s: Vec<f64> = a.photos.iter().map(|p| p.1).collect();
        let big: Vec<f64> = a
            .photos
            .iter()
            .filter(|p| p.0 >= 20.0)
            .map(|p| p.1)
            .collect();
        let big = if big.is_empty() {
            "none".into()
        } else {
            format!("{:.2} / {:.2} ({})", median(&big), max(&big), big.len())
        };
        let (mp, times) = if s.is_empty() {
            ("—".into(), "—".into())
        } else {
            (
                format!("{:.1} ({:.1})", median(&mp), max(&mp)),
                format!("{:.2} / {:.2} / {:.2}", median(&s), p95(&s), max(&s)),
            )
        };
        let failed = if a.failed_stages.is_empty() {
            "0".into()
        } else {
            counts(&a.failed_stages)
        };
        println!(
            "| {} | {} | {mp} | {times} | {big} | {:.1} ({}) | {failed} | {} |",
            a.backend,
            s.len(),
            a.load_s,
            counts(&a.sessions),
            a.peak_ram_mb.map_or("—".into(), |m| format!("{m:.0}")),
        );
    }
    if gpu.is_none() {
        println!(
            "\nNo GPU backend for analysis: set EVITA_BACKEND (webgpu on Linux, directml on Windows)."
        );
    }
    let target = if cfg!(windows) { 1.5 } else { 6.0 };
    if let Some(a) = rows.first() {
        let big: Vec<f64> = a
            .photos
            .iter()
            .filter(|p| p.0 >= 20.0)
            .map(|p| p.1)
            .collect();
        let verdict = verdict(&big, &a.failed_stages, target, &a.backend);
        println!(
            "\nTarget: ≤{target} s per 24 MP photo, model loading excluded ({}): {verdict}.",
            std::env::consts::OS
        );
    }
    let reasons: BTreeMap<&str, ()> = rows
        .iter()
        .flat_map(|a| a.reasons.iter().map(|r| (r.as_str(), ())))
        .collect();
    if !reasons.is_empty() {
        println!("\nAnalysis failures (count × stage: reason):");
        for r in reasons.keys() {
            println!("- {r}");
        }
    }
}

#[cfg(test)]
mod verdict_tests {
    use super::*;

    #[test]
    fn failed_stages_are_never_met() {
        let mut failed = BTreeMap::new();
        failed.insert("faces".to_owned(), 3);
        let v = verdict(&[0.0, 0.0], &failed, 1.5, "directml");
        assert!(v.starts_with("not judged"), "{v}");
        assert!(verdict(&[0.4], &BTreeMap::new(), 1.5, "directml").starts_with("met"));
        assert!(verdict(&[2.0], &BTreeMap::new(), 1.5, "directml").starts_with("NOT met"));
    }
}
