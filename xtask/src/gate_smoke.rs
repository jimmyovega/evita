//! `cargo xtask gate-smoke`: the real-photo part of an exploratory gate, in one
//! command (docs/test-plan.md, "Added after M1").
//!
//! Runs a release `evita apply --exposure 0` over every file in
//! `tests/fixtures/cache/` and `tests/fixtures/private/`, once on the default
//! (GPU) path and once with `--cpu`, then prints an aggregate Markdown table to
//! paste into the charter's session notes.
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
    let exe = build(root)?;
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

fn build(root: &Path) -> Result<PathBuf> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let ok = Command::new(cargo)
        .args(["build", "--release", "-p", "evita-cli"])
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
