//! `evita apply`: decode → render the edit list → encode, for each input.

use anyhow::{Context, Result, bail};
use evita_core::{EditOp, EditStack, Preset};
use evita_effects::{Gpu, render, validate};
use evita_gpu::{GpuContext, Kernels};
use evita_io::{DecodeLimits, EncodeOptions, ExifPolicy, OutFormat, decode_file, encode_file};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Debug, clap::Args)]
pub struct ApplyArgs {
    /// Images to process (JPEG, PNG, TIFF, WebP or camera RAW).
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// Output folder (created if missing). Files are named <stem>.<ext>.
    #[arg(short, long)]
    out: PathBuf,
    /// Preset file (JSON): {"version": 2, "name": .., "ops": [{"effect": .., "params": {..}}],
    /// "layers": [..]}. Version 1 presets are read too.
    #[arg(long, visible_alias = "edits")]
    preset: Option<PathBuf>,
    /// Add an exposure change in stops (−10..10), after the preset's edits.
    #[arg(long, allow_hyphen_values = true)]
    exposure: Option<f32>,
    /// Output format: jpg, png (16-bit), png8, tiff (16-bit).
    #[arg(long, default_value = "jpg")]
    format: String,
    /// JPEG quality, 1–100.
    #[arg(long, default_value_t = 92)]
    quality: u8,
    /// Render on the CPU even if a GPU is available.
    #[arg(long)]
    cpu: bool,
    /// Keep GPS location in the copied EXIF (removed by default).
    #[arg(long, conflicts_with = "no_exif")]
    keep_gps: bool,
    /// Write no EXIF at all.
    #[arg(long)]
    no_exif: bool,
    /// Replace existing output files.
    #[arg(long)]
    overwrite: bool,
}

pub fn run(a: ApplyArgs) -> Result<()> {
    let Some(format) = OutFormat::parse(&a.format, a.quality) else {
        bail!("unknown format {:?}; use jpg, png, png8 or tiff", a.format);
    };
    if let OutFormat::Jpeg { quality } = format
        && !(1..=100).contains(&quality)
    {
        bail!("--quality must be 1–100, got {quality}");
    }
    let ops = edit_list(a.preset.as_deref(), a.exposure)?;
    validate(&ops)?;
    let jobs = plan(&a.inputs, &a.out, format)?;
    if a.out.exists() && !a.out.is_dir() {
        bail!("--out {} is a file; it must be a folder", a.out.display());
    }
    fs::create_dir_all(&a.out).with_context(|| format!("creating {}", a.out.display()))?;
    // Checked after the folder exists, so paths can be canonicalised.
    for (input, output) in &jobs {
        if same_file(input, output) {
            bail!(
                "{} would overwrite its own input; choose another --out folder",
                output.display()
            );
        }
        if output.exists() && !a.overwrite {
            bail!(
                "{} already exists; pass --overwrite to replace it",
                output.display()
            );
        }
    }

    let gpu = if a.cpu { None } else { open_gpu() };
    let gpu_ref = gpu.as_ref().map(|(ctx, kernels)| Gpu { ctx, kernels });
    let exif = if a.no_exif {
        ExifPolicy::Drop
    } else if a.keep_gps {
        ExifPolicy::KeepAll
    } else {
        ExifPolicy::KeepWithoutLocation
    };

    let mut failed = 0;
    for (input, output) in &jobs {
        let t = Instant::now();
        match process(input, output, &ops, gpu_ref, format, exif, a.overwrite) {
            Ok(note) => println!(
                "{} -> {} ({note}, {:.2}s)",
                input.display(),
                output.display(),
                t.elapsed().as_secs_f32()
            ),
            Err(e) => {
                failed += 1;
                eprintln!("error: {}: {e:#}", input.display());
            }
        }
    }
    if failed > 0 {
        bail!("{failed} of {} files failed", jobs.len());
    }
    Ok(())
}

fn edit_list(path: Option<&Path>, exposure: Option<f32>) -> Result<EditStack> {
    let mut edits = match path {
        Some(p) => Preset::load(p)
            .with_context(|| format!("preset {}", p.display()))?
            .edits(),
        None => EditStack::default(),
    };
    if let Some(ev) = exposure {
        // After the preset's edits. With layers, that takes a whole-image
        // layer (an inverted empty mask) at the end.
        let mut l = evita_core::Layer::new(edits.next_id(), "Exposure (--exposure)");
        l.mask = evita_core::MaskSpec {
            sources: Vec::new(),
            invert: true,
        };
        l.ops.push(EditOp::new("exposure").with("ev", ev));
        if edits.layers.is_empty() {
            edits.ops.push(l.ops.remove(0));
        } else {
            edits.layers.push(l);
        }
    }
    Ok(edits)
}

/// Input → output path pairs. Two inputs mapping to one output is an error,
/// found before any file is written.
fn plan(inputs: &[PathBuf], out: &Path, format: OutFormat) -> Result<Vec<(PathBuf, PathBuf)>> {
    let mut seen: HashMap<PathBuf, &Path> = HashMap::new();
    let mut jobs = Vec::with_capacity(inputs.len());
    for input in inputs {
        if !input.exists() {
            bail!("{} does not exist", input.display());
        }
        if !input.is_file() {
            bail!(
                "{} is a folder; list the image files instead",
                input.display()
            );
        }
        let stem = input
            .file_stem()
            .with_context(|| format!("{} has no file name", input.display()))?;
        let mut name = stem.to_owned();
        name.push(".");
        name.push(format.extension());
        let output = out.join(name);
        // Case-insensitive on Windows/macOS file systems: compare lowercased.
        let key = PathBuf::from(output.to_string_lossy().to_lowercase());
        if let Some(prev) = seen.insert(key, input) {
            bail!(
                "{} and {} would both be written to {}",
                prev.display(),
                input.display(),
                output.display()
            );
        }
        jobs.push((input.clone(), output));
    }
    Ok(jobs)
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn open_gpu() -> Option<(GpuContext, Kernels)> {
    match GpuContext::new() {
        // A software adapter (WARP, lavapipe) emulates the GPU on the CPU and is
        // ~20x slower than the CPU kernels (#60); use it only when asked for.
        Ok(ctx) if ctx.is_software() && !evita_gpu::software_forced() => {
            eprintln!(
                "note: rendering on the CPU; the only GPU adapter is a software one ({})",
                ctx.adapter_info().name
            );
            None
        }
        Ok(ctx) => {
            let k = Kernels::new(&ctx);
            Some((ctx, k))
        }
        Err(e) => {
            eprintln!("note: rendering on the CPU ({e})");
            None
        }
    }
}

fn process(
    input: &Path,
    output: &Path,
    ops: &EditStack,
    gpu: Option<Gpu<'_>>,
    format: OutFormat,
    exif: ExifPolicy,
    overwrite: bool,
) -> Result<String> {
    let d = decode_file(input, &DecodeLimits::default())?;
    let software = gpu.is_some_and(|g| g.ctx.is_software());
    let (img, rep) = render(ops, d.image, gpu)?;
    let opts = EncodeOptions {
        exif,
        source_exif: d.exif,
    };
    let enc = encode_file(&img, output, format, &opts, overwrite)?;
    let mut note = match (rep.gpu_ops, rep.cpu_ops) {
        (0, 0) => "no edits".to_owned(),
        (_, 0) => "gpu".to_owned(),
        (0, _) => "cpu".to_owned(),
        _ => "gpu+cpu".to_owned(),
    };
    if software && rep.gpu_ops > 0 {
        note = note.replace("gpu", "gpu (software)");
    }
    if let Some(f) = rep.gpu_failure {
        eprintln!(
            "warning: {}: GPU failed, finished on the CPU ({f})",
            input.display()
        );
    }
    if enc.gps_removed {
        note.push_str(", GPS removed");
    }
    Ok(note)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_rejects_two_inputs_with_one_output() {
        let d = std::env::temp_dir().join(format!("evita-plan-{}", std::process::id()));
        fs::create_dir_all(d.join("a")).unwrap();
        fs::create_dir_all(d.join("b")).unwrap();
        let (x, y) = (d.join("a/IMG_1.jpg"), d.join("b/img_1.png"));
        fs::write(&x, b"").unwrap();
        fs::write(&y, b"").unwrap();
        let err = plan(&[x.clone(), y], &d.join("out"), OutFormat::Png16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("would both be written"), "{err}");
        let ok = plan(&[x], &d.join("out"), OutFormat::Png16).unwrap();
        assert_eq!(ok[0].1, d.join("out").join("IMG_1.png"));
        fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn exposure_flag_appends_after_edit_file() {
        let ops = edit_list(None, Some(-1.5)).unwrap();
        assert_eq!(ops.ops, vec![EditOp::new("exposure").with("ev", -1.5)]);
        assert!(ops.layers.is_empty());
        assert!(edit_list(None, None).unwrap().is_empty());
    }
}
