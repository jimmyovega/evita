//! `evita analyze`: run the whole scene analysis (#106) over photos and print
//! timings, for `cargo xtask gate-smoke` and benchmarks.
//!
//! Photos are decoded and analysed in chunks (about `--chunk-mp` megapixels
//! at a time) so memory stays bounded; each stage loads its model once per
//! chunk. Output is tab-separated on stdout, with no file names:
//!
//! ```text
//! photo   <n>  <megapixels>  <seconds>  <faces>  <people>  <failed stages, comma-separated or ->
//! load    <stage>  <seconds>  <backends, comma-separated>
//! peak_ram_mb  <n>        (when the platform reports it)
//! ```
//!
//! Failure reasons go to stderr, grouped by stage and message.

use anyhow::{Context, Result};
use evita_ml::{BackendKind, Manifest, ModelStore};
use evita_vision::{AnalysisCache, CancelToken, ImageId, Photo, Runner, analyze_scenes};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Debug, clap::Args)]
pub struct AnalyzeArgs {
    /// Photos to analyse.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// Inference backend: cpu, directml, webgpu. Default: EVITA_BACKEND, else cpu.
    #[arg(long)]
    backend: Option<String>,
    /// Model manifest. Default: models/manifest.toml in the current folder,
    /// then next to the evita executable.
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Use (and fill) this analysis cache. Default: no cache, so every photo
    /// is computed.
    #[arg(long)]
    cache: Option<PathBuf>,
    /// Megapixels decoded and analysed per chunk.
    #[arg(long, default_value_t = 100.0)]
    chunk_mp: f64,
}

pub fn run(args: AnalyzeArgs, manifest: PathBuf) -> Result<()> {
    let m = Manifest::load(&manifest)?;
    let models = manifest
        .parent()
        .context("manifest path has no folder")?
        .join("cache");
    let store = ModelStore::with_shared(m, models);
    let kind = match &args.backend {
        Some(b) => BackendKind::parse(b)?,
        None => BackendKind::from_env()?,
    };
    let gpu = match kind {
        BackendKind::Cpu => None,
        k => Some(k.create()?),
    };
    let runner = Runner::new(gpu, BackendKind::Cpu.create()?);
    let cache = args.cache.as_ref().map(AnalysisCache::open).transpose()?;
    let cancel = CancelToken::default();

    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut n = 0usize;
    let mut i = 0;
    while i < args.inputs.len() {
        // Decode up to chunk_mp megapixels (at least one photo).
        let mut chunk: Vec<(usize, ImageId, evita_core::ImageF32)> = Vec::new();
        let mut mp = 0.0;
        while i < args.inputs.len() && (chunk.is_empty() || mp < args.chunk_mp) {
            let path = &args.inputs[i];
            i += 1;
            n += 1;
            let bytes = match std::fs::read(path) {
                Ok(b) => b,
                Err(e) => {
                    *reasons.entry(format!("read: {}", e.kind())).or_default() += 1;
                    println!("photo\t{n}\t0\t0\t0\t0\tdecode");
                    continue;
                }
            };
            match evita_io::decode_bytes(&bytes, &evita_io::DecodeLimits::default()) {
                Ok(d) => {
                    mp += f64::from(d.image.width()) * f64::from(d.image.height()) / 1e6;
                    chunk.push((n, ImageId::of_bytes(&bytes), d.image));
                }
                Err(e) => {
                    *reasons.entry(format!("decode: {e}")).or_default() += 1;
                    println!("photo\t{n}\t0\t0\t0\t0\tdecode");
                }
            }
        }
        if chunk.is_empty() {
            continue;
        }
        let photos: Vec<Photo<'_>> = chunk
            .iter()
            .map(|(_, id, image)| Photo { id, image })
            .collect();
        let r = analyze_scenes(&runner, &store, cache.as_ref(), &photos, &cancel, |_| {});
        for l in &r.loads {
            println!(
                "load\t{}\t{:.3}\t{}",
                l.stage.name(),
                l.seconds,
                l.backends.join(",")
            );
        }
        for ((k, _, img), s) in chunk.iter().zip(&r.scenes) {
            let failed: Vec<&str> = s.failures.iter().map(|(st, _)| st.name()).collect();
            for (st, why) in &s.failures {
                *reasons.entry(format!("{}: {why}", st.name())).or_default() += 1;
            }
            println!(
                "photo\t{k}\t{:.2}\t{:.3}\t{}\t{}\t{}",
                f64::from(img.width()) * f64::from(img.height()) / 1e6,
                s.seconds(),
                s.faces.as_ref().map_or(0, |f| f.faces.len()),
                s.poses.as_ref().map_or(0, |p| p.people.len()),
                if failed.is_empty() {
                    "-".to_owned()
                } else {
                    failed.join(",")
                }
            );
        }
    }
    if let Some(mb) = peak_ram_mb() {
        println!("peak_ram_mb\t{mb:.0}");
    }
    for (why, k) in reasons {
        eprintln!("{k} × {why}");
    }
    Ok(())
}

/// Peak resident memory of this process, where the platform reports it
/// without native calls.
fn peak_ram_mb() -> Option<f64> {
    if cfg!(target_os = "linux") {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        let kb: f64 = s
            .lines()
            .find_map(|l| l.strip_prefix("VmHWM:"))?
            .trim()
            .trim_end_matches("kB")
            .trim()
            .parse()
            .ok()?;
        Some(kb / 1024.0)
    } else if cfg!(windows) {
        let pid = std::process::id();
        let out = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                &format!("(Get-Process -Id {pid}).PeakWorkingSet64"),
            ])
            .output()
            .ok()?;
        let bytes: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        Some(bytes / 1e6)
    } else {
        None
    }
}
