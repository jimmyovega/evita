//! Model lifecycle with real models (#40): 50 batches, each loading the
//! model, analysing a photo and unloading it, return process and GPU memory
//! to where they were after warm-up. Opt-in and slow; run in release:
//!
//!     cargo test --release -p evita-vision --test lifecycle -- --ignored --nocapture
//!
//! with `EVITA_BACKEND=directml` (Windows) or `webgpu` (Linux) to cover the
//! GPU as well as the CPU. Needs `cargo xtask fetch-models`.

use evita_core::ImageF32;
use evita_ml::{BackendKind, Manifest, ModelStore};
use evita_vision::{
    Analyzer, CancelToken, FaceDetector, ImageId, MATTE_MODEL, MatteAnalyzer, Photo, Runner,
    YUNET_MODEL,
};
use std::path::PathBuf;
use std::process::Command;

mod common;
use common::kinds;

const CYCLES: usize = 50;
/// Cycles before the baseline. DirectML's process memory climbs ~100 MB over
/// the first ~50 session creations (driver caches) and then stays flat
/// (2026-12-18, RTX 3050 Ti: 238 MB after 50, 243 MB after 100), so the GPU
/// baseline is taken after 50.
const WARM_UP_CPU: usize = 3;
const WARM_UP_GPU: usize = 50;
/// Allowed growth over 50 cycles (allocator arenas and driver caches settle
/// at a few MB; a leaked MODNet session is ~25 MB of weights plus buffers).
const PROCESS_MB: f64 = 64.0;
const GPU_MB: f64 = 64.0;

fn store() -> ModelStore {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let manifest = Manifest::load(&root.join("models/manifest.toml")).unwrap();
    ModelStore::new(manifest, root.join("models/cache"))
}

/// Private bytes (Windows) or resident set (Linux) of this process, in MB.
fn process_mb() -> Option<f64> {
    if cfg!(windows) {
        let pid = std::process::id();
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command"])
            .arg(format!("(Get-Process -Id {pid}).PrivateMemorySize64"))
            .output()
            .ok()?;
        let b: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        Some(b / 1048576.0)
    } else {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        let kb: f64 = s
            .lines()
            .find(|l| l.starts_with("VmRSS:"))?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()?;
        Some(kb / 1024.0)
    }
}

/// GPU memory this process holds, in MB: dedicated usage from the Windows
/// GPU performance counters, or VRAM + GTT from the DRM fdinfo on Linux
/// (the Vega 10's memory is GTT, carved from RAM). `None` if not readable.
fn gpu_mb() -> Option<f64> {
    if cfg!(windows) {
        let pid = std::process::id();
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command"])
            .arg(format!(
                "((Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage' \
                 -ErrorAction SilentlyContinue).CounterSamples | \
                 Measure-Object -Property CookedValue -Sum).Sum"
            ))
            .output()
            .ok()?;
        let b: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        Some(b / 1048576.0)
    } else {
        let mut kib = 0.0;
        let mut seen = false;
        for e in std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten() {
            let Ok(s) = std::fs::read_to_string(e.path()) else {
                continue;
            };
            for l in s.lines() {
                if l.starts_with("drm-memory-vram:") || l.starts_with("drm-memory-gtt:") {
                    seen = true;
                    kib += l
                        .split_whitespace()
                        .nth(1)
                        .and_then(|v| v.parse::<f64>().ok())
                        .unwrap_or(0.0);
                }
            }
        }
        seen.then_some(kib / 1024.0)
    }
}

fn photo() -> ImageF32 {
    // A smooth gradient at 3000x2000: big enough to tile, cheap to make.
    let (w, h) = (3000, 2000);
    let mut img = ImageF32::new(w, h).unwrap();
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
            img.set(x, y, [u, v, 0.5 * (u + v), 1.0]);
        }
    }
    img
}

/// Process memory is per process, and the test harness runs tests on parallel
/// threads: one test's loads showed up as the other's growth (Omarchy,
/// 2026-12-21: "face on cpu: process grew 173 MB" while matte ran alongside;
/// +0.0 MB run alone). One measurement at a time.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn cycles<A: Analyzer>(what: &str, kind: BackendKind, analyzer: &A, model: &str) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let store = store();
    if store.load(model).is_err() {
        eprintln!("skipped: {model} not available");
        return;
    }
    let gpu = (kind != BackendKind::Cpu).then(|| kind.create().unwrap());
    let runner = Runner::new(gpu, BackendKind::Cpu.create().unwrap());
    let img = photo();
    let id = ImageId::of_bytes(what.as_bytes());
    let photos = [Photo {
        id: &id,
        image: &img,
    }];
    let batch = || {
        let r = runner.run_batch(analyzer, &store, None, &photos, &CancelToken::default());
        assert!(
            r.results.iter().all(Result::is_ok),
            "{what}: a batch failed"
        );
        assert_eq!(r.loads.len(), 1, "{what}: one model load per batch");
    };
    // The counter really sees this process's sessions: read it with one
    // loaded.
    if kind != BackendKind::Cpu {
        let s = kind
            .create()
            .unwrap()
            .load(&store.load(model).unwrap())
            .unwrap();
        eprintln!(
            "{what} on {}: GPU with a session loaded {:?} MB",
            kind.name(),
            gpu_mb()
        );
        drop(s);
    }
    let warm = if kind == BackendKind::Cpu {
        WARM_UP_CPU
    } else {
        WARM_UP_GPU
    };
    for _ in 0..warm {
        batch();
    }
    let (p0, g0) = (process_mb(), gpu_mb());
    let n: usize = std::env::var("EVITA_LIFECYCLE_CYCLES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(CYCLES);
    for _ in 0..n {
        batch();
    }
    let (p1, g1) = (process_mb(), gpu_mb());
    let fmt = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => format!("{a:.0} -> {b:.0} MB ({:+.1})", b - a),
        _ => "not readable".to_owned(),
    };
    eprintln!(
        "{what} on {}: {n} cycles after {warm}; process {}; GPU {}",
        kind.name(),
        fmt(p0, p1),
        fmt(g0, g1)
    );
    if let (Some(a), Some(b)) = (p0, p1) {
        assert!(
            b - a <= PROCESS_MB,
            "{what} on {}: process grew {:.0} MB",
            kind.name(),
            b - a
        );
    }
    if let (Some(a), Some(b)) = (g0, g1) {
        assert!(
            b - a <= GPU_MB,
            "{what} on {}: GPU memory grew {:.0} MB",
            kind.name(),
            b - a
        );
    }
}

#[test]
#[ignore = "slow (50 model loads per backend): run in release"]
fn fifty_cycles_return_memory_matte() {
    for kind in kinds() {
        cycles("matte", kind, &MatteAnalyzer, MATTE_MODEL);
    }
}

#[test]
#[ignore = "slow (50 model loads per backend): run in release"]
fn fifty_cycles_return_memory_face() {
    for kind in kinds() {
        cycles("face", kind, &FaceDetector::default(), YUNET_MODEL);
    }
}
