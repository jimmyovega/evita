//! Backend spike benchmark (ADR-0002): CPU vs GPU backends on a generated conv stack.
//!
//!   cargo run -p evita-ml --release --example backend_bench -- [size] [channels] [layers] [runs]
//!
//! Defaults: 1024 px, 32 channels, 8 layers, 10 runs. Prints load time, first-run
//! latency, median latency and drift against the CPU result. Also prints GPU memory
//! in use after each step: dedicated memory from `nvidia-smi` if it is on PATH,
//! otherwise VRAM + GTT from amdgpu's sysfs counters (the Vega 10 iGPU's "VRAM" is
//! a carve-out of system RAM, and GTT is system RAM it borrows). No photos and no
//! downloads: the model and input are generated.
//!
//! Build with `--features webgpu` to include the ONNX Runtime WebGPU EP.

use evita_ml::{
    BackendKind, Tensor,
    testmodel::{ConvStack, TestStore, max_abs_diff},
};
use std::time::{Duration, Instant};

fn gpu_mem_mib() -> Option<u64> {
    nvidia_mem_mib().or_else(amdgpu_mem_mib)
}

fn nvidia_mem_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8(out.stdout)
        .ok()?
        .trim()
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

/// VRAM + GTT in use, summed over amdgpu devices (device totals: other processes,
/// including the desktop, share them).
fn amdgpu_mem_mib() -> Option<u64> {
    let mut total = None;
    for entry in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let dev = entry.path().join("device");
        let read = |f: &str| -> Option<u64> {
            std::fs::read_to_string(dev.join(f))
                .ok()?
                .trim()
                .parse()
                .ok()
        };
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        if let (Some(v), Some(g)) = (read("mem_info_vram_used"), read("mem_info_gtt_used")) {
            *total.get_or_insert(0) += (v + g) >> 20;
        }
    }
    total
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("number"))
        .collect();
    let size = *args.first().unwrap_or(&1024);
    let channels = *args.get(1).unwrap_or(&32) as i64;
    let layers = *args.get(2).unwrap_or(&8);
    let runs = (*args.get(3).unwrap_or(&10)).max(1);

    let model = ConvStack { channels, layers };
    let onnx = model.to_onnx();
    let ts = TestStore::new("bench", &[("convstack", &onnx)]);
    let n = 3 * size * size;
    let input = Tensor::new(
        vec![1, 3, size, size],
        (0..n)
            .map(|i| ((i * 7919) % 1000) as f32 / 1000.0)
            .collect(),
    )
    .unwrap();
    let gflops = 2.0
        * 9.0
        * (size * size) as f64
        * (3 * channels as usize
            + (layers - 2) * (channels * channels) as usize
            + channels as usize * 3) as f64
        / 1e9;

    println!(
        "convstack: {size}x{size}, {channels} ch, {layers} conv layers, {:.1} GFLOP/run, model {} KiB, {runs} runs",
        gflops,
        onnx.len() / 1024
    );
    if let Some(m) = gpu_mem_mib() {
        println!("gpu mem baseline: {m} MiB");
    }
    println!(
        "{:<10} {:>9} {:>11} {:>11} {:>9} {:>11} {:>10}",
        "backend", "load ms", "first ms", "median ms", "GFLOP/s", "max |diff|", "gpu MiB"
    );

    let mut reference: Option<Vec<f32>> = None;
    for kind in [
        BackendKind::Cpu,
        BackendKind::DirectMl,
        BackendKind::WebGpu,
        BackendKind::Cuda,
        BackendKind::Ncnn,
    ] {
        let Ok(backend) = kind.create() else { continue };
        let verified = ts.store.load("convstack").unwrap();
        let t = Instant::now();
        let mut s = match backend.load(&verified) {
            Ok(s) => s,
            Err(e) => {
                println!("{:<10} load failed: {e}", kind.name());
                continue;
            }
        };
        let load = t.elapsed();
        let t = Instant::now();
        let out = s.run(std::slice::from_ref(&input)).unwrap();
        let first = t.elapsed();
        let mut times: Vec<Duration> = (0..runs)
            .map(|_| {
                let t = Instant::now();
                s.run(std::slice::from_ref(&input)).unwrap();
                t.elapsed()
            })
            .collect();
        times.sort();
        let median = times[times.len() / 2];
        let mem = gpu_mem_mib().map_or("-".into(), |m| m.to_string());
        let data = out.into_iter().next().unwrap().into_data();
        let diff = match &reference {
            None => {
                reference = Some(data);
                "ref".to_string()
            }
            Some(r) => format!("{:.2e}", max_abs_diff(r, &data).unwrap()),
        };
        println!(
            "{:<10} {:>9.1} {:>11.1} {:>11.1} {:>9.1} {:>11} {:>10}",
            kind.name(),
            ms(load),
            ms(first),
            ms(median),
            gflops / median.as_secs_f64(),
            diff,
            mem
        );
        drop(s);
        if let Some(m) = gpu_mem_mib() {
            println!("{:<10} gpu mem after unload: {m} MiB", "");
        }
    }
}
