//! GPU render matches the CPU render. Skips without a GPU unless
//! `EVITA_REQUIRE_GPU=1` (CI runs it on lavapipe / WARP).

use evita_core::{EditOp, ImageF32};
use evita_effects::{Gpu, render};
use evita_gpu::{GpuContext, Kernels};

#[test]
fn gpu_and_cpu_renders_agree() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) if std::env::var("EVITA_REQUIRE_GPU").is_ok_and(|v| v == "1") => {
            panic!("EVITA_REQUIRE_GPU=1 but {e}")
        }
        Err(e) => return eprintln!("skipped: {e}"),
    };
    let kernels = Kernels::new(&ctx);
    let (w, h) = (45, 31);
    let data = (0..w * h * 4)
        .map(|i| ((i * 37) % 101) as f32 / 100.0)
        .collect();
    let img = ImageF32::from_raw(w, h, data).unwrap();
    let ops = [
        EditOp::new("exposure").with("ev", -0.5),
        EditOp::new("blur.box").with("radius", 3.0),
        EditOp::new("exposure").with("ev", 1.25),
    ];
    let (cpu, _) = render(&ops, img.clone(), None).unwrap();
    let gpu = Gpu {
        ctx: &ctx,
        kernels: &kernels,
    };
    let (out, rep) = render(&ops, img, Some(gpu)).unwrap();
    assert_eq!((rep.gpu_ops, rep.cpu_ops, rep.gpu_failure), (3, 0, None));
    let d = out
        .pixels()
        .iter()
        .zip(cpu.pixels())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(d <= 1e-4, "{d}");
}
