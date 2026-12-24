//! Whole edit stacks on the GPU (tiled, with layers and masks) vs the CPU
//! reference.
//! Skips without a GPU unless `EVITA_REQUIRE_GPU=1`; one shared device (#64).

use evita_core::{
    Combine, EditOp, EditStack, ImageF32, Layer, LayerId, Mask, MaskItem, MaskSource, MaskSpec,
    Stroke,
};
use evita_effects::{Gpu, render, render_gpu_tiled};
use evita_gpu::{GpuContext, Kernels};
use std::sync::{Mutex, MutexGuard, OnceLock};

fn gpu() -> Option<MutexGuard<'static, (GpuContext, Kernels)>> {
    static GPU: OnceLock<Option<Mutex<(GpuContext, Kernels)>>> = OnceLock::new();
    let shared = GPU.get_or_init(|| {
        GpuContext::new().ok().map(|ctx| {
            let k = Kernels::new(&ctx);
            Mutex::new((ctx, k))
        })
    });
    match shared {
        Some(m) => Some(m.lock().unwrap_or_else(|p| p.into_inner())),
        None if std::env::var("EVITA_REQUIRE_GPU").is_ok_and(|v| v == "1") => {
            panic!("EVITA_REQUIRE_GPU=1 but no GPU adapter could be opened")
        }
        None => None,
    }
}

fn face_like(w: u32, h: u32) -> ImageF32 {
    let mut s = 0x2545_F491u32;
    let mut img = ImageF32::new(w, h).unwrap();
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let n = (s >> 8) as f32 / (1u32 << 24) as f32 * 0.06;
            let d = ((x as f32 - 90.0).powi(2) + (y as f32 - 60.0).powi(2)).sqrt();
            let spot = if d < 6.0 { -0.1 } else { 0.0 };
            img.set(x, y, [0.55 + n + spot, 0.42 + n + spot, 0.36 + n, 1.0]);
        }
    }
    img
}

fn stroke(points: Vec<[f32; 2]>, radius: f32) -> Mask {
    Mask {
        strokes: vec![Stroke {
            erase: false,
            radius,
            hardness: 0.4,
            opacity: 1.0,
            points,
        }],
    }
}

/// Whole-image exposure, an M2-style skin layer, and a layer whose mask is a
/// brush minus another brush, inverted, with exposure and blur.
fn edits() -> EditStack {
    let mask = stroke(vec![[0.2, 0.2], [0.5, 0.35], [0.7, 0.3]], 0.15);
    let mut skin = Layer::new(LayerId(1), "Skin");
    skin.mask = MaskSpec::from_brush(mask.clone());
    skin.ops = vec![
        EditOp::new("skin.smooth")
            .with("amount", 0.9)
            .with("size", 10.0)
            .with("texture", 0.7),
        EditOp::new("blur.box").with("radius", 2.0),
        EditOp::new("skin.wrinkles")
            .with("amount", 0.9)
            .with("width", 9.0),
    ];
    let mut bg = Layer::new(LayerId(2), "Background");
    bg.mask = MaskSpec::from_brush(stroke(vec![[0.1, 0.5], [0.9, 0.5]], 0.2));
    bg.mask.sources.push(MaskItem {
        combine: Combine::Subtract,
        source: MaskSource::Brush(stroke(vec![[0.5, 0.5]], 0.1)),
        edge: Default::default(),
    });
    bg.mask.invert = true;
    bg.ops = vec![
        EditOp::new("exposure").with("ev", -0.7),
        EditOp::new("blur.box").with("radius", 3.0),
    ];
    EditStack {
        ops: vec![EditOp::new("exposure").with("ev", 0.3)],
        layers: vec![skin, bg],
        spots: Vec::new(),
    }
}

fn max_diff(a: &ImageF32, b: &ImageF32) -> f32 {
    a.pixels()
        .iter()
        .zip(b.pixels())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn tiled_gpu_chain_matches_cpu_across_seams() {
    let Some(g) = gpu() else { return };
    let (ctx, kernels) = &*g;
    let img = face_like(200, 130);
    let (want, _) = render(&edits(), img.clone(), None).unwrap();
    for tile in [64, 97, 4096] {
        let got = render_gpu_tiled(Gpu { ctx, kernels }, &edits(), &img, tile).unwrap();
        let d = max_diff(&got, &want);
        // Well inside 1/255 of the display range.
        assert!(d <= 3e-4, "tile {tile}: {d}");
    }
}

#[test]
fn gpu_render_reports_gpu_ops() {
    let Some(g) = gpu() else { return };
    let (ctx, kernels) = &*g;
    let (_, rep) = render(&edits(), face_like(80, 50), Some(Gpu { ctx, kernels })).unwrap();
    assert_eq!((rep.gpu_ops, rep.cpu_ops, rep.gpu_failure), (6, 0, None));
}
