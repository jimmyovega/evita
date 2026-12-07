//! GPU kernels vs CPU reference, including tiling seams.
//!
//! Without a GPU these tests skip, unless `EVITA_REQUIRE_GPU=1` (set in CI, which
//! runs them on a software adapter: lavapipe on Linux, WARP on Windows).

use evita_core::ImageF32;
use evita_gpu::{GpuContext, Kernels, cpu};

const TOL: f32 = 1e-5;

fn gpu() -> Option<(GpuContext, Kernels)> {
    match GpuContext::new() {
        Ok(ctx) => {
            let i = ctx.adapter_info();
            eprintln!("adapter: {} ({:?}, {:?})", i.name, i.backend, i.device_type);
            let k = Kernels::new(&ctx);
            Some((ctx, k))
        }
        Err(e) if std::env::var("EVITA_REQUIRE_GPU").is_ok_and(|v| v == "1") => {
            panic!("EVITA_REQUIRE_GPU=1 but {e}")
        }
        Err(e) => {
            eprintln!("skipped: {e}");
            None
        }
    }
}

/// Deterministic noise-like test image with varying alpha.
fn pattern(w: u32, h: u32) -> ImageF32 {
    let mut s = 0x9E37_79B9u32;
    let data = (0..w * h * 4)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1u32 << 24) as f32
        })
        .collect();
    ImageF32::from_raw(w, h, data).unwrap()
}

fn max_diff(a: &ImageF32, b: &ImageF32) -> f32 {
    assert_eq!((a.width(), a.height()), (b.width(), b.height()));
    a.pixels()
        .iter()
        .zip(b.pixels())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn exposure_matches_cpu() {
    let Some((ctx, k)) = gpu() else { return };
    let img = pattern(37, 23);
    for ev in [-2.0, 0.0, 0.5, 3.0] {
        let g = k.exposure(&ctx, &img, ev).unwrap();
        let d = max_diff(&g, &cpu::exposure(&img, ev));
        assert!(d <= TOL * 8.0, "ev {ev}: {d}");
    }
    // EV 0 is an exact identity, alpha untouched.
    assert_eq!(k.exposure(&ctx, &img, 0.0).unwrap(), img);
}

#[test]
fn box_blur_matches_cpu_without_tiling() {
    let Some((ctx, k)) = gpu() else { return };
    let img = pattern(41, 29);
    for r in [0, 1, 3] {
        let g = k.box_blur(&ctx, &img, r).unwrap();
        let d = max_diff(&g, &cpu::box_blur(&img, r));
        assert!(d <= TOL, "radius {r}: {d}");
    }
}

#[test]
fn tiled_blur_has_no_seams() {
    // Tiny tiles force many tile borders; with a halo equal to the radius the
    // result must match the untiled CPU reference everywhere, edges included.
    let Some((ctx, k)) = gpu() else { return };
    let img = pattern(53, 37);
    for (r, tile) in [(1, 8), (2, 7), (4, 5), (3, 64), (20, 16), (60, 9)] {
        let g = k.box_blur_tiled(&ctx, &img, r, tile).unwrap();
        let d = max_diff(&g, &cpu::box_blur(&img, r));
        assert!(d <= TOL, "radius {r}, tile {tile}: {d}");
        // And against the direct (2r+1)² window, the definition of the blur.
        let d = max_diff(&g, &cpu::box_blur_reference(&img, r));
        assert!(d <= TOL, "radius {r}, tile {tile} vs reference: {d}");
    }
}

#[test]
fn single_pixel_and_thin_images() {
    let Some((ctx, k)) = gpu() else { return };
    for (w, h) in [(1, 1), (1, 9), (9, 1)] {
        let img = pattern(w, h);
        let g = k.box_blur_tiled(&ctx, &img, 2, 4).unwrap();
        assert!(max_diff(&g, &cpu::box_blur(&img, 2)) <= TOL, "{w}x{h}");
    }
}

#[test]
fn max_tile_is_sane() {
    let Some((ctx, _)) = gpu() else { return };
    for halo in [0, 16] {
        let t = ctx.max_tile(halo);
        assert!((64..=2048).contains(&t), "{t}");
    }
}
