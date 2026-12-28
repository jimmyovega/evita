//! GPU kernels vs CPU reference, including tiling seams.
//!
//! Without a GPU these tests skip, unless `EVITA_REQUIRE_GPU=1` (set in CI, which
//! runs them on a software adapter: lavapipe on Linux, WARP on Windows).
//!
//! All tests share one device and take turns on it, like the app (one device
//! per process). Creating and dropping a device per test on parallel threads
//! crashed lavapipe intermittently (#64).

use evita_core::ImageF32;
use evita_gpu::{GpuContext, Kernels, cpu};
use std::sync::{Mutex, MutexGuard, OnceLock};

const TOL: f32 = 1e-5;

type Gpu = (GpuContext, Kernels);

/// The shared device, locked for the duration of one test. `None` = no GPU.
fn gpu() -> Option<MutexGuard<'static, Gpu>> {
    static GPU: OnceLock<Option<Mutex<Gpu>>> = OnceLock::new();
    let shared = GPU.get_or_init(|| match GpuContext::new() {
        Ok(ctx) => {
            let i = ctx.adapter_info();
            eprintln!("adapter: {} ({:?}, {:?})", i.name, i.backend, i.device_type);
            let k = Kernels::new(&ctx);
            Some(Mutex::new((ctx, k)))
        }
        Err(e) => {
            eprintln!("no GPU: {e}");
            None
        }
    });
    match shared {
        // A failed assertion in one test must not fail the others.
        Some(m) => Some(m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())),
        None if std::env::var("EVITA_REQUIRE_GPU").is_ok_and(|v| v == "1") => {
            panic!("EVITA_REQUIRE_GPU=1 but no GPU adapter could be opened")
        }
        None => {
            eprintln!("skipped: no GPU");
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
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let img = pattern(37, 23);
    for ev in [-2.0, 0.0, 0.5, 3.0] {
        let g = k.exposure(ctx, &img, ev).unwrap();
        let d = max_diff(&g, &cpu::exposure(&img, ev));
        assert!(d <= TOL * 8.0, "ev {ev}: {d}");
    }
    // EV 0 is an exact identity, alpha untouched.
    assert_eq!(k.exposure(ctx, &img, 0.0).unwrap(), img);
}

#[test]
fn box_blur_matches_cpu_without_tiling() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let img = pattern(41, 29);
    for r in [0, 1, 3] {
        let g = k.box_blur(ctx, &img, r).unwrap();
        let d = max_diff(&g, &cpu::box_blur(&img, r));
        assert!(d <= TOL, "radius {r}: {d}");
    }
}

#[test]
fn tiled_blur_has_no_seams() {
    // Tiny tiles force many tile borders; with a halo equal to the radius the
    // result must match the untiled CPU reference everywhere, edges included.
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let img = pattern(53, 37);
    for (r, tile) in [(1, 8), (2, 7), (4, 5), (3, 64), (20, 16), (60, 9)] {
        let g = k.box_blur_tiled(ctx, &img, r, tile).unwrap();
        let d = max_diff(&g, &cpu::box_blur(&img, r));
        assert!(d <= TOL, "radius {r}, tile {tile}: {d}");
        // And against the direct (2r+1)² window, the definition of the blur.
        let d = max_diff(&g, &cpu::box_blur_reference(&img, r));
        assert!(d <= TOL, "radius {r}, tile {tile} vs reference: {d}");
    }
}

#[test]
fn single_pixel_and_thin_images() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    for (w, h) in [(1, 1), (1, 9), (9, 1)] {
        let img = pattern(w, h);
        let g = k.box_blur_tiled(ctx, &img, 2, 4).unwrap();
        assert!(max_diff(&g, &cpu::box_blur(&img, 2)) <= TOL, "{w}x{h}");
    }
}

#[test]
fn max_tile_is_sane() {
    let Some(g) = gpu() else { return };
    let (ctx, _) = &*g;
    for halo in [0, 16] {
        let t = ctx.max_tile(halo);
        assert!((64..=2048).contains(&t), "{t}");
    }
}

// ---- resident API (M2) -----------------------------------------------------

#[test]
fn resident_chain_matches_cpu() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let img = pattern(53, 41);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    let src = k.upload(ctx, &img);
    let a = k.exposure_into(ctx, &mut enc, &src, 0.75);
    let b = k.box_blur_into(ctx, &mut enc, &a, 3);
    let c = k.gaussian_into(ctx, &mut enc, &b, 2.0);
    let got = k.download(ctx, enc, &c).unwrap();
    let want = cpu::gaussian(&cpu::box_blur(&cpu::exposure(&img, 0.75), 3), 2.0);
    let d = max_diff(&got, &want);
    assert!(d <= 1e-4, "{d}");
}

#[test]
fn resident_skin_smooth_matches_cpu_with_and_without_mask() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let (w, h) = (70u32, 48u32);
    let img = pattern(w, h);
    let mask: Vec<f32> = (0..w * h)
        .map(|i| ((i % w) as f32 / w as f32 * 1.4 - 0.2).clamp(0.0, 1.0))
        .collect();
    let sp = evita_gpu::SkinParams {
        amount: 0.8,
        texture: 0.6,
        sigma_fine: 1.5,
        sigma_coarse: 7.0,
    };
    for m in [None, Some(&mask[..])] {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let src = k.upload(ctx, &img);
        let gm = m.map(|m| k.upload_mask(ctx, w, h, m));
        let out = k.skin_smooth_into(ctx, &mut enc, &src, gm.as_ref(), sp);
        let got = k.download(ctx, enc, &out).unwrap();
        let d = max_diff(&got, &cpu::skin_smooth(&img, m, sp));
        assert!(d <= 2e-4, "mask {}: {d}", m.is_some());
    }
}

/// Regression (M2 exploratory): a blur radius that rounds to 0 copies instead
/// of blurring, and the copy target lacked COPY_DST. wgpu's default handler
/// panics on that validation error, so the editor crashed on the first slider
/// move over a small blemish size at preview scale.
#[test]
fn resident_zero_radius_blurs_are_valid_copies() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let (w, h) = (19u32, 13u32);
    let img = pattern(w, h);
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    let src = k.upload(ctx, &img);
    let a = k.box_blur_into(ctx, &mut enc, &src, 0);
    let b = k.gaussian_into(ctx, &mut enc, &a, 0.1);
    let sp = evita_gpu::SkinParams {
        amount: 1.0,
        texture: 0.8,
        sigma_fine: 0.2,
        sigma_coarse: 0.3,
    };
    let c = k.skin_smooth_into(ctx, &mut enc, &b, None, sp);
    let got = k.download(ctx, enc, &c).unwrap();
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "GPU validation error: {err:?}");
    let d = max_diff(&got, &cpu::skin_smooth(&img, None, sp));
    assert!(d <= 2e-4, "{d}");
}

#[test]
fn read_back_returns_the_requested_rectangle() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let img = pattern(20, 10);
    let src = k.upload(ctx, &img);
    let enc = ctx.device.create_command_encoder(&Default::default());
    let r = evita_gpu::tile::Rect {
        x: 3,
        y: 2,
        w: 5,
        h: 4,
    };
    let got = k.read_back(ctx, enc, &src, r).unwrap();
    for y in 0..4 {
        for x in 0..5 {
            let want = img.get(3 + x, 2 + y);
            let i = ((y * 5 + x) * 4) as usize;
            assert_eq!(&got[i..i + 4], &want, "({x},{y})");
        }
    }
}

#[test]
fn display_pass_writes_srgb_bytes() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let (w, h) = (4u32, 2u32);
    let vals = [0.0f32, 0.0031308, 0.214, 0.5, 1.0, 2.0, 0.05, 0.9];
    let data: Vec<f32> = vals.iter().flat_map(|&v| [v, v, v, 0.3]).collect();
    let src = k.upload_raw(ctx, w, h, &data);
    let bytes = display_bytes(ctx, k, &src, &[]);
    for (i, &v) in vals.iter().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        let px = &bytes[(y * 256 + x * 4) as usize..][..4];
        let want = (evita_core::color::linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8;
        assert!(px[0].abs_diff(want) <= 1, "{v}: {} vs {want}", px[0]);
        assert_eq!(px[3], 255, "opaque");
    }
}

/// "Show mask" tints in the layer's own colour, in proportion to the mask.
#[test]
fn display_overlay_uses_the_layer_colour() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let (w, h) = (4u32, 2u32);
    let src = k.upload_raw(ctx, w, h, &[0.0; 4 * 4 * 2]);
    let m: Vec<f32> = (0..8).map(|i| if i < 4 { 1.0 } else { 0.0 }).collect();
    let mask = k.upload_mask(ctx, w, h, &m);
    let color = [20u8, 200, 90];
    let ov = evita_gpu::Overlay {
        mask: &mask,
        strength: 1.0,
        color,
    };
    let bytes = display_bytes(ctx, k, &src, &[ov]);
    for x in 0..4usize {
        assert_eq!(&bytes[x * 4..x * 4 + 3], &color, "masked pixel {x}");
        assert_eq!(
            &bytes[256 + x * 4..256 + x * 4 + 3],
            &[0, 0, 0],
            "unmasked {x}"
        );
    }
}

/// Several masks tint in order: the later one covers the earlier one where
/// they overlap, and each keeps its colour elsewhere (#138).
#[test]
fn display_stacks_several_overlays_in_order() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let (w, h) = (4u32, 1u32);
    let src = k.upload_raw(ctx, w, h, &[0.0; 4 * 4]);
    // A covers pixels 0..3, B covers 1..4: overlap at 1 and 2.
    let a = k.upload_mask(ctx, w, h, &[1.0, 1.0, 1.0, 0.0]);
    let b = k.upload_mask(ctx, w, h, &[0.0, 1.0, 1.0, 1.0]);
    let (ca, cb) = ([255u8, 0, 0], [0u8, 0, 255]);
    let ov = |mask, color| evita_gpu::Overlay {
        mask,
        strength: 1.0,
        color,
    };
    let bytes = display_bytes(ctx, k, &src, &[ov(&a, ca), ov(&b, cb)]);
    let px = |x: usize| &bytes[x * 4..x * 4 + 3];
    assert_eq!(px(0), &ca);
    assert_eq!(px(1), &cb, "B is on top");
    assert_eq!(px(3), &cb);
    let bytes = display_bytes(ctx, k, &src, &[ov(&b, cb), ov(&a, ca)]);
    assert_eq!(&bytes[4..7], &ca, "order swapped: A on top");
    // Half strength: the lower colour shows through.
    let half = |mask, color| evita_gpu::Overlay {
        mask,
        strength: 0.5,
        color,
    };
    let bytes = display_bytes(ctx, k, &src, &[half(&a, ca), half(&b, cb)]);
    let p = &bytes[4..7];
    assert!(p[0] > 40 && p[2] > 100, "both show in the overlap: {p:?}");
}

fn display_bytes(
    ctx: &GpuContext,
    k: &Kernels,
    src: &evita_gpu::GpuImage,
    overlays: &[evita_gpu::Overlay<'_>],
) -> Vec<u8> {
    let (w, h) = (src.width(), src.height());
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    k.display_into(ctx, &mut enc, src, &view, overlays);
    let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256 * u64::from(h),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &read,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    ctx.queue.submit([enc.finish()]);
    read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    read.slice(..).get_mapped_range().unwrap().to_vec()
}

#[test]
fn mask_blend_matches_cpu() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let (a, b) = (pattern(31, 17), cpu::exposure(&pattern(31, 17), 1.3));
    let mask: Vec<f32> = (0..31 * 17).map(|i| (i % 5) as f32 / 4.0).collect();
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    let (ga, gb) = (k.upload(ctx, &a), k.upload(ctx, &b));
    let gm = k.upload_mask(ctx, 31, 17, &mask);
    let out = k.blend_into(ctx, &mut enc, &ga, &gb, &gm);
    let d = max_diff(
        &k.download(ctx, enc, &out).unwrap(),
        &cpu::mask_blend(&a, &b, &mask),
    );
    assert!(d <= 1e-6, "{d}");
}

/// #11: wrinkle softening on the GPU matches the CPU, with and without a mask,
/// including windows bigger than the image and a blur radius that rounds to 0.
#[test]
fn resident_soften_lines_matches_cpu() {
    let Some(g) = gpu() else { return };
    let (ctx, k) = &*g;
    let img = pattern(70, 48);
    let mask: Vec<f32> = (0..70 * 48)
        .map(|i| ((18.0 - ((i % 70) as f32 - 35.0).abs()) / 9.0).clamp(0.0, 1.0))
        .collect();
    for (width, keep) in [(6.0, 1.5), (1.0, 0.2), (30.0, 1.5), (90.0, 3.0)] {
        for mask in [None, Some(&mask[..])] {
            let lp = evita_gpu::LineParams {
                amount: 0.8,
                width,
                keep,
            };
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            let src = k.upload(ctx, &img);
            let gm = mask.map(|m| k.upload_mask(ctx, 70, 48, m));
            let out = k.soften_lines_into(ctx, &mut enc, &src, gm.as_ref(), lp);
            let got = k.download(ctx, enc, &out).unwrap();
            let want = cpu::soften_lines(&img, mask, lp);
            assert!(
                width == 1.0 || max_diff(&want, &img) > 0.01,
                "the effect did something"
            );
            let d = max_diff(&got, &want);
            assert!(d <= 5e-4, "width {width}, mask {}: {d}", mask.is_some());
        }
    }
}
