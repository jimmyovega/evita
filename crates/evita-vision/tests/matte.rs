//! Person matte against the real model (#104). Needs `cargo xtask
//! fetch-models`; fixture tests also need `cargo xtask fetch-fixtures`. Each
//! test prints "skipped" and passes when its inputs are missing.

use evita_core::ImageF32;
use evita_core::mask::Frame;
use evita_ml::{BackendKind, Manifest, ModelStore, Session};
use evita_vision::{
    Analyzer, CancelToken, Entry, FaceDetector, FaceLandmarker, FaceLandmarks, ImageId,
    LANDMARKER_MODEL, MATTE_MODEL, Matte, MatteAnalyzer, Photo, RunCtx, YUNET_MODEL, matte_mask,
};
mod common;
use common::{jpeg_with_orientation, kinds, store_with_fp16, stored_for, tolerance as tol};
use std::collections::HashMap;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn store() -> ModelStore {
    let manifest = Manifest::load(&root().join("models/manifest.toml")).unwrap();
    ModelStore::new(manifest, root().join("models/cache"))
}

fn session(kind: BackendKind, model: &str) -> Option<Box<dyn Session>> {
    session_in(&store(), kind, model)
}

fn session_in(store: &ModelStore, kind: BackendKind, model: &str) -> Option<Box<dyn Session>> {
    let Ok(m) = store.load(model) else {
        eprintln!("skipped: {model} not available; run `cargo xtask fetch-models`");
        return None;
    };
    Some(kind.create().unwrap().load(&m).unwrap())
}

fn ctx(cancel: &CancelToken) -> RunCtx<'_> {
    RunCtx {
        tile: 1024,
        backend: "test",
        cancel,
    }
}

fn matte(s: &mut dyn Session, img: &ImageF32) -> Entry<Matte> {
    let id = ImageId::of_bytes(b"test");
    let cancel = CancelToken::default();
    MatteAnalyzer
        .analyze(
            s,
            &Photo {
                id: &id,
                image: img,
            },
            &ctx(&cancel),
        )
        .unwrap()
}

fn fixtures() -> Vec<(String, Vec<String>)> {
    let text = std::fs::read_to_string(root().join("tests/fixtures/fixtures.toml")).unwrap();
    let doc: toml::Value = toml::from_str(&text).unwrap();
    doc["fixture"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| {
            let tags = f["tags"]
                .as_array()
                .map(|t| {
                    t.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            (f["id"].as_str().unwrap().to_owned(), tags)
        })
        .collect()
}

fn decode(bytes: &[u8]) -> ImageF32 {
    evita_io::decode_bytes(bytes, &evita_io::DecodeLimits::default())
        .unwrap()
        .image
}

fn load(id: &str) -> Option<ImageF32> {
    let bytes = std::fs::read(
        root()
            .join("tests/fixtures/cache")
            .join(format!("{id}.jpg")),
    )
    .ok()?;
    Some(decode(&bytes))
}

/// Alpha at image pixel (x, y).
fn alpha_at(m: &Entry<Matte>, x: f32, y: f32) -> f32 {
    let (w, h) = (m.meta.width, m.meta.height);
    let frame = Frame {
        full_w: w,
        full_h: h,
        x0: (x.max(0.0) as u32).min(w - 1),
        y0: (y.max(0.0) as u32).min(h - 1),
        w: 1,
        h: 1,
    };
    matte_mask(m, frame)[0]
}

fn landmarks(
    det: &mut dyn Session,
    lm: &mut dyn Session,
    sha: &str,
    img: &ImageF32,
) -> FaceLandmarks {
    let id = ImageId::of_bytes(b"test");
    let cancel = CancelToken::default();
    let photo = Photo {
        id: &id,
        image: img,
    };
    let d = FaceDetector::default()
        .analyze(det, &photo, &ctx(&cancel))
        .unwrap()
        .meta;
    FaceLandmarker::new(sha, HashMap::from([(id.clone(), d)]))
        .analyze(lm, &photo, &ctx(&cancel))
        .unwrap()
        .meta
}

/// Every confident face (landmarker) is subject: alpha is high at points
/// inside the face. Every photo has some background.
#[test]
fn faces_are_subject_and_photos_have_background() {
    let (Some(mut m), Some(mut det), Some(mut lm)) = (
        session(BackendKind::Cpu, MATTE_MODEL),
        session(BackendKind::Cpu, YUNET_MODEL),
        session(BackendKind::Cpu, LANDMARKER_MODEL),
    ) else {
        return;
    };
    let sha = store().sha256_of(YUNET_MODEL).unwrap();
    let (mut faces, mut inside, mut photos, mut with_bg) = (0, 0, 0, 0);
    let mut low = Vec::new();
    for (id, _) in fixtures() {
        let Some(img) = load(&id) else {
            eprintln!("skipped: no fixtures");
            return;
        };
        photos += 1;
        let e = matte(m.as_mut(), &img);
        let l = landmarks(det.as_mut(), lm.as_mut(), &sha, &img);
        for mesh in l.confident(0.5) {
            faces += 1;
            // Points that stay inside the face's silhouette at any head turn
            // (a cheek or nose tip sits on the outline in profile): between
            // the brows, nose bridge, mid-forehead, upper lip (MediaPipe 168,
            // 197, 151, 13).
            let min = [168, 197, 151, 13]
                .iter()
                .map(|&i| alpha_at(&e, mesh.points[i][0], mesh.points[i][1]))
                .fold(1.0f32, f32::min);
            if min > 0.9 {
                inside += 1;
            } else {
                low.push(min);
            }
        }
        // Background: at least 5% of the photo below 0.1.
        let all = matte_mask(&e, Frame::whole(256, 256));
        let bg = all.iter().filter(|&&v| v < 0.1).count() as f32 / all.len() as f32;
        if bg > 0.05 {
            with_bg += 1;
        }
    }
    eprintln!("faces inside the subject: {inside}/{faces} (others' lowest alpha {low:?})");
    eprintln!("photos with background: {with_bg}/{photos}");
    assert!(faces >= 25, "{faces}");
    assert!(inside as f32 / faces as f32 >= 0.95);
    assert!(with_bg as f32 / photos as f32 >= 0.9);
}

/// IoU of two mattes (threshold 0.5) on a common 512² grid over the image.
fn iou(a: &Entry<Matte>, b: &Entry<Matte>) -> f32 {
    let f = Frame::whole(512, 512);
    let (x, y) = (matte_mask(a, f), matte_mask(b, f));
    let (mut i, mut u) = (0, 0);
    for (p, q) in x.iter().zip(&y) {
        i += usize::from(*p >= 0.5 && *q >= 0.5);
        u += usize::from(*p >= 0.5 || *q >= 0.5);
    }
    i as f32 / u.max(1) as f32
}

fn mean_abs(a: &Entry<Matte>, b: &Entry<Matte>) -> f32 {
    let f = Frame::whole(512, 512);
    let (x, y) = (matte_mask(a, f), matte_mask(b, f));
    x.iter().zip(&y).map(|(p, q)| (p - q).abs()).sum::<f32>() / x.len() as f32
}

#[test]
fn all_exif_orientations_give_the_same_matte() {
    let Some(mut m) = session(BackendKind::Cpu, MATTE_MODEL) else {
        return;
    };
    let path = root().join("tests/fixtures/cache/face-portrait-unsplash.jpg");
    let Ok(upright) = image::open(&path) else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let upright = upright.resize(1200, 1200, image::imageops::FilterType::Triangle);
    let base = matte(m.as_mut(), &decode(&jpeg_with_orientation(&upright, 1)));
    for code in 2..=8u8 {
        let img = decode(&jpeg_with_orientation(&stored_for(&upright, code), code));
        let e = matte(m.as_mut(), &img);
        let (v, d) = (iou(&base, &e), mean_abs(&base, &e));
        eprintln!("orientation {code}: IoU {v:.4}, mean |diff| {d:.4}");
        assert!(
            v > tol::matte::ORIENTATION_IOU && d < tol::matte::ORIENTATION_DIFF,
            "orientation {code}: {v:.4} / {d:.4}"
        );
    }
}

/// Golden mattes from public fixtures (committed: 64×64 grids of alpha in
/// 0..9, one character per cell). `EVITA_UPDATE_GOLDEN=1` rewrites them.
#[test]
fn matches_golden_mattes() {
    let Some(mut m) = session(BackendKind::Cpu, MATTE_MODEL) else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    for id in [
        "face-portrait-unsplash",
        "bride-leans-into-husband-unsplash",
        "man-in-front-of-brick-wall-unsplash",
    ] {
        let Some(img) = load(id) else {
            eprintln!("skipped: no fixtures");
            return;
        };
        let grid: Vec<f32> = matte_mask(&matte(m.as_mut(), &img), Frame::whole(64, 64));
        let file = dir.join(format!("matte-{id}.txt"));
        if std::env::var_os("EVITA_UPDATE_GOLDEN").is_some() {
            let text: String = grid
                .chunks(64)
                .map(|row| {
                    let mut s: String = row
                        .iter()
                        .map(|v| char::from(b'0' + (v * 9.0).round() as u8))
                        .collect();
                    s.push('\n');
                    s
                })
                .collect();
            std::fs::write(&file, text).unwrap();
            continue;
        }
        let want: Vec<f32> = std::fs::read_to_string(&file)
            .unwrap()
            .bytes()
            .filter(u8::is_ascii_digit)
            .map(|c| f32::from(c - b'0') / 9.0)
            .collect();
        assert_eq!(want.len(), grid.len(), "{id}");
        let d = want
            .iter()
            .zip(&grid)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / grid.len() as f32;
        let (mut i, mut u) = (0, 0);
        for (a, b) in want.iter().zip(&grid) {
            i += usize::from(*a >= 0.5 && *b >= 0.5);
            u += usize::from(*a >= 0.5 || *b >= 0.5);
        }
        let v = i as f32 / u.max(1) as f32;
        eprintln!("{id}: IoU vs golden {v:.4}, mean |diff| {d:.4}");
        assert!(
            v > tol::matte::GOLDEN_IOU && d < tol::matte::GOLDEN_DIFF,
            "{id}: {v:.4} / {d:.4}"
        );
    }
}

/// `EVITA_BACKEND=directml` (or webgpu): GPU mattes match the CPU.
#[test]
fn gpu_matches_cpu() {
    let kind = BackendKind::from_env().unwrap();
    if kind == BackendKind::Cpu {
        eprintln!("skipped: set EVITA_BACKEND to a GPU backend");
        return;
    }
    let (Some(mut c), Some(mut g)) = (
        session(BackendKind::Cpu, MATTE_MODEL),
        session(kind, MATTE_MODEL),
    ) else {
        return;
    };
    let (mut worst_iou, mut worst_diff) = (1.0f32, 0.0f32);
    for (id, _) in fixtures() {
        let Some(img) = load(&id) else { continue };
        let (a, b) = (matte(c.as_mut(), &img), matte(g.as_mut(), &img));
        let (v, d) = (iou(&a, &b), mean_abs(&a, &b));
        if v <= tol::matte::GPU_IOU || d >= tol::matte::GPU_DIFF {
            // Public fixtures only: their ids are safe to print.
            eprintln!(
                "{id} ({}x{}): IoU vs CPU {v:.5}, mean |diff| {d:.5}",
                img.width(),
                img.height()
            );
        }
        worst_iou = worst_iou.min(v);
        worst_diff = worst_diff.max(d);
    }
    eprintln!(
        "{}: worst IoU vs CPU {worst_iou:.5}, worst mean |diff| {worst_diff:.5}",
        kind.name()
    );
    let matches = worst_iou > tol::matte::GPU_IOU && worst_diff < tol::matte::GPU_DIFF;
    if kind == BackendKind::WebGpu {
        // ONNX Runtime's WebGPU EP gets MODNet's 99-channel 3x3 Conv wrong
        // (runner.rs GPU_WRONG), so the runner keeps MODNet on the CPU there.
        // Once an ONNX Runtime update fixes it, drop that entry and this branch.
        assert!(
            !matches,
            "WebGPU now matches the CPU: remove the webgpu/MODNet entry from GPU_WRONG in runner.rs"
        );
        eprintln!("webgpu: known wrong, so the runner uses the CPU for MODNet");
        return;
    }
    assert!(matches);
}

/// #39: the local fp16 copy against fp32, on the CPU and EVITA_BACKEND.
#[test]
#[ignore = "measurement over the fixtures: run in release with --ignored"]
fn fp16_matches_fp32() {
    let Some(half) = store_with_fp16(MATTE_MODEL, &[]) else {
        return;
    };
    for kind in kinds() {
        // fp32 is already wrong there (GPU_WRONG in runner.rs), so fp16 vs
        // fp32 compares two wrong mattes (Vega 10, 2026-12-21: IoU 0.964).
        if kind == BackendKind::WebGpu {
            eprintln!("fp16 on webgpu: not measured; MODNet runs on the CPU there");
            continue;
        }
        let (Some(mut a), Some(mut b)) = (
            session(kind, MATTE_MODEL),
            session_in(&half.store, kind, MATTE_MODEL),
        ) else {
            return;
        };
        let (mut worst_iou, mut worst_diff) = (1.0f32, 0.0f32);
        for (id, _) in fixtures() {
            let Some(img) = load(&id) else { continue };
            let (x, y) = (matte(a.as_mut(), &img), matte(b.as_mut(), &img));
            worst_iou = worst_iou.min(iou(&x, &y));
            worst_diff = worst_diff.max(mean_abs(&x, &y));
        }
        eprintln!(
            "fp16 on {}: worst IoU vs fp32 {worst_iou:.5}, worst mean |diff| {worst_diff:.5}",
            kind.name()
        );
        let ok = worst_iou > tol::matte::FP16_IOU && worst_diff < tol::matte::FP16_DIFF;
        tol::fp16_verdict(tol::matte::FP16, kind.name(), ok);
    }
}

#[test]
fn model_contract() {
    let Some(s) = session(BackendKind::Cpu, MATTE_MODEL) else {
        return;
    };
    // #38: the upstream export still has the layout we feed and decode.
    assert_eq!(s.inputs().len(), 1);
    assert_eq!(s.inputs()[0].name, "input");
    assert_eq!(s.inputs()[0].shape, [None, Some(3), None, None]);
    assert_eq!(s.outputs().len(), 1);
    assert_eq!(s.outputs()[0].shape, [None, Some(1), None, None]);
}

/// Edge inputs: tiny, extreme aspect ratios, flat grey. No panic, values in
/// range, plane at the refined size.
#[test]
fn edge_inputs() {
    let Some(mut m) = session(BackendKind::Cpu, MATTE_MODEL) else {
        return;
    };
    for (w, h) in [(1, 1), (64, 64), (4000, 30), (30, 4000), (777, 333)] {
        let mut img = ImageF32::new(w, h).unwrap();
        for px in img.pixels_mut().as_chunks_mut::<4>().0 {
            *px = [0.3, 0.3, 0.3, 1.0];
        }
        let e = matte(m.as_mut(), &img);
        // Refined against the photo (#131), at most 2048 on the long side.
        let (mw, mh) = evita_vision::refine::refined_size(w, h);
        assert_eq!(
            (e.planes[0].width(), e.planes[0].height()),
            (mw, mh),
            "{w}x{h}"
        );
        assert_eq!((e.meta.width, e.meta.height), (w, h));
    }
}

/// Results come back from the cache unchanged.
#[test]
fn mattes_go_through_the_analysis_cache() {
    use evita_vision::{AnalysisCache, Runner, Source};
    let s = store();
    if s.load(MATTE_MODEL).is_err() {
        eprintln!("skipped: models not available");
        return;
    }
    let Some(img) = load("face-portrait-unsplash") else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let dir = std::env::temp_dir().join(format!("evita-matte-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache = AnalysisCache::open(&dir).unwrap();
    let runner = Runner::new(None, BackendKind::Cpu.create().unwrap());
    let id = ImageId::of_bytes(b"matte-cache");
    let photos = [Photo {
        id: &id,
        image: &img,
    }];
    let cancel = CancelToken::default();
    let a = runner.run_batch(&MatteAnalyzer, &s, Some(&cache), &photos, &cancel);
    let b = runner.run_batch(&MatteAnalyzer, &s, Some(&cache), &photos, &cancel);
    let (a, b) = (
        a.results[0].as_ref().unwrap(),
        b.results[0].as_ref().unwrap(),
    );
    assert!(matches!(a.source, Source::Computed { .. }));
    assert_eq!(b.source, Source::Cache);
    assert_eq!(a.entry, b.entry);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Writes the photo darkened outside the matte, for looking at by eye.
/// Public fixtures only.
#[test]
#[ignore = "debug helper: MATTE_OUT=<png> FIXTURE=<id>"]
fn dump_matte() {
    let (Some(out), Some(id)) = (std::env::var_os("MATTE_OUT"), std::env::var("FIXTURE").ok())
    else {
        return;
    };
    let mut m = session(BackendKind::Cpu, MATTE_MODEL).unwrap();
    let img = load(&id).unwrap();
    let e = matte(m.as_mut(), &img);
    let (w, h) = (img.width(), img.height());
    let a = matte_mask(&e, Frame::whole(w, h));
    let mut rgb = image::RgbImage::new(w, h);
    for (i, px) in img.pixels().as_chunks::<4>().0.iter().enumerate() {
        let k = 0.15 + 0.85 * a[i];
        let c =
            [px[0], px[1], px[2]].map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * k * 255.0) as u8);
        // Background tinted blue so thin hair against it is visible.
        let c = [c[0], c[1], c[2].saturating_add(((1.0 - a[i]) * 90.0) as u8)];
        rgb.put_pixel(i as u32 % w, i as u32 / w, image::Rgb(c));
    }
    image::DynamicImage::ImageRgb8(rgb)
        .resize(1200, 1200, image::imageops::FilterType::Triangle)
        .save(out)
        .unwrap();
}

/// A 24 MP photo end to end (downscale, warp, model, decode, refine) on
/// `EVITA_BACKEND`. Run in release: prints the time per photo.
#[test]
#[ignore = "timing: cargo test --release -p evita-vision --test matte -- --ignored twenty_four"]
fn twenty_four_megapixels() {
    let kind = BackendKind::from_env().unwrap();
    let Some(mut s) = session(kind, MATTE_MODEL) else {
        return;
    };
    let (w, h) = (6000, 4000);
    let mut img = ImageF32::new(w, h).unwrap();
    for (i, px) in img
        .pixels_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (x, y) = (
            (i as u32 % w) as f32 / w as f32,
            (i as u32 / w) as f32 / h as f32,
        );
        *px = [x, y, 0.5, 1.0];
    }
    matte(s.as_mut(), &img); // warm-up
    let t = std::time::Instant::now();
    let runs = 5;
    for _ in 0..runs {
        let e = matte(s.as_mut(), &img);
        assert_eq!((e.planes[0].width(), e.planes[0].height()), (2048, 1365));
    }
    let total = t.elapsed().as_secs_f64() * 1000.0 / f64::from(runs);
    // The refinement on its own (CPU, #131).
    let coarse = evita_vision::mask::MaskPlane::new(768, 512, vec![128; 768 * 512]).unwrap();
    let t = std::time::Instant::now();
    for _ in 0..runs {
        evita_vision::refine::refine(&img, &coarse);
    }
    let refine = t.elapsed().as_secs_f64() * 1000.0 / f64::from(runs);
    eprintln!(
        "{}: 24 MP matte {total:.0} ms per photo, of which refinement {refine:.0} ms",
        kind.name(),
    );
}

/// #131: in a group MODNet can miss people at the edges. Three public
/// single-person portraits side by side make a group with people at both
/// edges; each person's matte area in the group is compared with their own
/// matte alone. The whole-photo matte is printed as the baseline; with a run
/// per person ([`PeopleMatte`]) every person keeps at least 90 %.
#[test]
fn every_person_in_a_group_keeps_their_matte() {
    use evita_vision::PeopleMatte;
    let (Some(mut m), Some(mut d)) = (
        session(BackendKind::Cpu, MATTE_MODEL),
        session(BackendKind::Cpu, YUNET_MODEL),
    ) else {
        return;
    };
    let (tw, th) = (600u32, 900u32);
    let ids = [
        "sitting-and-smiling-unsplash",
        "man-in-front-of-brick-wall-unsplash",
        "helsinki-woman-in-hat-unsplash",
    ];
    let mut tiles = Vec::new();
    for id in ids {
        let Ok(i) = image::open(root().join(format!("tests/fixtures/cache/{id}.jpg"))) else {
            eprintln!("skipped: no fixtures");
            return;
        };
        tiles.push(
            i.resize_to_fill(tw, th, image::imageops::FilterType::Triangle)
                .to_rgb8(),
        );
    }
    let mut group = image::RgbImage::new(tw * 3, th);
    for (k, t) in tiles.iter().enumerate() {
        image::imageops::replace(&mut group, t, i64::from(tw) * k as i64, 0);
    }
    let decode = |img: &image::RgbImage| {
        let mut bytes = Vec::new();
        img.write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .unwrap();
        evita_io::decode_bytes(&bytes, &evita_io::DecodeLimits::default())
            .unwrap()
            .image
    };
    let img = decode(&group);
    let id = ImageId::of_bytes(b"group");
    let cancel = CancelToken::default();
    let photo = Photo {
        id: &id,
        image: &img,
    };
    let faces = FaceDetector::default()
        .analyze(d.as_mut(), &photo, &ctx(&cancel))
        .unwrap()
        .meta;
    assert!(faces.faces.len() >= 3, "{} faces", faces.faces.len());
    let sha = store().sha256_of(YUNET_MODEL).unwrap();
    let people = PeopleMatte::new(&sha, HashMap::from([(id.clone(), faces)]))
        .analyze(m.as_mut(), &photo, &ctx(&cancel))
        .unwrap();
    let whole = matte(m.as_mut(), &img);
    let (gw, gh) = (tw * 3, th);
    let area = |e: &Entry<Matte>, k: u32| -> f32 {
        let a = matte_mask(e, Frame::whole(gw, gh));
        (0..gh)
            .flat_map(|y| (k * tw..(k + 1) * tw).map(move |x| (y * gw + x) as usize))
            .map(|i| a[i])
            .sum()
    };
    let mut worst = f32::MAX;
    for (k, t) in tiles.iter().enumerate() {
        let alone = matte(m.as_mut(), &decode(t));
        let reference: f32 = matte_mask(&alone, Frame::whole(tw, th)).iter().sum();
        let (before, after) = (
            area(&whole, k as u32) / reference,
            area(&people, k as u32) / reference,
        );
        eprintln!(
            "person {k}: matte area vs alone: whole photo {:.0} %, per person {:.0} %",
            before * 100.0,
            after * 100.0
        );
        worst = worst.min(after);
    }
    assert!(worst >= 0.9, "a person kept only {:.0} %", worst * 100.0);

    // A single portrait keeps exactly the whole-photo matte.
    let one = decode(&tiles[1]);
    let photo = Photo {
        id: &id,
        image: &one,
    };
    let faces = FaceDetector::default()
        .analyze(d.as_mut(), &photo, &ctx(&cancel))
        .unwrap()
        .meta;
    let single = PeopleMatte::new(&sha, HashMap::from([(id.clone(), faces)]))
        .analyze(m.as_mut(), &photo, &ctx(&cancel))
        .unwrap();
    assert_eq!(single.planes, matte(m.as_mut(), &one).planes);
}
