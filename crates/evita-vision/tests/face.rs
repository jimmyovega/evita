//! YuNet face detection against the real model (#101).
//!
//! Needs `cargo xtask fetch-models`; the fixture tests also need
//! `cargo xtask fetch-fixtures`. Each test prints "skipped" and passes when its
//! inputs are missing (CI fetches models but not fixtures).
//! Set `EVITA_BACKEND=directml` (or `webgpu`) to also check GPU parity with the CPU.

use evita_core::ImageF32;
use evita_ml::{BackendKind, Manifest, ModelStore, Session};
use evita_vision::{
    Analyzer, CancelToken, FaceDetections, FaceDetector, ImageId, Photo, Point, RunCtx, YUNET_MODEL,
};
mod common;
use common::{jpeg_with_orientation, kinds, store_with_fp16, stored_for, tolerance as tol};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn session(kind: BackendKind) -> Option<Box<dyn Session>> {
    let manifest = Manifest::load(&root().join("models/manifest.toml")).unwrap();
    session_in(
        &ModelStore::new(manifest, root().join("models/cache")),
        kind,
    )
}

fn session_in(store: &ModelStore, kind: BackendKind) -> Option<Box<dyn Session>> {
    let model = match store.load(YUNET_MODEL) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("skipped: {YUNET_MODEL} not available ({e}); run `cargo xtask fetch-models`");
            return None;
        }
    };
    Some(kind.create().unwrap().load(&model).unwrap())
}

fn detect(session: &mut dyn Session, img: &ImageF32) -> FaceDetections {
    let id = ImageId::of_bytes(b"test");
    let cancel = CancelToken::default();
    let ctx = RunCtx {
        tile: 640,
        backend: "test",
        cancel: &cancel,
    };
    FaceDetector::default()
        .analyze(
            session,
            &Photo {
                id: &id,
                image: img,
            },
            &ctx,
        )
        .unwrap()
        .meta
}

/// (id, expected face count) from the fixture tags.
fn fixtures() -> Vec<(String, usize, Vec<String>)> {
    let text = std::fs::read_to_string(root().join("tests/fixtures/fixtures.toml")).unwrap();
    let doc: toml::Value = toml::from_str(&text).unwrap();
    doc["fixture"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| {
            let tags: Vec<String> = f["tags"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_str().unwrap().to_owned())
                .collect();
            let n = if tags.iter().any(|t| t == "no-face") {
                0
            } else if tags.iter().any(|t| t == "two-faces") {
                2
            } else {
                1
            };
            (f["id"].as_str().unwrap().to_owned(), n, tags)
        })
        .collect()
}

fn fixture_path(id: &str) -> PathBuf {
    root()
        .join("tests/fixtures/cache")
        .join(format!("{id}.jpg"))
}

fn decode(bytes: &[u8]) -> ImageF32 {
    evita_io::decode_bytes(bytes, &evita_io::DecodeLimits::default())
        .unwrap()
        .image
}

#[test]
fn public_portraits_recall() {
    let Some(mut cpu) = session(BackendKind::Cpu) else {
        return;
    };
    let gpu_kind = BackendKind::from_env().unwrap();
    let mut gpu = (gpu_kind != BackendKind::Cpu)
        .then(|| session(gpu_kind))
        .flatten();
    let (mut expected, mut found, mut extra, mut photos) = (0, 0, 0, 0);
    let mut parity_worst_iou = 1.0f32;
    let mut parity_worst_px = 0.0f32;
    for (id, n, tags) in fixtures() {
        let path = fixture_path(&id);
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        photos += 1;
        let img = decode(&bytes);
        let det = detect(cpu.as_mut(), &img);
        let got = det.faces.len();
        // Profiles are outside YuNet's training; count them but don't require them.
        let required = if tags.iter().any(|t| t == "profile") {
            0
        } else {
            n
        };
        expected += required;
        found += got.min(required);
        extra += got.saturating_sub(n);
        eprintln!(
            "{id}: expected {n}, found {got}, faces {:?}",
            det.faces
                .iter()
                .map(|f| (f.score, f.rect.x as i32, f.rect.y as i32, f.rect.w as i32))
                .collect::<Vec<_>>()
        );
        for f in &det.faces {
            assert!(f.rect.x >= 0.0 && f.rect.y >= 0.0);
            assert!(f.rect.x + f.rect.w <= img.width() as f32 + 0.01);
            assert!(f.rect.y + f.rect.h <= img.height() as f32 + 0.01);
        }
        if let Some(g) = gpu.as_mut() {
            let gd = detect(g.as_mut(), &img);
            assert_eq!(
                gd.faces.len(),
                got,
                "{id}: GPU found a different face count"
            );
            for (a, b) in det.faces.iter().zip(&gd.faces) {
                parity_worst_iou = parity_worst_iou.min(a.rect.iou(&b.rect));
                for (p, q) in a.keypoints.iter().zip(&b.keypoints) {
                    parity_worst_px = parity_worst_px.max(p.dist(*q));
                }
            }
        }
    }
    if photos == 0 {
        eprintln!("skipped: no fixtures; run `cargo xtask fetch-fixtures`");
        return;
    }
    eprintln!("recall {found}/{expected} on {photos} photos, {extra} extra faces");
    assert!(
        found as f32 >= expected as f32 * tol::face::RECALL,
        "recall {found}/{expected} below {}",
        tol::face::RECALL
    );
    assert!(extra <= tol::face::MAX_EXTRA, "{extra} false positives");
    if gpu.is_some() {
        eprintln!(
            "{}: worst box IoU {parity_worst_iou:.4}, worst keypoint {parity_worst_px:.2} px",
            gpu_kind.name()
        );
        assert!(
            parity_worst_iou >= tol::face::GPU_BOX_IOU
                && parity_worst_px <= tol::face::GPU_KEYPOINT_PX
        );
    }
}

#[test]
fn all_exif_orientations_land_in_upright_pixels() {
    let Some(mut s) = session(BackendKind::Cpu) else {
        return;
    };
    let path = fixture_path("brunette-woman-portrait-unsplash");
    let Ok(upright) = image::open(&path) else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let upright = upright.resize(1200, 1200, image::imageops::FilterType::Triangle);
    let base = detect(s.as_mut(), &decode(&jpeg_with_orientation(&upright, 1)));
    assert_eq!(base.faces.len(), 1);
    for code in 2..=8u8 {
        let bytes = jpeg_with_orientation(&stored_for(&upright, code), code);
        let det = detect(s.as_mut(), &decode(&bytes));
        assert_eq!((det.width, det.height), (base.width, base.height), "{code}");
        assert_eq!(det.faces.len(), 1, "orientation {code}");
        let worst = det.faces[0]
            .keypoints
            .iter()
            .zip(&base.faces[0].keypoints)
            .map(|(a, b)| a.dist(*b))
            .fold(0.0f32, f32::max);
        // Mirrored inputs give a mirrored face to the model; allow its jitter.
        assert!(
            worst <= 2.0,
            "orientation {code}: keypoints off by {worst:.2} px"
        );
        assert!(
            det.faces[0].rect.iou(&base.faces[0].rect) > 0.95,
            "orientation {code}"
        );
    }
}

fn grey(w: u32, h: u32) -> ImageF32 {
    let mut img = ImageF32::new(w, h).unwrap();
    for px in img.pixels_mut().as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[0.2, 0.2, 0.2, 1.0]);
    }
    img
}

#[test]
fn edge_inputs() {
    let Some(mut s) = session(BackendKind::Cpu) else {
        return;
    };
    // Contract (#38): the pinned file still has the input and heads we decode.
    assert_eq!(s.inputs().len(), 1);
    assert_eq!(
        s.inputs()[0].shape,
        [Some(1), Some(3), Some(640), Some(640)]
    );
    assert_eq!(s.outputs().len(), 12);
    // No face, tiny, extreme aspect ratios: no panic, no faces, coordinates sane.
    for (w, h) in [(640, 480), (64, 64), (1, 1), (4000, 3), (3, 4000)] {
        let d = detect(s.as_mut(), &grey(w, h));
        assert!(d.faces.is_empty(), "{w}x{h}");
        assert_eq!((d.width, d.height), (w, h));
    }
    let Ok(bytes) = std::fs::read(fixture_path("brunette-woman-portrait-unsplash")) else {
        return;
    };
    let img = decode(&bytes);
    // 64 px wide version of a headshot still finds the face.
    let tiny = evita_vision::box_downscale(&img, img.width() / 64);
    assert_eq!(detect(s.as_mut(), &tiny).faces.len(), 1);
    // Monochrome copy.
    let mut mono = img.clone();
    for px in mono.pixels_mut().as_chunks_mut::<4>().0 {
        let y = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
        px[..3].copy_from_slice(&[y; 3]);
    }
    assert_eq!(detect(s.as_mut(), &mono).faces.len(), 1);
    // 3×3 tiled mosaic (~9 faces) and a 50 MP upscale (the prefilter path).
    let small = evita_vision::box_downscale(&img, 4);
    let (sw, sh) = (small.width(), small.height());
    let mut grid = ImageF32::new(sw * 3, sh * 3).unwrap();
    for gy in 0..3 {
        for gx in 0..3 {
            for y in 0..sh {
                for x in 0..sw {
                    grid.set(gx * sw + x, gy * sh + y, small.get(x, y));
                }
            }
        }
    }
    let n = detect(s.as_mut(), &grid).faces.len();
    assert!(n >= 8, "mosaic: {n} of 9 faces");
}

/// 50 MP input through the prefilter path (~800 MB as f32; run in release:
/// `cargo test --release -p evita-vision --test face -- --ignored`).
#[test]
#[ignore = "800 MB image; run explicitly in release"]
fn fifty_megapixels() {
    let Some(mut s) = session(BackendKind::Cpu) else {
        return;
    };
    let Ok(bytes) = std::fs::read(fixture_path("brunette-woman-portrait-unsplash")) else {
        return;
    };
    let img = decode(&bytes);
    let big = nearest_upscale(&img, 8660, 5773);
    let d = detect(s.as_mut(), &big);
    assert_eq!(d.faces.len(), 1);
    let small_det = detect(s.as_mut(), &img);
    let sx = big.width() as f32 / img.width() as f32;
    let p = small_det.faces[0].keypoints[2];
    let q: Point = d.faces[0].keypoints[2];
    assert!(
        (q.x / sx - p.x).abs() < 4.0 && (q.y / sx - p.y).abs() < 4.0,
        "50 MP nose {q:?} vs {p:?}"
    );
}

fn nearest_upscale(img: &ImageF32, w: u32, h: u32) -> ImageF32 {
    let mut out = ImageF32::new(w, h).unwrap();
    let (iw, ih) = (img.width(), img.height());
    for y in 0..h {
        let sy = (u64::from(y) * u64::from(ih) / u64::from(h)) as u32;
        for x in 0..w {
            let sx = (u64::from(x) * u64::from(iw) / u64::from(w)) as u32;
            out.set(x, y, img.get(sx, sy));
        }
    }
    out
}

#[test]
fn results_go_through_the_analysis_cache() {
    use evita_vision::{AnalysisCache, Runner, Source};
    let manifest = Manifest::load(&root().join("models/manifest.toml")).unwrap();
    let store = ModelStore::new(manifest, root().join("models/cache"));
    if store.load(YUNET_MODEL).is_err() {
        eprintln!("skipped: {YUNET_MODEL} not available");
        return;
    }
    let dir = std::env::temp_dir().join(format!("evita-face-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache = AnalysisCache::open(&dir).unwrap();
    let runner = Runner::new(None, BackendKind::Cpu.create().unwrap());
    let img = grey(320, 240);
    let id = ImageId::of_bytes(b"grey-320x240");
    let photos = [Photo {
        id: &id,
        image: &img,
    }];
    let cancel = CancelToken::default();
    let first = runner.run_batch(
        &FaceDetector::default(),
        &store,
        Some(&cache),
        &photos,
        &cancel,
    );
    let second = runner.run_batch(
        &FaceDetector::default(),
        &store,
        Some(&cache),
        &photos,
        &cancel,
    );
    let (a, b) = (
        first.results[0].as_ref().unwrap(),
        second.results[0].as_ref().unwrap(),
    );
    assert!(matches!(a.source, Source::Computed { .. }));
    assert_eq!(b.source, Source::Cache);
    assert_eq!(a.entry, b.entry);
    assert!(
        second.loads.is_empty(),
        "a cache hit must not load the model"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Worst box IoU and keypoint distance between two detections of one photo
/// (`None` if the face counts differ).
fn compare(a: &FaceDetections, b: &FaceDetections) -> Option<(f32, f32)> {
    (a.faces.len() == b.faces.len()).then(|| {
        let (mut iou, mut px) = (1.0f32, 0.0f32);
        for (x, y) in a.faces.iter().zip(&b.faces) {
            iou = iou.min(x.rect.iou(&y.rect));
            for (p, q) in x.keypoints.iter().zip(&y.keypoints) {
                px = px.max(p.dist(*q));
            }
        }
        (iou, px)
    })
}

/// #38: golden detections from public fixtures (committed, coordinates
/// rounded to 0.1 px, scores to 0.01). `EVITA_UPDATE_GOLDEN=1` rewrites them.
#[test]
fn matches_golden_detections() {
    let Some(mut s) = session(BackendKind::Cpu) else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    for id in [
        "face-portrait-unsplash",
        "bride-leans-into-husband-unsplash",
        "woman-knitwear-car-unsplash",
    ] {
        let Ok(bytes) = std::fs::read(fixture_path(id)) else {
            eprintln!("skipped: no fixtures");
            return;
        };
        let d = detect(s.as_mut(), &decode(&bytes));
        let file = dir.join(format!("face-{id}.json"));
        if std::env::var_os("EVITA_UPDATE_GOLDEN").is_some() {
            let r = |v: f32, k: f32| (v * k).round() / k;
            let mut g = d.clone();
            for f in &mut g.faces {
                f.rect.x = r(f.rect.x, 10.0);
                f.rect.y = r(f.rect.y, 10.0);
                f.rect.w = r(f.rect.w, 10.0);
                f.rect.h = r(f.rect.h, 10.0);
                f.score = r(f.score, 100.0);
                for k in &mut f.keypoints {
                    k.x = r(k.x, 10.0);
                    k.y = r(k.y, 10.0);
                }
            }
            std::fs::write(&file, serde_json::to_string(&g).unwrap()).unwrap();
            continue;
        }
        let g: FaceDetections =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!((g.width, g.height), (d.width, d.height), "{id}");
        let (iou, px) = compare(&g, &d).unwrap_or_else(|| panic!("{id}: face count"));
        eprintln!("{id}: vs golden box IoU {iou:.4}, keypoint {px:.2} px");
        assert!(
            iou >= tol::face::GOLDEN_BOX_IOU && px <= tol::face::GOLDEN_KEYPOINT_PX,
            "{id}"
        );
    }
}

/// #39: YuNet's local fp16 copy against fp32, on the CPU and EVITA_BACKEND.
#[test]
#[ignore = "measurement over the fixtures: run in release with --ignored"]
fn fp16_matches_fp32() {
    let Some(half) = store_with_fp16(YUNET_MODEL, &[]) else {
        return;
    };
    for kind in kinds() {
        let (Some(mut a), Some(mut b)) = (session(kind), session_in(&half.store, kind)) else {
            return;
        };
        let (mut iou, mut px, mut differ, mut n) = (1.0f32, 0.0f32, 0, 0);
        for (id, _, _) in fixtures() {
            let Ok(bytes) = std::fs::read(fixture_path(&id)) else {
                continue;
            };
            let img = decode(&bytes);
            n += 1;
            match compare(&detect(a.as_mut(), &img), &detect(b.as_mut(), &img)) {
                Some((i, p)) => {
                    iou = iou.min(i);
                    px = px.max(p);
                }
                None => differ += 1,
            }
        }
        eprintln!(
            "fp16 on {}: {differ} of {n} photos with a different face count; \
             worst box IoU {iou:.4}, keypoint {px:.2} px",
            kind.name()
        );
        let ok = differ == 0 && iou >= tol::face::FP16_BOX_IOU && px <= tol::face::FP16_KEYPOINT_PX;
        tol::fp16_verdict(tol::face::FP16, kind.name(), ok);
    }
}
