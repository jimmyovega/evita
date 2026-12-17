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
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ExtendedColorType, ImageEncoder, metadata::Orientation};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn session(kind: BackendKind) -> Option<Box<dyn Session>> {
    let manifest = Manifest::load(&root().join("models/manifest.toml")).unwrap();
    let store = ModelStore::new(manifest, root().join("models/cache"));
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
        found * 100 >= expected * 95,
        "recall {found}/{expected} below 95%"
    );
    assert!(extra <= 1, "{extra} false positives");
    if gpu.is_some() {
        eprintln!(
            "{}: worst box IoU {parity_worst_iou:.4}, worst keypoint {parity_worst_px:.2} px",
            gpu_kind.name()
        );
        assert!(parity_worst_iou >= 0.95 && parity_worst_px <= 2.0);
    }
}

/// Stored pixels for EXIF orientation `code`: the inverse of what the decoder applies.
fn stored_for(upright: &DynamicImage, code: u8) -> DynamicImage {
    let inverse = match code {
        6 => 8,
        8 => 6,
        c => c,
    };
    let mut img = upright.clone();
    img.apply_orientation(Orientation::from_exif(inverse).unwrap());
    img
}

fn jpeg_with_orientation(img: &DynamicImage, orientation: u8) -> Vec<u8> {
    let rgb = img.to_rgb8();
    let mut jpg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpg, 95)
        .write_image(&rgb, rgb.width(), rgb.height(), ExtendedColorType::Rgb8)
        .unwrap();
    let mut app1 = vec![0xFF, 0xE1, 0x00, 0x22];
    app1.extend_from_slice(b"Exif\0\0MM\0\x2A\0\0\0\x08\0\x01");
    app1.extend_from_slice(&[0x01, 0x12, 0x00, 0x03, 0, 0, 0, 1]);
    app1.extend_from_slice(&u16::from(orientation).to_be_bytes());
    app1.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    let mut out = jpg[..2].to_vec();
    out.extend_from_slice(&app1);
    out.extend_from_slice(&jpg[2..]);
    out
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
