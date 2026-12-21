//! Whole-body pose against the real models (#105). Needs `cargo xtask
//! fetch-models`; fixture tests also need `cargo xtask fetch-fixtures`. Each
//! test prints "skipped" and passes when its inputs are missing.

use evita_core::ImageF32;
use evita_ml::{BackendKind, Manifest, ModelStore, Session};
use evita_vision::{
    Analyzer, CancelToken, Entry, FaceDetections, FaceDetector, ImageId, MATTE_MODEL,
    MatteAnalyzer, POSE_MODEL, POSE_POINTS, Photo, PoseEstimator, Poses, RunCtx, YUNET_MODEL,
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

struct Sessions {
    det: Box<dyn Session>,
    matte: Box<dyn Session>,
    pose: Box<dyn Session>,
    det_sha: String,
    matte_sha: String,
}

fn sessions(kind: BackendKind) -> Option<Sessions> {
    sessions_in(&store(), kind)
}

fn sessions_in(s: &ModelStore, kind: BackendKind) -> Option<Sessions> {
    let (Ok(d), Ok(m), Ok(p)) = (s.load(YUNET_MODEL), s.load(MATTE_MODEL), s.load(POSE_MODEL))
    else {
        eprintln!("skipped: models not available; run `cargo xtask fetch-models`");
        return None;
    };
    let b = kind.create().unwrap();
    // As the runner does (GPU_WRONG in runner.rs): MODNet on WebGPU gives
    // wrong mattes, so it runs on the CPU there; the person boxes come from it.
    let matte = if kind == BackendKind::WebGpu {
        BackendKind::Cpu.create().unwrap()
    } else {
        kind.create().unwrap()
    };
    Some(Sessions {
        det: b.load(&d).unwrap(),
        matte: matte.load(&m).unwrap(),
        pose: b.load(&p).unwrap(),
        det_sha: s.sha256_of(YUNET_MODEL).unwrap(),
        matte_sha: s.sha256_of(MATTE_MODEL).unwrap(),
    })
}

fn ctx(cancel: &CancelToken, tile: u32) -> RunCtx<'_> {
    RunCtx {
        tile,
        backend: "test",
        cancel,
    }
}

fn analyse(s: &mut Sessions, img: &ImageF32) -> (FaceDetections, Entry<Poses>) {
    let id = ImageId::of_bytes(b"test");
    let cancel = CancelToken::default();
    let photo = Photo {
        id: &id,
        image: img,
    };
    let d = FaceDetector::default()
        .analyze(s.det.as_mut(), &photo, &ctx(&cancel, 640))
        .unwrap()
        .meta;
    let m = MatteAnalyzer
        .analyze(s.matte.as_mut(), &photo, &ctx(&cancel, 1024))
        .unwrap();
    let p = PoseEstimator::new(
        &s.matte_sha,
        &s.det_sha,
        HashMap::from([(id.clone(), (m, d.clone()))]),
    )
    .analyze(s.pose.as_mut(), &photo, &ctx(&cancel, 384))
    .unwrap();
    (d, p)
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

fn dist(p: [f32; 3], x: f32, y: f32) -> f32 {
    ((p[0] - x).powi(2) + (p[1] - y).powi(2)).sqrt()
}

/// For each confident face, some person's pose puts its nose and eyes where
/// YuNet's keypoints are (within a quarter of the face width), and every
/// photo with a person has at least one pose.
#[test]
fn pose_agrees_with_the_face_detector() {
    let Some(mut s) = sessions(BackendKind::Cpu) else {
        return;
    };
    let (mut faces, mut agree, mut photos, mut with_pose) = (0, 0, 0, 0);
    for (id, tags) in fixtures() {
        let Some(img) = load(&id) else {
            eprintln!("skipped: no fixtures");
            return;
        };
        let (d, p) = analyse(&mut s, &img);
        photos += 1;
        if !p.meta.people.is_empty() {
            with_pose += 1;
        }
        if tags.iter().any(|t| t == "profile") {
            continue;
        }
        for f in d.faces.iter().filter(|f| f.score >= 0.8) {
            faces += 1;
            let tol = f.rect.w * 0.25;
            // YuNet: 0 right eye (image left), 1 left eye, 2 nose.
            // COCO: 0 nose, 1 left eye, 2 right eye.
            let [re, le, nose, ..] = f.keypoints;
            let ok = p.meta.people.iter().any(|person| {
                let q = &person.points;
                dist(q[0], nose.x, nose.y) < tol
                    && dist(q[1], le.x, le.y) < tol
                    && dist(q[2], re.x, re.y) < tol
            });
            if ok {
                agree += 1;
            } else {
                eprintln!("{id}: no pose matches a face at {:?}", f.rect);
            }
        }
    }
    eprintln!("faces matched by a pose: {agree}/{faces}; photos with a pose: {with_pose}/{photos}");
    assert!(faces >= 25);
    assert!(agree as f32 / faces as f32 >= 0.9);
    assert_eq!(with_pose, photos, "every public fixture shows a person");
}

/// A flat grey photo has no person: empty, no error.
#[test]
fn no_person_gives_no_pose() {
    let Some(mut s) = sessions(BackendKind::Cpu) else {
        return;
    };
    let mut img = ImageF32::new(640, 480).unwrap();
    for px in img.pixels_mut().as_chunks_mut::<4>().0 {
        *px = [0.4, 0.4, 0.4, 1.0];
    }
    let (_, p) = analyse(&mut s, &img);
    assert!(p.meta.people.is_empty(), "{:?}", p.meta.people.len());
}

/// Mean distance between visible points of two poses, over the person's height.
fn error(a: &Poses, b: &Poses) -> f32 {
    assert_eq!(a.people.len(), b.people.len());
    let mut worst = 0.0f32;
    for (x, y) in a.people.iter().zip(&b.people) {
        let (mut sum, mut n) = (0.0, 0);
        for (p, q) in x.points.iter().zip(&y.points) {
            if p[2] >= 0.3 && q[2] >= 0.3 {
                sum += dist(*p, q[0], q[1]);
                n += 1;
            }
        }
        worst = worst.max(sum / n.max(1) as f32 / x.bbox.h.max(1.0));
    }
    worst
}

#[test]
fn all_exif_orientations_give_the_same_pose() {
    let Some(mut s) = sessions(BackendKind::Cpu) else {
        return;
    };
    let path = root().join("tests/fixtures/cache/man-in-front-of-brick-wall-unsplash.jpg");
    let Ok(upright) = image::open(&path) else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let upright = upright.resize(1200, 1200, image::imageops::FilterType::Triangle);
    let (_, base) = analyse(&mut s, &decode(&jpeg_with_orientation(&upright, 1)));
    assert_eq!(base.meta.people.len(), 1);
    for code in 2..=8u8 {
        let img = decode(&jpeg_with_orientation(&stored_for(&upright, code), code));
        let (_, p) = analyse(&mut s, &img);
        let e = error(&base.meta, &p.meta);
        eprintln!("orientation {code}: error {e:.4} of the person's height");
        assert!(e < tol::pose::ORIENTATION, "orientation {code}: {e:.4}");
    }
}

/// Golden poses from public fixtures (committed, x/y rounded to 0.1 px, score
/// to 0.01). `EVITA_UPDATE_GOLDEN=1` rewrites them.
#[test]
fn matches_golden_poses() {
    let Some(mut s) = sessions(BackendKind::Cpu) else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    for id in [
        "man-in-front-of-brick-wall-unsplash",
        "bride-leans-into-husband-unsplash",
        // A hand at the cheek is detected as a second face: still one person.
        "woman-knitwear-car-unsplash",
    ] {
        let Some(img) = load(id) else {
            eprintln!("skipped: no fixtures");
            return;
        };
        let (_, p) = analyse(&mut s, &img);
        let file = dir.join(format!("pose-{id}.json"));
        let r = |v: f32, k: f32| (v * k).round() / k;
        if std::env::var_os("EVITA_UPDATE_GOLDEN").is_some() {
            let mut g = p.meta.clone();
            for person in &mut g.people {
                for q in &mut person.points {
                    *q = [r(q[0], 10.0), r(q[1], 10.0), r(q[2], 100.0)];
                }
            }
            std::fs::write(&file, serde_json::to_string(&g).unwrap()).unwrap();
            continue;
        }
        let g: Poses = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(g.people.len(), p.meta.people.len(), "{id}: people");
        let e = error(&g, &p.meta);
        eprintln!("{id}: error vs golden {e:.5} of the person's height");
        assert!(e < tol::pose::GOLDEN, "{id}: {e:.5}");
    }
}

/// `EVITA_BACKEND=directml` (or webgpu): GPU poses match the CPU.
#[test]
fn gpu_matches_cpu() {
    let kind = BackendKind::from_env().unwrap();
    if kind == BackendKind::Cpu {
        eprintln!("skipped: set EVITA_BACKEND to a GPU backend");
        return;
    }
    let (Some(mut c), Some(mut g)) = (sessions(BackendKind::Cpu), sessions(kind)) else {
        return;
    };
    let mut worst = 0.0f32;
    for (id, _) in fixtures() {
        let Some(img) = load(&id) else { continue };
        let (_, a) = analyse(&mut c, &img);
        let (_, b) = analyse(&mut g, &img);
        assert_eq!(a.meta.people.len(), b.meta.people.len(), "{id}");
        worst = worst.max(error(&a.meta, &b.meta));
    }
    eprintln!(
        "{}: worst error vs CPU {worst:.6} of the person's height",
        kind.name()
    );
    assert!(worst < tol::pose::GPU);
}

/// #39: DWPose's local fp16 copy against fp32 (detector and matte in fp32),
/// on the CPU and EVITA_BACKEND.
#[test]
#[ignore = "measurement over the fixtures: run in release with --ignored"]
fn fp16_matches_fp32() {
    let Some(half) = store_with_fp16(POSE_MODEL, &[YUNET_MODEL, MATTE_MODEL]) else {
        return;
    };
    for kind in kinds() {
        let (Some(mut a), Some(mut b)) = (sessions(kind), sessions_in(&half.store, kind)) else {
            return;
        };
        let (mut worst, mut differ, mut n) = (0.0f32, 0, 0);
        for (id, _) in fixtures() {
            let Some(img) = load(&id) else { continue };
            let (_, x) = analyse(&mut a, &img);
            let (_, y) = analyse(&mut b, &img);
            n += 1;
            if x.meta.people.len() == y.meta.people.len() {
                worst = worst.max(error(&x.meta, &y.meta));
            } else {
                // People are split by face; a nose near a face box's edge
                // can flip that decision.
                differ += 1;
            }
        }
        eprintln!(
            "fp16 on {}: {differ} of {n} photos with a different person count; \
             elsewhere worst error vs fp32 {worst:.6} of the person's height",
            kind.name()
        );
        let ok = differ == 0 && worst < tol::pose::FP16_ERROR;
        tol::fp16_verdict(tol::pose::FP16, kind.name(), ok);
    }
}

#[test]
fn model_contract() {
    let Some(s) = sessions(BackendKind::Cpu) else {
        return;
    };
    // #38: the upstream export still has the layout we feed and decode.
    let p = &s.pose;
    assert_eq!(p.inputs().len(), 1);
    assert_eq!(p.inputs()[0].shape, [None, Some(3), Some(384), Some(288)]);
    let names: Vec<_> = p.outputs().iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, ["simcc_x", "simcc_y"]);
    // The SimCC sizes are only known after a run.
    let zero = evita_ml::Tensor::new(vec![1, 3, 384, 288], vec![0.0; 3 * 384 * 288]).unwrap();
    let mut s = s;
    let out = s.pose.run(&[zero]).unwrap();
    assert_eq!(out[0].shape(), [1, POSE_POINTS, 576]);
    assert_eq!(out[1].shape(), [1, POSE_POINTS, 768]);
}

#[test]
fn poses_go_through_the_analysis_cache() {
    use evita_vision::{AnalysisCache, Runner, Source};
    let Some(mut s) = sessions(BackendKind::Cpu) else {
        return;
    };
    let Some(img) = load("man-in-front-of-brick-wall-unsplash") else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let id = ImageId::of_bytes(b"pose-cache");
    let cancel = CancelToken::default();
    let photo = Photo {
        id: &id,
        image: &img,
    };
    let d = FaceDetector::default()
        .analyze(s.det.as_mut(), &photo, &ctx(&cancel, 640))
        .unwrap()
        .meta;
    let m = MatteAnalyzer
        .analyze(s.matte.as_mut(), &photo, &ctx(&cancel, 1024))
        .unwrap();
    let dir = std::env::temp_dir().join(format!("evita-pose-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache = AnalysisCache::open(&dir).unwrap();
    let runner = Runner::new(None, BackendKind::Cpu.create().unwrap());
    let est = PoseEstimator::new(
        &s.matte_sha,
        &s.det_sha,
        HashMap::from([(id.clone(), (m.clone(), d.clone()))]),
    );
    let photos = [photo];
    let st = store();
    let a = runner.run_batch(&est, &st, Some(&cache), &photos, &cancel);
    let b = runner.run_batch(&est, &st, Some(&cache), &photos, &cancel);
    let (a, b) = (
        a.results[0].as_ref().unwrap(),
        b.results[0].as_ref().unwrap(),
    );
    assert!(matches!(a.source, Source::Computed { .. }));
    assert_eq!(b.source, Source::Cache);
    assert_eq!(a.entry.meta.people.len(), b.entry.meta.people.len());
    assert!(error(&a.entry.meta, &b.entry.meta) < 1e-6);
    let other = PoseEstimator::new(
        &"0".repeat(64),
        &s.det_sha,
        HashMap::from([(id.clone(), (m, d))]),
    );
    let c = runner.run_batch(&other, &st, Some(&cache), &photos, &cancel);
    assert!(matches!(
        c.results[0].as_ref().unwrap().source,
        Source::Computed { .. }
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Writes the photo with visible keypoints drawn (body red, hands green, face
/// blue) and the person boxes in yellow, for looking at by eye. Public
/// fixtures only.
#[test]
#[ignore = "debug helper: POSE_OUT=<png> FIXTURE=<id>"]
fn dump_pose() {
    let (Some(out), Some(id)) = (std::env::var_os("POSE_OUT"), std::env::var("FIXTURE").ok())
    else {
        return;
    };
    let mut s = sessions(BackendKind::Cpu).unwrap();
    let img = load(&id).unwrap();
    let (_, p) = analyse(&mut s, &img);
    let (w, h) = (img.width(), img.height());
    let mut rgb = image::RgbImage::new(w, h);
    for (i, px) in img.pixels().as_chunks::<4>().0.iter().enumerate() {
        let c = [px[0], px[1], px[2]].map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8);
        rgb.put_pixel(i as u32 % w, i as u32 / w, image::Rgb(c));
    }
    let r = (w.max(h) / 250).max(2) as i32;
    let mut dot = |x: f32, y: f32, c: [u8; 3], r: i32| {
        for dy in -r..=r {
            for dx in -r..=r {
                let (px, py) = (x as i32 + dx, y as i32 + dy);
                if dx * dx + dy * dy <= r * r
                    && px >= 0
                    && py >= 0
                    && (px as u32) < w
                    && (py as u32) < h
                {
                    rgb.put_pixel(px as u32, py as u32, image::Rgb(c));
                }
            }
        }
    };
    for person in &p.meta.people {
        let b = person.bbox;
        for t in 0..200 {
            let f = t as f32 / 200.0;
            for (x, y) in [
                (b.x + b.w * f, b.y),
                (b.x + b.w * f, b.y + b.h),
                (b.x, b.y + b.h * f),
                (b.x + b.w, b.y + b.h * f),
            ] {
                dot(x, y, [255, 220, 0], r / 2);
            }
        }
        for (k, q) in person.points.iter().enumerate() {
            if q[2] < 0.3 {
                continue;
            }
            let c = match k {
                0..23 => [255, 40, 40],
                23..91 => [60, 120, 255],
                _ => [40, 230, 40],
            };
            dot(q[0], q[1], c, if k < 23 { r } else { r / 2 });
        }
    }
    image::DynamicImage::ImageRgb8(rgb)
        .resize(1200, 1200, image::imageops::FilterType::Triangle)
        .save(out)
        .unwrap();
}
