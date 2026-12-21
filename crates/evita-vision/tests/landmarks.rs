//! Face landmarks against the real models (#102). Needs `cargo xtask
//! fetch-models`; fixture tests also need `cargo xtask fetch-fixtures`. Each
//! test prints "skipped" and passes when its inputs are missing.

use evita_core::ImageF32;
use evita_ml::{BackendKind, Manifest, ModelStore, Session};
use evita_vision::{
    Analyzer, CancelToken, FaceDetections, FaceDetector, FaceLandmarker, FaceLandmarks, FaceMesh,
    ImageId, LANDMARKER_MODEL, MESH_POINTS, Photo, Point, RunCtx, YUNET_MODEL,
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

/// Detector + landmarker sessions, or `None` (skip) when a model is missing.
/// Detector session, landmarker session, detector sha256.
type Sessions = (Box<dyn Session>, Box<dyn Session>, String);

fn sessions(kind: BackendKind) -> Option<Sessions> {
    sessions_in(&store(), kind)
}

fn sessions_in(s: &ModelStore, kind: BackendKind) -> Option<Sessions> {
    let (Ok(det), Ok(lm)) = (s.load(YUNET_MODEL), s.load(LANDMARKER_MODEL)) else {
        eprintln!("skipped: models not available; run `cargo xtask fetch-models`");
        return None;
    };
    let b = kind.create().unwrap();
    Some((
        b.load(&det).unwrap(),
        b.load(&lm).unwrap(),
        s.sha256_of(YUNET_MODEL).unwrap(),
    ))
}

fn ctx(cancel: &CancelToken) -> RunCtx<'_> {
    RunCtx {
        tile: 256,
        backend: "test",
        cancel,
    }
}

fn analyse(
    det: &mut dyn Session,
    lm: &mut dyn Session,
    sha: &str,
    img: &ImageF32,
) -> (FaceDetections, FaceLandmarks) {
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
    let l = FaceLandmarker::new(sha, HashMap::from([(id.clone(), d.clone())]))
        .analyze(lm, &photo, &ctx(&cancel))
        .unwrap()
        .meta;
    (d, l)
}

fn pt(p: [f32; 3]) -> Point {
    Point::new(p[0], p[1])
}

fn mean(points: &[[f32; 3]], idx: &[usize]) -> Point {
    let (x, y) = idx.iter().fold((0.0, 0.0), |(x, y), &i| {
        (x + points[i][0], y + points[i][1])
    });
    Point::new(x / idx.len() as f32, y / idx.len() as f32)
}

fn fixture_ids() -> Vec<String> {
    let text = std::fs::read_to_string(root().join("tests/fixtures/fixtures.toml")).unwrap();
    let doc: toml::Value = toml::from_str(&text).unwrap();
    doc["fixture"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["id"].as_str().unwrap().to_owned())
        .collect()
}

fn load(id: &str) -> Option<ImageF32> {
    let bytes = std::fs::read(
        root()
            .join("tests/fixtures/cache")
            .join(format!("{id}.jpg")),
    )
    .ok()?;
    Some(
        evita_io::decode_bytes(&bytes, &evita_io::DecodeLimits::default())
            .unwrap()
            .image,
    )
}

/// Mesh eye centres (MediaPipe eye-corner pairs 33/133 and 362/263) and nose
/// tip (1) agree with YuNet's keypoints, irises sit inside the eyes, and the
/// presence score is high for real frontal faces and low for the detector's
/// one false positive (a raised hand).
#[test]
fn mesh_agrees_with_detector_on_public_portraits() {
    let Some((mut det, mut lm, sha)) = sessions(BackendKind::Cpu) else {
        return;
    };
    let (mut faces, mut photos) = (0, 0);
    let mut worst = 0.0f32;
    let mut presences: Vec<f32> = Vec::new();
    for id in fixture_ids() {
        let Some(img) = load(&id) else { continue };
        photos += 1;
        let (d, l) = analyse(det.as_mut(), lm.as_mut(), &sha, &img);
        assert_eq!(l.meshes.len(), d.faces.len());
        for (m, f) in l.meshes.iter().zip(&d.faces) {
            assert_eq!(m.points.len(), MESH_POINTS);
            let [re, le, nose, ..] = f.keypoints;
            let iod = re.dist(le).max(1.0);
            let size = f.rect.w.max(f.rect.h);
            // Profiles: detector keypoints collapse and MediaPipe is unsure; skip.
            let profile = iod < 0.25 * f.rect.w;
            let a = mean(&m.points, &[33, 133]);
            let b = mean(&m.points, &[362, 263]);
            // Which mesh eye is the detector's "right eye" (image left)?
            let (mr, ml) = if a.dist(re) < b.dist(re) {
                (a, b)
            } else {
                (b, a)
            };
            let err = [mr.dist(re), ml.dist(le), pt(m.points[1]).dist(nose)]
                .into_iter()
                .fold(0.0f32, f32::max)
                / size;
            eprintln!(
                "{id}: presence {:.3}, detector score {:.3}, worst kp err {:.3} of face size, iris r {:.1}/{:.1} px, 468 is image-{}",
                m.presence,
                f.score,
                err,
                m.irises[0].radius,
                m.irises[1].radius,
                if m.irises[0].center.x < m.irises[1].center.x {
                    "left"
                } else {
                    "right"
                }
            );
            if f.score < 0.85 && !profile {
                // The raised-hand false positive in woman-knitwear-car (#101).
                presences.push(m.presence);
            }
            if m.presence >= 0.5 && !profile {
                faces += 1;
                worst = worst.max(err);
                for iris in &m.irises {
                    assert!(
                        iris.radius > 0.5 && iris.radius < iod * 0.5,
                        "{id}: iris {iris:?}"
                    );
                }
            }
        }
    }
    if photos == 0 {
        eprintln!("skipped: no fixtures");
        return;
    }
    eprintln!(
        "{faces} confident frontal meshes on {photos} photos; worst keypoint error {worst:.3} of face size"
    );
    assert!(
        presences.iter().any(|&p| p < 0.1),
        "the hand false positive should score low: {presences:?}"
    );
    assert!(faces >= 25, "only {faces} confident frontal meshes");
    // YuNet's eye points drift on turned faces; the mesh itself was checked
    // visually. This catches a broken crop or mapping (errors near 0.5+).
    assert!(worst < 0.15, "mesh disagrees with detector keypoints");
}

/// Normalised mean error: mean point distance over the inter-iris distance.
fn nme(a: &FaceMesh, b: &FaceMesh) -> f32 {
    let iod = b.irises[0].center.dist(b.irises[1].center).max(1.0);
    let sum: f32 = a
        .points
        .iter()
        .zip(&b.points)
        .map(|(p, q)| pt(*p).dist(pt(*q)))
        .sum();
    sum / a.points.len() as f32 / iod
}

fn decode(bytes: &[u8]) -> ImageF32 {
    evita_io::decode_bytes(bytes, &evita_io::DecodeLimits::default())
        .unwrap()
        .image
}

#[test]
fn all_exif_orientations_give_the_same_mesh() {
    let Some((mut det, mut lm, sha)) = sessions(BackendKind::Cpu) else {
        return;
    };
    let path = root().join("tests/fixtures/cache/face-portrait-unsplash.jpg");
    let Ok(upright) = image::open(&path) else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let upright = upright.resize(1200, 1200, image::imageops::FilterType::Triangle);
    let (_, base) = analyse(
        det.as_mut(),
        lm.as_mut(),
        &sha,
        &decode(&jpeg_with_orientation(&upright, 1)),
    );
    assert_eq!(base.meshes.len(), 1);
    for code in 2..=8u8 {
        let img = decode(&jpeg_with_orientation(&stored_for(&upright, code), code));
        let (_, l) = analyse(det.as_mut(), lm.as_mut(), &sha, &img);
        assert_eq!(l.meshes.len(), 1, "orientation {code}");
        let e = nme(&l.meshes[0], &base.meshes[0]);
        eprintln!("orientation {code}: NME {e:.4}");
        assert!(
            e < tol::landmarks::ORIENTATION_NME,
            "orientation {code}: NME {e:.4}"
        );
    }
}

/// #132: the detector can misread a three-quarter face's tilt by about 20°,
/// and one pass of the landmarker fixes only part of a crooked crop. With the
/// detector's eye points turned 20° either way, the re-cropped mesh matches
/// the mesh from the true keypoints.
#[test]
fn a_crooked_detector_crop_is_recovered() {
    let Some((mut det, mut lm, sha)) = sessions(BackendKind::Cpu) else {
        return;
    };
    let Some(img) = load("face-portrait-unsplash") else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let (d, base) = analyse(det.as_mut(), lm.as_mut(), &sha, &img);
    assert_eq!(base.meshes.len(), 1);
    let id = ImageId::of_bytes(b"test");
    let cancel = CancelToken::default();
    let photo = Photo {
        id: &id,
        image: &img,
    };
    for degrees in [-20.0f32, 20.0] {
        let mut crooked = d.clone();
        let face = &mut crooked.faces[0];
        let [re, le, ..] = face.keypoints;
        let mid = Point::new((re.x + le.x) / 2.0, (re.y + le.y) / 2.0);
        let (s, c) = degrees.to_radians().sin_cos();
        let turn = |p: Point| {
            let (x, y) = (p.x - mid.x, p.y - mid.y);
            Point::new(mid.x + x * c - y * s, mid.y + x * s + y * c)
        };
        face.keypoints[0] = turn(re);
        face.keypoints[1] = turn(le);
        let l = FaceLandmarker::new(&sha, HashMap::from([(id.clone(), crooked)]))
            .analyze(lm.as_mut(), &photo, &ctx(&cancel))
            .unwrap()
            .meta;
        let (m, b) = (&l.meshes[0], &base.meshes[0]);
        let e = nme(m, b);
        let tilt = (m.eye_angle() - b.eye_angle()).to_degrees().abs();
        eprintln!(
            "detector eyes turned {degrees}°: NME {e:.4}, eye line off by {tilt:.2}°, presence {:.3} (base {:.3})",
            m.presence, b.presence
        );
        assert!(m.presence >= 0.5, "{degrees}°: presence {}", m.presence);
        assert!(e < tol::landmarks::RECROP_NME, "{degrees}°: NME {e:.4}");
        assert!(tilt < 1.0, "{degrees}°: eye line off by {tilt:.2}°");
    }
}

/// Golden meshes from public fixtures (committed, coordinates only). Set
/// `EVITA_UPDATE_GOLDEN=1` to rewrite them after an intended change.
#[test]
fn matches_golden_meshes() {
    let Some((mut det, mut lm, sha)) = sessions(BackendKind::Cpu) else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    for id in [
        "face-portrait-unsplash",
        "bride-leans-into-husband-unsplash",
    ] {
        let Some(img) = load(id) else {
            eprintln!("skipped: no fixtures");
            return;
        };
        let (_, l) = analyse(det.as_mut(), lm.as_mut(), &sha, &img);
        let file = dir.join(format!("landmarks-{id}.json"));
        if std::env::var_os("EVITA_UPDATE_GOLDEN").is_some() {
            let rounded: Vec<Vec<[f32; 2]>> = l
                .meshes
                .iter()
                .map(|m| {
                    m.points
                        .iter()
                        .map(|p| [(p[0] * 10.0).round() / 10.0, (p[1] * 10.0).round() / 10.0])
                        .collect()
                })
                .collect();
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(&file, serde_json::to_string(&rounded).unwrap()).unwrap();
            continue;
        }
        let golden: Vec<Vec<[f32; 2]>> =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(golden.len(), l.meshes.len(), "{id}: face count");
        for (g, m) in golden.iter().zip(&l.meshes) {
            let iod = m.irises[0].center.dist(m.irises[1].center).max(1.0);
            let e: f32 = g
                .iter()
                .zip(&m.points)
                .map(|(a, b)| Point::new(a[0], a[1]).dist(pt(*b)))
                .sum::<f32>()
                / g.len() as f32
                / iod;
            eprintln!("{id}: NME vs golden {e:.5}");
            assert!(e < tol::landmarks::GOLDEN_NME, "{id}: NME vs golden {e:.5}");
        }
    }
}

/// `EVITA_BACKEND=directml` (or webgpu): GPU meshes match the CPU.
#[test]
fn gpu_matches_cpu() {
    let kind = BackendKind::from_env().unwrap();
    if kind == BackendKind::Cpu {
        eprintln!("skipped: set EVITA_BACKEND to a GPU backend");
        return;
    }
    let (Some((mut cd, mut cl, sha)), Some((mut gd, mut gl, _))) =
        (sessions(BackendKind::Cpu), sessions(kind))
    else {
        return;
    };
    let mut worst = 0.0f32;
    for id in fixture_ids() {
        let Some(img) = load(&id) else { continue };
        let (_, a) = analyse(cd.as_mut(), cl.as_mut(), &sha, &img);
        let (_, b) = analyse(gd.as_mut(), gl.as_mut(), &sha, &img);
        assert_eq!(a.meshes.len(), b.meshes.len(), "{id}");
        for (x, y) in a.meshes.iter().zip(&b.meshes) {
            worst = worst.max(nme(y, x));
            assert!(
                (x.presence - y.presence).abs() < tol::landmarks::PRESENCE,
                "{id}: presence"
            );
        }
    }
    eprintln!("{}: worst NME vs CPU {worst:.6}", kind.name());
    assert!(worst < tol::landmarks::GPU_NME);
}

/// #39: the landmarker's local fp16 copy against fp32 (detector in fp32), on
/// the CPU and EVITA_BACKEND.
#[test]
#[ignore = "measurement over the fixtures: run in release with --ignored"]
fn fp16_matches_fp32() {
    let Some(half) = store_with_fp16(LANDMARKER_MODEL, &[YUNET_MODEL]) else {
        return;
    };
    for kind in kinds() {
        let (Some((mut ad, mut al, sha)), Some((mut bd, mut bl, _))) =
            (sessions(kind), sessions_in(&half.store, kind))
        else {
            return;
        };
        let (mut worst, mut presence) = (0.0f32, 0.0f32);
        for id in fixture_ids() {
            let Some(img) = load(&id) else { continue };
            let (_, x) = analyse(ad.as_mut(), al.as_mut(), &sha, &img);
            let (_, y) = analyse(bd.as_mut(), bl.as_mut(), &sha, &img);
            assert_eq!(x.meshes.len(), y.meshes.len(), "{id}");
            for (p, q) in x.meshes.iter().zip(&y.meshes) {
                worst = worst.max(nme(q, p));
                presence = presence.max((p.presence - q.presence).abs());
            }
        }
        eprintln!(
            "fp16 on {}: worst NME vs fp32 {worst:.6}, presence {presence:.4}",
            kind.name()
        );
        let ok = worst < tol::landmarks::FP16_NME && presence < tol::landmarks::PRESENCE;
        tol::fp16_verdict(tol::landmarks::FP16, kind.name(), ok);
    }
}

#[test]
fn model_contract() {
    let Some((_, lm, _)) = sessions(BackendKind::Cpu) else {
        return;
    };
    // #38: the published conversion still has the layout we decode.
    assert_eq!(lm.inputs().len(), 1);
    assert_eq!(lm.inputs()[0].name, "input");
    assert_eq!(
        lm.inputs()[0].shape,
        [Some(1), Some(3), Some(256), Some(256)]
    );
    let outs: Vec<_> = lm.outputs().iter().map(|o| o.shape.clone()).collect();
    assert_eq!(outs[0], [Some(1), Some(1), Some(1), Some(1434)]);
    assert_eq!(outs[1], [Some(1), Some(1), Some(1), Some(1)]);
    assert_eq!(outs[2], [Some(1), Some(1)]);
}

#[test]
fn landmarks_go_through_the_analysis_cache() {
    use evita_vision::{AnalysisCache, Runner, Source};
    let s = store();
    if s.load(LANDMARKER_MODEL).is_err() || s.load(YUNET_MODEL).is_err() {
        eprintln!("skipped: models not available");
        return;
    }
    let dir = std::env::temp_dir().join(format!("evita-lm-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache = AnalysisCache::open(&dir).unwrap();
    let runner = Runner::new(None, BackendKind::Cpu.create().unwrap());
    let mut img = ImageF32::new(320, 240).unwrap();
    for px in img.pixels_mut().as_chunks_mut::<4>().0 {
        *px = [0.2, 0.2, 0.2, 1.0];
    }
    let id = ImageId::of_bytes(b"grey-lm");
    let photos = [Photo {
        id: &id,
        image: &img,
    }];
    let cancel = CancelToken::default();
    let det = runner.run_batch(&FaceDetector::default(), &s, Some(&cache), &photos, &cancel);
    let d = det.results[0].as_ref().unwrap().entry.meta.clone();
    let sha = s.sha256_of(YUNET_MODEL).unwrap();
    let lm = FaceLandmarker::new(&sha, HashMap::from([(id.clone(), d.clone())]));
    let a = runner.run_batch(&lm, &s, Some(&cache), &photos, &cancel);
    let b = runner.run_batch(&lm, &s, Some(&cache), &photos, &cancel);
    assert!(matches!(
        a.results[0].as_ref().unwrap().source,
        Source::Computed { .. }
    ));
    assert_eq!(b.results[0].as_ref().unwrap().source, Source::Cache);
    assert!(b.loads.is_empty());
    // A different detector gives a different cache key.
    let other = FaceLandmarker::new(&"0".repeat(64), HashMap::from([(id.clone(), d)]));
    let c = runner.run_batch(&other, &s, Some(&cache), &photos, &cancel);
    assert!(matches!(
        c.results[0].as_ref().unwrap().source,
        Source::Computed { .. }
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "debug helper: CROP_OUT=<png> FIXTURE=<id>"]
fn dump_crop() {
    // Like dump_matte: a plain `-- --ignored` run (the M3 gate's step 6) has
    // neither variable set, and must skip rather than fail.
    let (Ok(id), true) = (
        std::env::var("FIXTURE"),
        std::env::var_os("CROP_OUT").is_some(),
    ) else {
        eprintln!("skipped: set CROP_OUT=<png> FIXTURE=<id>");
        return;
    };
    let Some((mut det, mut lm, sha)) = sessions(BackendKind::Cpu) else {
        return;
    };
    let img = load(&id).unwrap();
    let (d, l) = analyse(det.as_mut(), lm.as_mut(), &sha, &img);
    let f = d.faces[0];
    let crop = evita_vision::face_crop(&f);
    let spec = evita_vision::InputSpec {
        width: 256,
        height: 256,
        bgr: false,
        srgb: true,
        range: 255.0,
        mean: [0.0; 3],
        std: [1.0; 3],
        pad: 0.0,
    };
    let t = evita_vision::warp_to_tensor(&img, &crop, &spec).unwrap();
    let data = t.data();
    let mut out = image::RgbImage::new(256, 256);
    for y in 0..256u32 {
        for x in 0..256u32 {
            let i = (y * 256 + x) as usize;
            let px = [data[i] as u8, data[65536 + i] as u8, data[131072 + i] as u8];
            out.put_pixel(x, y, image::Rgb(px));
        }
    }
    let mut dot = |p: Point, c: [u8; 3]| {
        let q = crop.apply(p);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y) = (q.x as i32 + dx, q.y as i32 + dy);
                if (0..256).contains(&x) && (0..256).contains(&y) {
                    out.put_pixel(x as u32, y as u32, image::Rgb(c));
                }
            }
        }
    };
    for p in &l.meshes[0].points {
        dot(pt(*p), [0, 255, 0]);
    }
    for k in f.keypoints {
        dot(k, [255, 0, 0]);
    }
    eprintln!("presence {}", l.meshes[0].presence);
    out.save(std::env::var("CROP_OUT").unwrap()).unwrap();
}
