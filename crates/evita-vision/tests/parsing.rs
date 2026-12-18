//! Face and skin parsing against the real models (#103). Needs `cargo xtask
//! fetch-models` plus the local BiSeNet conversion
//! (`models/convert/bisenet_face_parsing.py`); fixture tests also need
//! `cargo xtask fetch-fixtures`. Each test prints "skipped" and passes when
//! its inputs are missing (CI has no BiSeNet: its weights are convert-only).

use evita_core::ImageF32;
use evita_core::mask::Frame;
use evita_ml::{BackendKind, Manifest, ModelStore, Session};
use evita_vision::{
    Analyzer, CancelToken, Entry, FaceDetector, FaceLandmarker, FaceLandmarks, FaceParser,
    FaceParsing, ImageId, LANDMARKER_MODEL, PARSING_MODEL, Photo, Point, Region, RunCtx,
    YUNET_MODEL, region_mask,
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

/// Detector, landmarker and parser sessions plus the detector's sha256.
struct Sessions {
    det: Box<dyn Session>,
    lm: Box<dyn Session>,
    parse: Box<dyn Session>,
    sha: String,
}

fn sessions(kind: BackendKind) -> Option<Sessions> {
    sessions_in(&store(), kind)
}

fn sessions_in(s: &ModelStore, kind: BackendKind) -> Option<Sessions> {
    let (Ok(det), Ok(lm), Ok(parse)) = (
        s.load(YUNET_MODEL),
        s.load(LANDMARKER_MODEL),
        s.load(PARSING_MODEL),
    ) else {
        eprintln!(
            "skipped: models not available; run `cargo xtask fetch-models` and the BiSeNet converter"
        );
        return None;
    };
    let b = kind.create().unwrap();
    Some(Sessions {
        det: b.load(&det).unwrap(),
        lm: b.load(&lm).unwrap(),
        parse: b.load(&parse).unwrap(),
        sha: s.sha256_of(YUNET_MODEL).unwrap(),
    })
}

fn ctx(cancel: &CancelToken) -> RunCtx<'_> {
    RunCtx {
        tile: 512,
        backend: "test",
        cancel,
    }
}

fn analyse(s: &mut Sessions, img: &ImageF32) -> (Entry<FaceParsing>, FaceLandmarks) {
    let id = ImageId::of_bytes(b"test");
    let cancel = CancelToken::default();
    let photo = Photo {
        id: &id,
        image: img,
    };
    let d = FaceDetector::default()
        .analyze(s.det.as_mut(), &photo, &ctx(&cancel))
        .unwrap()
        .meta;
    let dets = HashMap::from([(id.clone(), d)]);
    let l = FaceLandmarker::new(&s.sha, dets.clone())
        .analyze(s.lm.as_mut(), &photo, &ctx(&cancel))
        .unwrap()
        .meta;
    let p = FaceParser::new(&s.sha, dets)
        .analyze(s.parse.as_mut(), &photo, &ctx(&cancel))
        .unwrap();
    (p, l)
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

/// Coverage of `regions` at image point `at` (one-pixel frame).
fn region_at(p: &Entry<FaceParsing>, regions: &[Region], at: Point) -> f32 {
    let (w, h) = (p.meta.width, p.meta.height);
    let x = (at.x.max(0.0) as u32).min(w - 1);
    let y = (at.y.max(0.0) as u32).min(h - 1);
    let frame = Frame {
        full_w: w,
        full_h: h,
        x0: x,
        y0: y,
        w: 1,
        h: 1,
    };
    region_mask(p, None, 0.0, regions, frame)[0]
}

/// Mean of mesh points `idx`.
fn mesh_point(points: &[[f32; 3]], idx: &[usize]) -> Point {
    let (x, y) = idx.iter().fold((0.0, 0.0), |(x, y), &i| {
        (x + points[i][0], y + points[i][1])
    });
    Point::new(x / idx.len() as f32, y / idx.len() as f32)
}

/// Landmarks from the independent landmark model fall in a parsing class
/// they may: nose tip in nose, lip midpoints in lips, cheeks and chin in skin
/// (or in hair for a beard, glasses for a frame across the cheek), iris
/// centres in eyes (or glasses: the dataset labels the lens area as glasses).
/// Checked on every confident frontal face of the public set.
#[test]
fn landmarks_fall_in_the_right_regions() {
    let Some(mut s) = sessions(BackendKind::Cpu) else {
        return;
    };
    use Region::*;
    // (name, accepted regions, MediaPipe mesh points averaged into one probe)
    let probes: [(&str, &[Region], &[usize]); 6] = [
        ("nose tip", &[Nose], &[4]),
        // Midway between the outer (0, 17) and inner (13, 14) lip edges.
        ("upper lip", &[Lips, Mouth], &[0, 13]),
        ("lower lip", &[Lips, Mouth], &[14, 17]),
        ("right cheek", &[FaceSkin, Glasses, Hair], &[50, 101]),
        ("left cheek", &[FaceSkin, Glasses, Hair], &[280, 330]),
        // Between the lower lip and the bottom of the chin.
        ("chin", &[FaceSkin, Hair], &[18, 200]),
    ];
    let (mut hits, mut total) = (vec![0; probes.len() + 1], 0);
    for id in fixture_ids() {
        let Some(img) = load(&id) else {
            eprintln!("skipped: no fixtures");
            return;
        };
        let (p, l) = analyse(&mut s, &img);
        assert_eq!(p.meta.faces.len(), l.meshes.len(), "{id}");
        for m in l.confident(0.5) {
            let w = &m.points;
            // Frontal only: the eyes are far enough apart relative to the face.
            let face_w = w.iter().map(|q| q[0]).fold(f32::MIN, f32::max)
                - w.iter().map(|q| q[0]).fold(f32::MAX, f32::min);
            if m.irises[0].center.dist(m.irises[1].center) < 0.3 * face_w {
                continue;
            }
            total += 1;
            for (k, (_, regions, idx)) in probes.iter().enumerate() {
                if region_at(&p, regions, mesh_point(w, idx)) > 0.5 {
                    hits[k] += 1;
                }
            }
            let eyes = m
                .irises
                .iter()
                .filter(|i| region_at(&p, &[Eyes, Glasses], i.center) > 0.5)
                .count();
            if eyes == 2 {
                hits[probes.len()] += 1;
            }
        }
    }
    assert!(total >= 20, "only {total} confident frontal faces");
    let mut bad = Vec::new();
    for (k, h) in hits.iter().enumerate() {
        let name = probes.get(k).map_or("both irises", |p| p.0);
        let rate = *h as f32 / total as f32;
        eprintln!("{name:12} in its region on {h}/{total} faces ({rate:.2})");
        // Closed or squinting eyes show no eye pixels at the iris, and a thin
        // upper lip is often parsed as skin (3 of the 26 public faces).
        let min = match name {
            "both irises" => 0.75,
            "upper lip" => 0.85,
            _ => 0.9,
        };
        if rate < min {
            bad.push(format!("{name}: {rate:.2}"));
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Coarse label grid (64×64 over each face crop) for golden and parity checks.
fn grid(p: &Entry<FaceParsing>) -> Vec<Vec<u8>> {
    p.meta
        .faces
        .iter()
        .map(|f| {
            let plane = &p.planes[f.plane];
            (0..64 * 64)
                .map(|i| {
                    let (x, y) = (i % 64 * 8 + 4, i / 64 * 8 + 4);
                    plane.data()[y * 512 + x]
                })
                .collect()
        })
        .collect()
}

/// Mean IoU over the regions present (either side has ≥ 8 cells) between two
/// label grids, and the worst region.
fn region_iou(a: &[u8], b: &[u8]) -> (f32, f32) {
    let (mut sum, mut n, mut worst) = (0.0, 0, 1.0f32);
    for r in Region::ALL {
        let cls = r.classes();
        let (mut inter, mut uni) = (0, 0);
        for (x, y) in a.iter().zip(b) {
            let (ia, ib) = (cls.contains(x), cls.contains(y));
            inter += usize::from(ia && ib);
            uni += usize::from(ia || ib);
        }
        let (ca, cb) = (
            a.iter().filter(|v| cls.contains(v)).count(),
            b.iter().filter(|v| cls.contains(v)).count(),
        );
        if ca.max(cb) < 8 {
            continue;
        }
        let iou = inter as f32 / uni as f32;
        sum += iou;
        n += 1;
        worst = worst.min(iou);
    }
    (if n == 0 { 1.0 } else { sum / n as f32 }, worst)
}

#[test]
fn all_exif_orientations_give_the_same_parse() {
    let Some(mut s) = sessions(BackendKind::Cpu) else {
        return;
    };
    let path = root().join("tests/fixtures/cache/face-portrait-unsplash.jpg");
    let Ok(upright) = image::open(&path) else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let upright = upright.resize(1200, 1200, image::imageops::FilterType::Triangle);
    let (base, _) = analyse(&mut s, &decode(&jpeg_with_orientation(&upright, 1)));
    assert_eq!(base.meta.faces.len(), 1);
    let (w, h) = (base.meta.width, base.meta.height);
    let skin =
        |p: &Entry<FaceParsing>| region_mask(p, None, 0.0, evita_vision::SKIN, Frame::whole(w, h));
    let want = skin(&base);
    for code in 2..=8u8 {
        let img = decode(&jpeg_with_orientation(&stored_for(&upright, code), code));
        let (p, _) = analyse(&mut s, &img);
        assert_eq!((p.meta.width, p.meta.height), (w, h), "orientation {code}");
        let got = skin(&p);
        let (mut inter, mut uni) = (0usize, 0usize);
        for (a, b) in want.iter().zip(&got) {
            inter += usize::from(*a > 0.5 && *b > 0.5);
            uni += usize::from(*a > 0.5 || *b > 0.5);
        }
        let iou = inter as f32 / uni.max(1) as f32;
        eprintln!("orientation {code}: skin IoU {iou:.4}");
        assert!(
            iou > tol::parsing::ORIENTATION_SKIN_IOU,
            "orientation {code}: skin IoU {iou:.4}"
        );
    }
}

/// Golden label grids from public fixtures (committed: a 64×64 class grid per
/// face, one character per cell). `EVITA_UPDATE_GOLDEN=1` rewrites them.
#[test]
fn matches_golden_parses() {
    let Some(mut s) = sessions(BackendKind::Cpu) else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    const DIGITS: &[u8] = b"0123456789abcdefghi";
    for id in [
        "face-portrait-unsplash",
        "bride-leans-into-husband-unsplash",
    ] {
        let Some(img) = load(id) else {
            eprintln!("skipped: no fixtures");
            return;
        };
        let (p, _) = analyse(&mut s, &img);
        let g = grid(&p);
        let file = dir.join(format!("parsing-{id}.json"));
        if std::env::var_os("EVITA_UPDATE_GOLDEN").is_some() {
            let text: Vec<String> = g
                .iter()
                .map(|cells| {
                    cells
                        .iter()
                        .map(|&c| DIGITS[usize::from(c)] as char)
                        .collect()
                })
                .collect();
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(&file, serde_json::to_string_pretty(&text).unwrap()).unwrap();
            continue;
        }
        let golden: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(golden.len(), g.len(), "{id}: face count");
        for (want, got) in golden.iter().zip(&g) {
            let want: Vec<u8> = want
                .bytes()
                .map(|c| DIGITS.iter().position(|&d| d == c).unwrap() as u8)
                .collect();
            let (mean, worst) = region_iou(&want, got);
            eprintln!("{id}: IoU vs golden mean {mean:.4}, worst region {worst:.4}");
            assert!(mean > 0.95 && worst > 0.8, "{id}: {mean:.4} / {worst:.4}");
        }
    }
}

/// `EVITA_BACKEND=directml` (or webgpu): GPU parses match the CPU.
#[test]
fn gpu_matches_cpu() {
    let kind = BackendKind::from_env().unwrap();
    if kind == BackendKind::Cpu {
        eprintln!("skipped: set EVITA_BACKEND to a GPU backend");
        return;
    }
    let (Some(mut cpu), Some(mut gpu)) = (sessions(BackendKind::Cpu), sessions(kind)) else {
        return;
    };
    let (mut worst, mut sum, mut n) = (1.0f32, 0.0, 0);
    for id in fixture_ids() {
        let Some(img) = load(&id) else { continue };
        let (a, _) = analyse(&mut cpu, &img);
        let (b, _) = analyse(&mut gpu, &img);
        assert_eq!(a.meta.faces.len(), b.meta.faces.len(), "{id}");
        for (x, y) in a.planes.iter().zip(&b.planes) {
            let same = x
                .data()
                .iter()
                .zip(y.data())
                .filter(|(p, q)| p == q)
                .count() as f32
                / x.data().len() as f32;
            worst = worst.min(same);
            sum += same;
            n += 1;
        }
    }
    let mean = sum / n.max(1) as f32;
    eprintln!(
        "{}: labels equal to CPU on {:.4} of pixels (worst face {worst:.4})",
        kind.name(),
        mean
    );
    assert!(mean > tol::parsing::GPU_SAME_MEAN && worst > tol::parsing::GPU_SAME_WORST);
}

/// #39: the parser's local fp16 copy against fp32 (detector and landmarker
/// in fp32), on the CPU and EVITA_BACKEND.
#[test]
#[ignore = "measurement over the fixtures: run in release with --ignored"]
fn fp16_matches_fp32() {
    let Some(half) = store_with_fp16(PARSING_MODEL, &[YUNET_MODEL, LANDMARKER_MODEL]) else {
        return;
    };
    for kind in kinds() {
        let (Some(mut a), Some(mut b)) = (sessions(kind), sessions_in(&half.store, kind)) else {
            return;
        };
        let (mut worst, mut sum, mut n) = (1.0f32, 0.0, 0);
        for id in fixture_ids() {
            let Some(img) = load(&id) else { continue };
            let (x, _) = analyse(&mut a, &img);
            let (y, _) = analyse(&mut b, &img);
            assert_eq!(x.meta.faces.len(), y.meta.faces.len(), "{id}");
            for (p, q) in x.planes.iter().zip(&y.planes) {
                let same = p
                    .data()
                    .iter()
                    .zip(q.data())
                    .filter(|(u, v)| u == v)
                    .count() as f32
                    / p.data().len() as f32;
                worst = worst.min(same);
                sum += same;
                n += 1;
            }
        }
        let mean = sum / n.max(1) as f32;
        eprintln!(
            "fp16 on {}: labels equal to fp32 on {mean:.4} of pixels (worst face {worst:.4})",
            kind.name()
        );
        let ok = mean > tol::parsing::FP16_SAME_MEAN && worst > tol::parsing::FP16_SAME_WORST;
        tol::fp16_verdict(tol::parsing::FP16, kind.name(), ok);
    }
}

#[test]
fn model_contract() {
    let Some(s) = sessions(BackendKind::Cpu) else {
        return;
    };
    // #38: the local conversion has the layout we decode.
    let p = &s.parse;
    assert_eq!(p.inputs().len(), 1);
    assert_eq!(p.inputs()[0].name, "input");
    assert_eq!(
        p.inputs()[0].shape,
        [Some(1), Some(3), Some(512), Some(512)]
    );
    assert_eq!(p.outputs().len(), 1);
    assert_eq!(
        p.outputs()[0].shape,
        [Some(1), Some(19), Some(512), Some(512)]
    );
}

/// Results, label planes included, come back from the cache unchanged; a
/// different detector recomputes.
#[test]
fn parses_go_through_the_analysis_cache() {
    use evita_vision::{AnalysisCache, Runner, Source};
    let s = store();
    if s.load(PARSING_MODEL).is_err() || s.load(YUNET_MODEL).is_err() {
        eprintln!("skipped: models not available");
        return;
    }
    let Some(img) = load("face-portrait-unsplash") else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let dir = std::env::temp_dir().join(format!("evita-parse-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache = AnalysisCache::open(&dir).unwrap();
    let runner = Runner::new(None, BackendKind::Cpu.create().unwrap());
    let id = ImageId::of_bytes(b"parse-cache");
    let photos = [Photo {
        id: &id,
        image: &img,
    }];
    let cancel = CancelToken::default();
    let det = runner.run_batch(&FaceDetector::default(), &s, Some(&cache), &photos, &cancel);
    let d = det.results[0].as_ref().unwrap().entry.meta.clone();
    assert_eq!(d.faces.len(), 1);
    let sha = s.sha256_of(YUNET_MODEL).unwrap();
    let parser = FaceParser::new(&sha, HashMap::from([(id.clone(), d.clone())]));
    let a = runner.run_batch(&parser, &s, Some(&cache), &photos, &cancel);
    let b = runner.run_batch(&parser, &s, Some(&cache), &photos, &cancel);
    let (a, b) = (
        a.results[0].as_ref().unwrap(),
        b.results[0].as_ref().unwrap(),
    );
    assert!(matches!(a.source, Source::Computed { .. }));
    assert_eq!(b.source, Source::Cache);
    assert_eq!(a.entry.planes, b.entry.planes, "planes survive the cache");
    // JSON keeps the crop map to within an ulp or so.
    for (x, y) in a.entry.meta.faces.iter().zip(&b.entry.meta.faces) {
        assert_eq!(x.plane, y.plane);
        for (p, q) in x.image_to_crop.iter().zip(&y.image_to_crop) {
            assert!((p - q).abs() <= 1e-9 * p.abs().max(1.0), "{p} vs {q}");
        }
    }
    let other = FaceParser::new(&"0".repeat(64), HashMap::from([(id.clone(), d)]));
    let c = runner.run_batch(&other, &s, Some(&cache), &photos, &cancel);
    assert!(matches!(
        c.results[0].as_ref().unwrap().source,
        Source::Computed { .. }
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Writes the photo with the skin mask tinted red and hair tinted blue, for
/// looking at by eye. Public fixtures only.
#[test]
#[ignore = "debug helper: PARSE_OUT=<png> FIXTURE=<id>"]
fn dump_parse() {
    let (Some(out), Some(id)) = (std::env::var_os("PARSE_OUT"), std::env::var("FIXTURE").ok())
    else {
        return;
    };
    let mut s = sessions(BackendKind::Cpu).unwrap();
    let img = load(&id).unwrap();
    let (p, _) = analyse(&mut s, &img);
    let (w, h) = (img.width(), img.height());
    let skin = region_mask(&p, None, 0.0, evita_vision::SKIN, Frame::whole(w, h));
    let hair = region_mask(&p, None, 0.0, &[Region::Hair], Frame::whole(w, h));
    let lips = region_mask(
        &p,
        None,
        0.0,
        &[Region::Lips, Region::Eyes],
        Frame::whole(w, h),
    );
    let mut rgb = image::RgbImage::new(w, h);
    for (i, px) in img.pixels().as_chunks::<4>().0.iter().enumerate() {
        let enc = |v: f32| v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0;
        let mut c = [enc(px[0]), enc(px[1]), enc(px[2])];
        for (m, tint) in [
            (&skin, [255.0, 0.0, 0.0]),
            (&hair, [0.0, 80.0, 255.0]),
            (&lips, [0.0, 255.0, 0.0]),
        ] {
            let a = m[i] * 0.45;
            for k in 0..3 {
                c[k] = c[k] * (1.0 - a) + tint[k] * a;
            }
        }
        rgb.put_pixel(i as u32 % w, i as u32 / w, image::Rgb(c.map(|v| v as u8)));
    }
    image::DynamicImage::ImageRgb8(rgb)
        .resize(1200, 1200, image::imageops::FilterType::Triangle)
        .save(out)
        .unwrap();
}
