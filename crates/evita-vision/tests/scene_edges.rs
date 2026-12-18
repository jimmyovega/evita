//! Edge inputs through the whole scene pipeline (#38): no face, a 64 px
//! headshot, monochrome, twelve faces, an extreme strip, 50 MP. Every stage
//! runs without failing, faces get one mesh and one parse each, and every
//! coordinate refers to the photo. Needs `cargo xtask fetch-models` (and the
//! BiSeNet conversion) and `cargo xtask fetch-fixtures`; skips without them.

use evita_core::ImageF32;
use evita_ml::{Manifest, ModelStore};
use evita_vision::{CancelToken, ImageId, Photo, Runner, Scene, analyze_scenes, box_downscale};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn ready() -> Option<(Runner, ModelStore, ImageF32)> {
    let manifest = Manifest::load(&root().join("models/manifest.toml")).unwrap();
    let store = ModelStore::new(manifest, root().join("models/cache"));
    let models = [
        evita_vision::YUNET_MODEL,
        evita_vision::LANDMARKER_MODEL,
        evita_vision::PARSING_MODEL,
        evita_vision::MATTE_MODEL,
        evita_vision::POSE_MODEL,
    ];
    if models.iter().any(|m| store.load(m).is_err()) {
        eprintln!("skipped: models not available");
        return None;
    }
    let path = root().join("tests/fixtures/cache/brunette-woman-portrait-unsplash.jpg");
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("skipped: no fixtures");
        return None;
    };
    let img = evita_io::decode_bytes(&bytes, &Default::default())
        .unwrap()
        .image;
    Some((Runner::from_env().unwrap(), store, img))
}

fn scene(runner: &Runner, store: &ModelStore, img: &ImageF32) -> Scene {
    let id = ImageId::of_bytes(&img.width().to_le_bytes());
    let r = analyze_scenes(
        runner,
        store,
        None,
        &[Photo {
            id: &id,
            image: img,
        }],
        &CancelToken::default(),
        |_| {},
    );
    r.scenes.into_iter().next().unwrap()
}

/// The checks every input must pass; returns the face count.
fn check(what: &str, s: &Scene, img: &ImageF32) -> usize {
    assert!(
        s.failures.is_empty(),
        "{what}: failed stages {:?}",
        s.failures
    );
    let (w, h) = (img.width(), img.height());
    let near = |x: f32, y: f32| {
        x.is_finite()
            && y.is_finite()
            && (-0.5 * w as f32..=1.5 * w as f32).contains(&x)
            && (-0.5 * h as f32..=1.5 * h as f32).contains(&y)
    };
    let faces = s.faces.as_ref().expect("faces");
    assert_eq!((faces.width, faces.height), (w, h), "{what}: face frame");
    for f in &faces.faces {
        assert!(f.rect.x >= -0.5 && f.rect.y >= -0.5, "{what}: box");
        assert!(f.rect.x + f.rect.w <= w as f32 + 0.5, "{what}: box");
        assert!(f.rect.y + f.rect.h <= h as f32 + 0.5, "{what}: box");
        assert!(
            f.keypoints.iter().all(|k| near(k.x, k.y)),
            "{what}: keypoints"
        );
    }
    let n = faces.faces.len();
    let lm = s.landmarks.as_ref().expect("landmarks");
    assert_eq!(lm.meshes.len(), n, "{what}: one mesh per face");
    for m in &lm.meshes {
        assert_eq!(m.points.len(), 478, "{what}");
        assert!(m.points.iter().all(|p| near(p[0], p[1])), "{what}: mesh");
    }
    let parsing = s.parsing.as_ref().expect("parsing");
    assert_eq!(parsing.meta.faces.len(), n, "{what}: one parse per face");
    assert_eq!(parsing.planes.len(), n, "{what}: one label plane per face");
    let matte = s.matte.as_ref().expect("matte");
    assert_eq!(
        (matte.meta.width, matte.meta.height),
        (w, h),
        "{what}: matte frame"
    );
    assert!(
        matte.planes.iter().all(|p| !p.data().is_empty()),
        "{what}: matte"
    );
    let poses = s.poses.as_ref().expect("poses");
    assert_eq!((poses.width, poses.height), (w, h), "{what}: pose frame");
    for p in &poses.people {
        assert!(p.points.iter().all(|q| near(q[0], q[1])), "{what}: pose");
    }
    eprintln!(
        "{what} ({w}x{h}): {n} faces, {} confident meshes, {} people",
        lm.meshes.iter().filter(|m| m.presence > 0.5).count(),
        poses.people.len()
    );
    n
}

fn grey(w: u32, h: u32) -> ImageF32 {
    let mut img = ImageF32::new(w, h).unwrap();
    for y in 0..h {
        for x in 0..w {
            img.set(x, y, [0.18, 0.18, 0.18, 1.0]);
        }
    }
    img
}

#[test]
fn edge_inputs_through_every_stage() {
    let Some((runner, store, img)) = ready() else {
        return;
    };
    // No face at all, and an extreme strip.
    assert_eq!(
        check(
            "grey",
            &scene(&runner, &store, &grey(640, 480)),
            &grey(640, 480)
        ),
        0
    );
    let strip = grey(4000, 60);
    let s = scene(&runner, &store, &strip);
    assert_eq!(check("strip", &s, &strip), 0);
    // Regression: the matte marks the strip's end, but no pose has nothing
    // visible.
    assert!(
        s.poses.as_ref().unwrap().people.is_empty(),
        "strip: a person"
    );
    // A 64 px wide headshot.
    let tiny = box_downscale(&img, img.width() / 64);
    check("64 px", &scene(&runner, &store, &tiny), &tiny);
    // Monochrome.
    let mut mono = img.clone();
    for px in mono.pixels_mut().as_chunks_mut::<4>().0 {
        let y = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
        px[..3].fill(y);
    }
    assert_eq!(
        check("monochrome", &scene(&runner, &store, &mono), &mono),
        1
    );
    // Twelve faces: a 4×3 mosaic of the headshot.
    let small = box_downscale(&img, 4);
    let (sw, sh) = (small.width(), small.height());
    let mut grid = ImageF32::new(sw * 4, sh * 3).unwrap();
    for ty in 0..3 {
        for tx in 0..4 {
            for y in 0..sh {
                for x in 0..sw {
                    grid.set(tx * sw + x, ty * sh + y, small.get(x, y));
                }
            }
        }
    }
    let n = check("12 faces", &scene(&runner, &store, &grid), &grid);
    assert!(n >= 10, "mosaic: {n} of 12 faces");
}

/// 50 MP through every stage (tiling, prefilters). About 3 GB of RAM: run in
/// release, `cargo test --release -p evita-vision --test scene_edges -- --ignored`.
#[test]
#[ignore = "50 MP: run in release"]
fn fifty_megapixels_through_every_stage() {
    let Some((runner, store, img)) = ready() else {
        return;
    };
    let (w, h) = (8660u32, 5773u32);
    let mut big = ImageF32::new(w, h).unwrap();
    let (sw, sh) = (img.width(), img.height());
    for y in 0..h {
        let sy = (u64::from(y) * u64::from(sh) / u64::from(h)) as u32;
        for x in 0..w {
            let sx = (u64::from(x) * u64::from(sw) / u64::from(w)) as u32;
            big.set(x, y, img.get(sx, sy));
        }
    }
    assert_eq!(check("50 MP", &scene(&runner, &store, &big), &big), 1);
}
