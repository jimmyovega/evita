//! 478 face landmarks + iris (#102) with MediaPipe Face Landmarker (Apache-2.0),
//! converted to ONNX on each computer by `models/convert/mediapipe_face_landmarker.py`.
//!
//! Each detected face (#101) becomes one short run: a 256×256 crop centred on
//! the face box, `CROP_SCALE` times its longer side, rotated so the eyes are
//! level, as the public MediaPipe pipeline describes. The model returns 478
//! points (x, y in crop pixels, z relative depth at the same scale) and a face
//! presence score; points are mapped back to upright image pixels.
//!
//! Points 468–472 and 473–477 are the two irises (centre, then four points
//! on the iris edge), in MediaPipe's published mesh order.
//!
//! The detector's eye keypoints can misread the tilt of a three-quarter face
//! with hair over an eye by 20° either way (#132), and the model corrects only
//! part of a crooked crop. So, as MediaPipe's own tracking does, the crop is
//! rebuilt from the mesh's own eye line and the model runs again
//! ([`recrop`]), up to [`MAX_PASSES`] times, while that line still turns by
//! more than [`RECROP_DEGREES`].

use crate::ImageId;
use crate::cache::Entry;
use crate::face::{Face, FaceDetections};
use crate::geom::{Affine, Point};
use crate::preprocess::{InputSpec, box_downscale, warp_to_tensor};
use crate::runner::{AnalyzeError, Analyzer, Photo, RunCtx};
use evita_core::ImageF32;
use evita_ml::Session;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// Model name in `models/manifest.toml`.
pub const LANDMARKER_MODEL: &str = "mediapipe_face_landmarker";
/// Cache task name.
pub const LANDMARKS_TASK: &str = "face-landmarks";
/// Points per face.
pub const MESH_POINTS: usize = 478;

const SIDE: u32 = 256;
/// Crop side relative to the detector box's longer side.
pub const CROP_SCALE: f32 = 1.5;
/// Bump when the crop or mapping changes.
const PREPROC_VERSION: u32 = 2;
/// Re-crop when the mesh's eye line differs from the crop's by more than
/// this (#132).
pub const RECROP_DEGREES: f64 = 3.0;
/// Most landmark runs per face (the first plus re-crops).
pub const MAX_PASSES: usize = 3;
/// A re-cropped mesh is kept unless its presence drops by more than this.
const PRESENCE_SLACK: f32 = 0.05;
/// Mesh points of the two eyes (corner pairs): subject's right, then left,
/// matching the detector's keypoints 0 and 1.
const RIGHT_EYE: [usize; 2] = [33, 133];
const LEFT_EYE: [usize; 2] = [362, 263];

/// One face's mesh, in upright image pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceMesh {
    /// Index into the [`FaceDetections`] the mesh was computed from.
    pub face: usize,
    /// 478 points: x, y in image pixels, z relative depth (same scale as x,
    /// smaller = nearer the camera).
    pub points: Vec<[f32; 3]>,
    /// 0..1: how sure the model is that the crop shows a face. Detector false
    /// positives (a hand, a pattern) score low here.
    pub presence: f32,
    /// The subject's right and left iris.
    pub irises: [Iris; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Iris {
    pub center: Point,
    /// Mean distance from the centre to the four edge points, in pixels.
    pub radius: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceLandmarks {
    pub width: u32,
    pub height: u32,
    /// One mesh per detected face, in detection order.
    pub meshes: Vec<FaceMesh>,
}

impl FaceLandmarks {
    /// Meshes the model believes are faces.
    pub fn confident(&self, min_presence: f32) -> impl Iterator<Item = &FaceMesh> {
        self.meshes
            .iter()
            .filter(move |m| m.presence >= min_presence)
    }
}

/// The landmark analyser. It needs each photo's detections, so build it after
/// the detection batch: `FaceLandmarker::new(detector_sha, detections)`.
#[derive(Debug, Clone)]
pub struct FaceLandmarker {
    detections: HashMap<ImageId, FaceDetections>,
    version: u32,
}

impl FaceLandmarker {
    /// `detector_sha256` is the detector model's pinned hash: landmarks are
    /// cached per detector, so a new detector recomputes them.
    pub fn new(detector_sha256: &str, detections: HashMap<ImageId, FaceDetections>) -> Self {
        let h = Sha256::new()
            .chain_update(PREPROC_VERSION.to_le_bytes())
            .chain_update(detector_sha256.as_bytes())
            .finalize();
        Self {
            detections,
            version: u32::from_le_bytes([h[0], h[1], h[2], h[3]]),
        }
    }
}

const INPUT: InputSpec = InputSpec {
    width: SIDE,
    height: SIDE,
    bgr: false,
    srgb: true,
    range: 1.0,
    mean: [0.0; 3],
    std: [1.0; 3],
    pad: 0.0,
};

/// Image → crop for one face: centred on the box, eyes level.
pub fn face_crop(face: &Face) -> Affine {
    let [re, le, ..] = face.keypoints;
    let side = face.rect.w.max(face.rect.h) * CROP_SCALE;
    Affine::aligned_crop(face.rect.center(), eye_angle(re, le), side, SIDE)
}

/// Angle of the line from the subject's right eye to the left one, radians.
pub fn eye_angle(right: Point, left: Point) -> f64 {
    f64::from(left.y - right.y).atan2(f64::from(left.x - right.x))
}

fn mean_of(points: &[[f32; 3]], idx: &[usize]) -> Point {
    let n = idx.len() as f32;
    let (x, y) = idx.iter().fold((0.0, 0.0), |(x, y), &i| {
        (x + points[i][0], y + points[i][1])
    });
    Point::new(x / n, y / n)
}

impl FaceMesh {
    /// The mesh's eye centres (subject's right, left), from the eye corners.
    pub fn eye_centres(&self) -> (Point, Point) {
        (
            mean_of(&self.points, &RIGHT_EYE),
            mean_of(&self.points, &LEFT_EYE),
        )
    }

    /// The mesh's own eye line, radians (see [`eye_angle`]).
    pub fn eye_angle(&self) -> f64 {
        let (r, l) = self.eye_centres();
        eye_angle(r, l)
    }
}

/// Image → crop rebuilt from a mesh (#132): the same size as the detector
/// crop, turned to the mesh's eye line and centred on the middle of its
/// points. `None` when the mesh is too unsure to steer the crop.
pub fn recrop(mesh: &FaceMesh, side: f32) -> Option<Affine> {
    if mesh.presence < crate::scene::MIN_PRESENCE {
        return None;
    }
    let (mut lo, mut hi) = (
        Point::new(f32::MAX, f32::MAX),
        Point::new(f32::MIN, f32::MIN),
    );
    for p in &mesh.points {
        lo = Point::new(lo.x.min(p[0]), lo.y.min(p[1]));
        hi = Point::new(hi.x.max(p[0]), hi.y.max(p[1]));
    }
    let centre = Point::new((lo.x + hi.x) / 2.0, (lo.y + hi.y) / 2.0);
    Some(Affine::aligned_crop(centre, mesh.eye_angle(), side, SIDE))
}

/// Difference of two angles in degrees, folded into 0..180.
fn degrees_apart(a: f64, b: f64) -> f64 {
    let d = (a - b).to_degrees().rem_euclid(360.0);
    d.min(360.0 - d)
}

/// The crop's eye line: the angle that maps to level in it.
fn crop_angle(crop: &Affine) -> Option<f64> {
    let back = crop.inverse()?;
    let (a, b) = (
        back.apply(Point::new(0.0, 0.0)),
        back.apply(Point::new(1.0, 0.0)),
    );
    Some(eye_angle(a, b))
}

/// Whether to run again on `next` after a mesh found on `crop`.
fn should_recrop(crop: &Affine, next: &Affine) -> bool {
    match (crop_angle(crop), crop_angle(next)) {
        (Some(a), Some(b)) => degrees_apart(a, b) > RECROP_DEGREES,
        _ => false,
    }
}

/// Keep a re-cropped mesh over the one before unless it is clearly less sure.
fn keep_recropped(before: &FaceMesh, after: &FaceMesh) -> bool {
    after.presence + PRESENCE_SLACK >= before.presence
}

impl Analyzer for FaceLandmarker {
    type Meta = FaceLandmarks;

    fn task(&self) -> &str {
        LANDMARKS_TASK
    }
    fn model(&self) -> &str {
        LANDMARKER_MODEL
    }
    fn preproc_version(&self) -> u32 {
        self.version
    }
    fn tiles(&self) -> &[u32] {
        &[SIDE]
    }

    fn analyze(
        &self,
        session: &mut dyn Session,
        photo: &Photo<'_>,
        ctx: &RunCtx<'_>,
    ) -> Result<Entry<FaceLandmarks>, AnalyzeError> {
        let img = photo.image;
        let det = self
            .detections
            .get(photo.id)
            .ok_or_else(|| AnalyzeError::Output("no face detections for this photo".into()))?;
        if (det.width, det.height) != (img.width(), img.height()) {
            return Err(AnalyzeError::Output(
                "detections were made on a different image size".into(),
            ));
        }
        let mut meshes = Vec::with_capacity(det.faces.len());
        // One prefiltered copy per shrink factor, shared by the faces that need it.
        let mut shrunk: HashMap<u32, ImageF32> = HashMap::new();
        for (i, face) in det.faces.iter().enumerate() {
            ctx.cancel.check()?;
            let side = face.rect.w.max(face.rect.h) * CROP_SCALE;
            let factor = (side / SIDE as f32).floor() as u32;
            let (src, image_to_src) = if factor >= 2 {
                let small = shrunk
                    .entry(factor)
                    .or_insert_with(|| box_downscale(img, factor));
                let s = 1.0 / f64::from(factor);
                (&*small, Affine::scale_translate(s, s, 0.0, 0.0))
            } else {
                (img, Affine::scale_translate(1.0, 1.0, 0.0, 0.0))
            };
            let src_to_image = image_to_src
                .inverse()
                .ok_or_else(|| AnalyzeError::Output("degenerate prefilter".into()))?;
            let mut run = |crop: &Affine| -> Result<FaceMesh, AnalyzeError> {
                let input = warp_to_tensor(src, &src_to_image.then(crop), &INPUT)?;
                let outputs = session.run(&[input])?;
                decode(i, &outputs, crop, side)
            };
            let mut crop = face_crop(face);
            let mut mesh = run(&crop)?;
            for _ in 1..MAX_PASSES {
                let Some(next) = recrop(&mesh, side) else {
                    break;
                };
                if !should_recrop(&crop, &next) {
                    break;
                }
                ctx.cancel.check()?;
                let again = run(&next)?;
                if !keep_recropped(&mesh, &again) {
                    break;
                }
                (crop, mesh) = (next, again);
            }
            meshes.push(mesh);
        }
        Ok(Entry {
            meta: FaceLandmarks {
                width: img.width(),
                height: img.height(),
                meshes,
            },
            planes: Vec::new(),
        })
    }
}

/// Model outputs for one crop → a mesh in image pixels.
/// Outputs: `[1,1,1,1434]` points, `[1,1,1,1]` face-presence logit, `[1,1]`
/// (a 0..1 score that is not face presence; unused).
pub fn decode(
    face: usize,
    outputs: &[evita_ml::Tensor],
    image_to_crop: &Affine,
    side: f32,
) -> Result<FaceMesh, AnalyzeError> {
    let [pts, presence, _] = outputs else {
        return Err(AnalyzeError::Output(format!(
            "expected 3 outputs, got {}",
            outputs.len()
        )));
    };
    if pts.data().len() != MESH_POINTS * 3 || presence.data().len() != 1 {
        return Err(AnalyzeError::Output(format!(
            "unexpected output shapes {:?} / {:?}",
            pts.shape(),
            presence.shape()
        )));
    }
    let to_image = image_to_crop
        .inverse()
        .ok_or_else(|| AnalyzeError::Output("degenerate crop".into()))?;
    let z_scale = side / SIDE as f32;
    let points: Vec<[f32; 3]> = pts
        .data()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let q = to_image.apply(Point::new(p[0], p[1]));
            [q.x, q.y, p[2] * z_scale]
        })
        .collect();
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err(AnalyzeError::Output("non-finite landmark".into()));
    }
    let logit = presence.data()[0];
    let presence = if logit.is_nan() {
        0.0
    } else {
        1.0 / (1.0 + (-logit).exp())
    };
    let iris = |c: usize| {
        let center = Point::new(points[c][0], points[c][1]);
        let radius = (1..=4)
            .map(|k| center.dist(Point::new(points[c + k][0], points[c + k][1])))
            .sum::<f32>()
            / 4.0;
        Iris { center, radius }
    };
    Ok(FaceMesh {
        face,
        irises: [iris(468), iris(473)],
        points,
        presence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Rect;
    use evita_ml::Tensor;

    fn outputs(points: Vec<f32>, logit: f32) -> Vec<Tensor> {
        vec![
            Tensor::new(vec![1, 1, 1, MESH_POINTS * 3], points).unwrap(),
            Tensor::new(vec![1, 1, 1, 1], vec![logit]).unwrap(),
            Tensor::new(vec![1, 1], vec![0.5]).unwrap(),
        ]
    }

    #[test]
    fn decode_maps_crop_pixels_back_and_scores_presence() {
        // Crop: 512-px side centred on (1000, 500), no rotation → 2 image px per crop px.
        let crop = Affine::aligned_crop(Point::new(1000.0, 500.0), 0.0, 512.0, SIDE);
        let mut pts = vec![0.0; MESH_POINTS * 3];
        for (i, p) in pts.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            p.copy_from_slice(&[128.0, 128.0, i as f32 * 0.01]);
        }
        // Iris 468: centre (100, 100), edge points 5 crop px away.
        for (k, (dx, dy)) in [(0.0, 0.0), (5.0, 0.0), (-5.0, 0.0), (0.0, 5.0), (0.0, -5.0)]
            .into_iter()
            .enumerate()
        {
            pts[(468 + k) * 3] = 100.0 + dx;
            pts[(468 + k) * 3 + 1] = 100.0 + dy;
        }
        let m = decode(3, &outputs(pts, 4.0), &crop, 512.0).unwrap();
        assert_eq!(m.face, 3);
        assert!((m.points[0][0] - 1000.0).abs() < 1e-3 && (m.points[0][1] - 500.0).abs() < 1e-3);
        assert!(
            (m.points[10][2] - 0.2).abs() < 1e-5,
            "z scales with the crop"
        );
        assert!((m.irises[0].center.x - (1000.0 - 56.0)).abs() < 1e-3);
        assert!((m.irises[0].radius - 10.0).abs() < 1e-3);
        assert!((m.presence - 1.0 / (1.0 + (-4.0f32).exp())).abs() < 1e-6);
        assert_eq!(
            decode(
                0,
                &outputs(vec![0.0; MESH_POINTS * 3], f32::NAN),
                &crop,
                512.0
            )
            .unwrap()
            .presence,
            0.0
        );
    }

    #[test]
    fn decode_rejects_bad_outputs() {
        let crop = Affine::aligned_crop(Point::new(0.0, 0.0), 0.0, 256.0, SIDE);
        let mut bad = vec![0.0; MESH_POINTS * 3];
        bad[7] = f32::INFINITY;
        assert!(decode(0, &outputs(bad, 0.0), &crop, 256.0).is_err());
        let short = vec![Tensor::new(vec![1, 3], vec![0.0; 3]).unwrap()];
        assert!(decode(0, &short, &crop, 256.0).is_err());
        let mut wrong = outputs(vec![0.0; MESH_POINTS * 3], 0.0);
        wrong[0] = Tensor::new(vec![1, 6], vec![0.0; 6]).unwrap();
        assert!(decode(0, &wrong, &crop, 256.0).is_err());
    }

    #[test]
    fn crop_levels_the_eyes() {
        let face = Face {
            rect: Rect::new(0.0, 0.0, 100.0, 100.0),
            // Eyes tilted 30° clockwise on screen.
            keypoints: [
                Point::new(30.0, 40.0),
                Point::new(30.0 + 40.0 * 0.866, 40.0 + 40.0 * 0.5),
                Point::new(50.0, 60.0),
                Point::new(35.0, 75.0),
                Point::new(65.0, 75.0),
            ],
            score: 0.9,
        };
        let t = face_crop(&face);
        let (a, b) = (t.apply(face.keypoints[0]), t.apply(face.keypoints[1]));
        assert!(
            (a.y - b.y).abs() < 1e-3,
            "eyes level in the crop: {a:?} {b:?}"
        );
        assert!(a.x < b.x, "no mirror");
        let c = t.apply(face.rect.center());
        assert!((c.x - 128.0).abs() < 1e-3 && (c.y - 128.0).abs() < 1e-3);
    }

    #[test]
    fn cache_version_depends_on_detector() {
        let a = FaceLandmarker::new("aa", HashMap::new());
        let b = FaceLandmarker::new("bb", HashMap::new());
        assert_ne!(a.preproc_version(), b.preproc_version());
        assert_eq!(
            a.preproc_version(),
            FaceLandmarker::new("aa", HashMap::new()).preproc_version()
        );
    }
}
