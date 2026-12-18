//! Whole-body pose (#105): 133 keypoints per person with DWPose (RTMPose-l,
//! 384×288, COCO-WholeBody order), from the authors' own ONNX export.
//!
//! DWPose is top-down: it needs a box per person. M3 has no person detector;
//! boxes come from the matte (#104) and the face boxes (#101):
//! - each connected region of the matte (alpha ≥ 0.5) that is big enough is a
//!   person, or several people when it holds several faces (a couple who
//!   touch): then each face gets its own box, a column of the region around
//!   that face, split halfway between neighbouring faces. A split pose is
//!   kept only if its nose lands in its face box; with fewer than two kept
//!   (a "face" on a hand or a print), the region is one person;
//! - with no matte region, a confident face alone gives no box (the body's
//!   extent is unknown), so a photo without a person returns no poses.
//!
//! Each box is padded by 1.25 and widened or heightened to the model's 3:4,
//! as upstream does. The model returns SimCC distributions along x and y; a
//! point's location is the argmax of each (at half-pixel resolution) and its
//! score the smaller of the two peaks, as in mmpose. Scores are not
//! probabilities; upstream keeps points above 0.3.

use crate::ImageId;
use crate::cache::Entry;
use crate::face::FaceDetections;
use crate::geom::{Affine, Point, Rect};
use crate::matte::Matte;
use crate::preprocess::{InputSpec, box_downscale, warp_to_tensor};
use crate::runner::{AnalyzeError, Analyzer, Photo, RunCtx};
use evita_core::ImageF32;
use evita_ml::Session;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// Model name in `models/manifest.toml`.
pub const POSE_MODEL: &str = "dwpose_wholebody";
/// Cache task name.
pub const POSE_TASK: &str = "pose";
/// Keypoints per person (COCO-WholeBody: 17 body, 6 feet, 68 face, 21 + 21 hands).
pub const POSE_POINTS: usize = 133;
/// Upstream's threshold for a visible point.
pub const VISIBLE: f32 = 0.3;

const IN_W: u32 = 288;
const IN_H: u32 = 384;
/// SimCC bins per input pixel.
const SPLIT: f32 = 2.0;
const PADDING: f32 = 1.25;
/// A matte region smaller than this fraction of the image is not a person.
const MIN_REGION: f32 = 0.01;
/// Faces below this score don't split a region.
const FACE_SCORE: f32 = 0.8;
const MAX_PEOPLE: usize = 16;
/// A pose needs at least this many of the 17 body points visible; fewer is
/// a matte false positive (#38: a 4000x60 grey strip gave a "person" with
/// 0 of 133 points visible).
const MIN_BODY_POINTS: usize = 3;
/// Bump when the boxes, the crop, the decoding or the filtering change.
const PREPROC_VERSION: u32 = 3;

/// Keypoint index ranges in COCO-WholeBody order.
pub mod parts {
    use std::ops::Range;
    pub const BODY: Range<usize> = 0..17;
    pub const FEET: Range<usize> = 17..23;
    pub const FACE: Range<usize> = 23..91;
    pub const LEFT_HAND: Range<usize> = 91..112;
    pub const RIGHT_HAND: Range<usize> = 112..133;
    pub const NOSE: usize = 0;
    pub const LEFT_EYE: usize = 1;
    pub const RIGHT_EYE: usize = 2;
    pub const LEFT_SHOULDER: usize = 5;
    pub const RIGHT_SHOULDER: usize = 6;
    pub const LEFT_HIP: usize = 11;
    pub const RIGHT_HIP: usize = 12;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersonPose {
    /// The person box the pose was computed in (image pixels, before padding).
    pub bbox: Rect,
    /// 133 points: x, y in upright image pixels, and score (see [`VISIBLE`]).
    pub points: Vec<[f32; 3]>,
}

impl PersonPose {
    pub fn point(&self, i: usize) -> Option<Point> {
        let p = self.points.get(i)?;
        (p[2] >= VISIBLE).then(|| Point::new(p[0], p[1]))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Poses {
    pub width: u32,
    pub height: u32,
    pub people: Vec<PersonPose>,
}

/// The pose analyser. It needs each photo's matte and face detections, so
/// build it after those batches.
#[derive(Debug, Clone)]
pub struct PoseEstimator {
    inputs: HashMap<ImageId, (Entry<Matte>, FaceDetections)>,
    version: u32,
}

impl PoseEstimator {
    /// `matte_sha256` and `detector_sha256` are those models' pinned hashes:
    /// poses are cached per box source, so a new matte or detector recomputes.
    pub fn new(
        matte_sha256: &str,
        detector_sha256: &str,
        inputs: HashMap<ImageId, (Entry<Matte>, FaceDetections)>,
    ) -> Self {
        let h = Sha256::new()
            .chain_update(PREPROC_VERSION.to_le_bytes())
            .chain_update(matte_sha256.as_bytes())
            .chain_update(b"|")
            .chain_update(detector_sha256.as_bytes())
            .finalize();
        Self {
            inputs,
            version: u32::from_le_bytes([h[0], h[1], h[2], h[3]]),
        }
    }
}

const INPUT: InputSpec = InputSpec {
    width: IN_W,
    height: IN_H,
    bgr: false,
    srgb: true,
    range: 255.0,
    mean: [123.675, 116.28, 103.53],
    std: [58.395, 57.12, 57.375],
    pad: 0.0,
};

/// Bounding boxes (in plane pixels) of the 4-connected regions where the
/// plane is ≥ 0.5, largest first, ignoring regions under `min_pixels`.
fn regions(plane: &crate::mask::MaskPlane, min_pixels: usize) -> Vec<(Rect, usize)> {
    let (w, h) = (plane.width() as usize, plane.height() as usize);
    let on = |i: usize| plane.data()[i] >= 128;
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if seen[start] || !on(start) {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let (mut x0, mut y0, mut x1, mut y1, mut n) = (w, h, 0, 0, 0usize);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            n += 1;
            let mut visit = |j: usize| {
                if !seen[j] && on(j) {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        if n >= min_pixels {
            let r = Rect::new(
                x0 as f32,
                y0 as f32,
                (x1 + 1 - x0) as f32,
                (y1 + 1 - y0) as f32,
            );
            out.push((r, n));
        }
    }
    out.sort_by_key(|r| std::cmp::Reverse(r.1));
    out
}

/// One person-shaped region of the matte, in image pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonRegion {
    /// The whole region.
    pub bbox: Rect,
    /// When the region holds two or more confident faces: one column of the
    /// region per face, with that face's box. Empty otherwise.
    pub split: Vec<(Rect, Rect)>,
}

/// Person regions from the matte, largest first, each with a split per face
/// when it holds several confident faces.
pub fn person_boxes(matte: &Entry<Matte>, faces: &FaceDetections) -> Vec<PersonRegion> {
    let Some(plane) = matte.planes.first() else {
        return Vec::new();
    };
    let sx = matte.meta.width as f32 / plane.width() as f32;
    let sy = matte.meta.height as f32 / plane.height() as f32;
    let min = ((plane.width() * plane.height()) as f32 * MIN_REGION) as usize;
    let fx = matte.meta.width as f32 / faces.width.max(1) as f32;
    let fy = matte.meta.height as f32 / faces.height.max(1) as f32;
    let face_rects: Vec<Rect> = faces
        .faces
        .iter()
        .filter(|f| f.score >= FACE_SCORE)
        .map(|f| Rect::new(f.rect.x * fx, f.rect.y * fy, f.rect.w * fx, f.rect.h * fy))
        .collect();
    let mut out = Vec::new();
    for (r, _) in regions(plane, min.max(1)) {
        let r = Rect::new(r.x * sx, r.y * sy, r.w * sx, r.h * sy);
        let mut inside: Vec<Rect> = face_rects
            .iter()
            .filter(|f| {
                let c = f.center();
                c.x >= r.x && c.x < r.x + r.w && c.y >= r.y && c.y < r.y + r.h
            })
            .copied()
            .collect();
        let mut split = Vec::new();
        if inside.len() >= 2 {
            inside.sort_by(|a, b| a.center().x.total_cmp(&b.center().x));
            let cx: Vec<f32> = inside.iter().map(|f| f.center().x).collect();
            for (k, face) in inside.iter().enumerate() {
                let left = if k == 0 {
                    r.x
                } else {
                    (cx[k - 1] + cx[k]) / 2.0
                };
                let right = if k + 1 == cx.len() {
                    r.x + r.w
                } else {
                    (cx[k] + cx[k + 1]) / 2.0
                };
                split.push((Rect::new(left, r.y, right - left, r.h), *face));
            }
        }
        out.push(PersonRegion { bbox: r, split });
    }
    out.truncate(MAX_PEOPLE);
    out
}

/// A split pose belongs to its face when its nose is visible and inside the
/// face box.
fn nose_in(points: &[[f32; 3]], face: &Rect) -> bool {
    let n = points[parts::NOSE];
    n[2] >= VISIBLE
        && n[0] >= face.x
        && n[0] <= face.x + face.w
        && n[1] >= face.y
        && n[1] <= face.y + face.h
}

/// Image → model input for one box: padded, aspect fixed to 3:4, centred.
pub fn pose_crop(bbox: &Rect) -> (Affine, f32) {
    let c = bbox.center();
    let (w, h) = (bbox.w * PADDING, bbox.h * PADDING);
    // Only the width sets the scale: the height follows from 3:4.
    let w = w.max(h * IN_W as f32 / IN_H as f32);
    let s = f64::from(IN_W) / f64::from(w.max(1e-3));
    let t = Affine::scale_translate(
        s,
        s,
        f64::from(IN_W) / 2.0 - f64::from(c.x) * s,
        f64::from(IN_H) / 2.0 - f64::from(c.y) * s,
    );
    (t, w)
}

impl Analyzer for PoseEstimator {
    type Meta = Poses;

    fn task(&self) -> &str {
        POSE_TASK
    }
    fn model(&self) -> &str {
        POSE_MODEL
    }
    fn preproc_version(&self) -> u32 {
        self.version
    }
    fn tiles(&self) -> &[u32] {
        &[IN_H]
    }

    fn analyze(
        &self,
        session: &mut dyn Session,
        photo: &Photo<'_>,
        ctx: &RunCtx<'_>,
    ) -> Result<Entry<Poses>, AnalyzeError> {
        let img = photo.image;
        let (matte, faces) = self
            .inputs
            .get(photo.id)
            .ok_or_else(|| AnalyzeError::Output("no matte or faces for this photo".into()))?;
        if (matte.meta.width, matte.meta.height) != (img.width(), img.height()) {
            return Err(AnalyzeError::Output(
                "the matte was made on a different image size".into(),
            ));
        }
        let mut shrunk: HashMap<u32, ImageF32> = HashMap::new();
        let mut run = |bbox: &Rect| -> Result<Vec<[f32; 3]>, AnalyzeError> {
            ctx.cancel.check()?;
            let (crop, side) = pose_crop(bbox);
            let factor = (side / IN_W as f32).floor() as u32;
            let (src, image_to_src) = if factor >= 2 {
                let small = shrunk
                    .entry(factor)
                    .or_insert_with(|| box_downscale(img, factor));
                let s = 1.0 / f64::from(factor);
                (&*small, Affine::scale_translate(s, s, 0.0, 0.0))
            } else {
                (img, Affine::IDENTITY)
            };
            let src_to_crop = image_to_src
                .inverse()
                .ok_or_else(|| AnalyzeError::Output("degenerate prefilter".into()))?
                .then(&crop);
            let input = warp_to_tensor(src, &src_to_crop, &INPUT)?;
            let outputs = session.run(&[input])?;
            decode(&outputs, &crop)
        };
        let mut people = Vec::new();
        for region in person_boxes(matte, faces) {
            // Several faces in one region (people touching): one pose per
            // face, kept only if it lands on its face. A face box on a hand
            // or a print leaves fewer than two, and the region is one person.
            let mut split = Vec::new();
            for (bbox, face) in &region.split {
                let points = run(bbox)?;
                if nose_in(&points, face) {
                    split.push(PersonPose {
                        bbox: *bbox,
                        points,
                    });
                }
            }
            if split.len() >= 2 {
                people.extend(split);
            } else {
                let points = run(&region.bbox)?;
                people.push(PersonPose {
                    bbox: region.bbox,
                    points,
                });
            }
        }
        people.retain(|p| {
            p.points[..17].iter().filter(|q| q[2] >= VISIBLE).count() >= MIN_BODY_POINTS
        });
        people.truncate(MAX_PEOPLE);
        Ok(Entry {
            meta: Poses {
                width: img.width(),
                height: img.height(),
                people,
            },
            planes: Vec::new(),
        })
    }
}

/// SimCC outputs `[1, 133, 576]` (x) and `[1, 133, 768]` (y) → 133 points in
/// image pixels with scores.
pub fn decode(
    outputs: &[evita_ml::Tensor],
    image_to_input: &Affine,
) -> Result<Vec<[f32; 3]>, AnalyzeError> {
    let [sx, sy] = outputs else {
        return Err(AnalyzeError::Output(format!(
            "expected 2 outputs, got {}",
            outputs.len()
        )));
    };
    let (nx, ny) = (
        (IN_W as f32 * SPLIT) as usize,
        (IN_H as f32 * SPLIT) as usize,
    );
    if sx.data().len() != POSE_POINTS * nx || sy.data().len() != POSE_POINTS * ny {
        return Err(AnalyzeError::Output(format!(
            "unexpected output shapes {:?} / {:?}",
            sx.shape(),
            sy.shape()
        )));
    }
    let to_image = image_to_input
        .inverse()
        .ok_or_else(|| AnalyzeError::Output("degenerate crop".into()))?;
    let argmax = |v: &[f32]| {
        v.iter()
            .copied()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, x)| {
                if x > bv { (i, x) } else { (bi, bv) }
            })
    };
    let mut points = Vec::with_capacity(POSE_POINTS);
    for k in 0..POSE_POINTS {
        let (ix, vx) = argmax(&sx.data()[k * nx..(k + 1) * nx]);
        let (iy, vy) = argmax(&sy.data()[k * ny..(k + 1) * ny]);
        let score = vx.min(vy);
        let score = if score.is_finite() {
            score.max(0.0)
        } else {
            0.0
        };
        let p = to_image.apply(Point::new(ix as f32 / SPLIT, iy as f32 / SPLIT));
        points.push([p.x, p.y, score]);
    }
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::Face;
    use crate::mask::MaskPlane;
    use evita_ml::Tensor;

    fn matte(w: u32, h: u32, mw: u32, mh: u32, on: impl Fn(u32, u32) -> bool) -> Entry<Matte> {
        let data = (0..mh)
            .flat_map(|y| (0..mw).map(move |x| (x, y)))
            .map(|(x, y)| if on(x, y) { 255 } else { 0 })
            .collect();
        Entry {
            meta: Matte {
                width: w,
                height: h,
            },
            planes: vec![MaskPlane::new(mw, mh, data).unwrap()],
        }
    }

    fn face_at(cx: f32, cy: f32) -> Face {
        Face {
            rect: Rect::new(cx - 20.0, cy - 20.0, 40.0, 40.0),
            keypoints: [Point::new(cx, cy); 5],
            score: 0.95,
        }
    }

    fn dets(w: u32, h: u32, faces: Vec<Face>) -> FaceDetections {
        FaceDetections {
            width: w,
            height: h,
            faces,
        }
    }

    #[test]
    fn one_box_per_region_scaled_to_the_image() {
        // Two separate blobs in a 100×50 plane for a 1000×500 image.
        let m = matte(1000, 500, 100, 50, |x, y| {
            (10..30).contains(&x) && (5..45).contains(&y)
                || (60..90).contains(&x) && (10..40).contains(&y)
        });
        let b = person_boxes(&m, &dets(1000, 500, vec![]));
        assert_eq!(b.len(), 2);
        // Largest first: 30×30 = 900 px beats 20×40 = 800 px.
        assert_eq!(b[0].bbox, Rect::new(600.0, 100.0, 300.0, 300.0));
        assert_eq!(b[1].bbox, Rect::new(100.0, 50.0, 200.0, 400.0));
        assert!(b.iter().all(|r| r.split.is_empty()));
    }

    #[test]
    fn tiny_regions_and_empty_mattes_give_no_person() {
        let m = matte(1000, 1000, 100, 100, |x, y| x < 3 && y < 3);
        assert!(person_boxes(&m, &dets(1000, 1000, vec![face_at(10.0, 10.0)])).is_empty());
        let m = matte(1000, 1000, 100, 100, |_, _| false);
        assert!(person_boxes(&m, &dets(1000, 1000, vec![])).is_empty());
    }

    #[test]
    fn a_region_with_two_faces_splits_between_them() {
        // One blob over x 100..900; faces at x 300 and 600 (detections made at
        // half size, so they are scaled).
        let m = matte(1000, 500, 100, 50, |x, y| {
            (10..90).contains(&x) && (5..50).contains(&y)
        });
        let d = dets(500, 250, vec![face_at(150.0, 50.0), face_at(300.0, 50.0)]);
        let r = person_boxes(&m, &d);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].bbox, Rect::new(100.0, 50.0, 800.0, 450.0));
        let b: Vec<Rect> = r[0].split.iter().map(|s| s.0).collect();
        assert_eq!(b.len(), 2);
        // The face boxes come along, scaled to the image.
        assert_eq!(r[0].split[0].1, Rect::new(260.0, 60.0, 80.0, 80.0));
        assert_eq!(b[0].x, 100.0);
        assert!((b[0].x + b[0].w - 450.0).abs() < 1e-3);
        assert!((b[1].x - 450.0).abs() < 1e-3);
        assert!((b[1].x + b[1].w - 900.0).abs() < 1e-3);
        assert_eq!((b[0].y, b[0].h), (50.0, 450.0));
        // A low-score face doesn't split.
        let mut weak = d.clone();
        weak.faces[1].score = 0.5;
        assert!(person_boxes(&m, &weak)[0].split.is_empty());
    }

    #[test]
    fn a_split_pose_must_land_on_its_face() {
        let face = Rect::new(100.0, 100.0, 50.0, 50.0);
        let mut p = vec![[0.0f32; 3]; POSE_POINTS];
        p[parts::NOSE] = [120.0, 130.0, 0.9];
        assert!(nose_in(&p, &face));
        p[parts::NOSE][2] = 0.1;
        assert!(!nose_in(&p, &face), "not visible");
        p[parts::NOSE] = [200.0, 130.0, 0.9];
        assert!(!nose_in(&p, &face), "outside");
    }

    #[test]
    fn crop_pads_and_fixes_the_aspect() {
        // A tall box: height wins, width follows 3:4.
        let (t, side) = pose_crop(&Rect::new(100.0, 100.0, 100.0, 400.0));
        assert!((side - 500.0 * 0.75).abs() < 1e-3);
        let c = t.apply(Point::new(150.0, 300.0));
        assert!((c.x - 144.0).abs() < 1e-3 && (c.y - 192.0).abs() < 1e-3);
        let top = t.apply(Point::new(150.0, 300.0 - 250.0));
        assert!(top.y.abs() < 1e-3, "{top:?}");
        // A wide box: width wins.
        let (t, side) = pose_crop(&Rect::new(0.0, 0.0, 400.0, 100.0));
        assert!((side - 500.0).abs() < 1e-3);
        assert!(t.apply(Point::new(-50.0, 50.0)).x.abs() < 1e-3);
    }

    fn simcc(peaks: &[(usize, usize, f32)]) -> Vec<Tensor> {
        let (nx, ny) = (576, 768);
        let mut x = vec![0.0f32; POSE_POINTS * nx];
        let mut y = vec![0.0f32; POSE_POINTS * ny];
        for (k, &(px, py, v)) in peaks.iter().enumerate() {
            x[k * nx + px] = v;
            y[k * ny + py] = v * 2.0;
        }
        vec![
            Tensor::new(vec![1, POSE_POINTS, nx], x).unwrap(),
            Tensor::new(vec![1, POSE_POINTS, ny], y).unwrap(),
        ]
    }

    #[test]
    fn decode_maps_peaks_to_image_pixels() {
        let (t, _) = pose_crop(&Rect::new(100.0, 100.0, 100.0, 400.0));
        // Point 0 at the input centre (144, 192) → bins (288, 384).
        let mut peaks = vec![(0, 0, 0.0); POSE_POINTS];
        peaks[0] = (288, 384, 0.9);
        peaks[1] = (0, 0, 0.1);
        let p = decode(&simcc(&peaks), &t).unwrap();
        assert_eq!(p.len(), POSE_POINTS);
        assert!((p[0][0] - 150.0).abs() < 1e-2 && (p[0][1] - 300.0).abs() < 1e-2);
        // Score is the smaller peak.
        assert!((p[0][2] - 0.9).abs() < 1e-6);
        let pose = PersonPose {
            bbox: Rect::new(0.0, 0.0, 1.0, 1.0),
            points: p,
        };
        assert!(pose.point(0).is_some());
        assert!(pose.point(1).is_none(), "below the visibility threshold");
        assert!(pose.point(500).is_none());
    }

    #[test]
    fn decode_rejects_bad_outputs() {
        let (t, _) = pose_crop(&Rect::new(0.0, 0.0, 10.0, 10.0));
        assert!(decode(&[], &t).is_err());
        let small = Tensor::new(vec![1, 2, 3], vec![0.0; 6]).unwrap();
        assert!(decode(&[small.clone(), small], &t).is_err());
    }

    #[test]
    fn cache_version_depends_on_the_box_sources() {
        let a = PoseEstimator::new("m", "d", HashMap::new());
        let b = PoseEstimator::new("m", "e", HashMap::new());
        let c = PoseEstimator::new("n", "d", HashMap::new());
        assert_ne!(a.preproc_version(), b.preproc_version());
        assert_ne!(a.preproc_version(), c.preproc_version());
    }
}
