//! Whole-body pose (#105): 133 keypoints per person with DWPose (RTMPose-l,
//! 384×288, COCO-WholeBody order), from the authors' own ONNX export.
//!
//! DWPose is top-down: it needs a box per person. M3 has no person detector;
//! boxes come from the matte (#104) and the face boxes (#101):
//! - each connected region of the matte (alpha ≥ 0.5) that is big enough is a
//!   person, or several people when it holds several faces (a couple who
//!   touch): then each face gets its own person box ([`crate::people`]),
//!   centred on that face and clipped to the region. Boxes of people who
//!   touch overlap (#135: disjoint columns gave each person the other's hand
//!   when it crossed the cut). A split pose is kept only if its nose lands in
//!   its face box; with fewer than two kept (a "face" on a hand or a print),
//!   the region is one person. When two people's poses then put a wrist on
//!   the same spot, the hand goes to the one whose arm is plausible
//!   ([`resolve_hands`]);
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
const MAX_PEOPLE: usize = 16;
/// A pose needs at least this many of the 17 body points visible; fewer is
/// a matte false positive (#38: a 4000x60 grey strip gave a "person" with
/// 0 of 133 points visible).
const MIN_BODY_POINTS: usize = 3;
/// Bump when the boxes, the crop, the decoding or the filtering change.
/// 4: overlapping person boxes, hand claims resolved (#135).
/// 5: the outermost people keep the region out to its edge.
/// 6: of the person box and the column, the pose that sees more of the body.
const PREPROC_VERSION: u32 = 6;
/// Two wrists closer than this (in face widths) are one hand claimed twice.
const SAME_HAND: f32 = 0.35;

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
    /// When the region holds two or more confident faces: one person box per
    /// face (they may overlap), with that face's box. Empty otherwise.
    pub split: Vec<(Rect, Rect)>,
    /// For each of `split`, the column of the region around that face, cut
    /// halfway between neighbouring faces: tried when the pose in the person
    /// box lands on the neighbour's face instead.
    pub columns: Vec<Rect>,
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
    let people = crate::people::people(faces, matte.meta.width, matte.meta.height);
    let mut out = Vec::new();
    for (r, _) in regions(plane, min.max(1)) {
        let r = Rect::new(r.x * sx, r.y * sy, r.w * sx, r.h * sy);
        let inside: Vec<(Rect, Rect)> = people
            .iter()
            .filter(|(f, _)| {
                let c = f.center();
                c.x >= r.x && c.x < r.x + r.w && c.y >= r.y && c.y < r.y + r.h
            })
            .map(|(f, body)| (crate::people::intersect(body, &r), *f))
            .collect();
        let mut split = if inside.len() >= 2 {
            inside
        } else {
            Vec::new()
        };
        // The outermost people keep the region out to its edge on their outer
        // side: a box three face widths wide cuts off broad shoulders or an
        // arm at the frame edge (M3 re-check), which the columns kept.
        if let Some((b, _)) = split.first_mut() {
            *b = Rect::new(r.x, b.y, b.x + b.w - r.x, b.h);
        }
        if let Some((b, _)) = split.last_mut() {
            *b = Rect::new(b.x, b.y, r.x + r.w - b.x, b.h);
        }
        let cx: Vec<f32> = split.iter().map(|(_, f)| f.center().x).collect();
        let columns = (0..cx.len())
            .map(|k| {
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
                Rect::new(left, r.y, right - left, r.h)
            })
            .collect();
        out.push(PersonRegion {
            bbox: r,
            split,
            columns,
        });
    }
    out.truncate(MAX_PEOPLE);
    out
}

/// How many of the 17 body points are visible.
fn body_points(points: &[[f32; 3]]) -> usize {
    points[parts::BODY]
        .iter()
        .filter(|q| q[2] >= VISIBLE)
        .count()
}

/// Of the poses tried for one face, in order of preference, the one that lands
/// on the face and sees the most body points (ties: the earlier one).
fn best_on_face(tried: Vec<PersonPose>, face: &Rect) -> Option<PersonPose> {
    let mut best: Option<PersonPose> = None;
    for p in tried {
        if nose_in(&p.points, face)
            && best
                .as_ref()
                .is_none_or(|b| body_points(&p.points) > body_points(&b.points))
        {
            best = Some(p);
        }
    }
    best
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

/// A pose's face width in pixels, from its own points: the jaw line, or the
/// eye distance when the jaw isn't seen.
fn face_width(p: &[[f32; 3]]) -> f32 {
    let d = |a: usize, b: usize| {
        let (a, b) = (p[a], p[b]);
        if a[2] < VISIBLE || b[2] < VISIBLE {
            return 0.0;
        }
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
    };
    d(parts::FACE.start, parts::FACE.start + 16)
        .max(d(parts::LEFT_EYE, parts::RIGHT_EYE) * 2.5)
        .max(1.0)
}

/// One arm: shoulder, elbow, wrist, the other shoulder, and its hand points.
struct Arm {
    shoulder: usize,
    elbow: usize,
    wrist: usize,
    other_shoulder: usize,
    hand: std::ops::Range<usize>,
}

const ARMS: [Arm; 2] = [
    Arm {
        shoulder: parts::LEFT_SHOULDER,
        elbow: 7,
        wrist: 9,
        other_shoulder: parts::RIGHT_SHOULDER,
        hand: parts::LEFT_HAND,
    },
    Arm {
        shoulder: parts::RIGHT_SHOULDER,
        elbow: 8,
        wrist: 10,
        other_shoulder: parts::LEFT_SHOULDER,
        hand: parts::RIGHT_HAND,
    },
];

/// How believable an arm is on its own body: (plausible, confidence).
/// Plausible: upper arm and forearm of human length for this face size, and
/// the elbow not far across the body past the other shoulder. Confidence:
/// the mean score of the arm's points and its hand.
fn arm_fit(p: &[[f32; 3]], arm: &Arm) -> (bool, f32) {
    let fw = face_width(p);
    let len = |a: usize, b: usize| {
        ((p[a][0] - p[b][0]).powi(2) + (p[a][1] - p[b][1]).powi(2)).sqrt() / fw
    };
    let seen = |i: usize| p[i][2] >= VISIBLE;
    let mut ok = true;
    if seen(arm.shoulder) && seen(arm.elbow) {
        ok &= (0.4..=3.0).contains(&len(arm.shoulder, arm.elbow));
    }
    if seen(arm.elbow) && seen(arm.wrist) {
        ok &= (0.3..=3.0).contains(&len(arm.elbow, arm.wrist));
    }
    if seen(arm.shoulder) && seen(arm.other_shoulder) && seen(arm.elbow) {
        let dir = (p[arm.other_shoulder][0] - p[arm.shoulder][0]).signum();
        let past = (p[arm.elbow][0] - p[arm.other_shoulder][0]) * dir / fw;
        ok &= past <= 1.0;
    }
    let pts: Vec<f32> = [arm.shoulder, arm.elbow, arm.wrist]
        .into_iter()
        .chain(arm.hand.clone())
        .map(|i| p[i][2])
        .collect();
    (ok, pts.iter().sum::<f32>() / pts.len() as f32)
}

/// When two people's poses put a wrist on the same spot, it is one hand
/// claimed twice (#135). It stays with the arm that is plausible (then the
/// more confident); the other pose loses that elbow, wrist and hand (scores
/// set to 0: not visible).
pub fn resolve_hands(people: &mut [PersonPose]) {
    for a in 0..people.len() {
        for b in a + 1..people.len() {
            for arm_a in &ARMS {
                for arm_b in &ARMS {
                    let (pa, pb) = (&people[a].points, &people[b].points);
                    let (wa, wb) = (pa[arm_a.wrist], pb[arm_b.wrist]);
                    if wa[2] < VISIBLE || wb[2] < VISIBLE {
                        continue;
                    }
                    let dist = ((wa[0] - wb[0]).powi(2) + (wa[1] - wb[1]).powi(2)).sqrt();
                    if dist >= SAME_HAND * face_width(pa).min(face_width(pb)) {
                        continue;
                    }
                    let (fa, fb) = (arm_fit(pa, arm_a), arm_fit(pb, arm_b));
                    let a_keeps = (fa.0, fa.1) >= (fb.0, fb.1);
                    let (loser, arm) = if a_keeps { (b, arm_b) } else { (a, arm_a) };
                    let p = &mut people[loser].points;
                    for i in [arm.elbow, arm.wrist].into_iter().chain(arm.hand.clone()) {
                        p[i][2] = 0.0;
                    }
                }
            }
        }
    }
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
            for ((bbox, face), column) in region.split.iter().zip(&region.columns) {
                // Both the person box and the column; keep the pose that lands
                // on this face and sees more of the body (ties: the person
                // box). The person box can miss a body that leans away from
                // the face (M3 re-check); the column misses one that leans
                // across the cut, and keeps the model on this person when the
                // person box shows it the neighbour.
                let mut tried = Vec::with_capacity(2);
                for b in [bbox, column] {
                    tried.push(PersonPose {
                        bbox: *b,
                        points: run(b)?,
                    });
                }
                split.extend(best_on_face(tried, face));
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
        people.retain(|p| body_points(&p.points) >= MIN_BODY_POINTS);
        resolve_hands(&mut people);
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
    fn a_region_with_two_faces_gets_a_person_box_per_face() {
        // One blob over x 100..900; faces at x 300 and 600 (detections made at
        // half size, so they are scaled).
        let m = matte(1000, 500, 100, 50, |x, y| {
            (10..90).contains(&x) && (5..50).contains(&y)
        });
        let d = dets(500, 250, vec![face_at(150.0, 50.0), face_at(300.0, 50.0)]);
        let r = person_boxes(&m, &d);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].bbox, Rect::new(100.0, 50.0, 800.0, 450.0));
        // The face boxes come along, scaled to the image.
        assert_eq!(r[0].split[0].1, Rect::new(260.0, 60.0, 80.0, 80.0));
        // Each box reaches 1.5 face widths past its face towards the other
        // person (not a column cut halfway between the faces), and out to the
        // region's edge on the outer side.
        let b: Vec<Rect> = r[0].split.iter().map(|s| s.0).collect();
        assert_eq!(
            b,
            [
                Rect::new(100.0, 50.0, 320.0, 450.0),
                Rect::new(480.0, 50.0, 420.0, 450.0)
            ]
        );
        // A low-score face doesn't split.
        let mut weak = d.clone();
        weak.faces[1].score = 0.5;
        assert!(person_boxes(&m, &weak)[0].split.is_empty());
    }

    /// #135: two people who touch get overlapping boxes, each centred on its
    /// face, so one's hand by the other's face is in both and each pose sees
    /// its own person in the middle (columns gave the hand to the wrong one).
    #[test]
    fn people_who_touch_get_overlapping_boxes() {
        let m = matte(1000, 1000, 100, 100, |x, y| {
            (10..70).contains(&x) && (10..100).contains(&y)
        });
        let d = dets(
            1000,
            1000,
            vec![face_at(240.0, 150.0), face_at(290.0, 140.0)],
        );
        let r = &person_boxes(&m, &d)[0];
        let (a, b) = (r.split[0].0, r.split[1].0);
        // Each reaches 1.5 face widths past its own face towards the other.
        assert!((a.x + a.w - 240.0 - 60.0).abs() < 1e-3 && (b.x - 290.0 + 60.0).abs() < 1e-3);
        assert!(crate::people::intersect(&a, &b).w > 50.0, "{a:?} {b:?}");
        // His hand at her chin (below her face centre) is in his box too.
        assert!(b.x < 240.0 && b.y < 170.0);
    }

    /// M3 re-check: a broad-shouldered person at the edge of a group, the
    /// region running to the frame edge well past three face widths. Their
    /// box keeps that side (a shoulder and crossed arm were cut off); the
    /// middle person's box is unchanged.
    #[test]
    fn the_person_at_the_edge_keeps_the_frame_edge() {
        let m = matte(1000, 500, 100, 50, |x, y| {
            (5..100).contains(&x) && (5..50).contains(&y)
        });
        let d = dets(
            1000,
            500,
            vec![
                face_at(300.0, 100.0),
                face_at(500.0, 100.0),
                face_at(780.0, 60.0),
            ],
        );
        let r = &person_boxes(&m, &d)[0];
        let b: Vec<Rect> = r.split.iter().map(|s| s.0).collect();
        assert_eq!(b[2].x + b[2].w, 1000.0, "right edge kept: {:?}", b[2]);
        assert_eq!(b[0].x, 50.0, "left edge kept: {:?}", b[0]);
        let mid = b[1];
        assert!(
            (mid.center().x - 500.0).abs() < 1e-3 && mid.w < 200.0,
            "{mid:?}"
        );
    }

    /// Body points of a standing person facing the camera with face centre
    /// (cx, 100), face 40 px wide, arms down, all visible.
    fn person(cx: f32) -> Vec<[f32; 3]> {
        let mut p = vec![[0.0f32; 3]; POSE_POINTS];
        let mut put = |i: usize, x: f32, y: f32| p[i] = [cx + x, y, 0.9];
        put(parts::NOSE, 0.0, 100.0);
        put(parts::LEFT_EYE, 8.0, 92.0);
        put(parts::RIGHT_EYE, -8.0, 92.0);
        put(parts::LEFT_SHOULDER, 40.0, 160.0);
        put(parts::RIGHT_SHOULDER, -40.0, 160.0);
        put(7, 45.0, 230.0);
        put(8, -45.0, 230.0);
        put(9, 45.0, 290.0);
        put(10, -45.0, 290.0);
        for i in parts::LEFT_HAND {
            put(i, 45.0, 300.0);
        }
        for i in parts::RIGHT_HAND {
            put(i, -45.0, 300.0);
        }
        p
    }

    /// #135: a hand claimed by two poses stays with the plausible arm; the
    /// other pose loses that arm's elbow, wrist and hand.
    #[test]
    fn a_hand_claimed_twice_goes_to_the_plausible_arm() {
        let him = person(300.0);
        // Her pose (face at x 200) reaches its left arm across her body to his
        // right hand: elbow far past her other shoulder.
        let mut her = person(200.0);
        her[7] = [330.0, 230.0, 0.8];
        her[9] = him[10];
        let mut people = vec![
            PersonPose {
                bbox: Rect::new(0.0, 0.0, 1.0, 1.0),
                points: her,
            },
            PersonPose {
                bbox: Rect::new(0.0, 0.0, 1.0, 1.0),
                points: him.clone(),
            },
        ];
        resolve_hands(&mut people);
        assert_eq!(people[1].points, him, "his arm is untouched");
        let her = &people[0].points;
        assert!(
            her[9][2] == 0.0 && her[7][2] == 0.0,
            "her wrong arm is dropped"
        );
        assert!(her[parts::LEFT_HAND].iter().all(|q| q[2] == 0.0));
        assert!(her[parts::LEFT_SHOULDER][2] > 0.5, "her shoulder stays");
        assert!(her[10][2] > 0.5, "her other arm stays");
        // Hands apart: nothing changes.
        let mut apart = vec![
            PersonPose {
                bbox: Rect::new(0.0, 0.0, 1.0, 1.0),
                points: person(100.0),
            },
            PersonPose {
                bbox: Rect::new(0.0, 0.0, 1.0, 1.0),
                points: person(400.0),
            },
        ];
        let before = apart.clone();
        resolve_hands(&mut apart);
        assert_eq!(apart, before);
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

    /// M3 re-check: a man leaning sideways behind his neighbour. His person
    /// box (around his face) saw 12 of 17 body points, the column 16; the
    /// first pose on his face used to win.
    #[test]
    fn the_pose_that_sees_more_of_the_body_wins() {
        let face = Rect::new(100.0, 100.0, 50.0, 50.0);
        let pose = |seen: usize, nose: [f32; 3]| {
            let mut p = vec![[0.0f32; 3]; POSE_POINTS];
            for q in p.iter_mut().take(seen) {
                *q = [120.0, 130.0, 0.9];
            }
            p[parts::NOSE] = nose;
            PersonPose {
                bbox: Rect::new(f32::from(u8::try_from(seen).unwrap()), 0.0, 1.0, 1.0),
                points: p,
            }
        };
        let on = [120.0, 130.0, 0.9];
        let off = [400.0, 130.0, 0.9];
        let pick =
            |tried: Vec<PersonPose>| best_on_face(tried, &face).map(|p| body_points(&p.points));
        assert_eq!(
            pick(vec![pose(12, on), pose(16, on)]),
            Some(16),
            "more body wins"
        );
        assert_eq!(pick(vec![pose(16, on), pose(12, on)]), Some(16));
        assert_eq!(
            pick(vec![pose(12, on), pose(17, off)]),
            Some(12),
            "off the face never wins"
        );
        assert_eq!(pick(vec![pose(17, off), pose(16, off)]), None);
        // A tie keeps the person box (tried first).
        let tie = best_on_face(vec![pose(14, on), pose(14, on)], &face).unwrap();
        assert_eq!(tie.bbox.x, 14.0);
        let mut first = pose(14, on);
        first.bbox.y = 1.0;
        let tie = best_on_face(vec![first, pose(14, on)], &face).unwrap();
        assert_eq!(tie.bbox.y, 1.0, "the earlier one");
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
