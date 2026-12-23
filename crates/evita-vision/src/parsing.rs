//! Face and skin parsing (#103): 19 CelebAMask-HQ classes per face with
//! BiSeNet (zllrunning/face-parsing.PyTorch). Its weights may not be
//! redistributed, so each machine converts its own copy
//! (`models/convert/bisenet_face_parsing.py`, ADR-0004).
//!
//! Each detected face (#101) becomes one 512×512 run on a crop centred on the
//! face box, [`PARSE_CROP_SCALE`] times its longer side, eyes level (the model
//! was trained on aligned CelebA-HQ portraits, which show hair, neck and some
//! clothes). The cache keeps, per face, the crop map and one 512×512 label
//! plane (the most likely class per crop pixel). Masks are rendered from it on
//! demand into any part of the image ([`region_mask`]): bilinear sampling of
//! the label map gives soft edges about one crop pixel wide (a few image
//! pixels), and coverage fades out over the crop's outer border so hair or
//! clothes cut by the crop never end in a hard line. The editor reads it
//! through [`crate::VisionMasks`].

use crate::ImageId;
use crate::cache::Entry;
use crate::face::{Face, FaceDetections};
use crate::geom::{Affine, Point};
use crate::landmarks::{FaceLandmarks, FaceMesh};
use crate::mask::MaskPlane;
use crate::preprocess::{InputSpec, box_downscale, warp_to_tensor};
use crate::runner::{AnalyzeError, Analyzer, Photo, RunCtx};
use evita_core::ImageF32;
use evita_core::mask::Frame;
use evita_ml::Session;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// Model name in `models/manifest.toml`.
pub const PARSING_MODEL: &str = "bisenet_face_parsing";
/// Cache task name.
pub const PARSING_TASK: &str = "face-parsing";
/// Classes the model predicts (0 = background).
pub const CLASSES: usize = 19;
/// Crop side relative to the detector box's longer side.
pub const PARSE_CROP_SCALE: f32 = 2.0;

const SIDE: u32 = 512;
/// Crop pixels over which coverage fades to 0 at the crop's edge.
const EDGE_FADE: f32 = 12.0;
/// Bump when the crop, the decoding or the stored layout changes.
/// 2: crop turned by the landmark mesh's eye line (#132), detector score
/// stored (#134).
const PREPROC_VERSION: u32 = 2;

/// Face regions, as groups of the model's classes. Left/right pairs are merged:
/// the dataset's left/right labels are not reliable enough to tell apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Region {
    /// Facial skin (forehead, cheeks, chin; not brows, eyes or lips).
    FaceSkin,
    Nose,
    Brows,
    Eyes,
    Glasses,
    Ears,
    Earrings,
    /// Inside of the mouth (teeth, tongue).
    Mouth,
    Lips,
    Neck,
    Necklace,
    Clothes,
    Hair,
    Hat,
}

impl Region {
    pub const ALL: [Region; 14] = [
        Region::FaceSkin,
        Region::Nose,
        Region::Brows,
        Region::Eyes,
        Region::Glasses,
        Region::Ears,
        Region::Earrings,
        Region::Mouth,
        Region::Lips,
        Region::Neck,
        Region::Necklace,
        Region::Clothes,
        Region::Hair,
        Region::Hat,
    ];

    /// The model's class ids for this region (CelebAMask-HQ order: 1 skin,
    /// 2–3 brows, 4–5 eyes, 6 glasses, 7–8 ears, 9 earrings, 10 nose,
    /// 11 mouth, 12–13 lips, 14 neck, 15 necklace, 16 clothes, 17 hair, 18 hat).
    pub fn classes(self) -> &'static [u8] {
        match self {
            Region::FaceSkin => &[1],
            Region::Brows => &[2, 3],
            Region::Eyes => &[4, 5],
            Region::Glasses => &[6],
            Region::Ears => &[7, 8],
            Region::Earrings => &[9],
            Region::Nose => &[10],
            Region::Mouth => &[11],
            Region::Lips => &[12, 13],
            Region::Neck => &[14],
            Region::Necklace => &[15],
            Region::Clothes => &[16],
            Region::Hair => &[17],
            Region::Hat => &[18],
        }
    }

    /// Name in the editor. Hair and clothes come from a crop around each
    /// face, so they say so: whole-person hair and clothes are #108.
    pub fn label(self) -> &'static str {
        match self {
            Region::FaceSkin => "Face skin",
            Region::Nose => "Nose",
            Region::Brows => "Brows",
            Region::Eyes => "Eyes",
            Region::Glasses => "Glasses",
            Region::Ears => "Ears",
            Region::Earrings => "Earrings",
            Region::Mouth => "Mouth",
            Region::Lips => "Lips",
            Region::Neck => "Neck",
            Region::Necklace => "Necklace",
            Region::Clothes => "Clothes (near the face)",
            Region::Hair => "Hair (near the face)",
            Region::Hat => "Hat",
        }
    }

    /// Tooltip in the editor, where there is more to say than the label.
    pub fn help(self) -> Option<&'static str> {
        match self {
            Region::Hair | Region::Clothes => Some(
                "Only within the crop around each face (twice the face box). Whole-person hair and clothes come with human parsing (#108).",
            ),
            _ => None,
        }
    }
}

/// The skin a skin retouch works on: face, nose, ears and neck, never eyes,
/// brows or lips. Body skin comes later from human parsing (#108).
pub const SKIN: &[Region] = &[Region::FaceSkin, Region::Nose, Region::Ears, Region::Neck];

/// The whole face (#133): no neck, hair, hat, clothes or accessories. The
/// editor's Face source was this until #152 replaced it with face parts; kept
/// to check that old projects still render the same.
pub const FACE: &[Region] = &[
    Region::FaceSkin,
    Region::Nose,
    Region::Brows,
    Region::Eyes,
    Region::Ears,
    Region::Mouth,
    Region::Lips,
];

/// One parsed face.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParsedFace {
    /// Index into the [`FaceDetections`] the parse was computed from.
    pub face: usize,
    /// The detector's score for that face: a confident detection keeps its
    /// parse even when the landmarker is unsure, as on a profile (#134).
    #[serde(default)]
    pub score: f32,
    /// Upright image pixels → 512×512 crop pixels (the [`Affine`] coefficients).
    pub image_to_crop: [f64; 6],
    /// Index of this face's label plane in the cache entry.
    pub plane: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceParsing {
    pub width: u32,
    pub height: u32,
    /// One per detected face, in detection order.
    pub faces: Vec<ParsedFace>,
}

/// The parsing analyser. It needs each photo's detections, so build it after
/// the detection batch: `FaceParser::new(detector_sha, detections)`, and
/// after the landmarks when there are any: `.with_landmarks(..)`.
#[derive(Debug, Clone)]
pub struct FaceParser {
    detections: HashMap<ImageId, FaceDetections>,
    landmarks: HashMap<ImageId, FaceLandmarks>,
    version: u32,
}

impl FaceParser {
    /// `detector_sha256` is the detector model's pinned hash: parses are
    /// cached per detector, so a new detector recomputes them.
    pub fn new(detector_sha256: &str, detections: HashMap<ImageId, FaceDetections>) -> Self {
        let h = Sha256::new()
            .chain_update(PREPROC_VERSION.to_le_bytes())
            .chain_update(detector_sha256.as_bytes())
            .finalize();
        Self {
            detections,
            landmarks: HashMap::new(),
            version: u32::from_le_bytes([h[0], h[1], h[2], h[3]]),
        }
    }

    /// Turn each crop by its face's landmark mesh rather than the detector's
    /// eye points (#132), which can be 20° off on a three-quarter face with
    /// hair over an eye. `landmarks_version` is the landmarker's cache
    /// version, so new landmarks recompute the parse.
    pub fn with_landmarks(
        mut self,
        landmarks_version: u32,
        landmarks: HashMap<ImageId, FaceLandmarks>,
    ) -> Self {
        let h = Sha256::new()
            .chain_update(self.version.to_le_bytes())
            .chain_update(landmarks_version.to_le_bytes())
            .finalize();
        self.version = u32::from_le_bytes([h[0], h[1], h[2], h[3]]);
        self.landmarks = landmarks;
        self
    }
}

const INPUT: InputSpec = InputSpec {
    width: SIDE,
    height: SIDE,
    bgr: false,
    srgb: true,
    range: 1.0,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    pad: 0.0,
};

/// Image → 512×512 parsing crop for one face: centred on the box, eyes level.
pub fn parse_crop(face: &Face) -> Affine {
    parse_crop_with(face, None)
}

/// As [`parse_crop`], eyes levelled by the face's mesh when it is confident
/// (#132), else by the detector's eye points.
pub fn parse_crop_with(face: &Face, mesh: Option<&FaceMesh>) -> Affine {
    let [re, le, ..] = face.keypoints;
    let angle = mesh
        .filter(|m| m.presence >= crate::scene::MIN_PRESENCE)
        .map_or_else(|| crate::landmarks::eye_angle(re, le), FaceMesh::eye_angle);
    let side = face.rect.w.max(face.rect.h) * PARSE_CROP_SCALE;
    Affine::aligned_crop(face.rect.center(), angle, side, SIDE)
}

impl Analyzer for FaceParser {
    type Meta = FaceParsing;

    fn task(&self) -> &str {
        PARSING_TASK
    }
    fn model(&self) -> &str {
        PARSING_MODEL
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
    ) -> Result<Entry<FaceParsing>, AnalyzeError> {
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
        let mut faces = Vec::with_capacity(det.faces.len());
        let mut planes = Vec::with_capacity(det.faces.len());
        let mut shrunk: HashMap<u32, ImageF32> = HashMap::new();
        for (i, face) in det.faces.iter().enumerate() {
            ctx.cancel.check()?;
            let mesh = self
                .landmarks
                .get(photo.id)
                .and_then(|l| l.meshes.iter().find(|m| m.face == i));
            let crop = parse_crop_with(face, mesh);
            let side = face.rect.w.max(face.rect.h) * PARSE_CROP_SCALE;
            let factor = (side / SIDE as f32).floor() as u32;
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
            let labels = decode(&outputs)?;
            faces.push(ParsedFace {
                face: i,
                score: face.score,
                image_to_crop: crop.0,
                plane: planes.len(),
            });
            planes.push(labels);
        }
        Ok(Entry {
            meta: FaceParsing {
                width: img.width(),
                height: img.height(),
                faces,
            },
            planes,
        })
    }
}

/// Model output `[1, 19, 512, 512]` logits → a label plane (the most likely
/// class per pixel; NaN logits never win).
pub fn decode(outputs: &[evita_ml::Tensor]) -> Result<MaskPlane, AnalyzeError> {
    let [logits] = outputs else {
        return Err(AnalyzeError::Output(format!(
            "expected 1 output, got {}",
            outputs.len()
        )));
    };
    let n = (SIDE * SIDE) as usize;
    if logits.data().len() != CLASSES * n {
        return Err(AnalyzeError::Output(format!(
            "unexpected output shape {:?}",
            logits.shape()
        )));
    }
    let d = logits.data();
    let mut best = d[..n].to_vec();
    let mut labels = vec![0u8; n];
    for c in 1..CLASSES {
        let plane = &d[c * n..(c + 1) * n];
        for ((b, l), &v) in best.iter_mut().zip(&mut labels).zip(plane) {
            if v > *b || b.is_nan() {
                *b = v;
                *l = c as u8;
            }
        }
    }
    MaskPlane::new(SIDE, SIDE, labels).map_err(|e| AnalyzeError::Output(e.to_string()))
}

/// Which faces to use: all, or those that are faces: a confident detection
/// ([`crate::scene::SURE_FACE_SCORE`]) or a mesh the landmarker believes. That
/// drops detector false positives such as a raised hand, which score low on
/// both, but keeps a real profile, which the landmarker (made for faces
/// towards the camera) scores low (#134).
pub(crate) fn kept_faces<'a>(
    parsing: &'a Entry<FaceParsing>,
    landmarks: Option<&'a FaceLandmarks>,
    min_presence: f32,
) -> impl Iterator<Item = &'a ParsedFace> {
    parsing.meta.faces.iter().filter(move |f| {
        f.score >= crate::scene::SURE_FACE_SCORE
            || landmarks.is_none_or(|l| {
                l.meshes
                    .iter()
                    .find(|m| m.face == f.face)
                    .is_some_and(|m| m.presence >= min_presence)
            })
    })
}

/// Coverage 0..1 of `regions` for the part of the image `frame` covers
/// (`frame.len()` values, row-major), the maximum over the kept faces. The
/// frame's full size may differ from the analysed size (a preview); it is
/// mapped by scale. Faces the landmarker scored below `min_presence` are
/// skipped when `landmarks` is given.
pub fn region_mask(
    parsing: &Entry<FaceParsing>,
    landmarks: Option<&FaceLandmarks>,
    min_presence: f32,
    regions: &[Region],
    frame: Frame,
) -> Vec<f32> {
    region_mask_with(parsing, landmarks, min_presence, regions, frame, |p| {
        std::borrow::Cow::Borrowed(p)
    })
}

/// Facial skin, the neck and the upper part of the nose (#151): the blemish
/// brush sizes its search by the face this gives.
pub fn blemish_area(
    parsing: &Entry<FaceParsing>,
    landmarks: Option<&FaceLandmarks>,
    min_presence: f32,
    frame: Frame,
) -> Vec<f32> {
    let regions = [Region::FaceSkin, Region::Nose, Region::Neck];
    region_mask_with(parsing, landmarks, min_presence, &regions, frame, |p| {
        std::borrow::Cow::Owned(without_nostrils(p))
    })
}

/// Where the blemish brush never heals, even when a stroke crosses it
/// (#151): every face part that isn't skin (brows, eyes, glasses, ears,
/// earrings, mouth, lips, necklace, clothes, hair, hat) and the lower part of
/// the nose (nostrils, the shadow under the tip). Skin away from the face
/// (shoulders, arms) is not kept out.
pub fn blemish_keep_out(
    parsing: &Entry<FaceParsing>,
    landmarks: Option<&FaceLandmarks>,
    min_presence: f32,
    frame: Frame,
) -> Vec<f32> {
    let parts: Vec<Region> = Region::ALL
        .into_iter()
        .filter(|r| !matches!(r, Region::FaceSkin | Region::Nose | Region::Neck))
        .collect();
    let mut out = region_mask(parsing, landmarks, min_presence, &parts, frame);
    let nose = region_mask(parsing, landmarks, min_presence, &[Region::Nose], frame);
    let upper = region_mask_with(
        parsing,
        landmarks,
        min_presence,
        &[Region::Nose],
        frame,
        |p| std::borrow::Cow::Owned(without_nostrils(p)),
    );
    for ((o, n), u) in out.iter_mut().zip(nose).zip(upper) {
        *o = o.max((n - u).clamp(0.0, 1.0));
    }
    out
}

/// Of the nose's rows in the crop (eyes level), the share from the top that
/// the blemish brush may heal; below it are the nostrils.
pub const NOSE_KEPT: f32 = 0.55;

/// `plane` with the lower part of the nose relabelled as background.
fn without_nostrils(plane: &MaskPlane) -> MaskPlane {
    let nose = Region::Nose.classes()[0];
    let mut data = plane.data().to_vec();
    let w = plane.width() as usize;
    let rows: Vec<usize> = data
        .chunks(w)
        .enumerate()
        .filter(|(_, r)| r.contains(&nose))
        .map(|(y, _)| y)
        .collect();
    if let (Some(&y0), Some(&y1)) = (rows.first(), rows.last()) {
        let cut = y0 + ((y1 - y0 + 1) as f32 * NOSE_KEPT).round() as usize;
        let start = cut.min(data.len() / w) * w;
        for v in data[start..].iter_mut() {
            if *v == nose {
                *v = 0;
            }
        }
    }
    MaskPlane::new(plane.width(), plane.height(), data).expect("same size")
}

fn region_mask_with(
    parsing: &Entry<FaceParsing>,
    landmarks: Option<&FaceLandmarks>,
    min_presence: f32,
    regions: &[Region],
    frame: Frame,
    prep: impl for<'p> Fn(&'p MaskPlane) -> std::borrow::Cow<'p, MaskPlane>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; frame.len()];
    if frame.is_empty() || frame.full_w == 0 || frame.full_h == 0 {
        return out;
    }
    let mut wanted = [false; 256];
    for r in regions {
        for &c in r.classes() {
            wanted[usize::from(c)] = true;
        }
    }
    // Frame pixels → analysed image pixels.
    let sx = f64::from(parsing.meta.width) / f64::from(frame.full_w);
    let sy = f64::from(parsing.meta.height) / f64::from(frame.full_h);
    let frame_to_image =
        Affine::scale_translate(sx, sy, f64::from(frame.x0) * sx, f64::from(frame.y0) * sy);
    for f in kept_faces(parsing, landmarks, min_presence) {
        let Some(plane) = parsing.planes.get(f.plane) else {
            continue;
        };
        let plane = prep(plane);
        let plane = &*plane;
        let to_crop = frame_to_image.then(&Affine(f.image_to_crop));
        let Some(from_crop) = to_crop.inverse() else {
            continue;
        };
        // Only visit frame pixels inside the crop's bounding box.
        let s = SIDE as f32;
        let corners = [(0.0, 0.0), (s, 0.0), (0.0, s), (s, s)]
            .map(|(x, y)| from_crop.apply(Point::new(x, y)));
        let (lo_x, hi_x) = span(corners.map(|p| p.x), frame.w);
        let (lo_y, hi_y) = span(corners.map(|p| p.y), frame.h);
        for y in lo_y..hi_y {
            for x in lo_x..hi_x {
                let p = to_crop.apply(Point::new(x as f32 + 0.5, y as f32 + 0.5));
                let v = coverage(plane, &wanted, p);
                let o = &mut out[y as usize * frame.w as usize + x as usize];
                *o = o.max(v);
            }
        }
    }
    out
}

fn span(v: [f32; 4], len: u32) -> (u32, u32) {
    let lo = v.iter().copied().fold(f32::INFINITY, f32::min).floor();
    let hi = v.iter().copied().fold(f32::NEG_INFINITY, f32::max).ceil();
    let clamp = |t: f32| t.clamp(0.0, len as f32) as u32;
    (clamp(lo), clamp(hi))
}

/// Soft coverage at crop point `p`: bilinear over the four nearest labels,
/// faded over the crop's outer [`EDGE_FADE`] pixels.
fn coverage(plane: &MaskPlane, wanted: &[bool; 256], p: Point) -> f32 {
    let s = SIDE as f32;
    if !(p.x.is_finite() && p.y.is_finite()) || p.x <= 0.0 || p.y <= 0.0 || p.x >= s || p.y >= s {
        return 0.0;
    }
    let edge = p.x.min(p.y).min(s - p.x).min(s - p.y);
    let fade = (edge / EDGE_FADE).min(1.0);
    let (fx, fy) = (p.x - 0.5, p.y - 0.5);
    let (x0, y0) = (fx.floor(), fy.floor());
    let (tx, ty) = (fx - x0, fy - y0);
    let at = |x: f32, y: f32| {
        let xi = x.clamp(0.0, s - 1.0) as u32;
        let yi = y.clamp(0.0, s - 1.0) as u32;
        let l = plane.data()[(yi * SIDE + xi) as usize];
        if wanted[usize::from(l)] { 1.0 } else { 0.0 }
    };
    let top = at(x0, y0) * (1.0 - tx) + at(x0 + 1.0, y0) * tx;
    let bot = at(x0, y0 + 1.0) * (1.0 - tx) + at(x0 + 1.0, y0 + 1.0) * tx;
    (top * (1.0 - ty) + bot * ty) * fade
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_masks::VisionMasks;
    use crate::geom::Rect;
    use crate::landmarks::{FaceMesh, Iris};
    use evita_core::{AiMasks, AiSource};
    use evita_ml::Tensor;

    fn logits_for(label: impl Fn(usize, usize) -> u8) -> Tensor {
        let n = (SIDE * SIDE) as usize;
        let mut d = vec![0.0f32; CLASSES * n];
        for y in 0..SIDE as usize {
            for x in 0..SIDE as usize {
                d[usize::from(label(x, y)) * n + y * SIDE as usize + x] = 5.0;
            }
        }
        Tensor::new(vec![1, CLASSES, SIDE as usize, SIDE as usize], d).unwrap()
    }

    fn face(cx: f32, cy: f32, size: f32) -> Face {
        Face {
            rect: Rect::new(cx - size / 2.0, cy - size / 2.0, size, size),
            keypoints: [
                Point::new(cx - size * 0.2, cy - size * 0.1),
                Point::new(cx + size * 0.2, cy - size * 0.1),
                Point::new(cx, cy),
                Point::new(cx - size * 0.15, cy + size * 0.2),
                Point::new(cx + size * 0.15, cy + size * 0.2),
            ],
            score: 0.9,
        }
    }

    /// Label of crop pixel (x, y).
    type Labeller<'a> = &'a dyn Fn(usize, usize) -> u8;

    /// A `w × h` image's parse with one label plane per face.
    fn parsed(w: u32, h: u32, faces: &[(Face, Labeller<'_>)]) -> Entry<FaceParsing> {
        let mut meta = FaceParsing {
            width: w,
            height: h,
            faces: Vec::new(),
        };
        let mut planes = Vec::new();
        for (i, (f, label)) in faces.iter().enumerate() {
            planes.push(decode(&[logits_for(label)]).unwrap());
            meta.faces.push(ParsedFace {
                face: i,
                score: f.score,
                image_to_crop: parse_crop(f).0,
                plane: i,
            });
        }
        Entry { meta, planes }
    }

    #[test]
    fn decode_takes_the_most_likely_class_and_ignores_nan() {
        let mut t = logits_for(|x, _| if x < 256 { 1 } else { 17 });
        let n = (SIDE * SIDE) as usize;
        let mut d = t.data().to_vec();
        d[5 * n] = f32::NAN; // NaN in class 5 at pixel 0 must not win.
        t = Tensor::new(t.shape().to_vec(), d).unwrap();
        let plane = decode(&[t]).unwrap();
        assert_eq!(plane.data()[0], 1);
        assert_eq!(plane.data()[300], 17);
    }

    #[test]
    fn decode_rejects_bad_outputs() {
        assert!(decode(&[]).is_err());
        let small = Tensor::new(vec![1, CLASSES, 4, 4], vec![0.0; CLASSES * 16]).unwrap();
        assert!(decode(&[small]).is_err());
    }

    #[test]
    fn regions_cover_every_class_once() {
        let mut seen = [0; CLASSES];
        for r in Region::ALL {
            for &c in r.classes() {
                seen[usize::from(c)] += 1;
            }
        }
        assert_eq!(seen[0], 0, "background is no region");
        assert!(seen[1..].iter().all(|&n| n == 1), "{seen:?}");
    }

    #[test]
    fn mask_lands_where_the_crop_labels_say_with_soft_edges() {
        // Skin in the left half of the crop, hair in the right half.
        let f = face(500.0, 400.0, 200.0);
        let p = parsed(1000, 800, &[(f, &|x, _| if x < 256 { 1 } else { 17 })]);
        let m = region_mask(&p, None, 0.0, &[Region::FaceSkin], Frame::whole(1000, 800));
        let at = |x: usize, y: usize| m[y * 1000 + x];
        // The crop spans 400 px around the centre; its left half is skin.
        assert!(at(420, 400) > 0.99, "{}", at(420, 400));
        assert!(at(580, 400) < 0.01);
        assert_eq!(at(100, 400), 0.0, "outside the crop");
        // The edge is soft: sampled finely (a 4× preview), the boundary row
        // has values strictly between 0 and 1.
        let fine = region_mask(&p, None, 0.0, &[Region::FaceSkin], Frame::whole(4000, 3200));
        let row = &fine[1600 * 4000 + 1990..1600 * 4000 + 2010];
        assert!(row.iter().any(|&v| v > 0.05 && v < 0.95), "{row:?}");
        // Near the crop's border coverage fades out.
        assert!(at(301, 400) < 0.3, "{}", at(301, 400));
        // Hair is the complement inside the crop.
        let h = region_mask(&p, None, 0.0, &[Region::Hair], Frame::whole(1000, 800));
        assert!(h[400 * 1000 + 580] > 0.99);
    }

    #[test]
    fn frames_and_previews_map_by_scale() {
        let f = face(500.0, 400.0, 200.0);
        let p = parsed(1000, 800, &[(f, &|_, _| 1)]);
        let full = region_mask(&p, None, 0.0, &[Region::FaceSkin], Frame::whole(1000, 800));
        // A half-size preview frame of the top-left quarter at (250, 200).
        let frame = Frame {
            full_w: 500,
            full_h: 400,
            x0: 125,
            y0: 100,
            w: 250,
            h: 200,
        };
        let part = region_mask(&p, None, 0.0, &[Region::FaceSkin], frame);
        assert_eq!(part.len(), 250 * 200);
        for (px, py) in [(100, 100), (40, 30), (200, 180)] {
            let ix = (125 + px) * 2 + 1;
            let iy = (100 + py) * 2 + 1;
            let a = part[py * 250 + px];
            let b = full[iy * 1000 + ix];
            assert!((a - b).abs() < 0.05, "({px},{py}) {a} vs {b}");
        }
    }

    #[test]
    fn faces_combine_and_low_presence_faces_drop_out() {
        let a = face(250.0, 300.0, 100.0);
        // A detector false positive (a raised hand): unsure on both counts.
        let b = Face {
            score: 0.6,
            ..face(750.0, 300.0, 100.0)
        };
        let p = parsed(1000, 600, &[(a, &|_, _| 1), (b, &|_, _| 1)]);
        let m = region_mask(&p, None, 0.0, &[Region::FaceSkin], Frame::whole(1000, 600));
        assert!(m[300 * 1000 + 250] > 0.99 && m[300 * 1000 + 750] > 0.99);

        let mesh = |face, presence| FaceMesh {
            face,
            points: Vec::new(),
            presence,
            irises: [Iris {
                center: Point::default(),
                radius: 0.0,
            }; 2],
        };
        let lm = FaceLandmarks {
            width: 1000,
            height: 600,
            meshes: vec![mesh(0, 0.99), mesh(1, 0.001)],
        };
        let m = region_mask(
            &p,
            Some(&lm),
            0.5,
            &[Region::FaceSkin],
            Frame::whole(1000, 600),
        );
        assert!(m[300 * 1000 + 250] > 0.99);
        assert_eq!(
            m[300 * 1000 + 750],
            0.0,
            "the low-presence face is left out"
        );

        // Only the false positive, unsure on both counts: no skin mask.
        let only_b = Face {
            score: 0.6,
            ..face(750.0, 300.0, 100.0)
        };
        let masks = VisionMasks {
            parsing: Some(parsed(1000, 600, &[(only_b, &|_, _| 1)])),
            landmarks: Some(FaceLandmarks {
                meshes: vec![mesh(0, 0.0)],
                ..lm
            }),
            min_presence: 0.5,
            ..Default::default()
        };
        assert!(
            !masks.has(AiSource::Skin),
            "no confident face, no skin mask"
        );
        assert!(
            masks
                .raster(AiSource::Skin, Frame::whole(1000, 600))
                .is_none()
        );
    }

    /// A profile (#134): the detector is sure, the landmarker made for faces
    /// towards the camera is not. The face keeps its parse (Skin); its mesh is
    /// left out elsewhere.
    #[test]
    fn a_confident_profile_keeps_its_skin() {
        let profile = Face {
            score: 0.91,
            ..face(500.0, 300.0, 100.0)
        };
        let p = parsed(1000, 600, &[(profile, &|_, _| 1)]);
        let mesh = FaceMesh {
            face: 0,
            points: Vec::new(),
            presence: 0.12,
            irises: [Iris {
                center: Point::default(),
                radius: 0.0,
            }; 2],
        };
        let lm = FaceLandmarks {
            width: 1000,
            height: 600,
            meshes: vec![mesh],
        };
        let masks = VisionMasks {
            parsing: Some(p),
            landmarks: Some(lm.clone()),
            min_presence: 0.5,
            ..Default::default()
        };
        assert!(masks.has(AiSource::Skin), "the profile keeps its skin");
        let m = masks
            .raster(AiSource::Skin, Frame::whole(1000, 600))
            .unwrap();
        assert!(m[300 * 1000 + 500] > 0.99);
        assert_eq!(lm.confident(0.5).count(), 0, "but its mesh isn't shown");
    }

    /// #133, #152: Skin never takes eyes, brows or lips, and each face-part
    /// source is exactly its region.
    #[test]
    fn skin_and_face_parts_cover_exactly_their_regions() {
        use crate::ai_masks::regions;
        for r in [Region::Eyes, Region::Brows, Region::Lips, Region::Mouth] {
            assert!(!SKIN.contains(&r), "{r:?} is not skin");
        }
        // Stripes across the crop: skin, brows, eyes, nose, mouth, lips, neck,
        // hair, clothes; 512 / 9 crop pixels each.
        const LABELS: [u8; 9] = [1, 2, 4, 10, 11, 12, 14, 17, 16];
        let f = face(500.0, 400.0, 200.0);
        let p = parsed(1000, 800, &[(f, &|x, _| LABELS[x * 9 / 512])]);
        let masks = VisionMasks {
            parsing: Some(p),
            ..Default::default()
        };
        let frame = Frame::whole(1000, 800);
        // Image x at the middle of stripe i (the crop spans 300..700).
        let at =
            |m: &[f32], i: u32| m[400 * 1000 + (300.0 + (i as f32 + 0.5) * 400.0 / 9.0) as usize];
        for a in AiSource::ALL.into_iter().filter(|a| a.is_face_part()) {
            assert!(masks.has(a), "{a:?}");
            let m = masks.raster(a, frame).unwrap();
            for (i, &label) in LABELS.iter().enumerate() {
                let inside = regions(a).iter().any(|r| r.classes().contains(&label));
                let v = at(&m, i as u32);
                assert!(
                    if inside { v > 0.99 } else { v < 0.01 },
                    "{a:?} at label {label}: {v}"
                );
            }
        }
    }

    /// #151: the blemish brush heals skin, the neck and the upper nose;
    /// never the nostrils, ears, eyes or lips.
    #[test]
    fn blemishes_keep_out_the_nostrils_and_face_parts() {
        // Crop: skin everywhere, a nose block (crop rows 200..300, columns
        // 220..290), an ear on the left, an eye and lips.
        let label = |x: usize, y: usize| -> u8 {
            if (220..290).contains(&x) && (200..300).contains(&y) {
                10
            } else if x < 60 {
                7
            } else if (100..180).contains(&x) && (150..180).contains(&y) {
                4
            } else if (200..310).contains(&x) && (350..390).contains(&y) {
                12
            } else {
                1
            }
        };
        let f = face(500.0, 400.0, 200.0);
        let p = parsed(1000, 800, &[(f, &label)]);
        let masks = VisionMasks {
            parsing: Some(p),
            ..Default::default()
        };
        let frame = Frame::whole(1000, 800);
        let m = masks.blemish_area(frame).unwrap();
        let out = masks.blemish_keep_out(frame).unwrap();
        // Crop (x, y) → image: the crop spans 300..700 and 200..600.
        let at = |x: f32, y: f32| {
            let (ix, iy) = (300.0 + x * 400.0 / 512.0, 200.0 + y * 400.0 / 512.0);
            let i = iy as usize * 1000 + ix as usize;
            (m[i], out[i])
        };
        let (area, kept_out) = (|p: (f32, f32)| p.0, |p: (f32, f32)| p.1);
        assert!(area(at(400.0, 250.0)) > 0.99, "cheek");
        assert!(kept_out(at(400.0, 250.0)) < 0.01, "cheek");
        assert!(area(at(255.0, 215.0)) > 0.99, "bridge of the nose");
        assert!(kept_out(at(255.0, 215.0)) < 0.01, "bridge of the nose");
        assert!(area(at(255.0, 290.0)) < 0.01, "nostrils");
        assert!(kept_out(at(255.0, 290.0)) > 0.99, "nostrils");
        assert!(kept_out(at(30.0, 250.0)) > 0.99, "ear");
        assert!(kept_out(at(140.0, 165.0)) > 0.99, "eye");
        assert!(kept_out(at(255.0, 370.0)) > 0.99, "lips");
        // Away from the face: not kept out.
        assert!(out[10 * 1000 + 10] < 0.01, "outside the face");
        assert!(VisionMasks::default().blemish_area(frame).is_none());
        assert!(VisionMasks::default().blemish_keep_out(frame).is_none());
    }

    /// #152: a project's old Face source (now Skin + Brows + Eyes + Lips +
    /// Mouth) renders as the old Face mask plus the neck, with no seam
    /// where the parts meet.
    #[test]
    fn legacy_face_renders_as_the_old_face_mask_plus_the_neck() {
        let f = face(500.0, 400.0, 200.0);
        // Soft-edged blobs of every class, so parts meet everywhere.
        let p = parsed(
            1000,
            800,
            &[(f, &|x, y| ((x / 23 + y / 31 * 3) % 19) as u8)],
        );
        let masks = VisionMasks {
            parsing: Some(p.clone()),
            ..Default::default()
        };
        let frame = Frame::whole(1000, 800);
        let spec: evita_core::MaskSpec =
            serde_json::from_str(r#"{"sources":[{"source":{"ai":"face"}}]}"#).unwrap();
        let got = spec.rasterize_region(frame, &masks);
        let mut with_neck = FACE.to_vec();
        with_neck.push(Region::Neck);
        let want = region_mask(&p, None, 0.0, &with_neck, frame);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "worst {worst}");
        // Apart from the neck it is the old mask.
        let old = region_mask(&p, None, 0.0, FACE, frame);
        let neck = region_mask(&p, None, 0.0, &[Region::Neck], frame);
        for ((g, o), n) in got.iter().zip(&old).zip(&neck) {
            assert!((g - o - n).abs() < 1e-4);
        }
    }

    #[test]
    fn skin_source_uses_skin_regions_only() {
        // Left half lips, right half skin.
        let f = face(500.0, 400.0, 200.0);
        let p = parsed(1000, 800, &[(f, &|x, _| if x < 256 { 12 } else { 1 })]);
        let masks = VisionMasks {
            parsing: Some(p),
            ..Default::default()
        };
        assert!(masks.has(AiSource::Skin));
        assert!(!masks.has(AiSource::Subject));
        let m = masks
            .raster(AiSource::Skin, Frame::whole(1000, 800))
            .unwrap();
        assert!(m[400 * 1000 + 420] < 0.01, "lips are not skin");
        assert!(m[400 * 1000 + 580] > 0.99);
    }

    #[test]
    fn cache_version_depends_on_the_detector() {
        let a = FaceParser::new("a", HashMap::new());
        let b = FaceParser::new("b", HashMap::new());
        assert_ne!(a.preproc_version(), b.preproc_version());
        // Parses aligned by a mesh are cached per landmarker.
        let with = |k| FaceParser::new("a", HashMap::new()).with_landmarks(k, HashMap::new());
        assert_ne!(with(1).preproc_version(), a.preproc_version());
        assert_ne!(with(1).preproc_version(), with(2).preproc_version());
    }
}
