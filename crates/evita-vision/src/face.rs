//! Face detection with YuNet (#101): a box, five keypoints and a score per face,
//! in upright image pixels.
//!
//! YuNet (`face_detection_yunet_2023mar`, MIT, OpenCV Zoo) takes a fixed
//! 640×640 BGR input in 0..255 and has anchor-free heads at strides 8, 16 and
//! 32. For each grid cell it outputs a class and an objectness score, a box
//! (centre offset in cells, log size in cells) and five keypoints (offsets in
//! cells). Decoding follows the model's public description in OpenCV Zoo; no
//! code is copied.
//!
//! The photo is letterboxed into the input. Large photos are first box-filtered
//! down by an integer factor so the warp does not alias (a 50 MP photo would
//! otherwise be point-sampled at ~1/12 and lose small faces).

use crate::cache::Entry;
use crate::geom::{Affine, Letterbox, Point, Rect};
use crate::preprocess::{InputSpec, box_downscale, warp_to_tensor};
use crate::runner::{AnalyzeError, Analyzer, Photo, RunCtx};
use evita_ml::{Session, Tensor};
use serde::{Deserialize, Serialize};

/// Model name in `models/manifest.toml`.
pub const YUNET_MODEL: &str = "yunet_2023mar";
/// Cache task name.
pub const FACE_DETECT_TASK: &str = "face-detect";

const SIDE: u32 = 640;
const STRIDES: [u32; 3] = [8, 16, 32];
/// Hard cap on faces kept per photo (T8: bounded meta and downstream runs).
pub const MAX_FACES: usize = 64;

/// One detected face, in upright image pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub rect: Rect,
    /// YuNet order: right eye, left eye, nose tip, right mouth corner, left
    /// mouth corner. "Right" is the subject's right, which is image left for a
    /// face looking at the camera.
    pub keypoints: [Point; 5],
    /// 0..1.
    pub score: f32,
}

/// Everything found in one photo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceDetections {
    /// Upright image size the coordinates refer to.
    pub width: u32,
    pub height: u32,
    /// Highest score first.
    pub faces: Vec<Face>,
}

/// The YuNet analyser.
#[derive(Debug, Clone, Copy)]
pub struct FaceDetector {
    /// Faces below this score are dropped. OpenCV's default is 0.9; we keep a
    /// little more recall for portraits with hands, hair or strong shadows.
    pub score_threshold: f32,
    /// Overlapping boxes above this IoU are merged (highest score wins).
    pub nms_iou: f32,
}

impl Default for FaceDetector {
    fn default() -> Self {
        Self {
            score_threshold: 0.75,
            nms_iou: 0.3,
        }
    }
}

const INPUT: InputSpec = InputSpec {
    width: SIDE,
    height: SIDE,
    bgr: true,
    srgb: true,
    range: 255.0,
    mean: [0.0; 3],
    std: [1.0; 3],
    pad: 0.0,
};

impl Analyzer for FaceDetector {
    type Meta = FaceDetections;

    fn task(&self) -> &str {
        FACE_DETECT_TASK
    }
    fn model(&self) -> &str {
        YUNET_MODEL
    }
    fn preproc_version(&self) -> u32 {
        1
    }
    fn tiles(&self) -> &[u32] {
        // Fixed-size input: one 640² run per photo (~10 MB of activations).
        &[SIDE]
    }

    fn analyze(
        &self,
        session: &mut dyn Session,
        photo: &Photo<'_>,
        ctx: &RunCtx<'_>,
    ) -> Result<Entry<FaceDetections>, AnalyzeError> {
        ctx.cancel.check()?;
        let img = photo.image;
        let (w, h) = (img.width(), img.height());
        let lb = Letterbox::fit(w, h, SIDE, SIDE);
        // Integer box prefilter when shrinking by 2× or more.
        let factor = (1.0 / lb.scale).floor() as u32;
        let small;
        let (src, image_to_src) = if factor >= 2 {
            small = box_downscale(img, factor);
            let s = 1.0 / f64::from(factor);
            (&small, Affine::scale_translate(s, s, 0.0, 0.0))
        } else {
            (img, Affine::scale_translate(1.0, 1.0, 0.0, 0.0))
        };
        let slb = Letterbox::fit(src.width(), src.height(), SIDE, SIDE);
        let input = warp_to_tensor(src, &slb.to_model(), &INPUT)?;
        ctx.cancel.check()?;
        let outputs = session.run(&[input])?;
        let names: Vec<&str> = session.outputs().iter().map(|s| s.name.as_str()).collect();
        let raw = decode(&names, &outputs, self.score_threshold)?;
        let kept = nms(raw, self.nms_iou);
        // Model input → image: undo the letterbox, then the prefilter.
        let to_image = slb.to_image().then(
            &image_to_src
                .inverse()
                .ok_or_else(|| AnalyzeError::Output("degenerate prefilter".into()))?,
        );
        let faces = kept
            .into_iter()
            .map(|f| map_face(&f, &to_image, w, h))
            .filter(|f| f.rect.w >= 1.0 && f.rect.h >= 1.0)
            .collect();
        Ok(Entry {
            meta: FaceDetections {
                width: w,
                height: h,
                faces,
            },
            planes: Vec::new(),
        })
    }
}

fn map_face(f: &Face, t: &Affine, w: u32, h: u32) -> Face {
    let r = f.rect.transform(t);
    // Clip to the image; padding area is not part of the photo.
    let (x0, y0) = (r.x.max(0.0), r.y.max(0.0));
    let (x1, y1) = ((r.x + r.w).min(w as f32), (r.y + r.h).min(h as f32));
    Face {
        rect: Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)),
        keypoints: f.keypoints.map(|p| t.apply(p)),
        score: f.score,
    }
}

fn output<'a>(
    names: &[&str],
    outputs: &'a [Tensor],
    name: &str,
    cells: usize,
    width: usize,
) -> Result<&'a [f32], AnalyzeError> {
    let i = names
        .iter()
        .position(|n| *n == name)
        .ok_or_else(|| AnalyzeError::Output(format!("missing output {name}")))?;
    let t = outputs
        .get(i)
        .ok_or_else(|| AnalyzeError::Output(format!("missing output {name}")))?;
    if t.shape() != [1, cells, width] {
        return Err(AnalyzeError::Output(format!(
            "output {name} has shape {:?}, expected [1, {cells}, {width}]",
            t.shape()
        )));
    }
    Ok(t.data())
}

/// Decodes YuNet's 12 heads into faces in model-input pixels (before NMS),
/// highest score first.
pub fn decode(
    names: &[&str],
    outputs: &[Tensor],
    score_threshold: f32,
) -> Result<Vec<Face>, AnalyzeError> {
    let mut faces = Vec::new();
    for stride in STRIDES {
        let cols = (SIDE / stride) as usize;
        let cells = cols * cols;
        let cls = output(names, outputs, &format!("cls_{stride}"), cells, 1)?;
        let obj = output(names, outputs, &format!("obj_{stride}"), cells, 1)?;
        let bbox = output(names, outputs, &format!("bbox_{stride}"), cells, 4)?;
        let kps = output(names, outputs, &format!("kps_{stride}"), cells, 10)?;
        let s = stride as f32;
        for i in 0..cells {
            let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
            // NaN scores (garbage output) never become faces.
            if score.is_nan() || score < score_threshold {
                continue;
            }
            let (c, r) = ((i % cols) as f32, (i / cols) as f32);
            let b = &bbox[i * 4..i * 4 + 4];
            let (cx, cy) = ((c + b[0]) * s, (r + b[1]) * s);
            // Cap the exponent so a wild output can't produce inf.
            let (bw, bh) = (b[2].min(8.0).exp() * s, b[3].min(8.0).exp() * s);
            if !(cx.is_finite() && cy.is_finite() && bw.is_finite() && bh.is_finite()) {
                continue;
            }
            let k = &kps[i * 10..i * 10 + 10];
            let keypoints =
                std::array::from_fn(|n| Point::new((c + k[2 * n]) * s, (r + k[2 * n + 1]) * s));
            faces.push(Face {
                rect: Rect::new(cx - bw * 0.5, cy - bh * 0.5, bw, bh),
                keypoints,
                score,
            });
        }
    }
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    Ok(faces)
}

/// Greedy non-maximum suppression; input sorted by score (highest first).
/// Keeps at most [`MAX_FACES`].
pub fn nms(sorted: Vec<Face>, iou: f32) -> Vec<Face> {
    let mut kept: Vec<Face> = Vec::new();
    for f in sorted {
        if kept.len() == MAX_FACES {
            break;
        }
        if kept.iter().all(|k| k.rect.iou(&f.rect) <= iou) {
            kept.push(f);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAMES: [&str; 12] = [
        "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32", "bbox_8", "bbox_16", "bbox_32",
        "kps_8", "kps_16", "kps_32",
    ];

    /// All-zero heads, with one hot cell at `stride`/`index`.
    fn heads(hot: Option<(u32, usize, [f32; 4], f32)>) -> Vec<Tensor> {
        let mut out = Vec::new();
        for (kind, width) in [("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10)] {
            for stride in STRIDES {
                let cells = ((SIDE / stride) * (SIDE / stride)) as usize;
                let mut data = vec![0.0; cells * width];
                if let Some((s, i, b, score)) = hot
                    && s == stride
                {
                    {
                        match kind {
                            "cls" | "obj" => data[i] = score,
                            "bbox" => data[i * 4..i * 4 + 4].copy_from_slice(&b),
                            _ => {
                                for n in 0..5 {
                                    data[i * 10 + 2 * n] = 0.1 * n as f32;
                                    data[i * 10 + 2 * n + 1] = 0.5;
                                }
                            }
                        }
                    }
                }
                out.push(Tensor::new(vec![1, cells, width], data).unwrap());
            }
        }
        out
    }

    #[test]
    fn decodes_one_cell() {
        // Stride 16, column 5, row 3 → index 3*40+5. Box centred in the cell,
        // 2 cells wide (ln 2), 1 cell high.
        let i = 3 * 40 + 5;
        let out = heads(Some((16, i, [0.5, 0.5, 2f32.ln(), 0.0], 0.9)));
        let faces = decode(&NAMES, &out, 0.5).unwrap();
        assert_eq!(faces.len(), 1);
        let f = faces[0];
        assert!((f.score - 0.9).abs() < 1e-6);
        let (cx, cy) = (5.5 * 16.0, 3.5 * 16.0);
        assert!((f.rect.x - (cx - 16.0)).abs() < 1e-3, "{f:?}");
        assert!((f.rect.y - (cy - 8.0)).abs() < 1e-3);
        assert!((f.rect.w - 32.0).abs() < 1e-3 && (f.rect.h - 16.0).abs() < 1e-3);
        assert!((f.keypoints[2].x - (5.0 + 0.2) * 16.0).abs() < 1e-3);
        assert!((f.keypoints[2].y - 3.5 * 16.0).abs() < 1e-3);
    }

    #[test]
    fn threshold_nan_and_bad_shapes() {
        assert!(decode(&NAMES, &heads(None), 0.5).unwrap().is_empty());
        let low = heads(Some((8, 0, [0.0; 4], 0.4)));
        assert!(decode(&NAMES, &low, 0.5).unwrap().is_empty());
        let mut nan = heads(Some((8, 0, [0.0; 4], 0.9)));
        nan[0] = {
            let mut d = nan[0].data().to_vec();
            d[0] = f32::NAN;
            Tensor::new(vec![1, 6400, 1], d).unwrap()
        };
        assert!(decode(&NAMES, &nan, 0.5).unwrap().is_empty());
        let wild = heads(Some((8, 0, [0.0, 0.0, 1e9, 1e9], 0.9)));
        let f = decode(&NAMES, &wild, 0.5).unwrap();
        assert!(f.iter().all(|f| f.rect.w.is_finite()));
        let mut short = heads(None);
        short[0] = Tensor::new(vec![1, 10, 1], vec![0.0; 10]).unwrap();
        assert!(matches!(
            decode(&NAMES, &short, 0.5),
            Err(AnalyzeError::Output(_))
        ));
        assert!(matches!(
            decode(&NAMES[..11], &heads(None)[..11], 0.5),
            Err(AnalyzeError::Output(_))
        ));
    }

    fn face(x: f32, score: f32) -> Face {
        Face {
            rect: Rect::new(x, 0.0, 10.0, 10.0),
            keypoints: [Point::default(); 5],
            score,
        }
    }

    #[test]
    fn nms_keeps_best_and_caps() {
        let kept = nms(vec![face(0.0, 0.9), face(1.0, 0.8), face(50.0, 0.7)], 0.3);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].score, 0.9);
        assert_eq!(kept[1].rect.x, 50.0);
        let many = (0..200).map(|i| face(i as f32 * 20.0, 0.9)).collect();
        assert_eq!(nms(many, 0.3).len(), MAX_FACES);
    }

    #[test]
    fn mapping_clips_to_image() {
        let t = Affine::scale_translate(2.0, 2.0, -10.0, -10.0);
        let f = map_face(&face(0.0, 0.9), &t, 5, 5);
        assert_eq!(f.rect, Rect::new(0.0, 0.0, 5.0, 5.0));
    }
}
