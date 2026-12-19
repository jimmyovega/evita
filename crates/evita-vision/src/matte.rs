//! Person matte (#104): soft subject alpha for the whole photo with MODNet
//! (Apache-2.0), from the authors' own ONNX export.
//!
//! The model is fully convolutional. As upstream does, the photo is resized
//! so its short side is [`REF_SIDE`] (both sides rounded down to a multiple of
//! 32), with the long side capped by the runner's tile (so an out-of-memory
//! GPU retries smaller, T8). The cache keeps the alpha at that resolution as
//! one plane; [`matte_mask`] samples it bilinearly into any frame, so preview
//! and export read the same matte.
//!
//! MODNet is a portrait model: it looks for one, roughly centred subject. In
//! a group it can miss half of the people at the edges (#131). With two or
//! more confident faces, [`PeopleMatte`] also runs it once per person box
//! ([`crate::people`]), each person then the centred subject, and keeps the
//! higher alpha of the whole-photo and per-person mattes at each pixel. One
//! face (or none) gives exactly the whole-photo matte.

use crate::ImageId;
use crate::cache::Entry;
use crate::face::FaceDetections;
use crate::geom::{Affine, Rect};
use crate::mask::MaskPlane;
use crate::preprocess::{InputSpec, box_downscale, warp_to_tensor};
use crate::runner::{AnalyzeError, Analyzer, Photo, RunCtx};
use evita_core::ImageF32;
use evita_core::mask::Frame;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// Model name in `models/manifest.toml`.
pub const MATTE_MODEL: &str = "modnet_photographic";
/// Cache task name.
pub const MATTE_TASK: &str = "matte";
/// Short side of the model input (MODNet's reference size).
pub const REF_SIDE: u32 = 512;
/// Long-side caps tried in order; the runner moves to the next on out-of-memory.
const TILES: [u32; 2] = [1024, 512];
const STRIDE: u32 = 32;
/// Bump when the resize, decoding or refinement changes (2: refined against
/// the photo, #131).
const PREPROC_VERSION: u32 = 2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Matte {
    /// Size of the analysed (upright) image. The alpha plane is smaller and
    /// covers the whole image.
    pub width: u32,
    pub height: u32,
}

/// The matte analyser.
#[derive(Debug, Clone, Copy, Default)]
pub struct MatteAnalyzer;

const fn spec(width: u32, height: u32) -> InputSpec {
    InputSpec {
        width,
        height,
        bgr: false,
        srgb: true,
        range: 1.0,
        mean: [0.5; 3],
        std: [0.5; 3],
        pad: 0.0,
    }
}

/// Model input size for a `w × h` image: short side [`REF_SIDE`], long side at
/// most `max_long`, both multiples of 32 (at least 32).
pub fn input_size(w: u32, h: u32, max_long: u32) -> (u32, u32) {
    let (w64, h64) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let s = (f64::from(REF_SIDE) / w64.min(h64)).min(f64::from(max_long) / w64.max(h64));
    let round = |v: f64| ((v as u32) / STRIDE * STRIDE).max(STRIDE);
    (round(w64 * s), round(h64 * s))
}

impl Analyzer for MatteAnalyzer {
    type Meta = Matte;

    fn task(&self) -> &str {
        MATTE_TASK
    }
    fn model(&self) -> &str {
        MATTE_MODEL
    }
    fn preproc_version(&self) -> u32 {
        PREPROC_VERSION
    }
    fn tiles(&self) -> &[u32] {
        &TILES
    }

    fn analyze(
        &self,
        session: &mut dyn evita_ml::Session,
        photo: &Photo<'_>,
        ctx: &RunCtx<'_>,
    ) -> Result<Entry<Matte>, AnalyzeError> {
        let mut entry = model_matte(session, photo, ctx)?;
        ctx.cancel.check()?;
        refine_entry(&mut entry, photo.image);
        Ok(entry)
    }
}

/// The matte refined against the photo (#131).
fn refine_entry(entry: &mut Entry<Matte>, img: &evita_core::ImageF32) {
    entry.planes[0] = crate::refine::refine(img, &entry.planes[0]);
}

/// The model's matte, at its own resolution.
fn model_matte(
    session: &mut dyn evita_ml::Session,
    photo: &Photo<'_>,
    ctx: &RunCtx<'_>,
) -> Result<Entry<Matte>, AnalyzeError> {
    {
        let img = photo.image;
        let (w, h) = (img.width(), img.height());
        let (mw, mh) = input_size(w, h, ctx.tile.max(STRIDE));
        let (sx, sy) = (f64::from(mw) / f64::from(w), f64::from(mh) / f64::from(h));
        // Average blocks first when shrinking a lot, so the warp doesn't alias.
        let factor = (1.0 / sx.max(sy)).floor() as u32;
        let shrunk;
        let (src, f) = if factor >= 2 {
            shrunk = box_downscale(img, factor);
            (&shrunk, f64::from(factor))
        } else {
            (img, 1.0)
        };
        ctx.cancel.check()?;
        let src_to_model = Affine::scale_translate(sx * f, sy * f, 0.0, 0.0);
        let input = warp_to_tensor(src, &src_to_model, &spec(mw, mh))?;
        let outputs = session.run(&[input])?;
        let plane = decode(&outputs, mw, mh)?;
        Ok(Entry {
            meta: Matte {
                width: w,
                height: h,
            },
            planes: vec![plane],
        })
    }
}

/// Per-person runs at most (the largest faces first).
const MAX_PERSON_RUNS: usize = 8;
/// A person's matte box: the person box widened by this around its centre,
/// so the model sees some background beside the arms.
const PERSON_MARGIN: f32 = 1.5;
/// Width of the fade at a person box's inner edges, as a fraction of the
/// box's smaller side (edges on the photo's border don't fade).
const FEATHER: f32 = 0.1;
/// Bump when the person runs or the merge change.
const PEOPLE_VERSION: u32 = 1;

/// The matte with a run per person for groups (#131). It needs each photo's
/// face detections, so build it after the detection batch.
#[derive(Debug, Clone)]
pub struct PeopleMatte {
    faces: HashMap<ImageId, FaceDetections>,
    version: u32,
}

impl PeopleMatte {
    /// `detector_sha256`: the face detector's pinned hash (the person boxes
    /// come from its faces, so a new detector recomputes the matte).
    pub fn new(detector_sha256: &str, faces: HashMap<ImageId, FaceDetections>) -> Self {
        let h = Sha256::new()
            .chain_update(PREPROC_VERSION.to_le_bytes())
            .chain_update(PEOPLE_VERSION.to_le_bytes())
            .chain_update(detector_sha256.as_bytes())
            .finalize();
        Self {
            faces,
            version: u32::from_le_bytes([h[0], h[1], h[2], h[3]]),
        }
    }
}

/// Where each person's matte runs: their person box widened by
/// [`PERSON_MARGIN`], clipped to the photo. Empty for fewer than two faces.
pub fn person_crops(faces: &FaceDetections, w: u32, h: u32) -> Vec<Rect> {
    let mut people = crate::people::people(faces, w, h);
    if people.len() < 2 {
        return Vec::new();
    }
    people.sort_by(|a, b| b.0.area().total_cmp(&a.0.area()));
    people.truncate(MAX_PERSON_RUNS);
    people
        .iter()
        .map(|(f, b)| {
            // Around the face: the person box may already be clipped.
            let c = f.center();
            let half = f.w * crate::people::BODY_WIDTH * PERSON_MARGIN / 2.0;
            let x0 = (c.x - half).max(0.0);
            let x1 = (c.x + half).min(w as f32);
            Rect::new(x0, b.y, x1 - x0, b.h)
        })
        .filter(|r| r.w >= 1.0 && r.h >= 1.0)
        .collect()
}

/// MODNet alpha for the `crop` of `img` (image pixels), at the model's
/// reference size for that crop.
fn crop_alpha(
    session: &mut dyn evita_ml::Session,
    img: &ImageF32,
    crop: &Rect,
    max_long: u32,
    shrunk: &mut HashMap<u32, ImageF32>,
) -> Result<MaskPlane, AnalyzeError> {
    let (cw, ch) = (crop.w.max(1.0), crop.h.max(1.0));
    let (mw, mh) = input_size(cw.round() as u32, ch.round() as u32, max_long);
    let (sx, sy) = (f64::from(mw) / f64::from(cw), f64::from(mh) / f64::from(ch));
    let factor = (1.0 / sx.max(sy)).floor() as u32;
    let (src, f) = if factor >= 2 {
        let s = shrunk
            .entry(factor)
            .or_insert_with(|| box_downscale(img, factor));
        (&*s, f64::from(factor))
    } else {
        (img, 1.0)
    };
    let image_to_model =
        Affine::scale_translate(sx, sy, -f64::from(crop.x) * sx, -f64::from(crop.y) * sy);
    let src_to_model = Affine::scale_translate(f, f, 0.0, 0.0).then(&image_to_model);
    let input = warp_to_tensor(src, &src_to_model, &spec(mw, mh))?;
    let outputs = session.run(&[input])?;
    decode(&outputs, mw, mh)
}

/// Fold a person's matte (`alpha` over `crop`) into the whole-photo `plane`
/// of a `w × h` photo: the higher of the two at each pixel, the person's
/// faded out towards the crop's inner edges.
pub fn merge_person(plane: &mut MaskPlane, w: u32, h: u32, crop: &Rect, alpha: &MaskPlane) {
    let (pw, ph) = (plane.width(), plane.height());
    let (kx, ky) = (w as f32 / pw as f32, h as f32 / ph as f32);
    let feather = (crop.w.min(crop.h) * FEATHER).max(1.0);
    let inner = |d: f32, at_border: bool| if at_border { f32::INFINITY } else { d };
    let mut data = plane.data().to_vec();
    for py in 0..ph {
        let iy = (py as f32 + 0.5) * ky;
        if iy < crop.y || iy >= crop.y + crop.h {
            continue;
        }
        for px in 0..pw {
            let ix = (px as f32 + 0.5) * kx;
            if ix < crop.x || ix >= crop.x + crop.w {
                continue;
            }
            let d = inner(ix - crop.x, crop.x <= 0.0)
                .min(inner(crop.x + crop.w - ix, crop.x + crop.w >= w as f32))
                .min(inner(iy - crop.y, crop.y <= 0.0))
                .min(inner(crop.y + crop.h - iy, crop.y + crop.h >= h as f32));
            let weight = (d / feather).clamp(0.0, 1.0);
            let a = alpha.sample(
                (ix - crop.x) / crop.w * alpha.width() as f32,
                (iy - crop.y) / crop.h * alpha.height() as f32,
            );
            let v = (a * weight * 255.0).round() as u8;
            let i = (py * pw + px) as usize;
            data[i] = data[i].max(v);
        }
    }
    *plane = MaskPlane::new(pw, ph, data).expect("same size");
}

impl Analyzer for PeopleMatte {
    type Meta = Matte;

    fn task(&self) -> &str {
        MATTE_TASK
    }
    fn model(&self) -> &str {
        MATTE_MODEL
    }
    fn preproc_version(&self) -> u32 {
        self.version
    }
    fn tiles(&self) -> &[u32] {
        &TILES
    }

    fn analyze(
        &self,
        session: &mut dyn evita_ml::Session,
        photo: &Photo<'_>,
        ctx: &RunCtx<'_>,
    ) -> Result<Entry<Matte>, AnalyzeError> {
        let mut entry = model_matte(session, photo, ctx)?;
        let img = photo.image;
        let (w, h) = (img.width(), img.height());
        let crops = self
            .faces
            .get(photo.id)
            .map(|f| person_crops(f, w, h))
            .unwrap_or_default();
        let mut shrunk = HashMap::new();
        for crop in &crops {
            ctx.cancel.check()?;
            let alpha = crop_alpha(session, img, crop, ctx.tile.max(STRIDE), &mut shrunk)?;
            merge_person(&mut entry.planes[0], w, h, crop, &alpha);
        }
        ctx.cancel.check()?;
        refine_entry(&mut entry, img);
        Ok(entry)
    }
}

/// Matte plane pixels around a region that still belong to it (its soft edge).
const PEOPLE_EDGE: usize = 3;

/// The matte keeping only the regions with a person in them (#131): a
/// connected region (alpha ≥ 0.5) is kept when a confident face centre or at
/// least 3 visible pose body points fall in it, with its soft edge. `faces`
/// and `points` are in image pixels. `None` when there is nothing to go by
/// (no face and no point): then the matte is left as it is.
pub fn people_only(
    matte: &Entry<Matte>,
    faces: &[Rect],
    points: &[Vec<[f32; 2]>],
) -> Option<Entry<Matte>> {
    let plane = matte.planes.first()?;
    if faces.is_empty() && points.iter().all(Vec::is_empty) {
        return None;
    }
    let (w, h) = (plane.width() as usize, plane.height() as usize);
    let (kx, ky) = (
        w as f32 / matte.meta.width.max(1) as f32,
        h as f32 / matte.meta.height.max(1) as f32,
    );
    // Label the regions.
    let mut label = vec![0u32; w * h];
    let mut next = 0u32;
    let mut stack = Vec::new();
    for start in 0..w * h {
        if label[start] != 0 || plane.data()[start] < 128 {
            continue;
        }
        next += 1;
        label[start] = next;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if label[j] == 0 && plane.data()[j] >= 128 {
                    label[j] = next;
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
    }
    let at = |x: f32, y: f32| -> u32 {
        let (px, py) = ((x * kx) as isize, (y * ky) as isize);
        if px < 0 || py < 0 || px as usize >= w || py as usize >= h {
            0
        } else {
            label[py as usize * w + px as usize]
        }
    };
    let mut keep = vec![false; next as usize + 1];
    for f in faces {
        let c = f.center();
        keep[at(c.x, c.y) as usize] = true;
    }
    for person in points {
        let mut votes: HashMap<u32, usize> = HashMap::new();
        for p in person {
            *votes.entry(at(p[0], p[1])).or_default() += 1;
        }
        for (l, n) in votes {
            if n >= 3 {
                keep[l as usize] = true;
            }
        }
    }
    keep[0] = false;
    let mut near: Vec<f32> = label
        .iter()
        .map(|&l| f32::from(u8::from(keep[l as usize])))
        .collect();
    evita_core::edge::dilate(&mut near, w, h, PEOPLE_EDGE);
    let data = plane
        .data()
        .iter()
        .zip(&near)
        .map(|(&v, &n)| if n > 0.5 { v } else { 0 })
        .collect();
    Some(Entry {
        meta: matte.meta.clone(),
        planes: vec![MaskPlane::new(plane.width(), plane.height(), data).expect("same size")],
    })
}

/// Model output `[1, 1, mh, mw]` alpha in 0..1 → a mask plane.
pub fn decode(outputs: &[evita_ml::Tensor], mw: u32, mh: u32) -> Result<MaskPlane, AnalyzeError> {
    let [alpha] = outputs else {
        return Err(AnalyzeError::Output(format!(
            "expected 1 output, got {}",
            outputs.len()
        )));
    };
    if alpha.data().len() != mw as usize * mh as usize {
        return Err(AnalyzeError::Output(format!(
            "unexpected output shape {:?} for a {mw}x{mh} input",
            alpha.shape()
        )));
    }
    MaskPlane::from_unit_f32(mw, mh, alpha.data()).map_err(|e| AnalyzeError::Output(e.to_string()))
}

/// Subject alpha 0..1 for the part of the image `frame` covers (`frame.len()`
/// values, row-major). The frame's full size may differ from the analysed
/// size (a preview); it is mapped by scale.
pub fn matte_mask(matte: &Entry<Matte>, frame: Frame) -> Vec<f32> {
    let mut out = vec![0.0f32; frame.len()];
    let Some(plane) = matte.planes.first() else {
        return out;
    };
    if frame.full_w == 0 || frame.full_h == 0 {
        return out;
    }
    let kx = plane.width() as f32 / frame.full_w as f32;
    let ky = plane.height() as f32 / frame.full_h as f32;
    for y in 0..frame.h {
        let my = (frame.y0 + y) as f32 + 0.5;
        for x in 0..frame.w {
            let mx = (frame.x0 + x) as f32 + 0.5;
            out[(y * frame.w + x) as usize] = plane.sample(mx * kx, my * ky);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use evita_ml::Tensor;

    #[test]
    fn input_size_keeps_the_short_side_at_512_in_steps_of_32() {
        assert_eq!(input_size(6000, 4000, 1024), (768, 512));
        assert_eq!(input_size(4000, 6000, 1024), (512, 768));
        assert_eq!(input_size(512, 512, 1024), (512, 512));
        // Small photos are scaled up, as upstream does.
        assert_eq!(input_size(300, 200, 1024), (768, 512));
        // A panorama is capped by the long side.
        assert_eq!(input_size(8000, 1000, 1024), (1024, 128));
        // A smaller tile (after out-of-memory) shrinks both sides.
        assert_eq!(input_size(6000, 4000, 512), (512, 320));
        // Extreme shapes still give at least one stride.
        assert_eq!(input_size(10000, 1, 1024), (1024, 32));
        assert_eq!(input_size(1, 1, 1024), (512, 512));
    }

    #[test]
    fn decode_checks_the_shape_and_clamps() {
        let t = Tensor::new(vec![1, 1, 2, 3], vec![0.0, 0.5, 1.0, -1.0, 2.0, f32::NAN]).unwrap();
        let p = decode(std::slice::from_ref(&t), 3, 2).unwrap();
        assert_eq!(p.data(), &[0, 128, 255, 0, 255, 0]);
        assert!(decode(std::slice::from_ref(&t), 2, 2).is_err());
        assert!(decode(&[t.clone(), t], 3, 2).is_err());
    }

    fn entry(mw: u32, mh: u32, f: impl Fn(u32, u32) -> u8, w: u32, h: u32) -> Entry<Matte> {
        let data = (0..mh)
            .flat_map(|y| (0..mw).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect();
        Entry {
            meta: Matte {
                width: w,
                height: h,
            },
            planes: vec![MaskPlane::new(mw, mh, data).unwrap()],
        }
    }

    #[test]
    fn mask_maps_frames_by_scale() {
        // Left half subject, in a 64×32 plane for a 6000×3000 photo.
        let m = entry(64, 32, |x, _| if x < 32 { 255 } else { 0 }, 6000, 3000);
        let whole = matte_mask(&m, Frame::whole(600, 300));
        assert!(whole[150 * 600 + 100] > 0.99);
        assert!(whole[150 * 600 + 500] < 0.01);
        // Soft across the boundary at x = 300.
        let edge = whole[150 * 600 + 300];
        assert!(edge > 0.05 && edge < 0.95, "{edge}");
        // A tile of a preview agrees with the whole preview.
        let frame = Frame {
            full_w: 600,
            full_h: 300,
            x0: 250,
            y0: 100,
            w: 100,
            h: 50,
        };
        let part = matte_mask(&m, frame);
        for (x, y) in [(0, 0), (49, 20), (99, 49)] {
            let a = part[y * 100 + x];
            let b = whole[(100 + y) * 600 + 250 + x];
            assert!((a - b).abs() < 1e-6);
        }
    }

    fn dets(faces: &[(f32, f32)]) -> FaceDetections {
        FaceDetections {
            width: 1000,
            height: 500,
            faces: faces
                .iter()
                .map(|&(x, y)| crate::face::Face {
                    rect: Rect::new(x, y, 40.0, 40.0),
                    keypoints: [crate::geom::Point::new(x, y); 5],
                    score: 0.9,
                })
                .collect(),
        }
    }

    /// #131: one run per person only in groups; single portraits are left
    /// to the whole-photo matte.
    #[test]
    fn person_crops_only_for_two_or_more_faces() {
        assert!(person_crops(&dets(&[]), 1000, 500).is_empty());
        assert!(person_crops(&dets(&[(480.0, 50.0)]), 1000, 500).is_empty());
        let c = person_crops(&dets(&[(10.0, 50.0), (940.0, 60.0)]), 1000, 500);
        assert_eq!(c.len(), 2);
        // 3 face widths × 1.5 around each face, clipped to the photo.
        assert_eq!((c[0].x, c[0].x + c[0].w), (0.0, 120.0));
        assert_eq!((c[1].x, c[1].x + c[1].w), (870.0, 1000.0));
        assert_eq!((c[0].y, c[0].y + c[0].h), (30.0, 370.0));
    }

    /// The merge keeps the higher alpha, fades a person's matte out towards
    /// the crop's inner edges, and not at the photo's border.
    #[test]
    fn merge_keeps_the_higher_alpha_and_fades_inner_edges() {
        // Whole-photo plane 100×50 for a 1000×500 photo: subject on the left
        // half only.
        let mut plane = MaskPlane::new(
            100,
            50,
            (0..50 * 100)
                .map(|i| if i % 100 < 50 { 200 } else { 0 })
                .collect(),
        )
        .unwrap();
        // A person crop at the right edge, x 800..1000, all subject.
        let crop = Rect::new(800.0, 100.0, 200.0, 300.0);
        let alpha = MaskPlane::new(20, 30, vec![255; 600]).unwrap();
        merge_person(&mut plane, 1000, 500, &crop, &alpha);
        let at = |x: u32, y: u32| plane.get(x, y);
        assert!(
            (at(10, 25) - 200.0 / 255.0).abs() < 1e-6,
            "left half unchanged"
        );
        assert_eq!(at(60, 25), 0.0, "outside the crop unchanged");
        assert_eq!(at(95, 25), 1.0, "inside: the person's alpha");
        assert_eq!(at(99, 25), 1.0, "no fade at the photo's right border");
        assert!(at(80, 25) < 0.5, "fades in at the crop's inner left edge");
        assert!(at(90, 10) < 0.5, "and at its top edge");
    }

    #[test]
    fn empty_entries_and_frames_are_safe() {
        let m = Entry {
            meta: Matte {
                width: 10,
                height: 10,
            },
            planes: Vec::new(),
        };
        assert_eq!(matte_mask(&m, Frame::whole(4, 4)), vec![0.0; 16]);
        let m = entry(4, 4, |_, _| 255, 10, 10);
        assert!(matte_mask(&m, Frame::whole(0, 0)).is_empty());
    }
}
