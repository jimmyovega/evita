//! Person matte (#104): soft subject alpha for the whole photo with MODNet
//! (Apache-2.0), from the authors' own ONNX export.
//!
//! The model is fully convolutional. As upstream does, the photo is resized
//! so its short side is [`REF_SIDE`] (both sides rounded down to a multiple of
//! 32), with the long side capped by the runner's tile (so an out-of-memory
//! GPU retries smaller, T8). The cache keeps the alpha at that resolution as
//! one plane; [`matte_mask`] samples it bilinearly into any frame, so preview
//! and export read the same matte.

use crate::cache::Entry;
use crate::geom::Affine;
use crate::mask::MaskPlane;
use crate::preprocess::{InputSpec, box_downscale, warp_to_tensor};
use crate::runner::{AnalyzeError, Analyzer, Photo, RunCtx};
use evita_core::mask::Frame;
use serde::{Deserialize, Serialize};

/// Model name in `models/manifest.toml`.
pub const MATTE_MODEL: &str = "modnet_photographic";
/// Cache task name.
pub const MATTE_TASK: &str = "matte";
/// Short side of the model input (MODNet's reference size).
pub const REF_SIDE: u32 = 512;
/// Long-side caps tried in order; the runner moves to the next on out-of-memory.
const TILES: [u32; 2] = [1024, 512];
const STRIDE: u32 = 32;
/// Bump when the resize or decoding changes.
const PREPROC_VERSION: u32 = 1;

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
