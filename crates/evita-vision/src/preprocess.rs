//! Image → model input tensor (#38): one warp covers resize, letterbox and
//! rotated face crops, so every model shares the same, tested sampling code.

use crate::geom::{Affine, Point};
use evita_core::ImageF32;
use evita_ml::{InferError, Tensor};

/// How a model wants its input (recorded per model; #38 checks it against the
/// model's documented spec).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InputSpec {
    pub width: u32,
    pub height: u32,
    /// Channel order in the tensor: `false` = RGB, `true` = BGR.
    pub bgr: bool,
    /// sRGB-encode the linear pixels first (nearly every vision model is
    /// trained on sRGB-encoded images).
    pub srgb: bool,
    /// Value range before normalisation: 1.0 for 0..1, 255.0 for 0..255.
    pub range: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Value (before normalisation, in `range` units) for pixels outside the image.
    pub pad: f32,
}

fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Bilinear sample of channel values at continuous image coordinates; `None`
/// outside the image.
fn sample(img: &ImageF32, p: Point) -> Option<[f32; 3]> {
    let (w, h) = (img.width() as f32, img.height() as f32);
    if !(0.0..w).contains(&p.x) || !(0.0..h).contains(&p.y) {
        return None;
    }
    let fx = (p.x - 0.5).clamp(0.0, w - 1.0);
    let fy = (p.y - 0.5).clamp(0.0, h - 1.0);
    let (x0, y0) = (fx.floor() as u32, fy.floor() as u32);
    let (x1, y1) = (
        (x0 + 1).min(img.width() - 1),
        (y0 + 1).min(img.height() - 1),
    );
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let (a, b, c, d) = (
        img.get(x0, y0),
        img.get(x1, y0),
        img.get(x0, y1),
        img.get(x1, y1),
    );
    let mut out = [0.0; 3];
    for (i, o) in out.iter_mut().enumerate() {
        let top = a[i] * (1.0 - tx) + b[i] * tx;
        let bot = c[i] * (1.0 - tx) + d[i] * tx;
        *o = top * (1.0 - ty) + bot * ty;
    }
    Some(out)
}

/// Average `factor × factor` blocks (in linear light) so a later warp that
/// shrinks a lot does not alias. Pixel `(x, y)` of the result covers source
/// pixels `[x·k, (x+1)·k)`, so image → result is an exact scale by `1/k`; the
/// last `< k` columns/rows are dropped unless that would leave nothing.
pub fn box_downscale(img: &ImageF32, factor: u32) -> ImageF32 {
    let k = factor.max(1);
    let (w, h) = (img.width(), img.height());
    let (ow, oh) = ((w / k).max(1), (h / k).max(1));
    let (bw, bh) = (k.min(w), k.min(h));
    let src = img.pixels();
    let mut data = vec![0.0f32; ow as usize * oh as usize * ImageF32::CHANNELS];
    let n = (bw * bh) as f32;
    for oy in 0..oh {
        for ox in 0..ow {
            let mut acc = [0.0f32; 4];
            for y in oy * k..oy * k + bh {
                let row = (y as usize * w as usize + (ox * k) as usize) * ImageF32::CHANNELS;
                for px in src[row..row + bw as usize * ImageF32::CHANNELS]
                    .as_chunks::<4>()
                    .0
                {
                    for (a, v) in acc.iter_mut().zip(px) {
                        *a += v;
                    }
                }
            }
            let o = (oy as usize * ow as usize + ox as usize) * ImageF32::CHANNELS;
            for c in 0..4 {
                data[o + c] = acc[c] / n;
            }
        }
    }
    ImageF32::from_raw(ow, oh, data).expect("size checked above")
}

/// Warp `img` into a `1 × 3 × H × W` NCHW tensor. `image_to_model` maps image
/// coordinates to model-input coordinates (e.g. [`crate::geom::Letterbox::to_model`]
/// or [`Affine::aligned_crop`]). Each output pixel centre is mapped back and
/// sampled bilinearly. Returns an error only if the map is degenerate.
pub fn warp_to_tensor(
    img: &ImageF32,
    image_to_model: &Affine,
    spec: &InputSpec,
) -> Result<Tensor, InferError> {
    let inv = image_to_model.inverse().ok_or_else(|| InferError::Run {
        backend: "preprocess",
        model: "-".into(),
        reason: "degenerate image-to-model transform".into(),
    })?;
    let (w, h) = (spec.width as usize, spec.height as usize);
    let plane = w * h;
    let mut data = vec![0.0f32; 3 * plane];
    for y in 0..h {
        for x in 0..w {
            let p = inv.apply(Point::new(x as f32 + 0.5, y as f32 + 0.5));
            let rgb = sample(img, p).map(|c| {
                c.map(|v| {
                    let v = if spec.srgb { linear_to_srgb(v) } else { v };
                    v * spec.range
                })
            });
            for (ch, slot) in (0..3).enumerate() {
                let src = if spec.bgr { 2 - ch } else { ch };
                let v = rgb.map_or(spec.pad, |c| c[src]);
                data[slot * plane + y * w + x] = (v - spec.mean[slot]) / spec.std[slot];
            }
        }
    }
    Tensor::new(vec![1, 3, h, w], data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Letterbox;

    const PLAIN: InputSpec = InputSpec {
        width: 4,
        height: 4,
        bgr: false,
        srgb: false,
        range: 1.0,
        mean: [0.0; 3],
        std: [1.0; 3],
        pad: -1.0,
    };

    fn ramp(w: u32, h: u32) -> ImageF32 {
        let mut img = ImageF32::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                img.set(x, y, [x as f32 / w as f32, y as f32 / h as f32, 0.25, 1.0]);
            }
        }
        img
    }

    #[test]
    fn box_downscale_averages_blocks() {
        let img = ramp(7, 5);
        let small = box_downscale(&img, 2);
        assert_eq!((small.width(), small.height()), (3, 2));
        let want =
            (img.get(2, 2)[0] + img.get(3, 2)[0] + img.get(2, 3)[0] + img.get(3, 3)[0]) / 4.0;
        assert!((small.get(1, 1)[0] - want).abs() < 1e-6);
        // Larger factor than the image: one pixel, the mean of what exists.
        let one = box_downscale(&ramp(3, 2), 8);
        assert_eq!((one.width(), one.height()), (1, 1));
        assert_eq!(box_downscale(&img, 1).pixels(), img.pixels());
    }

    #[test]
    fn identity_warp_copies_pixels() {
        let img = ramp(4, 4);
        let t = warp_to_tensor(&img, &Affine::IDENTITY, &PLAIN).unwrap();
        assert_eq!(t.shape(), &[1, 3, 4, 4]);
        for y in 0..4 {
            for x in 0..4 {
                let px = img.get(x, y);
                for (c, want) in px.iter().take(3).enumerate() {
                    let v = t.data()[c * 16 + y as usize * 4 + x as usize];
                    assert!((v - want).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn bgr_normalise_and_pad() {
        let img = ramp(2, 4);
        let spec = InputSpec {
            bgr: true,
            range: 255.0,
            mean: [10.0, 20.0, 30.0],
            std: [2.0, 2.0, 2.0],
            ..PLAIN
        };
        // 2×4 letterboxed into 4×4: one padded column each side.
        let lb = Letterbox::fit(2, 4, 4, 4);
        let t = warp_to_tensor(&img, &lb.to_model(), &spec).unwrap();
        let d = t.data();
        assert_eq!(d[0], (-1.0 - 10.0) / 2.0, "left pad");
        // Channel 0 holds blue (0.25 · 255) at an inside pixel.
        assert!((d[1] - (0.25 * 255.0 - 10.0) / 2.0).abs() < 1e-4);
    }

    #[test]
    fn srgb_encoding_applies() {
        let mut img = ImageF32::new(1, 1).unwrap();
        img.set(0, 0, [0.214_041, 0.0, 1.0, 1.0]);
        let spec = InputSpec {
            width: 1,
            height: 1,
            srgb: true,
            ..PLAIN
        };
        let t = warp_to_tensor(&img, &Affine::IDENTITY, &spec).unwrap();
        assert!((t.data()[0] - 0.5).abs() < 1e-3);
        assert_eq!(t.data()[1], 0.0);
        assert!((t.data()[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn degenerate_map_is_an_error() {
        let img = ramp(2, 2);
        let flat = Affine([0.0; 6]);
        assert!(warp_to_tensor(&img, &flat, &PLAIN).is_err());
    }
}
