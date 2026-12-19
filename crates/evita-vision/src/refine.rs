//! Matte edge refinement (#131): the model's alpha, made at 768×512, is
//! refined against the photo with a guided filter (He, Sun and Tang), so its
//! edge follows hair and clothes rather than a coarse outline. Where the
//! photo has an edge (dark hair against a pink wall), the refined alpha has
//! one too; where it is flat, the alpha stays smooth.
//!
//! It runs once per photo at analysis time, at most [`REFINE_SIDE`] pixels
//! on the long side, and the refined plane is what the cache keeps. CPU only:
//! a handful of O(pixels) box means, whatever the photo size.

use crate::mask::MaskPlane;
use crate::preprocess::box_downscale;
use evita_core::ImageF32;
use evita_core::edge::box_mean;

/// Long side of the refined plane (smaller photos keep their size).
pub const REFINE_SIDE: u32 = 2048;
/// Filter radius in matte pixels: the edge can move about this far, which
/// covers the softness of an upscaled matte.
const RADIUS: f32 = 3.0;
/// Regularisation: larger keeps the alpha smoother, smaller follows the
/// photo's edges more closely (guide values 0..1).
const EPS: f32 = 1e-4;
/// Filter passes.
const PASSES: usize = 2;

/// Size of the refined plane for a `w × h` photo.
pub fn refined_size(w: u32, h: u32) -> (u32, u32) {
    let long = w.max(h).max(1);
    if long <= REFINE_SIDE {
        return (w.max(1), h.max(1));
    }
    let s = REFINE_SIDE as f32 / long as f32;
    (
        ((w as f32 * s).round() as u32).max(1),
        ((h as f32 * s).round() as u32).max(1),
    )
}

/// The photo's grey guide at `rw × rh` (perceptual, 0..1).
fn guide(img: &ImageF32, rw: u32, rh: u32) -> Vec<f32> {
    let factor = (img.width() / rw).min(img.height() / rh);
    let small;
    let src = if factor >= 2 {
        small = box_downscale(img, factor);
        &small
    } else {
        img
    };
    let (sw, sh) = (src.width(), src.height());
    let (kx, ky) = (sw as f32 / rw as f32, sh as f32 / rh as f32);
    let px = src.pixels();
    // Linear luminance, interpolated, then made perceptual once per pixel.
    let grey = |x: u32, y: u32| {
        let i = (y as usize * sw as usize + x as usize) * ImageF32::CHANNELS;
        0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]
    };
    let mut out = Vec::with_capacity(rw as usize * rh as usize);
    for y in 0..rh {
        let fy = ((y as f32 + 0.5) * ky - 0.5).clamp(0.0, (sh - 1) as f32);
        let (y0, ty) = (fy.floor() as u32, fy.fract());
        let y1 = (y0 + 1).min(sh - 1);
        for x in 0..rw {
            let fx = ((x as f32 + 0.5) * kx - 0.5).clamp(0.0, (sw - 1) as f32);
            let (x0, tx) = (fx.floor() as u32, fx.fract());
            let x1 = (x0 + 1).min(sw - 1);
            let top = grey(x0, y0) * (1.0 - tx) + grey(x1, y0) * tx;
            let bot = grey(x0, y1) * (1.0 - tx) + grey(x1, y1) * tx;
            let l = top * (1.0 - ty) + bot * ty;
            out.push(evita_core::color::linear_to_srgb(l.clamp(0.0, 1.0)));
        }
    }
    out
}

/// Guided filter of `p` with guide `g` (both `w × h`), radius `r`.
pub fn guided_filter(g: &[f32], p: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let mean = |v: Vec<f32>| {
        let mut v = v;
        box_mean(&mut v, w, h, r);
        v
    };
    // The four means are independent: one thread each.
    let (mi, mp, mii, mip) = std::thread::scope(|s| {
        let mii = s.spawn(|| mean(g.iter().map(|v| v * v).collect()));
        let mip = s.spawn(|| mean(g.iter().zip(p).map(|(a, b)| a * b).collect()));
        let mp = s.spawn(|| mean(p.to_vec()));
        let mi = mean(g.to_vec());
        (
            mi,
            mp.join().unwrap(),
            mii.join().unwrap(),
            mip.join().unwrap(),
        )
    });
    let mut a = vec![0.0f32; g.len()];
    let mut b = vec![0.0f32; g.len()];
    for i in 0..g.len() {
        let var = (mii[i] - mi[i] * mi[i]).max(0.0);
        let cov = mip[i] - mi[i] * mp[i];
        a[i] = cov / (var + eps);
        b[i] = mp[i] - a[i] * mi[i];
    }
    let (ma, mb) = std::thread::scope(|s| {
        let mb = s.spawn(|| mean(b));
        (mean(a), mb.join().unwrap())
    });
    g.iter()
        .zip(ma.iter().zip(&mb))
        .map(|(gi, (a, b))| (a * gi + b).clamp(0.0, 1.0))
        .collect()
}

/// The matte `plane` (covering the whole photo) refined against `img`, at
/// [`refined_size`].
pub fn refine(img: &ImageF32, plane: &MaskPlane) -> MaskPlane {
    let (rw, rh) = refined_size(img.width(), img.height());
    let g = guide(img, rw, rh);
    let (kx, ky) = (
        plane.width() as f32 / rw as f32,
        plane.height() as f32 / rh as f32,
    );
    let p: Vec<f32> = (0..rh)
        .flat_map(|y| (0..rw).map(move |x| (x, y)))
        .map(|(x, y)| plane.sample((x as f32 + 0.5) * kx, (y as f32 + 0.5) * ky))
        .collect();
    let r = ((RADIUS * kx.recip().max(ky.recip())).round() as usize).max(2);
    // A second pass pulls the edge the rest of the way onto the photo's.
    let mut q = p;
    for _ in 0..PASSES {
        q = guided_filter(&g, &q, rw as usize, rh as usize, r, EPS);
    }
    MaskPlane::from_unit_f32(rw, rh, &q).expect("refined size matches")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refined_size_caps_the_long_side() {
        assert_eq!(refined_size(6000, 4000), (2048, 1365));
        assert_eq!(refined_size(4000, 6000), (1365, 2048));
        assert_eq!(refined_size(800, 600), (800, 600));
    }

    /// #131 regression (the pink wall by the hair): a dark "hair" disc on a
    /// bright saturated wall, and a coarse quarter-size matte that spills two
    /// matte pixels onto the wall with a soft edge. After
    /// refinement the matte's 0.5 edge is within 3 px of the hair's edge, on
    /// every side.
    #[test]
    fn refined_edge_follows_the_hair_not_the_spill() {
        let (w, h) = (400u32, 400u32);
        let (cx, cy, rad) = (200.0f32, 200.0f32, 100.0f32);
        let dist =
            |x: u32, y: u32| ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let px = if dist(x, y) < rad {
                    [0.02, 0.015, 0.01, 1.0] // dark hair
                } else {
                    [0.9, 0.25, 0.45, 1.0] // pink wall (linear)
                };
                data.extend_from_slice(&px);
            }
        }
        let img = ImageF32::from_raw(w, h, data).unwrap();
        // Coarse matte at a quarter size: edge at radius 108, soft over ±6 px.
        let (mw, mh) = (100u32, 100u32);
        let coarse: Vec<f32> = (0..mh)
            .flat_map(|y| (0..mw).map(move |x| (x, y)))
            .map(|(x, y)| {
                let d = dist(x * 4 + 2, y * 4 + 2);
                ((108.0 - d) / 12.0 + 0.5).clamp(0.0, 1.0)
            })
            .collect();
        let plane = MaskPlane::from_unit_f32(mw, mh, &coarse).unwrap();
        let refined = refine(&img, &plane);
        assert_eq!((refined.width(), refined.height()), (w, h));
        // Walk out from the centre along 8 directions: where does each matte
        // cross 0.5?
        let edge = |m: &dyn Fn(f32, f32) -> f32, ang: f32| -> f32 {
            let (dx, dy) = (ang.cos(), ang.sin());
            (0..190)
                .map(|t| t as f32)
                .find(|&t| m(cx + dx * t, cy + dy * t) < 0.5)
                .unwrap_or(190.0)
        };
        let before = |x: f32, y: f32| plane.sample(x / 4.0, y / 4.0);
        let after = |x: f32, y: f32| refined.sample(x, y);
        for k in 0..8 {
            let ang = k as f32 * std::f32::consts::FRAC_PI_4;
            let (b, a) = (edge(&before, ang), edge(&after, ang));
            assert!((b - rad).abs() >= 6.0, "the coarse matte spills: {b}");
            assert!(
                (a - rad).abs() <= 3.0,
                "direction {k}: edge at {a}, hair at {rad}"
            );
        }
    }

    #[test]
    fn a_flat_photo_keeps_the_alpha_smooth() {
        let img = ImageF32::from_raw(64, 64, [0.5f32, 0.5, 0.5, 1.0].repeat(64 * 64)).unwrap();
        let ramp: Vec<f32> = (0..64 * 64).map(|i| (i % 64) as f32 / 63.0).collect();
        let plane = MaskPlane::from_unit_f32(64, 64, &ramp).unwrap();
        let r = refine(&img, &plane);
        for x in 10..54u32 {
            assert!((r.get(x, 32) - plane.get(x, 32)).abs() < 0.03, "x {x}");
        }
    }
}
