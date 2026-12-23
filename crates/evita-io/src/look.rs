//! The default look of a developed RAW (#113, #117): a tone curve and light
//! capture sharpening. Without them a RAW is flatter, darker and softer than
//! the camera's own JPEG of the same shot.
//!
//! It is part of developing the RAW, before any edit, so the preview, scene
//! analysis and export all start from the same pixels.

use evita_core::{
    ImageF32,
    color::{linear_to_srgb, srgb_to_linear},
};

/// Contrast of the tone curve: the exponent of [`tone`].
const CONTRAST: f32 = 1.25;
/// Brightness of the tone curve: smaller is brighter.
const SHOULDER: f32 = 0.28;

/// Share of the fine detail added back.
const SHARPEN: f32 = 0.6;
/// Differences this small (sRGB-encoded) are always treated as noise.
const NOISE: f32 = 0.004;
/// A noisy photo's threshold: this many times its typical (median) difference.
const NOISE_SCALE: f32 = 3.0;
/// Most a pixel moves (sRGB-encoded), so hard edges don't get halos.
const LIMIT: f32 = 0.06;
/// Half of a 5-tap Gaussian (sigma 0.9 px), centre first.
const KERNEL: [f32; 3] = [0.442_1, 0.238_5, 0.040_45];

/// Entries of the lookup tables, which are interpolated.
const LUT: usize = 4096;

/// The tone curve on linear light: an S-curve that keeps black and white
/// fixed and never clips.
fn tone(x: f32) -> f32 {
    let p = x.powf(CONTRAST);
    (1.0 + SHOULDER) * p / (p + SHOULDER)
}

fn lut(f: impl Fn(f32) -> f32) -> Vec<f32> {
    (0..=LUT + 1).map(|i| f(i as f32 / LUT as f32)).collect()
}

/// `table` at `x`, clamped to `[0, 1]`.
#[inline]
fn at(table: &[f32], x: f32) -> f32 {
    let f = x.clamp(0.0, 1.0) * LUT as f32;
    let i = f as usize;
    table[i] + (table[i + 1] - table[i]) * (f - i as f32)
}

/// What sharpening adds to a pixel that differs by `d` from its surroundings.
#[inline]
fn sharpen(d: f32, noise: f32) -> f32 {
    let kept = (d.abs() - noise).max(0.0).copysign(d);
    (kept * SHARPEN).clamp(-LIMIT, LIMIT)
}

/// The noise threshold for this photo, from about 60,000 pixels spread over
/// it. Most of a photo is smooth or out of focus, so the median difference
/// from the surroundings is its noise, not its detail.
fn noise_level(luma: &[f32], w: usize, h: usize) -> f32 {
    let step = ((w * h) as f32 / 60_000.0).sqrt().ceil() as usize;
    let mut d = Vec::new();
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let mut blurred = 0.0;
            for dy in -2isize..=2 {
                let row = y.saturating_add_signed(dy).min(h - 1) * w;
                for dx in -2isize..=2 {
                    let k = KERNEL[dy.unsigned_abs()] * KERNEL[dx.unsigned_abs()];
                    blurred += k * luma[row + x.saturating_add_signed(dx).min(w - 1)];
                }
            }
            d.push((luma[y * w + x] - blurred).abs());
        }
    }
    let mid = d.len() / 2;
    let median = *d.select_nth_unstable_by(mid, f32::total_cmp).1;
    (median * NOISE_SCALE).max(NOISE)
}

/// Apply the look to linear-light RGBA in place.
pub(crate) fn apply(img: &mut ImageF32) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let rows = h.div_ceil(workers).max(1);
    // Indexed by the square root, which spends the entries on the shadows.
    let toned = lut(|r| linear_to_srgb(tone(r * r)));
    let linear = lut(srgb_to_linear);

    // Tone curve, leaving the pixels sRGB-encoded; and their brightness.
    let mut luma = vec![0f32; w * h];
    std::thread::scope(|s| {
        for (px, lu) in img
            .pixels_mut()
            .chunks_mut(rows * w * 4)
            .zip(luma.chunks_mut(rows * w))
        {
            let toned = &toned;
            s.spawn(move || {
                for (p, l) in px.as_chunks_mut::<4>().0.iter_mut().zip(lu) {
                    for c in &mut p[..3] {
                        *c = at(toned, c.max(0.0).sqrt());
                    }
                    *l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                }
            });
        }
    });

    let noise = noise_level(&luma, w, h);
    // Sharpen the brightness only, so colour noise isn't amplified.
    std::thread::scope(|s| {
        for (ci, px) in img.pixels_mut().chunks_mut(rows * w * 4).enumerate() {
            let (luma, linear) = (&luma, &linear);
            s.spawn(move || {
                let mut col = vec![0f32; w];
                for (ri, row) in px.chunks_exact_mut(w * 4).enumerate() {
                    let y = ci * rows + ri;
                    let line = |dy: isize| {
                        let y = y.saturating_add_signed(dy).min(h - 1);
                        &luma[y * w..(y + 1) * w]
                    };
                    let (a, b, c, d, e) = (line(-2), line(-1), line(0), line(1), line(2));
                    for x in 0..w {
                        col[x] = KERNEL[0] * c[x]
                            + KERNEL[1] * (b[x] + d[x])
                            + KERNEL[2] * (a[x] + e[x]);
                    }
                    let v = |x: usize, dx: isize| col[x.saturating_add_signed(dx).min(w - 1)];
                    for (x, p) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let blurred = KERNEL[0] * v(x, 0)
                            + KERNEL[1] * (v(x, -1) + v(x, 1))
                            + KERNEL[2] * (v(x, -2) + v(x, 2));
                        let add = sharpen(c[x] - blurred, noise);
                        for ch in &mut p[..3] {
                            *ch = at(linear, *ch + add);
                        }
                    }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 3]) -> ImageF32 {
        let px = (0..w * h)
            .flat_map(|i| {
                let [r, g, b] = f(i % w, i / w);
                [r, g, b, 1.0]
            })
            .collect();
        ImageF32::from_raw(w, h, px).unwrap()
    }

    #[test]
    fn the_kernel_keeps_brightness() {
        let sum = KERNEL[0] + 2.0 * (KERNEL[1] + KERNEL[2]);
        assert!((sum - 1.0).abs() < 1e-3, "{sum}");
    }

    #[test]
    fn tone_keeps_the_ends_rises_and_never_clips() {
        assert_eq!(tone(0.0), 0.0);
        assert!((tone(1.0) - 1.0).abs() < 1e-6);
        let v: Vec<f32> = (0..=1000).map(|i| tone(i as f32 / 1000.0)).collect();
        assert!(v.windows(2).all(|p| p[0] < p[1]), "strictly rising");
        assert!(v[999] < 1.0, "highlights below white stay below white");
        assert!(tone(0.18) > 0.18, "midtones get brighter");
    }

    /// Flat areas get the curve only, and neutral grey stays neutral.
    #[test]
    fn flat_areas_get_only_the_curve() {
        for g in [0.0, 0.001, 0.02, 0.18, 0.5, 0.99, 1.0] {
            let mut i = image(9, 7, |_, _| [g; 3]);
            apply(&mut i);
            for p in i.pixels().chunks(4) {
                assert!((linear_to_srgb(p[0]) - linear_to_srgb(tone(g))).abs() < 1.0 / 512.0);
                assert!(p[0] == p[1] && p[1] == p[2] && p[3] == 1.0, "{p:?}");
            }
        }
    }

    /// An edge gets steeper, by a limited amount, and noise is left alone.
    #[test]
    fn edges_sharpen_within_the_limit_and_noise_does_not() {
        let edge = |x: u32| if x < 8 { 0.1 } else { 0.4 };
        let mut i = image(16, 5, |x, _| [edge(x); 3]);
        apply(&mut i);
        let enc = |x: u32| linear_to_srgb(i.get(x, 2)[0]);
        let flat = |v: f32| linear_to_srgb(tone(v));
        let (dark, light) = (flat(0.1) - enc(7), enc(8) - flat(0.4));
        assert!(dark > 0.01 && light > 0.01, "{dark} {light}");
        assert!(dark <= LIMIT + 1e-3 && light <= LIMIT + 1e-3);
        assert!((enc(2) - flat(0.1)).abs() < 1e-3, "away from the edge");
        assert_eq!(sharpen(NOISE * 0.9, NOISE), 0.0);
    }

    /// In a grainy photo the grain isn't sharpened, but a real edge still is.
    #[test]
    fn grain_is_left_alone() {
        // Deterministic grain of about ±0.02 around two grey levels.
        let grain = |x: u32, y: u32| {
            let n = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263))
                .wrapping_mul(1_274_126_177);
            ((n >> 16) & 0xff) as f32 / 255.0 * 0.04 - 0.02
        };
        let base = |x: u32| if x < 64 { 0.2 } else { 0.6 };
        let mut i = image(128, 64, |x, y| [base(x) + grain(x, y); 3]);
        let curve_only = |x: u32, y: u32| linear_to_srgb(tone(base(x) + grain(x, y)));
        apply(&mut i);
        let moved = |x: u32, y: u32| (linear_to_srgb(i.get(x, y)[0]) - curve_only(x, y)).abs();
        let mean = |x0: u32, x1: u32| {
            let n = ((x1 - x0) * 64) as f32;
            (0..64)
                .flat_map(|y| (x0..x1).map(move |x| (x, y)))
                .map(|(x, y)| moved(x, y))
                .sum::<f32>()
                / n
        };
        let (flat, edge) = (mean(4, 60), mean(63, 65));
        // How far the grain itself strays from flat grey, on average.
        let size = (0..64)
            .flat_map(|y| (4..60).map(move |x| (x, y)))
            .map(|(x, y)| (curve_only(x, y) - linear_to_srgb(tone(0.2))).abs())
            .sum::<f32>()
            / (56.0 * 64.0);
        assert!(flat < 0.1 * size, "grain of {size} moved by {flat}");
        assert!(edge > 0.02, "edge moved by {edge}");
    }

    /// Bands are computed on several threads: no seams, tiny images included.
    #[test]
    fn any_size_works_and_rows_match() {
        for (w, h) in [(1, 1), (1, 9), (9, 1), (3, 2), (33, 131)] {
            let mut i = image(w, h, |x, _| [(x % 3) as f32 * 0.3; 3]);
            apply(&mut i);
            for y in 1..h {
                for x in 0..w {
                    assert_eq!(i.get(x, y), i.get(x, 0));
                }
            }
        }
    }
}
