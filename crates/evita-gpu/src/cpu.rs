//! CPU implementations of the GPU kernels. Golden tests compare GPU output against
//! these, and they are the renderer when no hardware GPU is available, so they are
//! written to be fast as well as simple.

use evita_core::ImageF32;

/// Multiply RGB by 2^`ev`; alpha unchanged.
pub fn exposure(img: &ImageF32, ev: f32) -> ImageF32 {
    let k = ev.exp2();
    let mut out = img.clone();
    for [r, g, b, _] in out.pixels_mut().as_chunks_mut::<4>().0 {
        *r *= k;
        *g *= k;
        *b *= k;
    }
    out
}

/// Box blur, all channels, clamp-to-edge.
///
/// Separable running sums: a horizontal pass and then a vertical pass, each O(1)
/// per pixel whatever the radius, and split across threads by rows. The result
/// equals [`box_blur_reference`] up to float rounding (sums are kept in f64).
pub fn box_blur(img: &ImageF32, radius: u32) -> ImageF32 {
    if radius == 0 {
        return img.clone();
    }
    let (w, h) = (img.width() as usize, img.height() as usize);
    let r = radius as usize;
    let stride = w * 4;
    let n = (2 * r + 1) as f64;
    let rows_per_worker = h.div_ceil(workers(h));

    // Horizontal pass: each row blurred along x.
    let src = img.pixels();
    let mut tmp = vec![0f32; stride * h];
    std::thread::scope(|s| {
        for (chunk_i, chunk) in tmp.chunks_mut(rows_per_worker * stride).enumerate() {
            s.spawn(move || {
                for (i, out) in chunk.chunks_mut(stride).enumerate() {
                    let y = chunk_i * rows_per_worker + i;
                    blur_row(&src[y * stride..(y + 1) * stride], out, r, n);
                }
            });
        }
    });

    // Vertical pass: a running sum of whole rows, so memory is read row by row.
    let mut out = img.clone();
    let tmp = &tmp;
    let row = |y: isize| {
        let y = y.clamp(0, h as isize - 1) as usize;
        &tmp[y * stride..(y + 1) * stride]
    };
    std::thread::scope(|s| {
        for (chunk_i, chunk) in out
            .pixels_mut()
            .chunks_mut(rows_per_worker * stride)
            .enumerate()
        {
            s.spawn(move || {
                let y0 = (chunk_i * rows_per_worker) as isize;
                let ri = r as isize;
                let mut acc = vec![0f64; stride];
                for dy in -ri..=ri {
                    add_into(&mut acc, row(y0 + dy));
                }
                for (i, dst) in chunk.chunks_mut(stride).enumerate() {
                    let y = y0 + i as isize;
                    for (d, a) in dst.iter_mut().zip(&acc) {
                        *d = (a / n) as f32;
                    }
                    add_into(&mut acc, row(y + ri + 1));
                    sub_from(&mut acc, row(y - ri));
                }
            });
        }
    });
    out
}

/// Three box blurs approximating a Gaussian of `sigma`. Matches
/// [`crate::Kernels::gaussian_into`].
pub fn gaussian(img: &ImageF32, sigma: f32) -> ImageF32 {
    let r = crate::box_radius(sigma);
    box_blur(&box_blur(&box_blur(img, r), r), r)
}

/// Frequency-separation skin smoothing; see `skin_combine` in kernels.wgsl.
/// `mask` holds one value per pixel (`None` = everywhere).
pub fn skin_smooth(img: &ImageF32, mask: Option<&[f32]>, p: crate::SkinParams) -> ImageF32 {
    let n = img.width() as usize * img.height() as usize;
    if let Some(m) = mask {
        assert_eq!(m.len(), n, "mask matches the image");
    }
    let w_at = |i: usize| mask.map_or(1.0, |m| m[i].clamp(0.0, 1.0));
    let mut packed = img.clone();
    for (i, px) in packed
        .pixels_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        let w = w_at(i);
        *px = [px[0] * w, px[1] * w, px[2] * w, w];
    }
    let gf = gaussian(&packed, p.sigma_fine);
    let gc = gaussian(&packed, p.sigma_coarse);
    let mut out = img.clone();
    let (gf, gc) = (
        gf.pixels().as_chunks::<4>().0,
        gc.pixels().as_chunks::<4>().0,
    );
    for (i, px) in out
        .pixels_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        let w = w_at(i);
        let (f, c) = (gf[i], gc[i]);
        let (df, dc) = (f[3].max(1e-4), c[3].max(1e-4));
        for ch in 0..3 {
            let lf = f[ch] / df;
            let lc = c[ch] / dc;
            let band = (lf - lc) + (1.0 - p.texture) * (px[ch] - lf);
            px[ch] = (px[ch] - p.amount * w * band).max(0.0);
        }
    }
    out
}

/// `mix(orig, effect, mask)` per pixel, all four channels.
pub fn mask_blend(orig: &ImageF32, effect: &ImageF32, mask: &[f32]) -> ImageF32 {
    assert_eq!(
        mask.len(),
        orig.pixels().len() / 4,
        "mask matches the image"
    );
    let mut out = effect.clone();
    let o = orig.pixels().as_chunks::<4>().0;
    for ((px, a), m) in out
        .pixels_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(o)
        .zip(mask)
    {
        let m = m.clamp(0.0, 1.0);
        for c in 0..4 {
            px[c] = a[c] + (px[c] - a[c]) * m;
        }
    }
    out
}

/// One row (RGBA interleaved), clamp-to-edge, running sum along x.
fn blur_row(row: &[f32], out: &mut [f32], r: usize, n: f64) {
    let w = (row.len() / 4) as isize;
    let ri = r as isize;
    let px = |x: isize| {
        let i = x.clamp(0, w - 1) as usize * 4;
        &row[i..i + 4]
    };
    let mut acc = [0f64; 4];
    for dx in -ri..=ri {
        add_into(&mut acc, px(dx));
    }
    for (x, dst) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        for (d, a) in dst.iter_mut().zip(&acc) {
            *d = (a / n) as f32;
        }
        let x = x as isize;
        add_into(&mut acc, px(x + ri + 1));
        sub_from(&mut acc, px(x - ri));
    }
}

fn add_into(acc: &mut [f64], v: &[f32]) {
    for (a, x) in acc.iter_mut().zip(v) {
        *a += f64::from(*x);
    }
}

fn sub_from(acc: &mut [f64], v: &[f32]) {
    for (a, x) in acc.iter_mut().zip(v) {
        *a -= f64::from(*x);
    }
}

fn workers(rows: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, rows.max(1))
}

/// The direct O(rÂ²) box blur: every output pixel averages its (2r+1)Â² window.
/// Too slow for real images; kept as the test oracle for [`box_blur`] and the
/// GPU kernels.
pub fn box_blur_reference(img: &ImageF32, radius: u32) -> ImageF32 {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let r = i64::from(radius);
    let n = ((2 * r + 1) * (2 * r + 1)) as f64;
    let src = img.pixels();
    let mut out = img.clone();
    let dst = out.pixels_mut();
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0f64; 4];
            for dy in -r..=r {
                let sy = (y + dy).clamp(0, h - 1);
                for dx in -r..=r {
                    let sx = (x + dx).clamp(0, w - 1);
                    let i = ((sy * w + sx) * 4) as usize;
                    for (a, v) in acc.iter_mut().zip(&src[i..i + 4]) {
                        *a += f64::from(*v);
                    }
                }
            }
            let o = ((y * w + x) * 4) as usize;
            for (d, a) in dst[o..o + 4].iter_mut().zip(acc) {
                *d = (a / n) as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: u32, h: u32) -> ImageF32 {
        let mut s = 0x1234_5678u32;
        let data = (0..w * h * 4)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 24) as f32
            })
            .collect();
        ImageF32::from_raw(w, h, data).unwrap()
    }

    fn max_diff(a: &ImageF32, b: &ImageF32) -> f32 {
        a.pixels()
            .iter()
            .zip(b.pixels())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn running_sum_blur_matches_the_direct_window() {
        // Radii larger than the image exercise clamping on both sides at once.
        for (w, h) in [(1, 1), (1, 7), (9, 1), (23, 17), (64, 5)] {
            let img = pattern(w, h);
            for r in [0, 1, 2, 5, 40] {
                let d = max_diff(&box_blur(&img, r), &box_blur_reference(&img, r));
                assert!(d <= 1e-5, "{w}x{h} r {r}: {d}");
            }
        }
    }

    fn params(amount: f32, texture: f32) -> crate::SkinParams {
        crate::SkinParams {
            amount,
            texture,
            sigma_fine: 1.5,
            sigma_coarse: 12.0,
        }
    }

    #[test]
    fn skin_smooth_zero_amount_or_empty_mask_is_identity() {
        let img = pattern(40, 30);
        assert_eq!(skin_smooth(&img, None, params(0.0, 0.5)), img);
        let zero = vec![0.0; 40 * 30];
        assert_eq!(skin_smooth(&img, Some(&zero), params(1.0, 0.0)), img);
    }

    #[test]
    fn skin_smooth_removes_blemishes_and_keeps_fine_texture() {
        // Flat skin tone + a fine checker (texture) + a soft dark spot (blemish).
        let (w, h) = (96u32, 96u32);
        let mut img = ImageF32::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let tex = if (x + y) % 2 == 0 { 0.02 } else { -0.02 };
                let d2 = (x as f32 - 48.0).powi(2) + (y as f32 - 48.0).powi(2);
                let spot = -0.15 * (-d2 / (2.0 * 4.0 * 4.0)).exp();
                img.set(
                    x,
                    y,
                    [0.5 + tex + spot, 0.4 + tex + spot, 0.35 + tex + spot, 1.0],
                );
            }
        }
        let out = skin_smooth(&img, None, params(1.0, 1.0));
        // The blemish centre comes back most of the way to the skin tone.
        let before = 0.5 - img.get(48, 48)[0];
        let after = 0.5 - (out.get(48, 48)[0] + out.get(49, 48)[0]) / 2.0;
        assert!(after < before * 0.35, "spot depth {before} -> {after}");
        // The checker survives away from the spot.
        let contrast = |im: &ImageF32| (im.get(10, 10)[0] - im.get(11, 10)[0]).abs();
        assert!(contrast(&out) > contrast(&img) * 0.8, "texture kept");
        // texture = 0 flattens it too.
        let flat = skin_smooth(&img, None, params(1.0, 0.0));
        assert!(contrast(&flat) < contrast(&img) * 0.3, "texture removed");
        // Alpha untouched.
        assert!(out.pixels().as_chunks::<4>().0.iter().all(|p| p[3] == 1.0));
    }

    #[test]
    fn skin_smooth_does_not_bleed_across_the_mask_edge() {
        // Left half dark "hair", right half skin with mask = 1 only on the skin.
        let (w, h) = (64u32, 16u32);
        let mut img = ImageF32::new(w, h).unwrap();
        let mut mask = vec![0.0; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let skin = x >= 32;
                let v = if skin { 0.5 } else { 0.02 };
                img.set(x, y, [v, v, v, 1.0]);
                mask[(y * w + x) as usize] = if skin { 1.0 } else { 0.0 };
            }
        }
        let out = skin_smooth(&img, Some(&mask), params(1.0, 1.0));
        // Skin next to the edge stays at its tone (no dark halo).
        for x in 32..40 {
            assert!(
                (out.get(x, 8)[0] - 0.5).abs() < 1e-3,
                "x {x}: {}",
                out.get(x, 8)[0]
            );
        }
        // Outside the mask nothing changes.
        assert_eq!(out.get(5, 8), img.get(5, 8));
    }

    #[test]
    fn blur_cost_does_not_grow_with_radius() {
        // #59: r=64 on 24 MP took over 10 minutes with the direct window. A 1 MP
        // image at r=64 must now take about as long as at r=1.
        let img = pattern(1000, 1000);
        let time = |r| {
            let t = std::time::Instant::now();
            std::hint::black_box(box_blur(&img, r));
            t.elapsed()
        };
        let (small, large) = (time(1), time(64));
        assert!(
            large < small * 4 + std::time::Duration::from_millis(250),
            "r=1 {small:?}, r=64 {large:?}"
        );
    }
}
