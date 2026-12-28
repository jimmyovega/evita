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

fn smoothstep(from: f32, to: f32, v: f32) -> f32 {
    let t = ((v - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn tone(c: [f32; 3]) -> f32 {
    (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(1e-4)
}

fn stops(a: [f32; 3], b: [f32; 3]) -> f32 {
    (tone(a) / tone(b)).log2().abs()
}

fn hue(a: [f32; 3], b: [f32; 3]) -> f32 {
    let sum = |c: [f32; 3]| (c[0] + c[1] + c[2]).max(1e-4);
    let (sa, sb) = (sum(a), sum(b));
    (0..3)
        .map(|k| (a[k] / sa - b[k] / sb).abs())
        .fold(0.0, f32::max)
}

/// `f(i)` for every pixel, split across threads.
fn per_pixel(w: u32, h: u32, f: impl Fn(usize) -> [f32; 4] + Sync) -> ImageF32 {
    let mut out = vec![0f32; w as usize * h as usize * 4];
    let rows = (h as usize).div_ceil(workers(h as usize)).max(1) * w as usize;
    std::thread::scope(|s| {
        for (n, chunk) in out.chunks_mut(rows * 4).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, px) in chunk.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *px = f(n * rows + i);
                }
            });
        }
    });
    ImageF32::from_raw(w, h, out).expect("same size")
}

/// The mean of each `k × k` cell; see `fill_reduce` in kernels.wgsl.
fn reduce(img: &ImageF32, k: u32) -> ImageF32 {
    if k == 1 {
        return img.clone();
    }
    let (w, h, k) = (img.width() as usize, img.height() as usize, k as usize);
    let (sw, sh) = (w.div_ceil(k), h.div_ceil(k));
    let px = img.pixels().as_chunks::<4>().0;
    per_pixel(sw as u32, sh as u32, |i| {
        let (x, y) = (i % sw * k, i / sw * k);
        let (x1, y1) = ((x + k).min(w), (y + k).min(h));
        let mut sum = [0f32; 4];
        for row in y..y1 {
            for p in &px[row * w + x..row * w + x1] {
                for c in 0..4 {
                    sum[c] += p[c];
                }
            }
        }
        sum.map(|v| v / ((x1 - x) * (y1 - y)) as f32)
    })
}

/// The value of a `k` times smaller image at pixel `i` of a `w` px wide one;
/// see `cells` in kernels.wgsl.
fn enlarged(small: &ImageF32, k: u32, w: u32, i: usize) -> [f32; 4] {
    let px = small.pixels().as_chunks::<4>().0;
    if k == 1 {
        return px[i];
    }
    let (sw, sh) = (small.width() as usize, small.height() as usize);
    let at = |v: usize, n: usize| {
        let q = ((v as f32 + 0.5) / k as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        (q as usize, (q as usize + 1).min(n - 1), q.fract())
    };
    let (x0, x1, tx) = at(i % w as usize, sw);
    let (y0, y1, ty) = at(i / w as usize, sh);
    let row = |y: usize| -> [f32; 4] {
        let (a, b) = (px[y * sw + x0], px[y * sw + x1]);
        std::array::from_fn(|c| a[c] + (b[c] - a[c]) * tx)
    };
    let (a, b) = (row(y0), row(y1));
    std::array::from_fn(|c| a[c] + (b[c] - a[c]) * ty)
}

/// Wrinkle softening by frequency separation: inside `mask` (`None` =
/// everywhere) the shading is replaced by a smooth fill from the skin around
/// it, and the photo's texture is put back. See kernels.wgsl, `fill_sources`
/// to `soften_lines`.
pub fn soften_lines(img: &ImageF32, mask: Option<&[f32]>, p: crate::LineParams) -> ImageF32 {
    let (w, h) = (img.width(), img.height());
    if let Some(m) = mask {
        assert_eq!(m.len(), img.pixels().len() / 4, "mask matches the image");
    }
    let m_at = |i: usize| mask.map_or(1.0, |m| m[i].clamp(0.0, 1.0));
    let px = |i: &ImageF32, n: usize| i.pixels().as_chunks::<4>().0[n];
    let rgb = |c: [f32; 4]| [c[0], c[1], c[2]];
    let mean = |c: [f32; 4]| rgb(c).map(|v| v / c[3].max(1e-6));

    let fine = gaussian(img, p.keep);
    let mid = gaussian(img, p.sigma_mid());
    let near = per_pixel(w, h, |i| {
        let (c, m) = (px(&mid, i), m_at(i));
        [c[0] * m, c[1] * m, c[2] * m, m]
    });
    // From here to the fill on cells of k px.
    let k = p.shrink();
    let small = |img: &ImageF32, sigma: f32| gaussian(img, sigma / k as f32);
    let near = small(&reduce(&near, k), p.sigma_near());
    let sources = per_pixel(w, h, |i| {
        let (c, n) = (rgb(px(&mid, i)), enlarged(&near, k, w, i));
        let r = mean(n);
        let e = rgb(px(img, i));
        let alike = (1.0 - smoothstep(0.7, 1.4, stops(c, r)))
            * (1.0 - smoothstep(0.06, 0.12, hue(c, r)))
            * (1.0 - smoothstep(0.7, 1.4, stops(e, r)))
            * (1.0 - smoothstep(0.06, 0.12, hue(e, r)))
            * (1.0 - smoothstep(0.2, 0.5, stops(c, e)));
        let m = mask.map_or(1.0, |m| m[i].abs());
        let v = (1.0 - 10.0 * m).max(0.0) * alike * (n[3] * 1000.0).clamp(0.0, 1.0);
        [c[0] * v, c[1] * v, c[2] * v, v]
    });
    let sources = reduce(&sources, k);
    let (sw, sh) = (sources.width(), sources.height());
    let gather = |from: &ImageF32, base: Option<&ImageF32>| {
        let mut fill: Option<ImageF32> = None;
        for sigma in p.sigmas_fill().into_iter().rev() {
            let around = small(from, sigma);
            let under = fill.as_ref().or(base).unwrap_or(&near);
            let next = per_pixel(sw, sh, |i| {
                let (g, u) = (px(&around, i), mean(px(under, i)));
                let b = base.map_or([0.0; 4], |b| px(b, i));
                let enough = if fill.is_none() { 0.2 } else { 0.5 };
                let (m, t) = (mean(g), smoothstep(0.02, enough, g[3]));
                let c: [f32; 3] = std::array::from_fn(|c| u[c] + (b[c] + m[c] - u[c]) * t);
                [c[0], c[1], c[2], 1.0]
            });
            fill = Some(next);
        }
        fill.expect("four sigmas")
    };
    let average = gather(&sources, None);
    let missed = per_pixel(sw, sh, |i| {
        let (s, f) = (px(&sources, i), px(&average, i));
        let v = s[3];
        [s[0] - f[0] * v, s[1] - f[1] * v, s[2] - f[2] * v, v]
    });
    let fill = gather(&missed, Some(&average));
    per_pixel(w, h, |i| {
        let (s, m) = (px(img, i), m_at(i));
        if m <= 0.0 {
            return s;
        }
        let (f, c) = (tone(rgb(px(&fine, i))), tone(rgb(px(&mid, i))));
        let (small, mids) = ((tone(rgb(s)) / f).ln(), (f / c).ln());
        let texture = small * (1.0 - smoothstep(0.08, 0.2, small.abs()))
            + mids * (1.0 - smoothstep(0.01, 0.04, mids.abs()));
        let deep = (tone(mean(enlarged(&near, k, w, i))) / c).log2();
        let t = p.amount * m * (1.0 - smoothstep(1.5, 2.5, deep));
        let (to, e) = (enlarged(&fill, k, w, i), texture.exp());
        let v = |c: usize| s[c] + (to[c].max(0.0) * e - s[c]) * t;
        [v(0), v(1), v(2), s[3]]
    })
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

    const SKIN: [f32; 3] = [0.6, 0.42, 0.34];

    fn lines(amount: f32, width: f32) -> crate::LineParams {
        crate::LineParams {
            amount,
            width,
            keep: 1.5,
        }
    }

    fn draw(w: u32, h: u32, f: impl Fn(f32, f32) -> [f32; 3]) -> ImageF32 {
        let mut img = ImageF32::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let c = f(x as f32, y as f32);
                img.set(x, y, [c[0], c[1], c[2], 1.0]);
            }
        }
        img
    }

    /// A soft-edged vertical stroke `half` px to each side of `cx`.
    fn stroke(w: u32, h: u32, cx: f32, half: f32) -> Vec<f32> {
        (0..w * h)
            .map(|i| ((half - ((i % w) as f32 - cx).abs()) / (half / 2.0)).clamp(0.0, 1.0))
            .collect()
    }

    /// A dark line goes, whatever its angle; pores stay on it; amount 0 and
    /// everything outside the stroke stay exactly as they were.
    #[test]
    fn soften_lines_takes_a_line_and_keeps_texture() {
        for deg in (0..180).step_by(30) {
            let (s, c) = (deg as f32).to_radians().sin_cos();
            let off = |x: f32, y: f32| ((x - 60.0) * s - (y - 60.0) * c).abs();
            let img = draw(120, 120, |x, y| {
                let k = 1.0 - 0.3 * (4.0 - off(x, y)).clamp(0.0, 1.0)
                    + if (x + y) % 2.0 == 0.0 { 0.02 } else { -0.02 };
                SKIN.map(|v| v * k)
            });
            let m: Vec<f32> = (0..120 * 120)
                .map(|i| ((20.0 - off((i % 120) as f32, (i / 120) as f32)) / 8.0).clamp(0.0, 1.0))
                .collect();
            let out = soften_lines(&img, Some(&m), lines(1.0, 16.0));
            let at = |i: &ImageF32| (i.get(60, 60)[1] + i.get(61, 60)[1]) / 2.0;
            let kept = (0.42 - at(&out)) / (0.42 - at(&img));
            assert!(kept.abs() < 0.12, "{deg} degrees: kept {kept:.2}");
            let step = |i: &ImageF32| (i.get(60, 60)[1] - i.get(61, 60)[1]).abs();
            assert!(step(&out) > 0.9 * step(&img), "{deg} degrees: texture lost");
            for (i, m) in m.iter().enumerate().filter(|(_, m)| **m == 0.0) {
                let (x, y) = (i as u32 % 120, i as u32 / 120);
                assert_eq!(out.get(x, y), img.get(x, y), "mask {m}");
            }
            assert_eq!(soften_lines(&img, Some(&m), lines(0.0, 16.0)), img);
        }
    }

    /// The user's smile fold (#11): a wide, reddish shadow on skin that is
    /// light on one side and darker on the other. It must blend from one to
    /// the other, in the skin's colour: no pale patch, no edge at the stroke.
    #[test]
    fn soften_lines_blends_a_wide_fold_into_both_sides() {
        let skin = |x: f32| {
            let k = 1.0 - 0.35 * smoothstep(60.0, 340.0, x);
            SKIN.map(|v| v * k)
        };
        let img = draw(400, 160, |x, _| {
            let g = (-((x - 200.0) / 22.0).powi(2)).exp();
            let c = skin(x);
            [
                c[0] * (1.0 - 0.35 * g),
                c[1] * (1.0 - 0.55 * g),
                c[2] * (1.0 - 0.6 * g),
            ]
        });
        let m = stroke(400, 160, 200.0, 70.0);
        for width in [40.0, 65.0, 100.0] {
            let out = soften_lines(&img, Some(&m), lines(1.0, width));
            let mut last = out.get(100, 80);
            for x in 120..280 {
                let (c, want) = (out.get(x, 80), skin(x as f32));
                for k in 0..3 {
                    let e = c[k] / want[k] - 1.0;
                    assert!(e.abs() < 0.1, "width {width}, x {x}: {c:?} not {want:?}");
                    let jump = (c[k] - last[k]).abs() / want[k];
                    assert!(
                        x == 120 || jump < 0.012,
                        "width {width}: a step of {jump:.4} at {x}"
                    );
                }
                last = c;
            }
        }
    }

    /// Even skin stays as it is under a stroke, whatever lies beside it: a
    /// shading gradient keeps its form, and lips and hair next to the stroke
    /// don't colour it.
    #[test]
    fn soften_lines_leaves_good_skin_alone() {
        let img = draw(300, 200, |x, _| match x {
            ..60.0 => [0.02, 0.015, 0.01],
            200.0.. => [0.35, 0.07, 0.1],
            _ => SKIN.map(|v| v * (0.8 + 0.2 * (x - 60.0) / 140.0)),
        });
        let m: Vec<f32> = (0..300 * 200)
            .map(|i| {
                let (x, y) = ((i % 300) as f32, (i / 300) as f32);
                // Lips and hair are never in the mask (the AI parts).
                let skin = (60.0..200.0).contains(&x);
                f32::from(u8::from(skin)) * ((40.0 - (y - 100.0).abs()) / 20.0).clamp(0.0, 1.0)
            })
            .collect();
        for width in [16.0, 65.0, 100.0] {
            let out = soften_lines(&img, Some(&m), lines(1.0, width));
            for x in 75..185 {
                let (a, b) = (img.get(x, 100), out.get(x, 100));
                for k in 0..3 {
                    let e = b[k] / a[k] - 1.0;
                    assert!(e.abs() < 0.08, "width {width}, x {x}: {a:?} -> {b:?}");
                }
            }
        }
    }

    /// A stroke far wider than the line width keeps the shading under it (a
    /// nose, a cheek), and what the mask marks as a face part (below 0) never
    /// lends its colour, even when it is close to the skin's.
    #[test]
    fn soften_lines_keeps_the_form_of_a_wide_area() {
        let lips = |x: f32| x > 420.0;
        let img = draw(500, 300, |x, _| {
            if lips(x) {
                [0.6, 0.3, 0.3]
            } else {
                SKIN.map(|v| v * (0.8 + 0.2 * (x / 60.0).sin()))
            }
        });
        let m: Vec<f32> = (0..500 * 300)
            .map(|i| if lips((i % 500) as f32) { -1.0 } else { 1.0 })
            .collect();
        let out = soften_lines(&img, Some(&m), lines(1.0, 30.0));
        for x in (40..415).step_by(5) {
            let (a, b) = (img.get(x, 150), out.get(x, 150));
            for k in 0..3 {
                assert!((b[k] / a[k] - 1.0).abs() < 0.12, "x {x}: {a:?} -> {b:?}");
            }
            let hue = b[0] / b[1] / (a[0] / a[1]) - 1.0;
            assert!(hue.abs() < 0.02, "x {x}: lip colour, {hue:.3}");
        }
        assert_eq!(out.get(450, 150), img.get(450, 150), "a face part changed");
    }

    /// A nostril inside the stroke stays dark.
    #[test]
    fn soften_lines_keeps_what_is_far_darker_than_skin() {
        let img = draw(200, 200, |x, y| {
            let k = if (x - 100.0).hypot(y - 100.0) < 14.0 {
                0.04
            } else {
                1.0
            };
            SKIN.map(|v| v * k)
        });
        let out = soften_lines(&img, Some(&stroke(200, 200, 100.0, 50.0)), lines(1.0, 40.0));
        assert!(out.get(100, 100)[1] < 0.1, "{:?}", out.get(100, 100));
    }
}
