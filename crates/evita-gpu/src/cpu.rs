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

/// See `lighten_lines` in kernels.wgsl.
const LINE_FROM: f32 = 0.015;
const LINE_FULL: f32 = 0.06;
const POINTS_FROM: f32 = 0.5;
const POINTS_FULL: f32 = 0.9;
const DEEP_FROM: f32 = 0.6;
const DEEP_FULL: f32 = 0.85;
#[allow(clippy::approx_constant)] // The same rounded values as the shader.
const DIRECTIONS: [[f32; 2]; 8] = [
    [1.0, 0.0],
    [0.92388, 0.38268],
    [0.70711, 0.70711],
    [0.38268, 0.92388],
    [0.0, 1.0],
    [-0.38268, 0.92388],
    [-0.70711, 0.70711],
    [-0.92388, 0.38268],
];

fn smoothstep(from: f32, to: f32, v: f32) -> f32 {
    let t = ((v - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Lighten long, thin lines darker than the skin on both sides of them
/// (wrinkles); see `lighten_lines` in kernels.wgsl. One pass per line width,
/// narrow to wide. Nothing gets darker, and spots, pores, edges and wide
/// shading stay as they are.
pub fn lighten_lines(img: &ImageF32, p: crate::LineParams) -> ImageF32 {
    let passes = p.passes();
    // How dark a line is, is judged on the photo, not on what the narrower
    // passes made of it.
    let photo = gaussian(img, passes[0].sigma_fine);
    let mut out = img.clone();
    for pass in passes {
        out = lighten_width(&out, &photo, p.amount, pass);
    }
    out
}

fn lighten_width(img: &ImageF32, photo: &ImageF32, amount: f32, p: crate::LinePass) -> ImageF32 {
    let photo = photo.pixels().as_chunks::<4>().0;
    let (w, h) = (img.width() as isize, img.height() as isize);
    let fine = gaussian(img, p.sigma_fine);
    let soft = box_blur(&box_blur(&fine, p.soft), p.soft);
    let fine = fine.pixels().as_chunks::<4>().0;
    let soft = soft.pixels().as_chunks::<4>().0;
    let luma = |c: &[f32]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let tone: Vec<f32> = soft.iter().map(|c| luma(c)).collect();
    // Per direction: the offset to one side, and to the five points along.
    let r = p.radius as f32;
    let px = |v: f32| (v + 0.5).floor() as isize;
    let offsets = DIRECTIONS.map(|[dx, dy]| {
        let along = [-2.0f32, -1.0, 0.0, 1.0, 2.0]
            .map(|k| (px(dx * (k * 0.6 * r)), px(dy * (k * 0.6 * r))));
        ((px(-dy * r), px(dx * r)), along)
    });
    let mut out = img.clone();
    let rows = (h as usize).div_ceil(workers(h as usize));
    let stride = w as usize * 4;
    std::thread::scope(|s| {
        for (chunk_i, chunk) in out.pixels_mut().chunks_mut(rows * stride).enumerate() {
            let (tone, offsets) = (&tone, &offsets);
            s.spawn(move || {
                let at = |x: isize, y: isize| (y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize;
                for (i, px) in chunk.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (x, y) = (i as isize % w, (chunk_i * rows) as isize + i as isize / w);
                    let here = tone[at(x, y)];
                    // The skin beside the line, over the directions it could
                    // run in, weighted by how clearly it does.
                    let (mut side, mut weight, mut found) = ([0f32; 4], 0.0, 0.0f32);
                    for ((sx, sy), along) in offsets {
                        let mut line = 0.0;
                        for (n, (ax, ay)) in along.iter().enumerate() {
                            // Too few of the points left to reach POINTS_FROM.
                            if line + (5 - n) as f32 <= 5.0 * POINTS_FROM {
                                break;
                            }
                            let (qx, qy) = (x + ax, y + ay);
                            let base = tone[at(qx + sx, qy + sy)].min(tone[at(qx - sx, qy - sy)]);
                            let rel = (base - tone[at(qx, qy)]) / base.max(1e-4);
                            line += ((rel - LINE_FROM) / (LINE_FULL - LINE_FROM)).clamp(0.0, 1.0);
                        }
                        let g = smoothstep(POINTS_FROM, POINTS_FULL, line / 5.0);
                        if g == 0.0 {
                            continue;
                        }
                        let (a, b) = (at(x + sx, y + sy), at(x - sx, y - sy));
                        let base = tone[a].min(tone[b]);
                        let k = g * (base - here).max(0.0) / base.max(1e-4);
                        for c in 0..3 {
                            side[c] += k * (soft[a][c] + soft[b][c]);
                        }
                        side[3] += k * base;
                        weight += k;
                        found = found.max(g);
                    }
                    if weight <= 0.0 {
                        continue;
                    }
                    let base = side[3] / weight;
                    let f = &fine[at(x, y)];
                    let lf = luma(f);
                    if lf >= base {
                        continue;
                    }
                    let deep = (base - luma(&photo[at(x, y)])) / base.max(1e-4);
                    let t = amount * found * (1.0 - smoothstep(DEEP_FROM, DEEP_FULL, deep));
                    // Towards the colour of the skin beside the line.
                    let scale = base / luma(&side).max(1e-6);
                    for c in 0..3 {
                        px[c] += t * (side[c] * scale - f[c]).max(0.0);
                    }
                }
            });
        }
    });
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

    /// Skin with a dark line 6 px wide at x = 40, a wide shadow (x 80..130),
    /// a bright line at x = 150 and a hard edge to dark at x = 180, plus fine
    /// texture (a 1 px checker).
    fn lined(w: u32, h: u32) -> ImageF32 {
        let mut img = ImageF32::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let k = match x {
                    37..=42 => 0.7,
                    80..=129 => 0.8,
                    148..=152 => 1.2,
                    180.. => 0.3,
                    _ => 1.0,
                } + if (x + y) % 2 == 0 { 0.02 } else { -0.02 };
                img.set(x, y, [0.6 * k, 0.42 * k, 0.34 * k, 1.0]);
            }
        }
        img
    }

    fn lines(amount: f32) -> crate::LineParams {
        crate::LineParams {
            amount,
            width: 8.0,
            keep: 1.5,
        }
    }

    #[test]
    fn lighten_lines_fills_dark_lines_only_and_keeps_texture() {
        let img = lined(220, 40);
        let out = lighten_lines(&img, lines(1.0));
        let at = |i: &ImageF32, x: u32| (i.get(x, 20)[1] + i.get(x + 1, 20)[1]) / 2.0;
        let (skin, before, after) = (at(&img, 20), at(&img, 39), at(&out, 39));
        assert!(
            skin - after < 0.25 * (skin - before),
            "line {before} -> {after}, skin {skin}"
        );
        // The checker is still there on the line.
        let step = |i: &ImageF32| (i.get(39, 20)[1] - i.get(40, 20)[1]).abs();
        assert!(step(&out) > 0.9 * step(&img));
        // Skin, the wide shadow's middle, the bright line and both sides of the
        // hard edge stay (the edge within a hundredth of a step).
        for x in [10, 20, 60, 100, 150, 170, 178, 179, 180, 181, 200] {
            let d = (at(&out, x) - at(&img, x)).abs();
            assert!(d < 0.002, "x {x} moved by {d}");
        }
        // Never darker, alpha untouched, nothing at amount 0.
        for (a, b) in img.pixels().iter().zip(out.pixels()) {
            assert!(b >= a);
        }
        assert_eq!(out.get(39, 20)[3], 1.0);
        assert_eq!(lighten_lines(&img, lines(0.0)), img);
    }

    /// A grey line on brown skin fades to the skin's colour, not to a lighter
    /// grey.
    #[test]
    fn lighten_lines_gives_a_line_the_colour_of_the_skin() {
        let mut img = ImageF32::new(120, 120).unwrap();
        for y in 0..120 {
            for x in 0..120 {
                let line = (56..64).contains(&x);
                img.set(
                    x,
                    y,
                    if line {
                        [0.2, 0.2, 0.2, 1.0]
                    } else {
                        [0.6, 0.42, 0.34, 1.0]
                    },
                );
            }
        }
        for width in [8.0, 30.0, 100.0] {
            let p = crate::LineParams {
                width,
                ..lines(1.0)
            };
            let c = lighten_lines(&img, p).get(60, 60);
            assert!(
                (c[0] / c[1] - 0.6 / 0.42).abs() < 0.08,
                "width {width}: {c:?}"
            );
            assert!(
                (c[2] / c[1] - 0.34 / 0.42).abs() < 0.08,
                "width {width}: {c:?}"
            );
        }
    }

    /// A line width far wider than the lines leaves no pattern: along curved
    /// lines close together the result is as even as the lines were.
    #[test]
    fn lighten_lines_leaves_no_pattern_at_a_wide_setting() {
        let mut img = ImageF32::new(400, 400).unwrap();
        let ring = |x: u32, y: u32| (x as f32 - 200.0).hypot(y as f32 - 200.0);
        for y in 0..400 {
            for x in 0..400 {
                let d = [90.0f32, 130.0]
                    .iter()
                    .map(|r| (ring(x, y) - r).abs())
                    .fold(f32::MAX, f32::min);
                let k = 1.0 - 0.3 * (4.5 - d).clamp(0.0, 1.0);
                img.set(x, y, [0.6 * k, 0.42 * k, 0.34 * k, 1.0]);
            }
        }
        let p = crate::LineParams {
            width: 90.0,
            ..lines(1.0)
        };
        let out = lighten_lines(&img, p);
        let (mut lo, mut hi) = (f32::MAX, 0f32);
        for y in 0..400 {
            for x in 0..400 {
                if (ring(x, y) - 90.0).abs() < 1.0 {
                    let v = out.get(x, y)[1];
                    (lo, hi) = (lo.min(v), hi.max(v));
                }
            }
        }
        assert!(
            hi - lo < 0.05 * 0.42,
            "from {lo:.3} to {hi:.3} along one line"
        );
        assert!(lo > 0.85 * 0.42, "the line barely softened: {lo:.3}");
    }

    /// Spots and pores aren't lines: a round dark dot stays, a line of the same
    /// width and darkness softens, at any angle.
    #[test]
    fn lighten_lines_leaves_dots_and_finds_any_angle() {
        let draw = |dark: &dyn Fn(f32, f32) -> bool| {
            let mut img = ImageF32::new(120, 120).unwrap();
            for y in 0..120 {
                for x in 0..120 {
                    let k = if dark(x as f32 - 60.0, y as f32 - 60.0) {
                        0.75
                    } else {
                        1.0
                    };
                    img.set(x, y, [0.6 * k, 0.42 * k, 0.34 * k, 1.0]);
                }
            }
            img
        };
        let left = |img: &ImageF32| {
            let out = lighten_lines(img, lines(1.0));
            (0.42 - out.get(60, 60)[1]) / (0.42 - img.get(60, 60)[1])
        };
        let dot = left(&draw(&|x, y| x.hypot(y) < 3.0));
        assert!(dot > 0.8, "a dot lost {:.2} of its darkness", 1.0 - dot);
        for deg in (0..180).step_by(11) {
            let (s, c) = (deg as f32).to_radians().sin_cos();
            let line = left(&draw(&|x, y| (x * s - y * c).abs() < 2.0));
            assert!(line < 0.4, "a line at {deg} degrees kept {line:.2}");
        }
    }
}
