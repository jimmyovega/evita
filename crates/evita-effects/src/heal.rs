//! Spot healing and cloning (#151): renders [`Spot`]s onto an image.
//!
//! **Heal** is a membrane fill: the source disc's pixels, plus a smooth
//! correction that makes the patch's edge match the destination's
//! surroundings. The correction is the harmonic function on the disc whose
//! boundary values are the colour differences (destination − source) measured
//! on a ring just outside the spot, averaged in angular bins; for a disc that is
//! the Poisson integral. So the patch takes the low-frequency colour and tone
//! from around the spot (and its gradients) and only the texture from the
//! source: pores, grain and fine detail. **Clone** copies the source as it is.
//! Both blend in over the outer 40 % of the radius.
//!
//! Spots run on the CPU over the image before every other edit, one after
//! another (each sees the ones before), touching only their discs: a few
//! milliseconds per spot at full size. [`pick_source`] chooses a source for a
//! new heal spot.

use evita_core::mask::Frame;
use evita_core::{ImageF32, Spot, SpotMode};

/// Angular bins on the ring around a spot.
const BINS: usize = 32;
/// The ring the colour match is measured on: from the radius out to this
/// many radii.
const RING: f32 = 1.3;
/// Inside this share of the radius a spot is at full strength.
const SOFT: f32 = 0.6;

/// Spots in pixels of the image being rendered.
#[derive(Debug, Clone, Copy)]
struct PxSpot {
    c: [f32; 2],
    r: f32,
    o: [f32; 2],
    mode: SpotMode,
}

fn to_px(s: &Spot, frame: Frame) -> PxSpot {
    let long = frame.scale();
    PxSpot {
        c: [
            s.at[0] * long - frame.x0 as f32,
            s.at[1] * long - frame.y0 as f32,
        ],
        r: s.radius * long,
        // Whole pixels: a fractional offset would interpolate the source and
        // soften the very grain healing is meant to keep.
        o: [(s.offset[0] * long).round(), (s.offset[1] * long).round()],
        mode: s.mode,
    }
}

/// How far from its centre a spot reads pixels, long-edge units: a crop of
/// the photo needs this much margin around the area it shows.
pub fn reach(spots: &[Spot]) -> f32 {
    spots
        .iter()
        .map(|s| s.radius * RING + s.offset[0].hypot(s.offset[1]))
        .fold(0.0, f32::max)
}

/// Render `spots` in order onto `img`, which covers `frame` of the photo at
/// the render's scale. Pixels a spot reads from outside `img` are clamped to
/// its edge, so give a crop [`reach`] of margin.
pub fn apply(img: &mut ImageF32, spots: &[Spot], frame: Frame) {
    debug_assert_eq!((img.width(), img.height()), (frame.w, frame.h));
    for s in spots {
        heal_one(img, to_px(s, frame));
    }
}

fn lum(p: [f32; 4]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

/// Bilinear sample at pixel-index coordinates `(x, y)`, clamped to the image.
fn sample(img: &ImageF32, x: f32, y: f32) -> [f32; 4] {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let x = x.clamp(0.0, w - 1.0);
    let y = y.clamp(0.0, h - 1.0);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as u32, y0 as u32);
    let x1 = (x0 + 1).min(img.width() - 1);
    let y1 = (y0 + 1).min(img.height() - 1);
    let (a, b, c, d) = (
        img.get(x0, y0),
        img.get(x1, y0),
        img.get(x0, y1),
        img.get(x1, y1),
    );
    let mut out = [0.0; 4];
    for i in 0..4 {
        let top = a[i] + (b[i] - a[i]) * fx;
        let bot = c[i] + (d[i] - c[i]) * fx;
        out[i] = top + (bot - top) * fy;
    }
    out
}

/// Integer pixel bounds of a disc, clipped to the image; `None` if empty.
fn bounds(img: &ImageF32, c: [f32; 2], r: f32) -> Option<(u32, u32, u32, u32)> {
    let clip = |v: f32, n: u32| v.clamp(0.0, n as f32) as u32;
    let (x0, x1) = (
        clip((c[0] - r).floor(), img.width()),
        clip((c[0] + r).ceil(), img.width()),
    );
    let (y0, y1) = (
        clip((c[1] - r).floor(), img.height()),
        clip((c[1] + r).ceil(), img.height()),
    );
    (x0 < x1 && y0 < y1).then_some((x0, x1, y0, y1))
}

fn bin_angles() -> [[f32; 2]; BINS] {
    std::array::from_fn(|k| {
        let phi = -std::f32::consts::PI + (k as f32 + 0.5) * std::f32::consts::TAU / BINS as f32;
        [phi.cos(), phi.sin()]
    })
}

/// Destination − source colour on the ring around the spot, per angular
/// bin. Bins with no pixels (at the image edge) take their nearest
/// neighbours'.
fn ring_diffs(img: &ImageF32, s: &PxSpot) -> [[f32; 3]; BINS] {
    let mut sum = [[0.0f64; 3]; BINS];
    let mut n = [0u32; BINS];
    if let Some((x0, x1, y0, y1)) = bounds(img, s.c, s.r * RING) {
        for y in y0..y1 {
            for x in x0..x1 {
                let (dx, dy) = (x as f32 + 0.5 - s.c[0], y as f32 + 0.5 - s.c[1]);
                let rho = dx.hypot(dy);
                if rho < s.r || rho >= s.r * RING {
                    continue;
                }
                let t = (dy.atan2(dx) + std::f32::consts::PI) / std::f32::consts::TAU;
                let k = ((t * BINS as f32) as usize).min(BINS - 1);
                let d = img.get(x, y);
                let src = sample(img, x as f32 + s.o[0], y as f32 + s.o[1]);
                for c in 0..3 {
                    sum[k][c] += f64::from(d[c] - src[c]);
                }
                n[k] += 1;
            }
        }
    }
    let mean: Vec<Option<[f32; 3]>> = (0..BINS)
        .map(|k| (n[k] > 0).then(|| sum[k].map(|v| (v / f64::from(n[k])) as f32)))
        .collect();
    if mean.iter().all(Option::is_none) {
        return [[0.0; 3]; BINS];
    }
    std::array::from_fn(|k| {
        if let Some(m) = mean[k] {
            return m;
        }
        // Nearest filled bins either way round, weighted by closeness.
        let find = |step: isize| {
            (1..BINS as isize).find_map(|i| {
                let j = (k as isize + step * i).rem_euclid(BINS as isize) as usize;
                mean[j].map(|m| (i as f32, m))
            })
        };
        let ((da, a), (db, b)) = (find(-1).expect("one bin"), find(1).expect("one bin"));
        let wa = db / (da + db);
        std::array::from_fn(|c| a[c] * wa + b[c] * (1.0 - wa))
    })
}

/// The Poisson integral of the ring differences at `(u, v)` (radius units).
fn membrane(diffs: &[[f32; 3]; BINS], angles: &[[f32; 2]; BINS], u: f32, v: f32) -> [f32; 3] {
    let t = u.hypot(v).min(0.98);
    let mut out = [0.0f32; 3];
    if t < 1e-6 {
        for d in diffs {
            for c in 0..3 {
                out[c] += d[c] / BINS as f32;
            }
        }
        return out;
    }
    let (cu, cv) = (u / u.hypot(v), v / u.hypot(v));
    let t2 = t * t;
    for (d, a) in diffs.iter().zip(angles) {
        let cos = cu * a[0] + cv * a[1];
        let p = (1.0 - t2) / (1.0 - 2.0 * t * cos + t2) / BINS as f32;
        for c in 0..3 {
            out[c] += p * d[c];
        }
    }
    out
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn heal_one(img: &mut ImageF32, s: PxSpot) {
    if s.r <= 0.0 {
        return;
    }
    let Some((x0, x1, y0, y1)) = bounds(img, s.c, s.r) else {
        return;
    };
    let heal = s.mode == SpotMode::Heal;
    let diffs = if heal {
        ring_diffs(img, &s)
    } else {
        [[0.0; 3]; BINS]
    };
    let angles = bin_angles();
    // Read everything first: the source may overlap the destination.
    let mut patch = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            let (dx, dy) = (x as f32 + 0.5 - s.c[0], y as f32 + 0.5 - s.c[1]);
            let rho = dx.hypot(dy);
            if rho >= s.r {
                continue;
            }
            let wgt = 1.0 - smoothstep(SOFT * s.r, s.r, rho);
            let src = sample(img, x as f32 + s.o[0], y as f32 + s.o[1]);
            let corr = if heal {
                membrane(&diffs, &angles, dx / s.r, dy / s.r)
            } else {
                [0.0; 3]
            };
            let mut p = img.get(x, y);
            for c in 0..3 {
                p[c] += wgt * (src[c] + corr[c] - p[c]);
            }
            patch.push((x, y, p));
        }
    }
    for (x, y, p) in patch {
        img.set(x, y, p);
    }
}

/// Mean colour, fine-texture energy and coarse unevenness over a disc
/// (sampled with a stride so big discs stay cheap), and the mean of `weight`
/// there.
struct Stats {
    mean: [f32; 3],
    texture: f32,
    uneven: f32,
    weight: f32,
}

fn stats(
    img: &ImageF32,
    c: [f32; 2],
    r_in: f32,
    r_out: f32,
    weight: Option<&[f32]>,
) -> Option<Stats> {
    let (x0, x1, y0, y1) = bounds(img, c, r_out)?;
    let step = ((r_out / 12.0) as u32).max(1);
    let (w, h) = (img.width(), img.height());
    let (mut sum, mut n, mut tex, mut wsum) = ([0.0f32; 3], 0u32, 0.0f32, 0.0f32);
    let mut lums = Vec::new();
    for y in (y0..y1).step_by(step as usize) {
        for x in (x0..x1).step_by(step as usize) {
            let rho = (x as f32 + 0.5 - c[0]).hypot(y as f32 + 0.5 - c[1]);
            if rho < r_in || rho >= r_out {
                continue;
            }
            let p = img.get(x, y);
            for i in 0..3 {
                sum[i] += p[i];
            }
            let l = lum(p);
            let nb = |dx: i64, dy: i64| {
                let xx = (i64::from(x) + dx).clamp(0, i64::from(w) - 1) as u32;
                let yy = (i64::from(y) + dy).clamp(0, i64::from(h) - 1) as u32;
                lum(img.get(xx, yy))
            };
            tex += (l - (nb(1, 0) + nb(-1, 0) + nb(0, 1) + nb(0, -1)) / 4.0).abs();
            // Coarse: the mean of a 5x5 neighbourhood, so grain averages out
            // and a blemish inside the disc shows up.
            let mut box5 = 0.0;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    box5 += nb(dx, dy);
                }
            }
            lums.push(box5 / 25.0);
            if let Some(wt) = weight {
                wsum += wt[y as usize * w as usize + x as usize];
            }
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let nf = n as f32;
    let ml = lums.iter().sum::<f32>() / nf;
    let uneven = (lums.iter().map(|l| (l - ml).powi(2)).sum::<f32>() / nf).sqrt();
    Some(Stats {
        mean: sum.map(|v| v / nf),
        texture: tex / nf,
        uneven,
        weight: if weight.is_some() { wsum / nf } else { 1.0 },
    })
}

/// Choose a source for a heal spot at `at` with `radius` (long-edge units),
/// on `img` covering `frame` of the photo (the preview proxy will do).
/// Candidates sit 2.4–4.2 radii away in 16 directions, entirely on the
/// image and clear of the spots in `avoid`. The best one matches the colour
/// and the fine texture around the spot, is even (no blemish of its own),
/// lies on `skin` (a raster for `frame`, if given) and is close. Returns the
/// offset in long-edge units.
pub fn pick_source(
    img: &ImageF32,
    frame: Frame,
    at: [f32; 2],
    radius: f32,
    avoid: &[Spot],
    skin: Option<&[f32]>,
) -> [f32; 2] {
    let s = to_px(
        &Spot {
            at,
            radius,
            offset: [0.0, 0.0],
            mode: SpotMode::Heal,
            auto: false,
        },
        frame,
    );
    let r = s.r.max(1.0);
    let long = frame.scale();
    let fallback = || {
        // Away from the nearer edge, sideways.
        let right = s.c[0] < img.width() as f32 / 2.0;
        let d = 2.4 * r / long;
        [if right { d } else { -d }, 0.0]
    };
    let Some(around) = stats(img, s.c, r, r * RING, None) else {
        return fallback();
    };
    let avoid: Vec<PxSpot> = avoid.iter().map(|a| to_px(a, frame)).collect();
    let (w, h) = (img.width() as f32, img.height() as f32);
    let mut best: Option<(f32, [f32; 2])> = None;
    for dist in [2.4, 3.2, 4.2] {
        for k in 0..16 {
            let a = k as f32 * std::f32::consts::TAU / 16.0;
            let q = [s.c[0] + dist * r * a.cos(), s.c[1] + dist * r * a.sin()];
            let reach = r * RING;
            if q[0] - reach < 0.0 || q[1] - reach < 0.0 || q[0] + reach > w || q[1] + reach > h {
                continue;
            }
            let clash = avoid
                .iter()
                .any(|o| (q[0] - o.c[0]).hypot(q[1] - o.c[1]) < reach + o.r);
            if clash {
                continue;
            }
            let Some(st) = stats(img, q, 0.0, reach, skin) else {
                continue;
            };
            let l = lum([around.mean[0], around.mean[1], around.mean[2], 1.0]).max(1e-3);
            let colour = (0..3)
                .map(|i| (st.mean[i] - around.mean[i]).powi(2))
                .sum::<f32>()
                .sqrt()
                / l;
            let texture = (st.texture - around.texture).abs() / around.texture.max(1e-4);
            let uneven = (st.uneven / around.uneven.max(1e-4) - 1.5).max(0.0);
            let score =
                4.0 * colour + 0.5 * texture + uneven + 3.0 * (1.0 - st.weight) + 0.05 * dist;
            if best.is_none_or(|(b, _)| score < b) {
                best = Some((score, [(q[0] - s.c[0]) / long, (q[1] - s.c[1]) / long]));
            }
        }
    }
    best.map_or_else(fallback, |(_, o)| o)
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: u32 = 200;

    /// Deterministic per-pixel noise in [-1, 1].
    fn noise(x: u32, y: u32) -> f32 {
        let mut v = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263);
        v = (v ^ (v >> 13)).wrapping_mul(1_274_126_177);
        ((v ^ (v >> 16)) & 0xffff) as f32 / 32767.5 - 1.0
    }

    /// Skin-like: a warm tone with a gentle gradient and per-pixel grain.
    fn skin() -> ImageF32 {
        let mut img = ImageF32::new(N, N).unwrap();
        for y in 0..N {
            for x in 0..N {
                let g = 1.0 + 0.2 * x as f32 / N as f32;
                let n = 1.0 + 0.08 * noise(x, y);
                img.set(x, y, [0.50 * g * n, 0.32 * g * n, 0.25 * g * n, 1.0]);
            }
        }
        img
    }

    fn darken_disc(img: &mut ImageF32, c: [f32; 2], r: f32, f: [f32; 3]) {
        for y in 0..img.height() {
            for x in 0..img.width() {
                if (x as f32 + 0.5 - c[0]).hypot(y as f32 + 0.5 - c[1]) < r {
                    let mut p = img.get(x, y);
                    for i in 0..3 {
                        p[i] *= f[i];
                    }
                    img.set(x, y, p);
                }
            }
        }
    }

    /// CIE Lab of a linear sRGB colour (D65).
    fn lab(p: [f32; 3]) -> [f32; 3] {
        let x = 0.4124 * p[0] + 0.3576 * p[1] + 0.1805 * p[2];
        let y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        let z = 0.0193 * p[0] + 0.1192 * p[1] + 0.9505 * p[2];
        let f = |t: f32| {
            if t > 0.008_856 {
                t.cbrt()
            } else {
                7.787 * t + 16.0 / 116.0
            }
        };
        let (fx, fy, fz) = (f(x / 0.9505), f(y), f(z / 1.089));
        [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
    }

    fn delta_e(a: [f32; 3], b: [f32; 3]) -> f32 {
        let (a, b) = (lab(a), lab(b));
        (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
    }

    fn region(img: &ImageF32, c: [f32; 2], r0: f32, r1: f32) -> Stats {
        stats(img, c, r0, r1, None).unwrap()
    }

    #[test]
    fn heal_removes_a_dark_spot_and_keeps_the_texture() {
        let c = [100.0, 100.0];
        let mut img = skin();
        darken_disc(&mut img, c, 6.0, [0.55, 0.45, 0.45]);
        let frame = Frame::whole(N, N);
        let long = frame.scale();
        let at = [c[0] / long, c[1] / long];
        let radius = 11.0 / long;
        let before = region(&img, c, 0.0, 6.0);
        let around = region(&img, c, 11.0, 15.0);
        assert!(delta_e(before.mean, around.mean) > 15.0, "the spot shows");

        let offset = pick_source(&img, frame, at, radius, &[], None);
        let spot = Spot {
            at,
            radius,
            offset,
            mode: SpotMode::Heal,
            auto: false,
        };
        let mut out = img.clone();
        apply(&mut out, &[spot], frame);
        let inside = region(&out, c, 0.0, 6.0);
        let de = delta_e(inside.mean, around.mean);
        assert!(de < 2.0, "ΔE {de} to the surroundings");
        let tex = inside.texture / around.texture;
        assert!((0.7..1.3).contains(&tex), "texture kept: {tex}");
        // Nothing outside the spot moves.
        for y in 0..N {
            for x in 0..N {
                if (x as f32 + 0.5 - c[0]).hypot(y as f32 + 0.5 - c[1]) > 11.5 {
                    assert_eq!(out.get(x, y), img.get(x, y), "({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn heal_takes_the_tone_from_around_the_spot_not_the_source() {
        // Source on a brighter part of the gradient: the patch still matches
        // where it lands.
        let c = [40.0, 100.0];
        let mut img = skin();
        darken_disc(&mut img, c, 5.0, [0.5, 0.5, 0.5]);
        let frame = Frame::whole(N, N);
        let long = frame.scale();
        let spot = Spot {
            at: [c[0] / long, c[1] / long],
            radius: 9.0 / long,
            offset: [120.0 / long, 0.0],
            mode: SpotMode::Heal,
            auto: false,
        };
        let mut out = img.clone();
        apply(&mut out, &[spot], frame);
        let inside = region(&out, c, 0.0, 5.0);
        let around = region(&img, c, 9.0, 12.0);
        let src = region(&img, [160.0, 100.0], 0.0, 5.0);
        assert!(
            delta_e(src.mean, around.mean) > 2.5,
            "the source is brighter"
        );
        assert!(delta_e(inside.mean, around.mean) < 1.5);
    }

    #[test]
    fn clone_copies_the_source_exactly_at_full_strength() {
        let img = skin();
        let frame = Frame::whole(N, N);
        let long = frame.scale();
        let spot = Spot {
            at: [100.0 / long, 100.0 / long],
            radius: 10.0 / long,
            offset: [-30.0 / long, 20.0 / long],
            mode: SpotMode::Clone,
            auto: false,
        };
        let mut out = img.clone();
        apply(&mut out, &[spot], frame);
        // Full strength inside 0.6 radii.
        for y in 96..104u32 {
            for x in 96..104u32 {
                let (a, b) = (out.get(x, y), img.get(x - 30, y + 20));
                for i in 0..4 {
                    assert!((a[i] - b[i]).abs() < 1e-5, "({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn a_crop_with_margin_renders_like_the_whole_image() {
        let mut img = skin();
        darken_disc(&mut img, [120.0, 80.0], 5.0, [0.5, 0.6, 0.6]);
        let whole = Frame::whole(N, N);
        let long = whole.scale();
        let spots = [
            Spot {
                at: [120.0 / long, 80.0 / long],
                radius: 9.0 / long,
                offset: [0.0, 30.0 / long],
                mode: SpotMode::Heal,
                auto: false,
            },
            Spot {
                at: [125.0 / long, 85.0 / long],
                radius: 6.0 / long,
                offset: [-25.0 / long, 0.0],
                mode: SpotMode::Clone,
                auto: false,
            },
        ];
        let mut all = img.clone();
        apply(&mut all, &spots, whole);
        // The crop (100..150, 60..110) plus reach.
        let m = (reach(&spots) * long).ceil() as u32;
        let (x0, y0, x1, y1) = (100 - m, 60 - m, 150 + m, 110 + m);
        let mut crop = ImageF32::new(x1 - x0, y1 - y0).unwrap();
        for y in y0..y1 {
            for x in x0..x1 {
                crop.set(x - x0, y - y0, img.get(x, y));
            }
        }
        let frame = Frame {
            full_w: N,
            full_h: N,
            x0,
            y0,
            w: x1 - x0,
            h: y1 - y0,
        };
        apply(&mut crop, &spots, frame);
        for y in 60..110 {
            for x in 100..150 {
                let (a, b) = (crop.get(x - x0, y - y0), all.get(x, y));
                for i in 0..3 {
                    assert!((a[i] - b[i]).abs() < 1e-5, "({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn pick_source_stays_on_skin_on_the_photo_and_off_other_spots() {
        // Left third "hair" (dark, flat), the rest skin.
        let mut img = skin();
        for y in 0..N {
            for x in 0..70 {
                img.set(x, y, [0.03, 0.02, 0.015, 1.0]);
            }
        }
        let frame = Frame::whole(N, N);
        let long = frame.scale();
        let skin_mask: Vec<f32> = (0..N * N)
            .map(|i| if i % N < 70 { 0.0 } else { 1.0 })
            .collect();
        let at = [85.0 / long, 100.0 / long];
        let radius = 8.0 / long;
        let o = pick_source(&img, frame, at, radius, &[], Some(&skin_mask));
        let q = [(at[0] + o[0]) * long, (at[1] + o[1]) * long];
        assert!(q[0] - 8.0 * RING >= 70.0, "source on skin: {q:?}");
        // A spot sitting on the chosen source pushes it elsewhere.
        let there = Spot {
            at: [q[0] / long, q[1] / long],
            radius,
            offset: [0.0, 0.0],
            mode: SpotMode::Heal,
            auto: false,
        };
        let o2 = pick_source(&img, frame, at, radius, &[there], Some(&skin_mask));
        let q2 = [(at[0] + o2[0]) * long, (at[1] + o2[1]) * long];
        assert!((q2[0] - q[0]).hypot(q2[1] - q[1]) >= 8.0 * RING + 8.0);
        // Near the photo's edge the source stays inside it.
        let edge = [3.0 / long, 3.0 / long];
        let o3 = pick_source(&img, frame, edge, 2.0 / long, &[], None);
        let q3 = [(edge[0] + o3[0]) * long, (edge[1] + o3[1]) * long];
        assert!(q3[0] >= 2.0 * RING && q3[1] >= 2.0 * RING, "{q3:?}");
    }

    /// #151 acceptance: the export cost of 50 spots on a 24 MP photo. Run
    /// on each machine with
    /// `cargo test --release -p evita-effects heal_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing; run by hand on each machine"]
    fn heal_cost_24mp_50_spots() {
        let (w, h) = (6000u32, 4000u32);
        let mut img = ImageF32::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let n = 1.0 + 0.08 * noise(x, y);
                img.set(x, y, [0.5 * n, 0.32 * n, 0.25 * n, 1.0]);
            }
        }
        let frame = Frame::whole(w, h);
        let long = frame.scale();
        // Radii 15–60 px (blemishes on a 24 MP portrait), sources 3 radii away.
        let spots: Vec<Spot> = (0..50)
            .map(|i| {
                let r = 15.0 + (i % 10) as f32 * 5.0;
                Spot {
                    at: [
                        (1000.0 + (i % 10) as f32 * 400.0) / long,
                        (800.0 + (i / 10) as f32 * 500.0) / long,
                    ],
                    radius: r / long,
                    offset: [3.0 * r / long, 0.0],
                    mode: SpotMode::Heal,
                    auto: false,
                }
            })
            .collect();
        let t = std::time::Instant::now();
        let picked: Vec<[f32; 2]> = spots
            .iter()
            .map(|s| pick_source(&img, frame, s.at, s.radius, &[], None))
            .collect();
        let pick_ms = t.elapsed().as_secs_f64() * 1e3 / 50.0;
        let t = std::time::Instant::now();
        apply(&mut img, &spots, frame);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "heal: 50 spots (r 15-60 px) on 24 MP: {ms:.0} ms; source pick {pick_ms:.1} ms per spot ({} picked)",
            picked.len()
        );
    }

    #[test]
    fn no_spots_or_spots_off_the_image_change_nothing() {
        let img = skin();
        let frame = Frame::whole(N, N);
        let mut out = img.clone();
        apply(&mut out, &[], frame);
        assert_eq!(out, img);
        // A crop that doesn't reach the spot.
        let far = Spot {
            at: [0.9, 0.9],
            radius: 0.01,
            offset: [0.0, -0.05],
            mode: SpotMode::Heal,
            auto: false,
        };
        let crop_frame = Frame {
            full_w: 1000,
            full_h: 1000,
            x0: 0,
            y0: 0,
            w: N,
            h: N,
        };
        apply(&mut out, &[far], crop_frame);
        assert_eq!(out, img);
    }
}
