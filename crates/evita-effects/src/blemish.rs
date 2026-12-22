//! The blemish brush (#151): heal the small dark or red spots inside a
//! stroke the user paints, and leave the skin between them alone.
//!
//! A classical detector, no model. The photo is box-downscaled so the face's
//! skin is about [`WORK`] pixels across, whatever the photo's resolution
//! (without a face, half the photo's short side stands in for it). Then, at a
//! few sizes relative to the skin, each pixel's centre is compared with the
//! ring around it: darker (log brightness) or redder (log red/green) than the
//! ring by more than the skin's own grain, with an even ring (no edge,
//! wrinkle or hairline through it), an even centre (not a patch of stubble)
//! and the ring clear of face parts (eyes, brows, lips, nostrils, hair; see
//! `evita_vision::parsing::blemish_keep_out`). A spot among many like it
//! (stubble, pores, freckles: texture, not blemishes) must stand well above
//! its neighbours to count. Only spots centred inside the stroke are kept;
//! local maxima are merged across sizes, strongest first.
//!
//! The user chooses where; [`threshold`] turns the sensitivity slider into
//! how much a spot must stand out. A spot much darker than its ring without
//! being redder is marked a mole: moles are identity, so the caller keeps
//! them unless the user asks (#12). Each spot found becomes an ordinary heal
//! spot, so preview and export render the same.

use evita_core::ImageF32;
use evita_core::mask::Frame;

/// The skin's size in working pixels (square root of its area).
pub const WORK: f32 = 360.0;
/// Spot sizes searched, as a share of the skin's size.
const SCALES: [f32; 6] = [0.0042, 0.006, 0.0085, 0.012, 0.017, 0.024];
/// Contrast (log units) a spot needs at sensitivity 0 (only obvious spots,
/// about 13 %) and at 1 (faint marks, about 3.5 %).
const THRESHOLD_LOW: f32 = 0.14;
const THRESHOLD_HIGH: f32 = 0.035;
/// The sensitivity the brush starts at.
pub const SENSITIVITY: f32 = 0.5;
/// Darker than this (log units, about 30 %) and not redder: a mole.
const MOLE_DARK: f32 = 0.3;
/// A heal spot's radius over the detected one. The strongest response comes
/// from a centre box inside the spot, about 0.65 of its radius, and heal is
/// at full strength inside 0.6 of its own radius: this covers the spot, its
/// halo and a spot a little bigger than the size it matched.
const COVER: f32 = 3.2;
/// Spots stay this far from face parts (share of the skin's size): clear of
/// lash lines, brow hairs and lip edges that parsing puts just outside.
const INSET: f32 = 0.02;
/// Neighbourhood for the isolation test, in spot radii.
const NEIGHBOURHOOD: f32 = 8.0;
/// With more than this many similar spots around it (itself included)…
const CROWD: usize = 3;
/// …a spot must be this many times stronger than their mean to count.
const STAND_OUT: f32 = 2.0;
/// Spots this weak (of the threshold) still count as neighbours.
const WEAK: f32 = 0.6;
/// At most this many spots per stroke.
pub const MAX_SPOTS: usize = 200;

/// One spot found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Centre, long-edge units.
    pub at: [f32; 2],
    /// Radius for a heal spot that covers it, long-edge units.
    pub radius: f32,
    /// The spot's radius as a share of the skin's size.
    pub size: f32,
    /// How much it stands out (log units).
    pub contrast: f32,
    pub mole: bool,
}

/// A brush stroke: its centre line and radius, long-edge units.
#[derive(Debug, Clone, Copy)]
pub struct Stroke<'a> {
    pub points: &'a [[f32; 2]],
    pub radius: f32,
}

/// What the face analysis tells the brush, for a frame (coverage 0..1);
/// each gives `None` without a face.
pub struct Face<'a> {
    /// Facial skin (sets the spot sizes searched).
    pub skin: &'a dyn Fn(Frame) -> Option<Vec<f32>>,
    /// Where nothing is healed.
    pub keep_out: &'a dyn Fn(Frame) -> Option<Vec<f32>>,
}

impl std::fmt::Debug for Face<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Face").finish_non_exhaustive()
    }
}

impl Face<'_> {
    /// No face analysis: sizes from the photo, nothing kept out.
    pub const NONE: Face<'static> = Face {
        skin: &|_| None,
        keep_out: &|_| None,
    };
}

/// The contrast a spot needs at `sensitivity` (0..=1): geometric between
/// only obvious spots and faint marks.
pub fn threshold(sensitivity: f32) -> f32 {
    let s = sensitivity.clamp(0.0, 1.0);
    THRESHOLD_LOW * (THRESHOLD_HIGH / THRESHOLD_LOW).powf(s)
}

/// The spots in `img` (the whole photo) centred inside `stroke`, strongest
/// first. Moles are included, marked.
pub fn find(img: &ImageF32, stroke: Stroke, face: &Face, sensitivity: f32) -> Vec<Candidate> {
    let (w, h) = (img.width(), img.height());
    if w == 0
        || h == 0
        || stroke.points.is_empty()
        || !stroke.radius.is_finite()
        || stroke.radius <= 0.0
    {
        return Vec::new();
    }
    let long = w.max(h) as f32;
    let skin = skin_size(w, h, face);
    let k = ((skin / WORK).floor() as u32).max(1);
    let (ww, wh) = (w / k, h / k);
    if ww < 8 || wh < 8 {
        return Vec::new();
    }
    let s_work = skin / k as f32;
    // The stroke's box in working pixels, with room for the widest ring.
    let to_work = long / k as f32;
    let inset = ((INSET * s_work).round() as u32).max(2);
    let margin = SCALES[SCALES.len() - 1] * s_work * 3.0 + 2.0 + inset as f32;
    let rad = stroke.radius * to_work;
    let (mut bx0, mut by0, mut bx1, mut by1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in stroke.points {
        bx0 = bx0.min(p[0] * to_work - rad);
        by0 = by0.min(p[1] * to_work - rad);
        bx1 = bx1.max(p[0] * to_work + rad);
        by1 = by1.max(p[1] * to_work + rad);
    }
    let clamp = |v: f32, len: u32| v.clamp(0.0, len as f32) as u32;
    let (x0, y0) = (
        clamp((bx0 - margin).floor(), ww),
        clamp((by0 - margin).floor(), wh),
    );
    let (x1, y1) = (
        clamp((bx1 + margin).ceil(), ww),
        clamp((by1 + margin).ceil(), wh),
    );
    let (rw, rh) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if rw < 8 || rh < 8 {
        return Vec::new();
    }
    let frame = Frame {
        full_w: ww,
        full_h: wh,
        x0,
        y0,
        w: rw,
        h: rh,
    };
    // Where rings may lie, and where centres may be.
    let allowed: Vec<f32> = match (face.keep_out)(frame) {
        Some(out) => out.into_iter().map(|v| 1.0 - v.clamp(0.0, 1.0)).collect(),
        None => vec![1.0; frame.len()],
    };
    let inside = rasterize(stroke, to_work, frame);
    // Box-downscale the region: log brightness and log red/green.
    let (mut lum, mut red) = (vec![0.0f32; frame.len()], vec![0.0f32; frame.len()]);
    let inv = 1.0 / (k * k) as f32;
    for y in 0..rh {
        for x in 0..rw {
            let mut acc = [0.0f32; 3];
            for sy in 0..k {
                for sx in 0..k {
                    let p = img.get((x0 + x) * k + sx, (y0 + y) * k + sy);
                    for c in 0..3 {
                        acc[c] += p[c];
                    }
                }
            }
            let [r, g, b] = acc.map(|v| v * inv);
            let i = (y * rw + x) as usize;
            lum[i] = (0.2126 * r + 0.7152 * g + 0.0722 * b + 0.01).ln();
            red[i] = ((r + 0.01) / (g + 0.01)).ln();
        }
    }
    let sq: Vec<f32> = lum.iter().map(|v| v * v).collect();
    let (il, il2, ir, ia) = (
        Integral::new(&lum, rw, rh),
        Integral::new(&sq, rw, rh),
        Integral::new(&red, rw, rh),
        Integral::new(&allowed, rw, rh),
    );
    let need0 = threshold(sensitivity);

    // Each size: centre box vs the ring around it.
    let mut found: Vec<(u32, u32, f32, f32, f32, f32)> = Vec::new(); // x, y, r, score, dark, red
    for rel in SCALES {
        let r = rel * s_work;
        let hc = ((0.886 * r).round() as u32).max(1);
        let hs = ((2.4 * r).round() as u32).max(hc + 2);
        // The box that must be clear of face parts.
        let ha = hs.max(inset);
        if 2 * ha + 1 >= rw.min(rh) {
            continue;
        }
        let an = ((2 * ha + 1) * (2 * ha + 1)) as f64;
        let (cn, sn) = (
            ((2 * hc + 1) * (2 * hc + 1)) as f64,
            ((2 * hs + 1) * (2 * hs + 1)) as f64,
        );
        let rn = sn - cn;
        let mut score = vec![0.0f32; frame.len()];
        let mut info = vec![(0.0f32, 0.0f32, false); frame.len()];
        for y in ha..rh - ha {
            for x in ha..rw - ha {
                if ia.sum(x - ha, y - ha, x + ha + 1, y + ha + 1) < 0.97 * an {
                    continue;
                }
                let (sx0, sy0, sx1, sy1) = (x - hs, y - hs, x + hs + 1, y + hs + 1);
                let (cx0, cy0, cx1, cy1) = (x - hc, y - hc, x + hc + 1, y + hc + 1);
                let lc = il.sum(cx0, cy0, cx1, cy1);
                let ls = il.sum(sx0, sy0, sx1, sy1);
                let ring_l = (ls - lc) / rn;
                let ring_l2 = (il2.sum(sx0, sy0, sx1, sy1) - il2.sum(cx0, cy0, cx1, cy1)) / rn;
                let std = (ring_l2 - ring_l * ring_l).max(0.0).sqrt() as f32;
                // A blemish is smooth inside; a patch of stubble or pores
                // isn't.
                let cen_l = lc / cn;
                let cen_l2 = il2.sum(cx0, cy0, cx1, cy1) / cn;
                let cen_std = (cen_l2 - cen_l * cen_l).max(0.0).sqrt() as f32;
                let dark = (ring_l - lc / cn) as f32;
                let rc = ir.sum(cx0, cy0, cx1, cy1);
                let redc = (rc / cn - (ir.sum(sx0, sy0, sx1, sy1) - rc) / rn) as f32;
                let s = dark.max(0.0) + 0.7 * redc.max(0.0);
                let need = need0 + 3.0 * std / (2 * hc + 1) as f32;
                if dark > -0.01
                    && s >= WEAK * need
                    && std <= 0.6 * s + 0.03
                    && cen_std <= 0.35 * s + 0.04
                {
                    let i = (y * rw + x) as usize;
                    score[i] = s;
                    info[i] = (dark, redc, s >= need);
                }
            }
        }
        // Local maxima within this size, weak ones too (for the crowd).
        let mut maxima: Vec<(u32, u32, f32, f32, f32, bool)> = Vec::new();
        for y in hs..rh - hs {
            for x in hs..rw - hs {
                let i = (y * rw + x) as usize;
                let s = score[i];
                if s <= 0.0 {
                    continue;
                }
                let mut top = true;
                'n: for ny in y.saturating_sub(hc)..=(y + hc).min(rh - 1) {
                    for nx in x.saturating_sub(hc)..=(x + hc).min(rw - 1) {
                        let o = score[(ny * rw + nx) as usize];
                        if o > s || (o == s && (ny, nx) < (y, x)) {
                            top = false;
                            break 'n;
                        }
                    }
                }
                if top {
                    let (dark, redc, strong) = info[i];
                    maxima.push((x, y, s, dark, redc, strong));
                }
            }
        }
        // Isolation: count the spots around each one (bucketed by the
        // neighbourhood's size).
        let reach = (NEIGHBOURHOOD * r).max(4.0);
        let cell = reach.ceil() as u32;
        let (gw, gh) = (rw / cell + 1, rh / cell + 1);
        let mut grid: Vec<Vec<usize>> = vec![Vec::new(); (gw * gh) as usize];
        for (n, m) in maxima.iter().enumerate() {
            grid[((m.1 / cell) * gw + m.0 / cell) as usize].push(n);
        }
        for m in maxima.iter().filter(|m| m.5) {
            if inside[(m.1 * rw + m.0) as usize] < 0.5 {
                continue;
            }
            let (gx, gy) = (m.0 / cell, m.1 / cell);
            let (mut count, mut sum) = (0usize, 0.0f32);
            for ny in gy.saturating_sub(1)..=(gy + 1).min(gh - 1) {
                for nx in gx.saturating_sub(1)..=(gx + 1).min(gw - 1) {
                    for &o in &grid[(ny * gw + nx) as usize] {
                        let q = &maxima[o];
                        if (q.0 as f32 - m.0 as f32).hypot(q.1 as f32 - m.1 as f32) <= reach {
                            count += 1;
                            sum += q.2;
                        }
                    }
                }
            }
            let others = (sum - m.2) / (count.max(2) - 1) as f32;
            if count > CROWD && m.2 < STAND_OUT * others {
                continue;
            }
            found.push((m.0, m.1, r, m.2, m.3, m.4));
        }
    }
    // Merge across sizes: strongest first, no two overlapping.
    found.sort_by(|a, b| b.3.total_cmp(&a.3).then((a.1, a.0).cmp(&(b.1, b.0))));
    let mut kept: Vec<(u32, u32, f32, f32, f32, f32)> = Vec::new();
    for f in found {
        let clear = kept.iter().all(|g| {
            let d = (f.0 as f32 - g.0 as f32).hypot(f.1 as f32 - g.1 as f32);
            d >= 0.9 * (f.2 + g.2)
        });
        if clear {
            kept.push(f);
            if kept.len() == MAX_SPOTS {
                break;
            }
        }
    }
    let kf = k as f32;
    kept.into_iter()
        .map(|(x, y, r, s, dark, redc)| Candidate {
            at: [
                ((x0 + x) as f32 + 0.5) * kf / long,
                ((y0 + y) as f32 + 0.5) * kf / long,
            ],
            radius: COVER * r * kf / long,
            size: r / s_work,
            contrast: s,
            mole: dark >= MOLE_DARK && redc <= 0.35 * dark,
        })
        .collect()
}

/// The face's skin size in photo pixels (square root of its area), from a
/// coarse look at the skin; half the short side without a face.
fn skin_size(w: u32, h: u32, face: &Face) -> f32 {
    let fallback = 0.5 * w.min(h) as f32;
    let cs = 256.0 / w.max(h) as f32;
    let (cw, ch) = (
        ((w as f32 * cs).ceil() as u32).max(1),
        ((h as f32 * cs).ceil() as u32).max(1),
    );
    let Some(coarse) = (face.skin)(Frame::whole(cw, ch)) else {
        return fallback;
    };
    let n = coarse.iter().filter(|&&v| v > 0.5).count();
    if n < 64 {
        return fallback;
    }
    (n as f32).sqrt() * (w as f32 / cw as f32)
}

/// The stroke's coverage (0 or 1) on `frame`; `scale` takes long-edge units
/// to the frame's full size.
fn rasterize(stroke: Stroke, scale: f32, frame: Frame) -> Vec<f32> {
    let mut out = vec![0.0f32; frame.len()];
    let r = stroke.radius * scale;
    let pts: Vec<[f32; 2]> = stroke
        .points
        .iter()
        .map(|p| {
            [
                p[0] * scale - frame.x0 as f32,
                p[1] * scale - frame.y0 as f32,
            ]
        })
        .collect();
    let segs = pts.iter().zip(pts.iter().skip(1).chain(pts.last()));
    for (a, b) in segs {
        let lo = |u: f32, v: f32| (u.min(v) - r).floor().max(0.0) as u32;
        let hi = |u: f32, v: f32, len: u32| ((u.max(v) + r).ceil().max(0.0) as u32).min(len);
        let (xa, xb) = (lo(a[0], b[0]), hi(a[0], b[0], frame.w));
        let (ya, yb) = (lo(a[1], b[1]), hi(a[1], b[1], frame.h));
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = dx * dx + dy * dy;
        for y in ya..yb {
            for x in xa..xb {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let t = if len2 > 0.0 {
                    (((px - a[0]) * dx + (py - a[1]) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if (px - a[0] - t * dx).hypot(py - a[1] - t * dy) <= r {
                    out[(y * frame.w + x) as usize] = 1.0;
                }
            }
        }
    }
    out
}

/// Summed-area table (f64, so long sums keep their precision).
struct Integral {
    w: usize,
    t: Vec<f64>,
}

impl Integral {
    fn new(v: &[f32], w: u32, h: u32) -> Self {
        let (w, h) = (w as usize, h as usize);
        let mut t = vec![0.0f64; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row = 0.0f64;
            for x in 0..w {
                row += f64::from(v[y * w + x]);
                t[(y + 1) * (w + 1) + x + 1] = t[y * (w + 1) + x + 1] + row;
            }
        }
        Self { w: w + 1, t }
    }

    /// Sum over `[x0, x1) × [y0, y1)`.
    fn sum(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> f64 {
        let at = |x: u32, y: u32| self.t[y as usize * self.w + x as usize];
        at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(x: u32, y: u32) -> f32 {
        let mut s = x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ 0x9e37_79b9;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s % 10_000) as f32 / 10_000.0 - 0.5
    }

    type Disc = ([f32; 2], f32);

    struct Patch([f32; 4]);
    impl Patch {
        fn contains(&self, x: f32, y: f32) -> bool {
            let [x0, y0, x1, y1] = self.0;
            (x0..x1).contains(&x) && (y0..y1).contains(&y)
        }
    }
    /// Stubble on the jaw (layout units).
    const STUBBLE: Patch = Patch([1000.0, 880.0, 1110.0, 970.0]);

    struct Synth {
        img: ImageF32,
        /// Pixels per unit of the 1600×1200 layout.
        k: f32,
        /// Not skin (eyes, brows, lips, nostrils): dark, outside the area.
        holes: Vec<Disc>,
        oval: ([f32; 2], [f32; 2]),
        blemishes: Vec<Disc>,
        /// A blemish only the default sensitivity finds, not the lowest.
        faint: Disc,
        moles: Vec<Disc>,
    }

    /// A "face" on a 1600×1200 layout at `k` pixels per unit: a skin oval
    /// with grain and soft side light, dark eyes, brows, lips and nostrils
    /// (outside the area, as parsing leaves them out), six red blemishes and
    /// two moles, a faint red mark and a patch of stubble (dense dark dots)
    /// on the jaw.
    /// `spots: false` leaves out the blemishes, moles, stubble and parts.
    fn face(k: f32, spots: bool) -> Synth {
        let (w, h) = ((1600.0 * k) as u32, (1200.0 * k) as u32);
        let oval = ([800.0, 600.0], [380.0, 500.0]);
        let holes = vec![
            ([660.0, 470.0], 40.0), // eyes
            ([940.0, 470.0], 40.0),
            ([660.0, 400.0], 28.0), // brows
            ([940.0, 400.0], 28.0),
            ([800.0, 860.0], 55.0), // lips
            ([770.0, 720.0], 14.0), // nostrils
            ([830.0, 720.0], 14.0),
        ];
        let blemishes = vec![
            ([600.0, 650.0], 5.0),
            ([1000.0, 640.0], 7.0),
            ([720.0, 300.0], 9.0),
            ([880.0, 260.0], 6.0),
            ([980.0, 800.0], 11.0),
            ([620.0, 820.0], 8.0),
        ];
        let faint = ([700.0, 580.0], 7.0);
        let moles = vec![([1040.0, 560.0], 8.0), ([560.0, 540.0], 10.0)];
        let mut img = ImageF32::new(w, h).unwrap();
        let disc = |(c, r): Disc, x: f32, y: f32| {
            (1.0 - ((x - c[0]).hypot(y - c[1]) - r + 0.5)).clamp(0.0, 1.0)
        };
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = ((x as f32 + 0.5) / k, (y as f32 + 0.5) / k);
                let light = 0.85 + 0.3 * (fx / 1600.0);
                let n = 1.0 + 0.06 * noise(x, y);
                let mut p = [0.55 * light * n, 0.36 * light * n, 0.28 * light * n];
                if spots {
                    for &d in &blemishes {
                        let t = disc(d, fx, fy);
                        // Red and a little darker: inflamed.
                        p = [
                            p[0] * (1.0 - 0.1 * t),
                            p[1] * (1.0 - 0.3 * t),
                            p[2] * (1.0 - 0.3 * t),
                        ];
                    }
                    let t = disc(faint, fx, fy);
                    p = [p[0], p[1] * (1.0 - 0.08 * t), p[2] * (1.0 - 0.08 * t)];
                    for &d in moles.iter().chain(&holes) {
                        let t = disc(d, fx, fy);
                        p = p.map(|v| v * (1.0 - 0.6 * t));
                    }
                    if STUBBLE.contains(fx, fy) {
                        // Follicles on a 12-unit grid, jittered.
                        let (gx, gy) = ((fx / 12.0).floor(), (fy / 12.0).floor());
                        let j = noise(gx as u32, gy as u32);
                        let c = [(gx + 0.5 + 0.4 * j) * 12.0, (gy + 0.5 - 0.4 * j) * 12.0];
                        let t = disc((c, 2.5), fx, fy);
                        p = p.map(|v| v * (1.0 - 0.5 * t));
                    }
                }
                img.set(x, y, [p[0], p[1], p[2], 1.0]);
            }
        }
        Synth {
            img,
            k,
            holes,
            oval,
            blemishes,
            faint,
            moles,
        }
    }

    /// A mask on a frame from a test in layout units.
    fn mask<'a>(
        f: &'a Synth,
        test: impl Fn(f32, f32) -> bool + 'a,
    ) -> impl Fn(Frame) -> Option<Vec<f32>> + 'a {
        move |fr: Frame| {
            // Frame pixels → layout units.
            let s = f.img.width() as f32 / fr.full_w as f32 / f.k;
            let mut out = Vec::with_capacity(fr.len());
            for y in 0..fr.h {
                for x in 0..fr.w {
                    let px = ((fr.x0 + x) as f32 + 0.5) * s;
                    let py = ((fr.y0 + y) as f32 + 0.5) * s;
                    out.push(if test(px, py) { 1.0 } else { 0.0 });
                }
            }
            Some(out)
        }
    }

    /// Skin and keep-out as the face analysis would give them: the oval, and
    /// the parts with a rim around them.
    fn find_in(f: &Synth, stroke: Stroke, sensitivity: f32) -> Vec<Candidate> {
        let (c, r) = f.oval;
        let skin = mask(f, move |x, y| {
            ((x - c[0]) / r[0]).powi(2) + ((y - c[1]) / r[1]).powi(2) < 1.0
        });
        let keep_out = mask(f, |x, y| {
            f.holes
                .iter()
                .any(|&(hc, hr)| (x - hc[0]).hypot(y - hc[1]) < hr + 4.0)
        });
        let face = Face {
            skin: &skin,
            keep_out: &keep_out,
        };
        find(&f.img, stroke, &face, sensitivity)
    }

    /// A one-dab stroke at `c` with radius `r`, layout units.
    fn dab(f: &Synth, c: [f32; 2], r: f32) -> ([[f32; 2]; 1], f32) {
        let long = f.img.width().max(f.img.height()) as f32 / f.k;
        ([[c[0] / long, c[1] / long]], r / long)
    }

    /// A stroke over the whole face.
    fn whole_face(f: &Synth, sensitivity: f32) -> Vec<Candidate> {
        let (p, r) = dab(f, f.oval.0, 520.0);
        find_in(
            f,
            Stroke {
                points: &p,
                radius: r,
            },
            sensitivity,
        )
    }

    /// Candidate centre in layout units.
    fn at(f: &Synth, c: &Candidate) -> [f32; 2] {
        let long = f.img.width().max(f.img.height()) as f32 / f.k;
        [c.at[0] * long, c.at[1] * long]
    }

    fn near(f: &Synth, c: &Candidate, (d, r): Disc) -> bool {
        let p = at(f, c);
        (p[0] - d[0]).hypot(p[1] - d[1]) <= r.max(4.0)
    }

    fn check(f: &Synth) {
        let found = whole_face(f, SENSITIVITY);
        let chosen: Vec<_> = found.iter().filter(|c| !c.mole).collect();
        for &b in f.blemishes.iter().chain([&f.faint]) {
            assert!(
                chosen.iter().any(|c| near(f, c, b)),
                "blemish {b:?} not found: {found:?}"
            );
        }
        for &m in &f.moles {
            let c = found.iter().find(|c| near(f, c, m));
            assert!(c.is_some_and(|c| c.mole), "mole {m:?}: {c:?}");
        }
        let long = f.img.width().max(f.img.height()) as f32 / f.k;
        for c in &found {
            let p = at(f, c);
            assert!(
                f.blemishes
                    .iter()
                    .chain(&f.moles)
                    .chain([&f.faint])
                    .any(|&b| near(f, c, b)),
                "false find at {p:?} (r {:.1}, contrast {:.3})",
                c.radius * long,
                c.contrast
            );
            for &(hc, hr) in &f.holes {
                let d = (p[0] - hc[0]).hypot(p[1] - hc[1]);
                assert!(d - c.radius * long > hr, "spot over a part at {hc:?}");
            }
        }
        // Heal spots cover what they found (full strength inside 0.6 r).
        for &b in &f.blemishes {
            let c = chosen.iter().find(|c| near(f, c, b)).unwrap();
            assert!(
                c.radius * long * 0.6 >= b.1 * 0.9,
                "{c:?} too small for {b:?}"
            );
        }
        // Stubble is texture, not blemishes.
        let stubble = found
            .iter()
            .filter(|c| {
                let p = at(f, c);
                STUBBLE.contains(p[0], p[1])
            })
            .count();
        assert_eq!(stubble, 0, "spots found in the stubble");
    }

    #[test]
    fn finds_the_blemishes_and_keeps_moles_eyes_lips_and_nostrils() {
        check(&face(1.0, true));
    }

    #[test]
    fn resolution_does_not_change_what_is_found() {
        check(&face(0.6, true));
        check(&face(1.7, true));
    }

    /// Only spots inside the stroke: a dab on one cheek heals that cheek.
    #[test]
    fn only_what_the_stroke_covers() {
        let f = face(1.0, true);
        let ([p], r) = dab(&f, [610.0, 660.0], 60.0);
        let found = find_in(
            &f,
            Stroke {
                points: &[p],
                radius: r,
            },
            SENSITIVITY,
        );
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(near(&f, &found[0], f.blemishes[0]));
        // A stroke along the forehead finds the two there, nothing else.
        let long = 1600.0;
        let line = [[690.0 / long, 290.0 / long], [900.0 / long, 260.0 / long]];
        let found = find_in(
            &f,
            Stroke {
                points: &line,
                radius: 40.0 / long,
            },
            SENSITIVITY,
        );
        assert_eq!(found.len(), 2, "{found:?}");
        // Painting over an eye heals nothing.
        let ([p], r) = dab(&f, [660.0, 470.0], 45.0);
        let found = find_in(
            &f,
            Stroke {
                points: &[p],
                radius: r,
            },
            1.0,
        );
        assert!(found.is_empty(), "{found:?}");
    }

    /// Lower sensitivity leaves the faint mark; higher finds at least as much.
    #[test]
    fn sensitivity_chooses_how_faint() {
        let f = face(1.0, true);
        let low = whole_face(&f, 0.0);
        assert!(!low.iter().any(|c| near(&f, c, f.faint)), "{low:?}");
        for &b in &f.blemishes {
            assert!(low.iter().any(|c| near(&f, c, b)), "{b:?} at 0");
        }
        let high = whole_face(&f, 1.0);
        assert!(high.len() >= whole_face(&f, SENSITIVITY).len());
        assert!(threshold(0.0) > threshold(SENSITIVITY));
        assert!(threshold(SENSITIVITY) > threshold(1.0));
    }

    #[test]
    fn clean_skin_or_no_stroke_finds_nothing() {
        let f = face(1.0, true);
        let none = Stroke {
            points: &[],
            radius: 0.1,
        };
        assert!(find(&f.img, none, &Face::NONE, SENSITIVITY).is_empty());
        let clean = face(1.0, false);
        let found = whole_face(&clean, SENSITIVITY);
        assert!(found.is_empty(), "{found:?}");
    }

    /// Without a face analysis the brush still works where it is painted.
    #[test]
    fn works_without_a_face() {
        let f = face(1.0, true);
        let ([p], r) = dab(&f, [990.0, 800.0], 60.0);
        let found = find(
            &f.img,
            Stroke {
                points: &[p],
                radius: r,
            },
            &Face::NONE,
            SENSITIVITY,
        );
        assert!(
            found.iter().any(|c| near(&f, c, f.blemishes[4])),
            "{found:?}"
        );
    }

    /// Detection on a 24 MP photo:
    /// `cargo test --release -p evita-effects blemish_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing; run by hand on each machine"]
    fn blemish_cost_24mp() {
        let f = face(3.54, true); // 5664×4248
        let t = std::time::Instant::now();
        let found = whole_face(&f, SENSITIVITY);
        println!(
            "blemish: a whole-face stroke on {}x{}: {:.0} ms, {} spots",
            f.img.width(),
            f.img.height(),
            t.elapsed().as_secs_f64() * 1e3,
            found.len()
        );
        check(&f);
    }
}
