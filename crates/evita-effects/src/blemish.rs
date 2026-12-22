//! Automatic blemish detection (#151): small dark or red spots on skin.
//!
//! A classical detector, no model. The skin area (from face parsing, without
//! eyes, brows, lips, mouth, hair, ears or nostrils) is box-downscaled so the
//! skin is about [`WORK`] pixels across, whatever the photo's resolution.
//! Then, at a few sizes relative to the skin, each pixel's centre is compared
//! with the ring around it: darker (log brightness) or redder (log red/green)
//! than the ring by more than the skin's own grain, with an even ring (no
//! edge, wrinkle or hairline through it), an even centre (not a patch of
//! stubble) and the ring all on skin. A spot
//! among many like it (stubble, pores, freckles: texture, not blemishes)
//! must stand well above its neighbours to count. Local maxima are merged
//! across sizes, strongest first.
//!
//! A spot much darker than its ring without being redder is marked a mole:
//! moles are identity, so they're kept unless the user asks (#12).
//!
//! Detection gives [`Candidate`]s once per photo; the size slider and the
//! mole toggle only choose among them ([`select`]), and the chosen ones
//! become ordinary heal spots, so preview and export render the same.

use evita_core::ImageF32;
use evita_core::mask::Frame;

/// The skin's size in working pixels (square root of its area).
pub const WORK: f32 = 360.0;
/// Spot sizes searched, as a share of the skin's size.
const SCALES: [f32; 6] = [0.0042, 0.006, 0.0085, 0.012, 0.017, 0.024];
/// The smallest and largest spot the size slider reaches (share of the skin).
pub const SIZE_MIN: f32 = 0.0042;
pub const SIZE_MAX: f32 = 0.025;
/// Contrast (log units: 0.14 is about 13 %) a spot needs on clean skin.
const THRESHOLD: f32 = 0.14;
/// Darker than this (log units, about 30 %) and not redder: a mole.
const MOLE_DARK: f32 = 0.3;
/// A heal spot's radius over the detected one. The strongest response comes
/// from a centre box inside the spot, about 0.65 of its radius, and heal is
/// at full strength inside 0.6 of its own radius: this covers the spot and
/// its halo.
const COVER: f32 = 2.6;
/// Spots stay this far inside the skin (share of its size): clear of lash
/// lines, brow hairs and lip edges that parsing puts just outside.
const INSET: f32 = 0.02;
/// Neighbourhood for the isolation test, in spot radii.
const NEIGHBOURHOOD: f32 = 8.0;
/// With more than this many similar spots around it (itself included)…
const CROWD: usize = 3;
/// …a spot must be this many times stronger than their mean to count.
const STAND_OUT: f32 = 2.0;
/// Spots this weak (of the threshold) still count as neighbours.
const WEAK: f32 = 0.6;
/// At most this many candidates per photo.
pub const MAX_CANDIDATES: usize = 400;

/// One detected spot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Centre, long-edge units.
    pub at: [f32; 2],
    /// Radius for a heal spot that covers it, long-edge units.
    pub radius: f32,
    /// The spot's radius as a share of the skin's size (for the slider).
    pub size: f32,
    /// How much it stands out (log units).
    pub contrast: f32,
    pub mole: bool,
}

/// The candidates the slider (0..=1) and the mole toggle keep, strongest
/// first.
pub fn select(c: &[Candidate], size: f32, moles: bool) -> impl Iterator<Item = &Candidate> {
    // A hair over, so the smallest size searched is in at 0.
    let limit = SIZE_MIN + (SIZE_MAX - SIZE_MIN) * size.clamp(0.0, 1.0) + 1e-6;
    c.iter()
        .filter(move |c| c.size <= limit && (moles || !c.mole))
}

/// Find spots in `img` (the whole photo) inside the area `area` gives for a
/// frame (coverage 0..1, see `evita_vision::parsing::blemish_area`). Empty
/// without skin.
pub fn detect(img: &ImageF32, area: &dyn Fn(Frame) -> Option<Vec<f32>>) -> Vec<Candidate> {
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let long = w.max(h) as f32;
    // Coarse pass: where the skin is and how big.
    let cs = 256.0 / long;
    let (cw, ch) = (
        ((w as f32 * cs).ceil() as u32).max(1),
        ((h as f32 * cs).ceil() as u32).max(1),
    );
    let Some(coarse) = area(Frame::whole(cw, ch)) else {
        return Vec::new();
    };
    let mut n = 0usize;
    let (mut bx0, mut by0, mut bx1, mut by1) = (u32::MAX, u32::MAX, 0, 0);
    for y in 0..ch {
        for x in 0..cw {
            if coarse[(y * cw + x) as usize] > 0.5 {
                n += 1;
                bx0 = bx0.min(x);
                by0 = by0.min(y);
                bx1 = bx1.max(x + 1);
                by1 = by1.max(y + 1);
            }
        }
    }
    if n < 64 {
        return Vec::new();
    }
    let skin = (n as f32).sqrt() * (w as f32 / cw as f32);
    let k = ((skin / WORK).floor() as u32).max(1);
    let (ww, wh) = (w / k, h / k);
    if ww < 8 || wh < 8 {
        return Vec::new();
    }
    let s_work = skin / k as f32;
    // Working-scale box around the skin, with room for the widest ring.
    let to_work = ww as f32 / cw as f32;
    let inset = ((INSET * s_work).round() as u32).max(2);
    let margin = (SCALES[SCALES.len() - 1] * s_work * 3.0).ceil() as i64 + 2 + i64::from(inset);
    let clamp = |v: f32, m: i64, len: u32| ((v as i64) + m).clamp(0, i64::from(len)) as u32;
    let (x0, y0) = (
        clamp(bx0 as f32 * to_work, -margin, ww),
        clamp(by0 as f32 * to_work, -margin, wh),
    );
    let (x1, y1) = (
        clamp((bx1 as f32 * to_work).ceil(), margin, ww),
        clamp((by1 as f32 * to_work).ceil(), margin, wh),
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
    let Some(cover) = area(frame) else {
        return Vec::new();
    };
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
        Integral::new(&cover, rw, rh),
    );

    // Each size: centre box vs the ring around it.
    let mut found: Vec<(u32, u32, f32, f32, f32, f32)> = Vec::new(); // x, y, r, score, dark, red
    for rel in SCALES {
        let r = rel * s_work;
        let hc = ((0.886 * r).round() as u32).max(1);
        let hs = ((2.4 * r).round() as u32).max(hc + 2);
        // The box that must be all skin.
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
                let need = THRESHOLD + 3.0 * std / (2 * hc + 1) as f32;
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
            if kept.len() == MAX_CANDIDATES {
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

    struct Face {
        img: ImageF32,
        /// Pixels per unit of the 1600×1200 layout.
        k: f32,
        /// Not skin (eyes, brows, lips, nostrils): dark, outside the area.
        holes: Vec<Disc>,
        oval: ([f32; 2], [f32; 2]),
        blemishes: Vec<Disc>,
        moles: Vec<Disc>,
    }

    /// A "face" on a 1600×1200 layout at `k` pixels per unit: a skin oval
    /// with grain and soft side light, dark eyes, brows, lips and nostrils
    /// (outside the area, as parsing leaves them out), six red blemishes and
    /// two moles, and a patch of stubble (dense dark dots) on the jaw.
    /// `spots: false` leaves out the blemishes, moles, stubble and parts.
    fn face(k: f32, spots: bool) -> Face {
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
        Face {
            img,
            k,
            holes,
            oval,
            blemishes,
            moles,
        }
    }

    /// The area as parsing would give it: the oval, without the parts and a
    /// rim around them.
    fn area(f: &Face) -> impl Fn(Frame) -> Option<Vec<f32>> + '_ {
        move |fr: Frame| {
            // Frame pixels → layout units.
            let s = f.img.width() as f32 / fr.full_w as f32 / f.k;
            let mut out = Vec::with_capacity(fr.len());
            for y in 0..fr.h {
                for x in 0..fr.w {
                    let px = ((fr.x0 + x) as f32 + 0.5) * s;
                    let py = ((fr.y0 + y) as f32 + 0.5) * s;
                    let (c, r) = f.oval;
                    let inside = ((px - c[0]) / r[0]).powi(2) + ((py - c[1]) / r[1]).powi(2) < 1.0;
                    let part = f
                        .holes
                        .iter()
                        .any(|&(hc, hr)| (px - hc[0]).hypot(py - hc[1]) < hr + 4.0);
                    out.push(if inside && !part { 1.0 } else { 0.0 });
                }
            }
            Some(out)
        }
    }

    /// Candidate centre in layout units.
    fn at(f: &Face, c: &Candidate) -> [f32; 2] {
        let long = f.img.width().max(f.img.height()) as f32 / f.k;
        [c.at[0] * long, c.at[1] * long]
    }

    fn near(f: &Face, c: &Candidate, (d, r): Disc) -> bool {
        let p = at(f, c);
        (p[0] - d[0]).hypot(p[1] - d[1]) <= r.max(4.0)
    }

    fn check(f: &Face) {
        let found = detect(&f.img, &area(f));
        let chosen: Vec<_> = select(&found, 1.0, false).collect();
        for &b in &f.blemishes {
            assert!(
                chosen.iter().any(|c| near(f, c, b)),
                "blemish {b:?} not found: {found:?}"
            );
        }
        for &m in &f.moles {
            let c = found.iter().find(|c| near(f, c, m));
            assert!(c.is_some_and(|c| c.mole), "mole {m:?}: {c:?}");
            assert!(
                !chosen.iter().any(|c| near(f, c, m)),
                "mole kept by default"
            );
        }
        let long = f.img.width().max(f.img.height()) as f32 / f.k;
        for c in &chosen {
            let p = at(f, c);
            assert!(
                f.blemishes.iter().any(|&b| near(f, c, b)),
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
        // With moles on, the moles are chosen too.
        let all = select(&found, 1.0, true).count();
        assert_eq!(all, chosen.len() + f.moles.len());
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

    #[test]
    fn the_size_slider_keeps_the_small_spots_first() {
        let f = face(1.0, true);
        let found = detect(&f.img, &area(&f));
        let small: Vec<_> = select(&found, 0.0, false).collect();
        let big = select(&found, 1.0, false).count();
        assert!(
            !small.is_empty() && small.len() < big,
            "{} {big}",
            small.len()
        );
        assert!(small.iter().all(|c| c.size <= SIZE_MIN + 1e-6));
    }

    #[test]
    fn no_skin_or_clean_skin_finds_nothing() {
        let f = face(1.0, true);
        assert!(detect(&f.img, &|_| None).is_empty());
        assert!(detect(&f.img, &|fr: Frame| Some(vec![0.0; fr.len()])).is_empty());
        let clean = face(1.0, false);
        let found = detect(&clean.img, &area(&clean));
        assert!(found.is_empty(), "{found:?}");
    }

    /// Detection on a 24 MP photo:
    /// `cargo test --release -p evita-effects blemish_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing; run by hand on each machine"]
    fn blemish_cost_24mp() {
        let f = face(3.54, true); // 5664×4248
        let t = std::time::Instant::now();
        let found = detect(&f.img, &area(&f));
        println!(
            "blemish: detect on {}x{}: {:.0} ms, {} candidates",
            f.img.width(),
            f.img.height(),
            t.elapsed().as_secs_f64() * 1e3,
            found.len()
        );
        check(&f);
    }
}
