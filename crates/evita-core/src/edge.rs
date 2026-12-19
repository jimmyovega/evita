//! Edge controls for AI mask sources (#131): threshold, grow or shrink, and
//! feather, applied to an AI source's raster before it is combined.
//!
//! Sizes are fractions of the photo's long side, like brush radii, so the
//! preview and the export look the same. Every filter runs in O(pixels)
//! whatever the size (running max/min after van Herk and Gil–Werman, running
//! box sums), and a region is filtered with a halo of context around it
//! ([`Edge::halo`]), so a tile matches the same part of a whole render.

use crate::mask::Frame;
use serde::{Deserialize, Serialize};

/// Largest grow or shrink, as a fraction of the long side.
pub const MAX_GROW: f32 = 0.05;
/// Largest feather, as a fraction of the long side.
pub const MAX_FEATHER: f32 = 0.05;
/// Largest threshold (coverage below it is dropped).
pub const MAX_THRESHOLD: f32 = 0.95;
/// Box-blur passes for the feather (three approximate a Gaussian).
const PASSES: usize = 3;

/// How an AI source's edge is adjusted. The default changes nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Edge {
    /// Grow (positive) or shrink (negative), fraction of the long side.
    pub grow: f32,
    /// Feather width, fraction of the long side.
    pub feather: f32,
    /// Coverage below this is dropped; above it is stretched back to 0..1.
    pub threshold: f32,
    /// Subject and Background: only the parts of the matte with a person in
    /// them (a face or pose points), dropping reflections and look-alikes.
    pub people_only: bool,
}

impl Edge {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Whether the pixel filters (not `people_only`) change anything.
    pub fn filters(&self) -> bool {
        self.grow != 0.0 || self.feather != 0.0 || self.threshold != 0.0
    }

    /// Values in range (files are untrusted).
    pub fn is_valid(&self) -> bool {
        self.grow.is_finite()
            && self.feather.is_finite()
            && self.threshold.is_finite()
            && self.grow.abs() <= MAX_GROW
            && (0.0..=MAX_FEATHER).contains(&self.feather)
            && (0.0..=MAX_THRESHOLD).contains(&self.threshold)
    }

    fn grow_px(&self, frame: &Frame) -> i32 {
        (self.grow * frame.scale()).round() as i32
    }

    /// Box radius of each feather pass, in pixels of `frame`.
    fn box_px(&self, frame: &Frame) -> u32 {
        (self.feather * frame.scale() / (2.0 * PASSES as f32)).round() as u32
    }

    /// Pixels of context the filters need around a region of `frame`.
    pub fn halo(&self, frame: &Frame) -> u32 {
        self.grow_px(frame).unsigned_abs() + self.box_px(frame) * PASSES as u32
    }

    /// `frame` grown by the halo on every side, clipped to the full image.
    pub fn padded(&self, frame: &Frame) -> Frame {
        let h = self.halo(frame);
        let x0 = frame.x0.saturating_sub(h);
        let y0 = frame.y0.saturating_sub(h);
        let x1 = (frame.x0 + frame.w + h).min(frame.full_w);
        let y1 = (frame.y0 + frame.h + h).min(frame.full_h);
        Frame {
            full_w: frame.full_w,
            full_h: frame.full_h,
            x0,
            y0,
            w: x1 - x0,
            h: y1 - y0,
        }
    }

    /// Filter `values` (row-major over `padded`, see [`Self::padded`]) and
    /// return the part over `frame`.
    pub fn apply(&self, mut values: Vec<f32>, padded: &Frame, frame: &Frame) -> Vec<f32> {
        let (w, h) = (padded.w as usize, padded.h as usize);
        assert_eq!(values.len(), w * h, "padded raster size");
        if self.threshold > 0.0 {
            let t = self.threshold;
            for v in &mut values {
                *v = if *v <= t { 0.0 } else { (*v - t) / (1.0 - t) };
            }
        }
        let g = self.grow_px(frame);
        if g != 0 {
            let r = g.unsigned_abs() as usize;
            let grow = g > 0;
            running_extreme(&mut values, w, h, r, grow, true);
            running_extreme(&mut values, w, h, r, grow, false);
        }
        let b = self.box_px(frame) as usize;
        if b > 0 {
            for _ in 0..PASSES {
                box_blur(&mut values, w, h, b, true);
                box_blur(&mut values, w, h, b, false);
            }
        }
        let (dx, dy) = (
            (frame.x0 - padded.x0) as usize,
            (frame.y0 - padded.y0) as usize,
        );
        let mut out = Vec::with_capacity(frame.len());
        for y in 0..frame.h as usize {
            let s = (dy + y) * w + dx;
            out.extend_from_slice(&values[s..s + frame.w as usize]);
        }
        out
    }
}

/// Grey dilation of a `w × h` raster by a square of radius `r` (O(pixels)).
pub fn dilate(v: &mut [f32], w: usize, h: usize, r: usize) {
    if r > 0 && w > 0 && h > 0 {
        running_extreme(v, w, h, r, true, true);
        running_extreme(v, w, h, r, true, false);
    }
}

/// Mean over a `(2r + 1)²` square around each pixel, clamped at the edges
/// (O(pixels)).
pub fn box_mean(v: &mut [f32], w: usize, h: usize, r: usize) {
    if r > 0 && w > 0 && h > 0 {
        box_blur(v, w, h, r, true);
        box_blur(v, w, h, r, false);
    }
}

/// Lines of `v` (rows, or columns when `!rows`): (start, step, length).
fn lines(w: usize, h: usize, rows: bool) -> impl Iterator<Item = (usize, usize, usize)> {
    let (n, step, len) = if rows { (h, 1, w) } else { (w, w, h) };
    (0..n).map(move |i| (if rows { i * w } else { i }, step, len))
}

/// Max (`grow`) or min over a window of `2r + 1` along each line, clamped at
/// the ends (van Herk / Gil–Werman: O(n) whatever `r`).
fn running_extreme(v: &mut [f32], w: usize, h: usize, r: usize, grow: bool, rows: bool) {
    let pick = |a: f32, b: f32| if grow { a.max(b) } else { a.min(b) };
    let k = 2 * r + 1;
    let mut line = Vec::new();
    let (mut pre, mut suf) = (Vec::new(), Vec::new());
    for (start, step, len) in lines(w, h, rows) {
        // The line padded by r copies of its end values.
        line.clear();
        let at = |i: usize| v[start + i * step];
        line.extend(std::iter::repeat_n(at(0), r));
        line.extend((0..len).map(at));
        line.extend(std::iter::repeat_n(at(len - 1), r));
        let n = line.len();
        pre.resize(n, 0.0);
        suf.resize(n, 0.0);
        for i in 0..n {
            pre[i] = if i % k == 0 {
                line[i]
            } else {
                pick(pre[i - 1], line[i])
            };
        }
        for i in (0..n).rev() {
            suf[i] = if i % k == k - 1 || i == n - 1 {
                line[i]
            } else {
                pick(suf[i + 1], line[i])
            };
        }
        // Window [i, i + 2r] of the padded line is output i.
        for i in 0..len {
            v[start + i * step] = pick(suf[i], pre[i + 2 * r]);
        }
    }
}

/// Mean over a window of `2r + 1` along each line, clamped at the ends.
fn box_blur(v: &mut [f32], w: usize, h: usize, r: usize, rows: bool) {
    if !rows {
        return box_cols(v, w, h, r);
    }
    let mut line: Vec<f32> = Vec::new();
    let inv = 1.0 / (2 * r + 1) as f32;
    for (start, step, len) in lines(w, h, rows) {
        line.clear();
        line.extend((0..len).map(|i| v[start + i * step]));
        let at = |i: isize| line[i.clamp(0, len as isize - 1) as usize];
        let r = r as isize;
        let mut sum: f32 = (-r..=r).map(at).sum();
        for i in 0..len as isize {
            v[start + i as usize * step] = sum * inv;
            sum += at(i + r + 1) - at(i - r);
        }
    }
}

/// The column pass of [`box_blur`], swept a row at a time with a running sum
/// per column (cache friendly; the same sums in the same order).
fn box_cols(v: &mut [f32], w: usize, h: usize, r: usize) {
    let src = v.to_vec();
    let inv = 1.0 / (2 * r + 1) as f32;
    let row = |y: isize| {
        let y = y.clamp(0, h as isize - 1) as usize;
        &src[y * w..(y + 1) * w]
    };
    let r = r as isize;
    let mut sum = vec![0.0f32; w];
    for k in -r..=r {
        for (s, a) in sum.iter_mut().zip(row(k)) {
            *s += a;
        }
    }
    for y in 0..h as isize {
        let o = y as usize * w;
        for (out, s) in v[o..o + w].iter_mut().zip(&sum) {
            *out = s * inv;
        }
        for ((s, a), b) in sum.iter_mut().zip(row(y + r + 1)).zip(row(y - r)) {
            *s += a - b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 1000×10 frame (long side 1000) with a block of coverage at x 400..600.
    fn block() -> (Vec<f32>, Frame) {
        let f = Frame::whole(1000, 10);
        let v = (0..f.len())
            .map(|i| f32::from(u8::from((400..600).contains(&(i % 1000)))))
            .collect();
        (v, f)
    }

    fn row(v: &[f32]) -> &[f32] {
        &v[5 * 1000..6 * 1000]
    }

    #[test]
    fn default_changes_nothing() {
        let (v, f) = block();
        let e = Edge::default();
        assert!(e.is_default() && !e.filters() && e.halo(&f) == 0);
        assert_eq!(e.apply(v.clone(), &f, &f), v);
    }

    #[test]
    fn grow_and_shrink_move_the_edge() {
        let (v, f) = block();
        let grown = Edge {
            grow: 0.02,
            ..Default::default()
        }
        .apply(v.clone(), &f, &f);
        let r = row(&grown);
        assert_eq!((r[380], r[379], r[619], r[620]), (1.0, 0.0, 1.0, 0.0));
        let shrunk = Edge {
            grow: -0.02,
            ..Default::default()
        }
        .apply(v, &f, &f);
        let r = row(&shrunk);
        assert_eq!((r[419], r[420], r[579], r[580]), (0.0, 1.0, 1.0, 0.0));
    }

    #[test]
    fn feather_softens_and_threshold_drops_faint_coverage() {
        let (v, f) = block();
        let soft = Edge {
            feather: 0.02,
            ..Default::default()
        }
        .apply(v, &f, &f);
        let r = row(&soft);
        assert!(r[500] > 0.99 && r[300] < 0.01);
        assert!(r[400] > 0.3 && r[400] < 0.7, "{}", r[400]);
        let faint = vec![0.3, 0.5, 0.9];
        let f3 = Frame::whole(3, 1);
        let t = Edge {
            threshold: 0.5,
            ..Default::default()
        }
        .apply(faint, &f3, &f3);
        assert_eq!(t[0], 0.0);
        assert_eq!(t[1], 0.0);
        assert!((t[2] - 0.8).abs() < 1e-6);
    }

    /// A region filtered with its halo equals the same part of the whole.
    #[test]
    fn a_tile_with_its_halo_matches_the_whole() {
        let f = Frame::whole(300, 200);
        let v: Vec<f32> = (0..f.len())
            .map(|i| {
                let (x, y) = ((i % 300) as f32, (i / 300) as f32);
                // A disc and a strip.
                f32::from(u8::from(
                    (x - 140.0).powi(2) + (y - 90.0).powi(2) < 2500.0 || x < 30.0,
                ))
            })
            .collect();
        let e = Edge {
            grow: 0.01,
            feather: 0.03,
            threshold: 0.2,
            people_only: false,
        };
        let whole = e.apply(v.clone(), &f, &f);
        let tile = Frame {
            x0: 120,
            y0: 70,
            w: 60,
            h: 50,
            ..f
        };
        let p = e.padded(&tile);
        let crop: Vec<f32> = (0..p.h)
            .flat_map(|y| (0..p.w).map(move |x| (x, y)))
            .map(|(x, y)| v[((p.y0 + y) * 300 + p.x0 + x) as usize])
            .collect();
        let part = e.apply(crop, &p, &tile);
        for y in 0..tile.h {
            for x in 0..tile.w {
                let a = part[(y * tile.w + x) as usize];
                let b = whole[((tile.y0 + y) * 300 + tile.x0 + x) as usize];
                assert!((a - b).abs() < 1e-5, "({x}, {y}): {a} vs {b}");
            }
        }
    }

    #[test]
    fn out_of_range_values_are_invalid() {
        assert!(Edge::default().is_valid());
        for e in [
            Edge {
                grow: 0.06,
                ..Default::default()
            },
            Edge {
                feather: -0.01,
                ..Default::default()
            },
            Edge {
                threshold: 1.0,
                ..Default::default()
            },
            Edge {
                grow: f32::NAN,
                ..Default::default()
            },
        ] {
            assert!(!e.is_valid(), "{e:?}");
        }
    }
}
