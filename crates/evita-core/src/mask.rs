//! Brush masks, stored as strokes (parameters), never as pixels.
//!
//! A mask is a list of brush strokes. Each stroke is a polyline with a radius,
//! hardness and opacity, painting into or erasing from the mask. Coordinates and
//! radii are in units of the image's **long edge** (0..1 along it), measured on
//! the upright image, so one mask renders the same at any resolution: the
//! preview proxy, a full-resolution export, or a crop of either.
//!
//! Rasterising is exact rather than dab-based: a stroke's coverage at a pixel is
//! the brush falloff at that pixel's distance from the polyline, which is what
//! an infinitely dense row of dabs would give, with no spacing artefacts. Within
//! one stroke, overlapping segments don't build up (max); strokes then
//! composite in order (paint: `m + s(1 - m)`, erase: `m(1 - s)`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Most strokes in one mask. A project file is capped at 64 MB anyway; these
/// caps bound the rasterising work an untrusted file can ask for.
pub const MAX_STROKES: usize = 10_000;
/// Most points across all strokes of one mask.
pub const MAX_POINTS: usize = 200_000;
/// Coordinates are kept within this margin around the image (brushes may hang
/// over the edge).
const COORD_MIN: f32 = -1.0;
const COORD_MAX: f32 = 2.0;

#[derive(Debug, Error, PartialEq)]
pub enum MaskError {
    #[error("mask has {0} strokes (limit {MAX_STROKES})")]
    TooManyStrokes(usize),
    #[error("mask has {0} points (limit {MAX_POINTS})")]
    TooManyPoints(usize),
    #[error("stroke {index}: {what}")]
    BadStroke { index: usize, what: String },
}

/// One brush stroke.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stroke {
    /// Erase from the mask instead of painting into it.
    #[serde(default)]
    pub erase: bool,
    /// Brush radius in long-edge units, `(0, 1]`.
    pub radius: f32,
    /// Fraction of the radius at full strength before the falloff, `[0, 1]`.
    pub hardness: f32,
    /// Strength of the whole stroke, `[0, 1]`.
    pub opacity: f32,
    /// Polyline points `[x, y]` in long-edge units. At least one.
    pub points: Vec<[f32; 2]>,
}

impl Stroke {
    fn check(&self, index: usize) -> Result<(), MaskError> {
        let bad = |what: String| Err(MaskError::BadStroke { index, what });
        if !(self.radius > 0.0 && self.radius <= 1.0) {
            return bad(format!("radius {} is outside (0, 1]", self.radius));
        }
        if !(0.0..=1.0).contains(&self.hardness) {
            return bad(format!("hardness {} is outside [0, 1]", self.hardness));
        }
        if !(0.0..=1.0).contains(&self.opacity) {
            return bad(format!("opacity {} is outside [0, 1]", self.opacity));
        }
        if self.points.is_empty() {
            return bad("has no points".into());
        }
        if let Some(p) = self
            .points
            .iter()
            .find(|p| !p.iter().all(|c| (COORD_MIN..=COORD_MAX).contains(c)))
        {
            return bad(format!("point {p:?} is outside [{COORD_MIN}, {COORD_MAX}]"));
        }
        Ok(())
    }
}

/// A brush mask: strokes applied in order. An empty mask selects nothing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "MaskData")]
pub struct Mask {
    pub strokes: Vec<Stroke>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MaskData {
    strokes: Vec<Stroke>,
}

impl TryFrom<MaskData> for Mask {
    type Error = MaskError;
    fn try_from(d: MaskData) -> Result<Self, MaskError> {
        let m = Mask { strokes: d.strokes };
        m.validate()?;
        Ok(m)
    }
}

impl Mask {
    /// Check the limits and value ranges (done on every deserialisation).
    pub fn validate(&self) -> Result<(), MaskError> {
        if self.strokes.len() > MAX_STROKES {
            return Err(MaskError::TooManyStrokes(self.strokes.len()));
        }
        let points: usize = self.strokes.iter().map(|s| s.points.len()).sum();
        if points > MAX_POINTS {
            return Err(MaskError::TooManyPoints(points));
        }
        for (i, s) in self.strokes.iter().enumerate() {
            s.check(i)?;
        }
        Ok(())
    }

    /// Rasterise the whole mask for a `width × height` image.
    pub fn rasterize(&self, width: u32, height: u32) -> Vec<f32> {
        self.rasterize_region(Frame::whole(width, height))
    }

    /// Rasterise the part of the mask that `frame` covers, together with its
    /// *keep* plane: what fraction of a mask underneath survives the strokes
    /// (`Π (1 - s·opacity)` over every stroke, paint or erase).
    ///
    /// Each stroke maps the mask under it affinely (paint: `m(1-s) + s`,
    /// erase: `m(1-s)`), so the whole brush maps `m` to `keep·m + value`.
    /// That is how a brush paints on top of an AI source and erases from it
    /// (#83) while it is still stored as strokes.
    pub fn rasterize_region_with_keep(&self, frame: Frame) -> (Vec<f32>, Vec<f32>) {
        let mut out = vec![0f32; frame.len()];
        let mut keep = vec![1f32; frame.len()];
        let mut stroke = vec![0f32; frame.len()];
        for s in &self.strokes {
            stroke.fill(0.0);
            let mut r = StrokeRaster::new(s, frame);
            if let Some(rect) = r.add_points(&mut stroke, &s.points) {
                composite(&mut out, &stroke, frame, rect, s.erase, s.opacity);
                composite_keep(&mut keep, &stroke, frame, rect, s.opacity);
            }
        }
        (out, keep)
    }

    /// Rasterise the part of the mask that `frame` covers.
    pub fn rasterize_region(&self, frame: Frame) -> Vec<f32> {
        let mut out = vec![0f32; frame.len()];
        let mut stroke = vec![0f32; frame.len()];
        for s in &self.strokes {
            stroke.fill(0.0);
            let mut r = StrokeRaster::new(s, frame);
            if let Some(rect) = r.add_points(&mut stroke, &s.points) {
                composite(&mut out, &stroke, frame, rect, s.erase, s.opacity);
            }
        }
        out
    }
}

/// Where a raster sits: a `w × h` window at (`x0`, `y0`) of an image that is
/// `full_w × full_h` pixels (all at the raster's own resolution).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    pub full_w: u32,
    pub full_h: u32,
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

impl Frame {
    pub fn whole(width: u32, height: u32) -> Self {
        Self {
            full_w: width,
            full_h: height,
            x0: 0,
            y0: 0,
            w: width,
            h: height,
        }
    }

    /// Pixels per long-edge unit.
    pub fn scale(&self) -> f32 {
        self.full_w.max(self.full_h) as f32
    }

    pub fn len(&self) -> usize {
        self.w as usize * self.h as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Raster-local pixel rectangle `[x0, x1) × [y0, y1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl PixelRect {
    pub fn union(self, o: Self) -> Self {
        Self {
            x0: self.x0.min(o.x0),
            y0: self.y0.min(o.y0),
            x1: self.x1.max(o.x1),
            y1: self.y1.max(o.y1),
        }
    }
}

/// Incremental rasteriser for one stroke, so the editor can draw a stroke as it
/// is painted and get exactly what [`Mask::rasterize_region`] gives later.
#[derive(Debug, Clone)]
pub struct StrokeRaster {
    frame: Frame,
    radius_px: f32,
    hardness: f32,
    last: Option<[f32; 2]>,
}

impl StrokeRaster {
    pub fn new(s: &Stroke, frame: Frame) -> Self {
        Self {
            frame,
            radius_px: s.radius * frame.scale(),
            hardness: s.hardness,
            last: None,
        }
    }

    /// Extend the stroke through `points` (long-edge units), writing coverage
    /// into `buf` (the frame's size) with max. Returns the pixels touched.
    pub fn add_points(&mut self, buf: &mut [f32], points: &[[f32; 2]]) -> Option<PixelRect> {
        let mut dirty: Option<PixelRect> = None;
        for &p in points {
            let a = self.last.unwrap_or(p);
            self.last = Some(p);
            if let Some(r) = self.segment(buf, a, p) {
                dirty = Some(dirty.map_or(r, |d| d.union(r)));
            }
        }
        dirty
    }

    fn segment(&self, buf: &mut [f32], a: [f32; 2], b: [f32; 2]) -> Option<PixelRect> {
        let f = self.frame;
        let s = f.scale();
        // Into raster-local pixel coordinates (pixel centres at +0.5).
        let to_px = |p: [f32; 2]| [p[0] * s - f.x0 as f32, p[1] * s - f.y0 as f32];
        let (a, b) = (to_px(a), to_px(b));
        let r = self.radius_px;
        let lo = |v: f32| (v - r).floor().max(0.0);
        let x0 = lo(a[0].min(b[0])) as u32;
        let y0 = lo(a[1].min(b[1])) as u32;
        let x1 = ((a[0].max(b[0]) + r).ceil().max(0.0) as u32).min(f.w);
        let y1 = ((a[1].max(b[1]) + r).ceil().max(0.0) as u32).min(f.h);
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        let d = [b[0] - a[0], b[1] - a[1]];
        let len2 = d[0] * d[0] + d[1] * d[1];
        let inv_r = 1.0 / r;
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            let row = &mut buf[(y * f.w) as usize..((y + 1) * f.w) as usize];
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let (vx, vy) = (px - a[0], py - a[1]);
                let t = if len2 > 0.0 {
                    ((vx * d[0] + vy * d[1]) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (ex, ey) = (vx - t * d[0], vy - t * d[1]);
                let dist = (ex * ex + ey * ey).sqrt() * inv_r;
                if dist < 1.0 {
                    let v = falloff(dist, self.hardness);
                    let c = &mut row[x as usize];
                    if v > *c {
                        *c = v;
                    }
                }
            }
        }
        Some(PixelRect { x0, y0, x1, y1 })
    }
}

/// Brush profile: 1 inside `hardness`, smoothstep down to 0 at the radius.
#[inline]
pub fn falloff(d: f32, hardness: f32) -> f32 {
    if d <= hardness {
        return 1.0;
    }
    if d >= 1.0 {
        return 0.0;
    }
    let t = (d - hardness) / (1.0 - hardness);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// Multiply a stroke into a keep plane over `rect` (see
/// [`Mask::rasterize_region_with_keep`]).
pub fn composite_keep(
    keep: &mut [f32],
    stroke: &[f32],
    frame: Frame,
    rect: PixelRect,
    opacity: f32,
) {
    for y in rect.y0..rect.y1 {
        let i0 = (y * frame.w + rect.x0) as usize;
        let i1 = (y * frame.w + rect.x1) as usize;
        for (k, s) in keep[i0..i1].iter_mut().zip(&stroke[i0..i1]) {
            *k *= 1.0 - s * opacity;
        }
    }
}

/// Composite a stroke's coverage into `mask` over `rect`.
pub fn composite(
    mask: &mut [f32],
    stroke: &[f32],
    frame: Frame,
    rect: PixelRect,
    erase: bool,
    opacity: f32,
) {
    for y in rect.y0..rect.y1 {
        let i0 = (y * frame.w + rect.x0) as usize;
        let i1 = (y * frame.w + rect.x1) as usize;
        for (m, s) in mask[i0..i1].iter_mut().zip(&stroke[i0..i1]) {
            let s = s * opacity;
            *m = if erase {
                *m * (1.0 - s)
            } else {
                *m + s * (1.0 - *m)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stroke(points: Vec<[f32; 2]>, radius: f32) -> Stroke {
        Stroke {
            erase: false,
            radius,
            hardness: 0.5,
            opacity: 1.0,
            points,
        }
    }

    #[test]
    fn empty_mask_selects_nothing() {
        assert!(Mask::default().rasterize(8, 5).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn dot_covers_its_disc_and_nothing_else() {
        // 100 px wide: radius 0.1 = 10 px around (50, 20).
        let m = Mask {
            strokes: vec![stroke(vec![[0.5, 0.2]], 0.1)],
        };
        let r = m.rasterize(100, 40);
        let at = |x: usize, y: usize| r[y * 100 + x];
        assert_eq!(at(50, 20), 1.0);
        assert_eq!(at(53, 20), 1.0, "inside the hard core");
        assert!(at(57, 20) > 0.0 && at(57, 20) < 1.0, "falloff");
        assert_eq!(at(61, 20), 0.0);
        assert_eq!(at(0, 0), 0.0);
    }

    #[test]
    fn line_has_no_spacing_ripple() {
        // Along a horizontal stroke, coverage on the centre line is constant.
        let m = Mask {
            strokes: vec![Stroke {
                hardness: 0.0,
                ..stroke(vec![[0.1, 0.5], [0.9, 0.5]], 0.05)
            }],
        };
        let r = m.rasterize(200, 200);
        let row: Vec<f32> = (30..170).map(|x| r[100 * 200 + x]).collect();
        let (lo, hi) = row
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(hi - lo < 1e-6, "{lo}..{hi}");
    }

    #[test]
    fn erase_and_opacity_compose_in_order() {
        let paint = stroke(vec![[0.5, 0.5]], 0.4);
        let erase = Stroke {
            erase: true,
            opacity: 0.5,
            ..paint.clone()
        };
        let m = Mask {
            strokes: vec![paint, erase],
        };
        let r = m.rasterize(10, 10);
        assert!((r[55] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn same_mask_at_any_resolution_and_any_crop() {
        let m = Mask {
            strokes: vec![
                stroke(vec![[0.2, 0.1], [0.6, 0.3], [0.7, 0.05]], 0.08),
                Stroke {
                    erase: true,
                    opacity: 0.7,
                    ..stroke(vec![[0.5, 0.2]], 0.05)
                },
            ],
        };
        // A crop rasterised on its own equals the same window of the whole.
        let whole = m.rasterize(300, 120);
        let f = Frame {
            full_w: 300,
            full_h: 120,
            x0: 40,
            y0: 10,
            w: 150,
            h: 70,
        };
        let crop = m.rasterize_region(f);
        for y in 0..70 {
            for x in 0..150 {
                let w = whole[(y + 10) * 300 + x + 40];
                assert_eq!(crop[y * 150 + x], w, "({x},{y})");
            }
        }
        // Half resolution: coverage at matching points is close.
        let half = m.rasterize(150, 60);
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        assert!((mean(&whole) - mean(&half)).abs() < 0.01);
    }

    #[test]
    fn incremental_raster_matches_batch() {
        let s = stroke(vec![[0.1, 0.1], [0.3, 0.4], [0.35, 0.42], [0.8, 0.2]], 0.06);
        let f = Frame::whole(120, 90);
        let batch = Mask {
            strokes: vec![s.clone()],
        }
        .rasterize_region(f);
        let mut buf = vec![0.0; f.len()];
        let mut r = StrokeRaster::new(&s, f);
        for p in &s.points {
            r.add_points(&mut buf, std::slice::from_ref(p));
        }
        let mut out = vec![0.0; f.len()];
        let all = PixelRect {
            x0: 0,
            y0: 0,
            x1: 120,
            y1: 90,
        };
        composite(&mut out, &buf, f, all, false, 1.0);
        assert_eq!(out, batch);
    }

    #[test]
    fn json_is_validated() {
        let ok = r#"{"strokes":[{"radius":0.1,"hardness":0.5,"opacity":1,"points":[[0.5,0.5]]}]}"#;
        assert!(serde_json::from_str::<Mask>(ok).is_ok());
        for bad in [
            r#"{"strokes":[{"radius":0,"hardness":0.5,"opacity":1,"points":[[0.5,0.5]]}]}"#,
            r#"{"strokes":[{"radius":0.1,"hardness":2,"opacity":1,"points":[[0.5,0.5]]}]}"#,
            r#"{"strokes":[{"radius":0.1,"hardness":0.5,"opacity":1,"points":[]}]}"#,
            r#"{"strokes":[{"radius":0.1,"hardness":0.5,"opacity":1,"points":[[1e9,0]]}]}"#,
            r#"{"strokes":[],"extra":1}"#,
        ] {
            assert!(serde_json::from_str::<Mask>(bad).is_err(), "{bad}");
        }
        let many = Mask {
            strokes: vec![stroke(vec![[0.5, 0.5]; 1000], 0.1); 201],
        };
        let json = serde_json::to_string(&many).unwrap();
        let err = serde_json::from_str::<Mask>(&json).unwrap_err().to_string();
        assert!(err.contains("points"), "{err}");
    }
}
