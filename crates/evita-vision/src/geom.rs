//! Coordinate mapping shared by every analysis model (#38, #100).
//!
//! Convention: continuous pixel coordinates. Pixel `(i, j)` covers
//! `[i, i+1) × [j, j+1)`, so its centre is `(i + 0.5, j + 0.5)` and an image of
//! width `w` spans `0..w`. Every model result is stored in the coordinates of the
//! **upright** decoded image (`evita-io` already applies the EXIF orientation),
//! so masks and landmarks line up with what the editor shows and exports.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    pub fn dist(self, o: Self) -> f32 {
        (self.x - o.x).hypot(self.y - o.y)
    }
}

/// Axis-aligned rectangle: top-left `(x, y)`, size `w × h`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    pub fn area(&self) -> f32 {
        self.w.max(0.0) * self.h.max(0.0)
    }
    pub fn center(&self) -> Point {
        Point::new(self.x + self.w * 0.5, self.y + self.h * 0.5)
    }
    /// Intersection over union; 0 when either rectangle is empty.
    pub fn iou(&self, o: &Self) -> f32 {
        let iw = ((self.x + self.w).min(o.x + o.w) - self.x.max(o.x)).max(0.0);
        let ih = ((self.y + self.h).min(o.y + o.h) - self.y.max(o.y)).max(0.0);
        let inter = iw * ih;
        let union = self.area() + o.area() - inter;
        if union > 0.0 { inter / union } else { 0.0 }
    }
    /// Bounding box of the rectangle's corners after `t`.
    pub fn transform(&self, t: &Affine) -> Self {
        let pts = [
            t.apply(Point::new(self.x, self.y)),
            t.apply(Point::new(self.x + self.w, self.y)),
            t.apply(Point::new(self.x, self.y + self.h)),
            t.apply(Point::new(self.x + self.w, self.y + self.h)),
        ];
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for p in pts {
            x0 = x0.min(p.x);
            y0 = y0.min(p.y);
            x1 = x1.max(p.x);
            y1 = y1.max(p.y);
        }
        Self::new(x0, y0, x1 - x0, y1 - y0)
    }
}

/// 2-D affine map `x' = a·x + b·y + c`, `y' = d·x + e·y + f`, stored `[a, b, c, d, e, f]`.
/// Computed in f64 so chains of maps (orientation → letterbox → crop) stay exact
/// to well under a pixel at 50 MP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine(pub [f64; 6]);

impl Affine {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);

    pub fn scale_translate(sx: f64, sy: f64, tx: f64, ty: f64) -> Self {
        Self([sx, 0.0, tx, 0.0, sy, ty])
    }

    /// Rotation by `angle` radians (counter-clockwise in a y-up frame, i.e.
    /// clockwise on screen) and uniform `scale` about `center`.
    pub fn similarity(center: Point, angle: f64, scale: f64) -> Self {
        let (s, c) = angle.sin_cos();
        let (a, b, d, e) = (scale * c, -scale * s, scale * s, scale * c);
        let (cx, cy) = (f64::from(center.x), f64::from(center.y));
        Self([a, b, cx - a * cx - b * cy, d, e, cy - d * cx - e * cy])
    }

    pub fn apply(&self, p: Point) -> Point {
        let [a, b, c, d, e, f] = self.0;
        let (x, y) = (f64::from(p.x), f64::from(p.y));
        Point::new((a * x + b * y + c) as f32, (d * x + e * y + f) as f32)
    }

    /// `self` first, then `next`.
    pub fn then(&self, next: &Self) -> Self {
        let [a1, b1, c1, d1, e1, f1] = self.0;
        let [a2, b2, c2, d2, e2, f2] = next.0;
        Self([
            a2 * a1 + b2 * d1,
            a2 * b1 + b2 * e1,
            a2 * c1 + b2 * f1 + c2,
            d2 * a1 + e2 * d1,
            d2 * b1 + e2 * e1,
            d2 * c1 + e2 * f1 + f2,
        ])
    }

    /// `None` when the map is degenerate (zero area).
    pub fn inverse(&self) -> Option<Self> {
        let [a, b, c, d, e, f] = self.0;
        let det = a * e - b * d;
        if det.abs() < 1e-12 || !det.is_finite() {
            return None;
        }
        let (ia, ib, id, ie) = (e / det, -b / det, -d / det, a / det);
        Some(Self([
            ia,
            ib,
            -(ia * c + ib * f),
            id,
            ie,
            -(id * c + ie * f),
        ]))
    }

    /// Map from an image to a square `out × out` crop of side `side` image pixels,
    /// centred on `center` and rotated by `angle` so that the crop is upright.
    /// Used to align faces before landmarks and parsing (#102, #103).
    pub fn aligned_crop(center: Point, angle: f64, side: f32, out: u32) -> Self {
        let s = f64::from(out) / f64::from(side);
        let half = f64::from(out) * 0.5;
        let to_origin = Self::scale_translate(1.0, 1.0, -f64::from(center.x), -f64::from(center.y));
        let rot_scale = Self::similarity(Point::default(), -angle, s);
        to_origin
            .then(&rot_scale)
            .then(&Self::scale_translate(1.0, 1.0, half, half))
    }
}

/// Fit a `src_w × src_h` image into a `dst_w × dst_h` model input, keeping the
/// aspect ratio and centring it with padding ("letterbox").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox {
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub scale: f64,
    pub pad_x: f64,
    pub pad_y: f64,
}

impl Letterbox {
    pub fn fit(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Self {
        let scale = (f64::from(dst_w) / f64::from(src_w)).min(f64::from(dst_h) / f64::from(src_h));
        Self {
            src_w,
            src_h,
            dst_w,
            dst_h,
            scale,
            pad_x: (f64::from(dst_w) - f64::from(src_w) * scale) * 0.5,
            pad_y: (f64::from(dst_h) - f64::from(src_h) * scale) * 0.5,
        }
    }
    /// Image → model input.
    pub fn to_model(&self) -> Affine {
        Affine::scale_translate(self.scale, self.scale, self.pad_x, self.pad_y)
    }
    /// Model input → image.
    pub fn to_image(&self) -> Affine {
        let s = 1.0 / self.scale;
        Affine::scale_translate(s, s, -self.pad_x * s, -self.pad_y * s)
    }
}

/// EXIF orientation (1–8): how the stored pixels must be transformed for display.
/// Maps points between the stored and the upright frame, matching
/// `image::DynamicImage::apply_orientation`, which `evita-io` uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Orientation(u8);

impl Orientation {
    pub const ALL: [Self; 8] = [
        Self(1),
        Self(2),
        Self(3),
        Self(4),
        Self(5),
        Self(6),
        Self(7),
        Self(8),
    ];

    pub fn from_exif(code: u8) -> Option<Self> {
        (1..=8).contains(&code).then_some(Self(code))
    }
    pub fn code(self) -> u8 {
        self.0
    }
    /// 5–8 swap width and height.
    pub fn swaps_axes(self) -> bool {
        self.0 >= 5
    }
    pub fn upright_size(self, stored_w: u32, stored_h: u32) -> (u32, u32) {
        if self.swaps_axes() {
            (stored_h, stored_w)
        } else {
            (stored_w, stored_h)
        }
    }

    /// Stored frame → upright frame, for an image stored as `w × h`.
    pub fn to_upright(self, w: u32, h: u32) -> Affine {
        let (w, h) = (f64::from(w), f64::from(h));
        Affine(match self.0 {
            1 => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            2 => [-1.0, 0.0, w, 0.0, 1.0, 0.0],
            3 => [-1.0, 0.0, w, 0.0, -1.0, h],
            4 => [1.0, 0.0, 0.0, 0.0, -1.0, h],
            5 => [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            6 => [0.0, -1.0, h, 1.0, 0.0, 0.0],
            7 => [0.0, -1.0, h, -1.0, 0.0, w],
            _ => [0.0, 1.0, 0.0, -1.0, 0.0, w],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn close(a: Point, b: Point, tol: f32) -> bool {
        a.dist(b) <= tol
    }

    #[test]
    fn iou_basics() {
        let a = Rect::new(0.0, 0.0, 10.0, 10.0);
        assert_eq!(a.iou(&a), 1.0);
        assert_eq!(a.iou(&Rect::new(20.0, 0.0, 5.0, 5.0)), 0.0);
        let half = Rect::new(5.0, 0.0, 10.0, 10.0);
        assert!((a.iou(&half) - 50.0 / 150.0).abs() < 1e-6);
        assert_eq!(Rect::default().iou(&Rect::default()), 0.0);
    }

    #[test]
    fn letterbox_wide_and_tall() {
        let lb = Letterbox::fit(4000, 2000, 640, 640);
        assert!((lb.scale - 0.16).abs() < 1e-12);
        assert_eq!(lb.pad_x, 0.0);
        assert!((lb.pad_y - 160.0).abs() < 1e-9);
        // Image corners land on the content edges of the model input.
        let m = lb.to_model();
        assert!(close(
            m.apply(Point::new(0.0, 0.0)),
            Point::new(0.0, 160.0),
            1e-4
        ));
        assert!(close(
            m.apply(Point::new(4000.0, 2000.0)),
            Point::new(640.0, 480.0),
            1e-4
        ));
        let tall = Letterbox::fit(1000, 3000, 320, 320);
        assert!(tall.pad_x > 0.0 && tall.pad_y.abs() < 1e-9);
    }

    #[test]
    fn aligned_crop_puts_center_mid_and_rotates() {
        let c = Point::new(500.0, 300.0);
        let t = Affine::aligned_crop(c, std::f64::consts::FRAC_PI_2, 200.0, 256);
        assert!(close(t.apply(c), Point::new(128.0, 128.0), 1e-3));
        // 100 px right of centre in the image, rotated by -90°, scaled 256/200.
        let p = t.apply(Point::new(600.0, 300.0));
        assert!(close(p, Point::new(128.0, 128.0 - 128.0), 1e-3), "{p:?}");
    }

    /// Each orientation's point map agrees with how `image` rotates pixels:
    /// the centre of a marked stored pixel lands on the centre of the marked
    /// upright pixel.
    #[test]
    fn orientation_matches_image_crate() {
        use image::{DynamicImage, GenericImageView, Rgba, RgbaImage, metadata::Orientation as O};
        let (w, h) = (7u32, 4u32);
        let codes = [
            O::NoTransforms,
            O::FlipHorizontal,
            O::Rotate180,
            O::FlipVertical,
            O::Rotate90FlipH,
            O::Rotate90,
            O::Rotate270FlipH,
            O::Rotate270,
        ];
        for (o, io) in Orientation::ALL.into_iter().zip(codes) {
            for (sx, sy) in [(0, 0), (6, 0), (2, 3), (5, 1)] {
                let mut stored = RgbaImage::new(w, h);
                stored.put_pixel(sx, sy, Rgba([255, 0, 0, 255]));
                let mut img = DynamicImage::ImageRgba8(stored);
                img.apply_orientation(io);
                assert_eq!((img.width(), img.height()), o.upright_size(w, h));
                let (ux, uy) = img
                    .pixels()
                    .find(|(_, _, p)| p.0[0] == 255)
                    .map(|(x, y, _)| (x, y))
                    .unwrap();
                let got = o
                    .to_upright(w, h)
                    .apply(Point::new(sx as f32 + 0.5, sy as f32 + 0.5));
                let want = Point::new(ux as f32 + 0.5, uy as f32 + 0.5);
                assert!(
                    close(got, want, 1e-5),
                    "orientation {}: {got:?} vs {want:?}",
                    o.code()
                );
            }
        }
    }

    fn affine() -> impl Strategy<Value = Affine> {
        (
            0.1f64..10.0,
            -3.2f64..3.2,
            -5000.0f64..5000.0,
            -5000.0f64..5000.0,
        )
            .prop_map(|(s, a, tx, ty)| {
                Affine::similarity(Point::default(), a, s)
                    .then(&Affine::scale_translate(1.0, 1.0, tx, ty))
            })
    }

    proptest! {
        #[test]
        fn inverse_round_trips(t in affine(), x in -8000.0f32..8000.0, y in -8000.0f32..8000.0) {
            let p = Point::new(x, y);
            let back = t.inverse().unwrap().apply(t.apply(p));
            prop_assert!(close(back, p, 0.01), "{p:?} -> {back:?}");
        }

        /// Upright → model → upright through every orientation and a letterbox:
        /// within 0.5 px on a 50 MP image (#38).
        #[test]
        fn orientation_letterbox_round_trip(
            code in 1u8..=8, x in 0.0f32..1.0, y in 0.0f32..1.0, side in 64u32..1024,
        ) {
            let (w, h) = (8660u32, 5774u32);
            let o = Orientation::from_exif(code).unwrap();
            let to_up = o.to_upright(w, h);
            let (uw, uh) = o.upright_size(w, h);
            let lb = Letterbox::fit(uw, uh, side, side);
            let p = Point::new(x * w as f32, y * h as f32);
            let chain = to_up.then(&lb.to_model());
            let back = chain.then(&lb.to_image()).then(&to_up.inverse().unwrap());
            prop_assert!(close(back.apply(p), p, 0.5));
        }
    }
}
