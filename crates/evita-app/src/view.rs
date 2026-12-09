//! Canvas zoom and pan. All image coordinates are full-size pixels of the
//! upright image, whatever resolution is on screen.

use egui::{Pos2, Rect, Vec2, pos2, vec2};

pub const MIN_ZOOM: f32 = 0.01;
pub const MAX_ZOOM: f32 = 32.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// Screen points per image pixel.
    pub zoom: f32,
    /// Image point shown at the canvas centre.
    pub center: Pos2,
    /// Keep fitting the image to the canvas (until the user zooms or pans).
    pub fit: bool,
}

impl Default for View {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            center: Pos2::ZERO,
            fit: true,
        }
    }
}

impl View {
    /// Zoom that shows the whole `image` inside `canvas` with a small margin.
    pub fn fit_zoom(canvas: Rect, image: Vec2) -> f32 {
        let avail = canvas.size() - vec2(16.0, 16.0);
        (avail.x / image.x)
            .min(avail.y / image.y)
            .clamp(MIN_ZOOM, MAX_ZOOM)
    }

    pub fn fit_to(&mut self, canvas: Rect, image: Vec2) {
        self.zoom = Self::fit_zoom(canvas, image);
        self.center = (image / 2.0).to_pos2();
        self.fit = true;
    }

    pub fn image_to_screen(&self, canvas: Rect, p: Pos2) -> Pos2 {
        canvas.center() + (p - self.center) * self.zoom
    }

    pub fn screen_to_image(&self, canvas: Rect, s: Pos2) -> Pos2 {
        self.center + (s - canvas.center()) / self.zoom
    }

    /// Screen rectangle covered by the image.
    pub fn image_rect(&self, canvas: Rect, image: Vec2) -> Rect {
        Rect::from_min_max(
            self.image_to_screen(canvas, Pos2::ZERO),
            self.image_to_screen(canvas, image.to_pos2()),
        )
    }

    /// Image rectangle visible on the canvas, clamped to the image.
    pub fn visible(&self, canvas: Rect, image: Vec2) -> Rect {
        let r = Rect::from_min_max(
            self.screen_to_image(canvas, canvas.min),
            self.screen_to_image(canvas, canvas.max),
        );
        r.intersect(Rect::from_min_size(Pos2::ZERO, image))
    }

    /// Multiply the zoom by `factor`, keeping the image point under `anchor`
    /// (a screen position) where it is.
    pub fn zoom_at(&mut self, canvas: Rect, anchor: Pos2, factor: f32) {
        let before = self.screen_to_image(canvas, anchor);
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        let after = self.screen_to_image(canvas, anchor);
        self.center += before - after;
        self.fit = false;
    }

    /// Move the image by a screen-space drag.
    pub fn pan(&mut self, delta: Vec2) {
        self.center -= delta / self.zoom;
        self.fit = false;
    }

    /// Keep at least part of the image on screen.
    pub fn clamp_center(&mut self, image: Vec2) {
        self.center = pos2(
            self.center.x.clamp(0.0, image.x),
            self.center.y.clamp(0.0, image.y),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas() -> Rect {
        Rect::from_min_size(pos2(100.0, 50.0), vec2(800.0, 600.0))
    }

    #[test]
    fn fit_shows_the_whole_image_centred() {
        let mut v = View::default();
        let img = vec2(6000.0, 4000.0);
        v.fit_to(canvas(), img);
        let r = v.image_rect(canvas(), img);
        assert!(canvas().contains_rect(r), "{r:?}");
        assert!((r.center() - canvas().center()).length() < 0.01);
    }

    #[test]
    fn screen_and_image_round_trip() {
        let v = View {
            zoom: 0.37,
            center: pos2(1234.0, 567.0),
            fit: false,
        };
        let p = pos2(321.5, 99.25);
        let back = v.screen_to_image(canvas(), v.image_to_screen(canvas(), p));
        assert!((back - p).length() < 1e-3);
    }

    #[test]
    fn zoom_keeps_the_point_under_the_cursor() {
        let mut v = View {
            zoom: 0.5,
            center: pos2(1000.0, 800.0),
            fit: true,
        };
        let cursor = pos2(250.0, 400.0);
        let under = v.screen_to_image(canvas(), cursor);
        v.zoom_at(canvas(), cursor, 3.0);
        assert!((v.zoom - 1.5).abs() < 1e-6);
        assert!((v.screen_to_image(canvas(), cursor) - under).length() < 1e-3);
        assert!(!v.fit);
        v.zoom_at(canvas(), cursor, 1e9);
        assert_eq!(v.zoom, MAX_ZOOM);
    }

    #[test]
    fn pan_moves_with_the_pointer() {
        let mut v = View {
            zoom: 2.0,
            center: pos2(500.0, 500.0),
            fit: false,
        };
        let p = pos2(510.0, 490.0);
        let s = v.image_to_screen(canvas(), p);
        v.pan(vec2(40.0, -10.0));
        let s2 = v.image_to_screen(canvas(), p);
        assert!((s2 - s - vec2(40.0, -10.0)).length() < 1e-3);
    }

    #[test]
    fn visible_region_is_clamped_to_the_image() {
        let v = View {
            zoom: 1.0,
            center: pos2(100.0, 100.0),
            fit: false,
        };
        let r = v.visible(canvas(), vec2(3000.0, 2000.0));
        assert_eq!(r.min, Pos2::ZERO);
        assert_eq!(r.max, pos2(500.0, 400.0));
    }
}
