//! Analysis overlays on the canvas (#106): face boxes, landmarks, irises,
//! parsing regions, the matte and the pose skeleton. Debug views of the
//! cached analysis; drawing them runs no model.

use crate::analysis::State;
use crate::view::View;
use egui::{Color32, Painter, Pos2, Rect, Stroke, pos2};
use evita_core::mask::Frame;
use evita_vision::{MIN_PRESENCE, Region, Scene, VISIBLE, matte_mask, region_mask};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Overlays {
    pub faces: bool,
    pub landmarks: bool,
    pub iris: bool,
    pub matte: bool,
    pub pose: bool,
    /// One per [`Region::ALL`].
    pub regions: [bool; Region::ALL.len()],
}

impl Overlays {
    /// The part drawn as a mask texture (what its cache depends on).
    pub fn mask_key(&self) -> (bool, [bool; Region::ALL.len()]) {
        (self.matte, self.regions)
    }

    pub fn any_mask(&self) -> bool {
        self.matte || self.regions.iter().any(|&r| r)
    }
}

/// Display colour of a parsing region.
pub fn region_colour(r: Region) -> Color32 {
    const PALETTE: [[u8; 3]; 14] = [
        [255, 170, 120], // face skin
        [255, 90, 60],   // nose
        [120, 70, 30],   // brows
        [40, 200, 255],  // eyes
        [200, 200, 200], // glasses
        [255, 210, 0],   // ears
        [255, 0, 200],   // earrings
        [160, 0, 60],    // mouth
        [255, 20, 90],   // lips
        [255, 140, 200], // neck
        [0, 255, 160],   // necklace
        [80, 120, 255],  // clothes
        [150, 90, 255],  // hair
        [0, 160, 80],    // hat
    ];
    let i = Region::ALL.iter().position(|&x| x == r).unwrap_or(0);
    let [r, g, b] = PALETTE[i];
    Color32::from_rgb(r, g, b)
}

/// The panel's overlay toggles. Returns true when something changed.
pub fn panel(ui: &mut egui::Ui, o: &mut Overlays, state: &State) -> bool {
    let before = *o;
    ui.heading("Analysis");
    ui.label(state.summary());
    if let State::Done(scene, _) = state {
        for (stage, why) in &scene.failures {
            ui.label(
                egui::RichText::new(format!("{}: {why}", stage.name()))
                    .small()
                    .color(ui.visuals().warn_fg_color),
            );
        }
    }
    let has = |f: fn(&Scene) -> bool| state.scene().is_some_and(|s| f(s));
    ui.add_enabled(
        has(|s| s.faces.is_some()),
        egui::Checkbox::new(&mut o.faces, "Face boxes"),
    );
    ui.add_enabled(
        has(|s| s.landmarks.is_some()),
        egui::Checkbox::new(&mut o.landmarks, "Landmarks"),
    );
    ui.add_enabled(
        has(|s| s.landmarks.is_some()),
        egui::Checkbox::new(&mut o.iris, "Iris"),
    );
    ui.add_enabled(
        has(|s| s.matte.is_some()),
        egui::Checkbox::new(&mut o.matte, "Matte"),
    );
    ui.add_enabled(
        has(|s| s.poses.is_some()),
        egui::Checkbox::new(&mut o.pose, "Pose"),
    );
    let parsed = has(|s| s.parsing.is_some());
    egui::CollapsingHeader::new("Face regions")
        .id_salt("overlay-regions")
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new("From a crop around each face (twice the face box).").weak(),
            );
            ui.add_enabled_ui(parsed, |ui| {
                ui.horizontal(|ui| {
                    if ui.small_button("All").clicked() {
                        o.regions = [true; Region::ALL.len()];
                    }
                    if ui.small_button("None").clicked() {
                        o.regions = [false; Region::ALL.len()];
                    }
                });
                egui::Grid::new("overlay-region-grid")
                    .num_columns(2)
                    .show(ui, |ui| {
                        for (k, r) in Region::ALL.iter().enumerate() {
                            ui.horizontal(|ui| {
                                let (rect, _) = ui.allocate_exact_size(
                                    egui::vec2(10.0, 10.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect_filled(rect, 2.0, region_colour(*r));
                                let c = ui.checkbox(&mut o.regions[k], r.label());
                                if let Some(help) = r.help() {
                                    c.on_hover_text(help);
                                }
                            });
                            if k % 2 == 1 {
                                ui.end_row();
                            }
                        }
                    });
            });
        });
    *o != before
}

/// Matte and region overlays as one RGBA image of `w × h` (the preview
/// size), or None when neither is on or nothing is computed.
pub fn mask_image(scene: &Scene, o: &Overlays, w: u32, h: u32) -> Option<egui::ColorImage> {
    if !o.any_mask() || w == 0 || h == 0 {
        return None;
    }
    let frame = Frame::whole(w, h);
    let mut layers: Vec<(Vec<f32>, Color32, f32)> = Vec::new();
    if o.matte
        && let Some(m) = &scene.matte
    {
        // Tint the background so the subject's edge (hair) reads clearly.
        let mut bg = matte_mask(m, frame);
        for v in &mut bg {
            *v = 1.0 - *v;
        }
        layers.push((bg, Color32::from_rgb(20, 40, 200), 0.6));
    }
    if let Some(p) = &scene.parsing {
        for (k, r) in Region::ALL.iter().enumerate() {
            if o.regions[k] {
                let m = region_mask(p, scene.landmarks.as_ref(), MIN_PRESENCE, &[*r], frame);
                layers.push((m, region_colour(*r), 0.55));
            }
        }
    }
    if layers.is_empty() {
        return None;
    }
    let mut px = vec![Color32::TRANSPARENT; (w * h) as usize];
    for (i, out) in px.iter_mut().enumerate() {
        let (mut r, mut g, mut b, mut a) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (m, c, strength) in &layers {
            let t = m[i].clamp(0.0, 1.0) * strength;
            if t <= 0.0 {
                continue;
            }
            // "Over" compositing, premultiplied.
            r = f32::from(c.r()) * t + r * (1.0 - t);
            g = f32::from(c.g()) * t + g * (1.0 - t);
            b = f32::from(c.b()) * t + b * (1.0 - t);
            a = t + a * (1.0 - t);
        }
        if a > 0.0 {
            *out = Color32::from_rgba_premultiplied(r as u8, g as u8, b as u8, (a * 255.0) as u8);
        }
    }
    Some(egui::ColorImage::new([w as usize, h as usize], px))
}

/// COCO-WholeBody skeleton: body and feet bones.
const BONES: [(usize, usize); 25] = [
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
    (15, 17),
    (15, 18),
    (15, 19),
    (16, 20),
    (16, 21),
    (16, 22),
];

/// Hand bones, relative to the hand's first point (wrist).
const HAND: [(usize, usize); 20] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
];

/// Vector overlays (boxes, points, skeletons) in screen space.
pub fn draw(painter: &Painter, view: &View, canvas: Rect, scene: &Scene, o: &Overlays) {
    let to = |x: f32, y: f32| view.image_to_screen(canvas, pos2(x, y));
    let dot = |p: Pos2, r: f32, c: Color32| {
        painter.circle_filled(p, r, Color32::BLACK);
        painter.circle_filled(p, (r - 1.0).max(0.8), c);
    };
    if o.faces
        && let Some(f) = &scene.faces
    {
        let c = Color32::from_rgb(255, 220, 0);
        for face in &f.faces {
            let r = Rect::from_min_max(
                to(face.rect.x, face.rect.y),
                to(face.rect.x + face.rect.w, face.rect.y + face.rect.h),
            );
            painter.rect_stroke(
                r,
                0.0,
                Stroke::new(3.0, Color32::BLACK),
                egui::StrokeKind::Middle,
            );
            painter.rect_stroke(r, 0.0, Stroke::new(1.5, c), egui::StrokeKind::Middle);
            for k in face.keypoints {
                dot(to(k.x, k.y), 3.5, c);
            }
            painter.text(
                r.left_top() + egui::vec2(2.0, -2.0),
                egui::Align2::LEFT_BOTTOM,
                format!("{:.2}", face.score),
                egui::FontId::proportional(12.0),
                c,
            );
        }
    }
    if let Some(l) = &scene.landmarks {
        for mesh in l.meshes.iter().filter(|m| m.presence >= MIN_PRESENCE) {
            if o.landmarks {
                for p in &mesh.points {
                    painter.circle_filled(to(p[0], p[1]), 1.2, Color32::from_rgb(60, 255, 120));
                }
            }
            if o.iris {
                for iris in &mesh.irises {
                    let c = to(iris.center.x, iris.center.y);
                    let r = iris.radius * view.zoom;
                    painter.circle_stroke(c, r, Stroke::new(3.0, Color32::BLACK));
                    painter.circle_stroke(c, r, Stroke::new(1.5, Color32::from_rgb(0, 230, 255)));
                }
            }
        }
    }
    if o.pose
        && let Some(p) = &scene.poses
    {
        for person in &p.people {
            let pt = |i: usize| {
                let q = person.points.get(i)?;
                (q[2] >= VISIBLE).then(|| to(q[0], q[1]))
            };
            let line = |a: Pos2, b: Pos2, c: Color32, w: f32| {
                painter.line_segment([a, b], Stroke::new(w + 2.0, Color32::BLACK));
                painter.line_segment([a, b], Stroke::new(w, c));
            };
            for (a, b) in BONES {
                if let (Some(a), Some(b)) = (pt(a), pt(b)) {
                    line(a, b, Color32::from_rgb(255, 80, 60), 2.5);
                }
            }
            for base in [91, 112] {
                for (a, b) in HAND {
                    if let (Some(a), Some(b)) = (pt(base + a), pt(base + b)) {
                        line(a, b, Color32::from_rgb(80, 255, 80), 1.5);
                    }
                }
            }
            for i in 0..23 {
                if let Some(q) = pt(i) {
                    dot(q, 3.5, Color32::from_rgb(255, 80, 60));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use evita_vision::{Entry, MaskPlane, Matte};

    fn scene_with_matte() -> Scene {
        Scene {
            matte: Some(Entry {
                meta: Matte {
                    width: 4,
                    height: 2,
                },
                // Left half subject, right half background.
                planes: vec![MaskPlane::new(4, 2, vec![255, 255, 0, 0, 255, 255, 0, 0]).unwrap()],
            }),
            ..Default::default()
        }
    }

    #[test]
    fn matte_overlay_tints_the_background_only() {
        let s = scene_with_matte();
        let o = Overlays {
            matte: true,
            ..Default::default()
        };
        let img = mask_image(&s, &o, 4, 2).unwrap();
        assert_eq!(img.resolution(), [4, 2]);
        assert_eq!(img.pixels()[0].a(), 0, "subject stays clear");
        assert!(img.pixels()[3].a() > 100, "background is tinted");
    }

    #[test]
    fn no_mask_overlay_without_toggles_or_results() {
        let s = scene_with_matte();
        assert!(mask_image(&s, &Overlays::default(), 4, 2).is_none());
        let o = Overlays {
            regions: [true; Region::ALL.len()],
            ..Default::default()
        };
        assert!(mask_image(&s, &o, 4, 2).is_none(), "no parsing computed");
    }

    #[test]
    fn every_region_has_its_own_colour() {
        let mut c: Vec<_> = Region::ALL
            .iter()
            .map(|r| region_colour(*r).to_array())
            .collect();
        c.sort();
        c.dedup();
        assert_eq!(c.len(), Region::ALL.len());
    }

    #[test]
    fn skeleton_indices_are_in_range() {
        assert!(BONES.iter().all(|&(a, b)| a < 23 && b < 23));
        assert!(HAND.iter().all(|&(a, b)| a < 21 && b < 21));
    }
}
