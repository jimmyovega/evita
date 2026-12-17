//! Window layout pieces that must stay put while the user edits.

/// Width of the adjustments panel on the right, in points.
pub const ADJUST_PANEL_W: f32 = 300.0;

/// The adjustments panel: fixed width, and a scroll area that fills it.
///
/// M2 exploratory finding: with a content-sized panel, a slider value growing
/// from "2 px" to "200 px" widened the panel, which narrowed the canvas and
/// re-centred the photo, so the preview jumped sideways while dragging.
pub fn adjust_panel(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Panel::right("adjust")
        .resizable(false)
        .exact_size(ADJUST_PANEL_W)
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, add);
        });
}

/// The filmstrip's horizontal scroll area.
pub fn filmstrip_scroll(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::ScrollArea::horizontal()
        .id_salt("filmstrip")
        .show(ui, |ui| {
            ui.horizontal(add);
        });
}

/// Scroll the filmstrip just enough to show `thumb`.
///
/// M2 exploratory finding: with more photos than fit, the arrow keys moved
/// the selection past the edge of the strip and out of sight.
pub fn reveal_thumb(thumb: &egui::Response) {
    thumb.scroll_to_me(None);
}

/// Whether a thumbnail counts as shown: inside the strip's view, give or take
/// half a point.
///
/// M2 Linux gate finding: thumbnails are 115.2 points wide, so the scroll
/// offset is fractional and, for some photo counts, the last thumbnail ends a
/// fraction of a pixel past the view (0.4 pt with 29 photos). An exact
/// containment check called that "lost"; on screen it is fully shown.
pub fn thumb_in_view(clip: egui::Rect, thumb: egui::Rect) -> bool {
    clip.expand(0.5).contains_rect(thumb)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lay out a strip of `n` thumbnails, revealing `selected` if `follow`,
    /// and return whether the selected thumbnail is fully inside the view.
    fn strip_shows(ctx: &egui::Context, n: usize, selected: usize, follow: bool) -> bool {
        strip_shows_sized(ctx, 800.0, egui::vec2(120.0, 90.0), n, selected, follow)
    }

    fn strip_shows_sized(
        ctx: &egui::Context,
        width: f32,
        thumb: egui::Vec2,
        n: usize,
        selected: usize,
        follow: bool,
    ) -> bool {
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(width, 200.0),
            )),
            ..Default::default()
        };
        let mut visible = false;
        // Scrolling is animated: step the clock so it can finish.
        let t0 = ctx.input(|i| i.time);
        for step in 1..=4 {
            let raw = egui::RawInput {
                time: Some(t0 + f64::from(step)),
                ..raw.clone()
            };
            let mut frame = ctx.run_ui(raw, |ui| {
                filmstrip_scroll(ui, |ui| {
                    for k in 0..n {
                        let (rect, resp) = ui.allocate_exact_size(thumb, egui::Sense::click());
                        if k == selected {
                            if follow {
                                reveal_thumb(&resp);
                            }
                            visible = thumb_in_view(ui.clip_rect(), rect);
                        }
                    }
                });
            });
            frame.textures_delta.clear();
        }
        visible
    }

    #[test]
    fn filmstrip_follows_the_selected_photo() {
        let ctx = egui::Context::default();
        // Step through 60 photos like the arrow keys do, then back again.
        for k in (0..60).chain((0..60).rev()) {
            assert!(strip_shows(&ctx, 60, k, true), "photo {k} is out of view");
        }
    }

    /// M2 Linux gate regression: the app's fractional thumbnail size (115.2 pt)
    /// left the last of 29 photos a fraction of a point past the view.
    #[test]
    fn filmstrip_shows_the_last_photo_with_fractional_thumbnails() {
        let thumb = egui::vec2(115.2, 131.2);
        for n in 20..=40 {
            let ctx = egui::Context::default();
            assert!(
                strip_shows_sized(&ctx, 1400.0, thumb, n, n - 1, true),
                "last of {n} photos is out of view"
            );
        }
    }

    #[test]
    fn sub_pixel_overhang_counts_as_shown_but_a_pixel_does_not() {
        let clip = egui::Rect::from_min_max(egui::pos2(8.0, 0.0), egui::pos2(1392.0, 100.0));
        let at =
            |x1: f32| egui::Rect::from_min_max(egui::pos2(x1 - 115.2, 0.0), egui::pos2(x1, 90.0));
        assert!(thumb_in_view(clip, at(1392.4)));
        assert!(!thumb_in_view(clip, at(1393.0)));
    }

    /// Documents the bug: without revealing, a far photo stays out of view.
    #[test]
    fn filmstrip_without_reveal_leaves_far_photos_hidden() {
        let ctx = egui::Context::default();
        assert!(!strip_shows(&ctx, 60, 45, false));
    }

    /// Lay out one frame with `value` in a slider-like row and return the
    /// rect left over for the canvas.
    fn canvas_rect(ctx: &egui::Context, value: &str, panel: fn(&mut egui::Ui, &str)) -> egui::Rect {
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
            ..Default::default()
        };
        let mut out = egui::Rect::NOTHING;
        // Two passes per value: panels settle their size from the previous frame.
        for _ in 0..3 {
            let mut frame = ctx.run_ui(raw.clone(), |ui| {
                panel(ui, value);
                egui::CentralPanel::default().show(ui, |ui| out = ui.max_rect());
            });
            // No renderer here: drop the font-atlas uploads.
            frame.textures_delta.clear();
        }
        out
    }

    fn row(ui: &mut egui::Ui, value: &str) {
        ui.heading("Skin smoothing");
        ui.horizontal(|ui| {
            let mut v = 0.5f32;
            ui.add(egui::Slider::new(&mut v, 0.0..=1.0).show_value(false));
            ui.label(value);
            ui.label("Blemish size");
        });
    }

    #[test]
    fn canvas_keeps_its_place_when_slider_text_grows() {
        let fixed = |ui: &mut egui::Ui, value: &str| adjust_panel(ui, |ui| row(ui, value));
        let ctx = egui::Context::default();
        let short = canvas_rect(&ctx, "2 px", fixed);
        // Real values (Blemish size 2–200, brush up to 2000 px) plus a longer one.
        for value in ["200 px", "2000 px", "-0.50 EV", "123456789 px"] {
            let other = canvas_rect(&ctx, value, fixed);
            assert_eq!(
                short, other,
                "canvas moved for {value}: {short:?} vs {other:?}"
            );
        }
        let back = canvas_rect(&ctx, "2 px", fixed);
        assert_eq!(short, back);
        // The canvas ends where the fixed-width panel starts (less its margin).
        let edge = 1400.0 - ADJUST_PANEL_W;
        assert!(
            short.right() <= edge && short.right() > edge - 16.0,
            "{short:?}"
        );
    }

    /// M2 exploratory finding: "→" and "←" rendered as empty boxes because
    /// egui's built-in fonts lack them. Every non-ASCII character in the UI
    /// source (outside comments) must be in those fonts.
    #[test]
    fn ui_text_uses_only_characters_the_fonts_have() {
        let sources = [
            ("app.rs", include_str!("app.rs")),
            ("export.rs", include_str!("export.rs")),
            ("masks.rs", include_str!("masks.rs")),
            ("photo.rs", include_str!("photo.rs")),
            ("preview.rs", include_str!("preview.rs")),
            ("privacy.rs", include_str!("privacy.rs")),
            ("view.rs", include_str!("view.rs")),
            ("main.rs", include_str!("main.rs")),
        ];
        let ctx = egui::Context::default();
        // One frame loads the default fonts.
        let mut frame = ctx.run_ui(egui::RawInput::default(), |ui| {
            ui.label("x");
        });
        frame.textures_delta.clear();
        let mut missing = Vec::new();
        for (file, src) in sources {
            for (n, line) in src.lines().enumerate() {
                let code = line.trim_start();
                if code.starts_with("//") {
                    continue;
                }
                for c in code.chars().filter(|c| !c.is_ascii()) {
                    for font in [
                        egui::FontId::proportional(14.0),
                        egui::FontId::monospace(14.0),
                    ] {
                        if !ctx.fonts_mut(|f| f.has_glyph(&font, c)) {
                            missing.push(format!("{file}:{}: {c:?} ({:?})", n + 1, font.family));
                        }
                    }
                }
            }
        }
        assert!(
            missing.is_empty(),
            "characters the fonts can't draw:\n{}",
            missing.join("\n")
        );
    }

    /// Documents the bug the fixed panel avoids (the M2 layout).
    #[test]
    fn content_sized_panel_moves_the_canvas() {
        let old = |ui: &mut egui::Ui, value: &str| {
            egui::Panel::right("old")
                .default_size(300.0)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| row(ui, value));
                });
        };
        let ctx = egui::Context::default();
        let short = canvas_rect(&ctx, "2 px", old);
        let long = canvas_rect(&ctx, "2000 px · a longer label", old);
        assert_ne!(short, long, "expected the old layout to shift");
    }
}
