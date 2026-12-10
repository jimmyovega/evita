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

#[cfg(test)]
mod tests {
    use super::*;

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
