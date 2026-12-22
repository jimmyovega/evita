//! The heal tool (#151): spots on the canvas and their list in the panel.
//!
//! With the Heal tool (J), a click heals a spot the size of the brush: Evita
//! picks a nearby source on skin and matches it to the colour around the spot.
//! In Clone mode a click copies from the point set with Alt-click. Dragging a
//! spot moves it; the list deletes spots. Every action is one undo step.
//!
//! "Remove blemishes" finds spots on skin once per photo (`evita_effects::
//! blemish`) and adds the ones its size slider and mole toggle choose as heal
//! spots marked auto; moving the slider replaces them.

use crate::edits::Edits;
use crate::preview::Preview;
use crate::view::View;
use egui::{Color32, Painter, Pos2, Rect, Stroke as UiStroke, pos2};
use evita_core::spot::MAX_SPOT_RADIUS;
use evita_core::{AiSource, AutoBlemishes, ImageF32, Spot, SpotMode};
use evita_effects::{blemish, heal};
use evita_vision::Scene;
use std::sync::Arc;

/// Most spots automatic removal places on one photo.
pub const MAX_AUTO: usize = 300;

/// Detected blemish candidates for one photo's analysis.
pub struct Detected {
    /// The photo's index and the analysis they came from.
    key: (usize, usize),
    pub candidates: Vec<blemish::Candidate>,
}

/// The candidates for photo `index` with `scene`, detected on first use.
pub fn detected<'a>(
    cache: &'a mut Option<Detected>,
    index: usize,
    scene: &Arc<Scene>,
    full: &ImageF32,
) -> &'a Detected {
    let key = (index, Arc::as_ptr(scene) as usize);
    if cache.as_ref().is_none_or(|d| d.key != key) {
        let masks = scene.masks();
        let t = std::time::Instant::now();
        let candidates = blemish::detect(full, &|f| masks.blemish_area(f));
        let ms = t.elapsed().as_secs_f64() * 1e3;
        log::info!(
            "blemishes: {} candidates ({} moles) in {ms:.0} ms",
            candidates.len(),
            candidates.iter().filter(|c| c.mole).count()
        );
        *cache = Some(Detected { key, candidates });
    }
    cache.as_ref().expect("just set")
}

/// Heal spots for the candidates `b` chooses, with sources picked on the
/// preview, clear of `keep` (the user's own spots) and of each other.
pub fn auto_spots(
    candidates: &[blemish::Candidate],
    b: AutoBlemishes,
    preview: &Preview,
    keep: &[Spot],
) -> Vec<Spot> {
    let frame = preview.frame();
    let ai = preview.ai();
    let skin = ai
        .has(AiSource::Skin)
        .then(|| ai.raster(AiSource::Skin, frame))
        .flatten();
    let mut placed: Vec<Spot> = keep.iter().filter(|s| !s.auto).copied().collect();
    let first = placed.len();
    for c in blemish::select(candidates, b.size, b.moles).take(MAX_AUTO) {
        let radius = c.radius.clamp(1e-4, MAX_SPOT_RADIUS);
        let offset = heal::pick_source(
            preview.proxy(),
            frame,
            c.at,
            radius,
            &placed,
            skin.as_deref(),
        );
        placed.push(Spot {
            at: c.at,
            radius,
            offset: offset.map(|v| v.clamp(-1.0, 1.0)),
            mode: SpotMode::Heal,
            auto: true,
        });
    }
    placed.split_off(first)
}

/// What the heal tool does on the next click, and where Clone copies from.
#[derive(Debug, Clone, Default)]
pub struct HealTool {
    pub mode: SpotMode,
    /// Long-edge units.
    pub clone_source: Option<[f32; 2]>,
    /// The spot being dragged.
    pub moving: Option<usize>,
    /// A hint for the panel (e.g. no clone source yet).
    pub note: Option<&'static str>,
}

/// The spot under `at` (long-edge units), topmost first.
pub fn hit(spots: &[Spot], at: [f32; 2]) -> Option<usize> {
    spots
        .iter()
        .rposition(|s| (s.at[0] - at[0]).hypot(s.at[1] - at[1]) <= s.radius)
}

/// A new spot at `at` with brush radius `radius` (long-edge units), or
/// `None` (with a note) when Clone has no source yet.
pub fn new_spot(
    tool: &mut HealTool,
    preview: &Preview,
    spots: &[Spot],
    at: [f32; 2],
    radius: f32,
) -> Option<Spot> {
    let radius = radius.clamp(1e-4, MAX_SPOT_RADIUS);
    let offset = match tool.mode {
        SpotMode::Clone => {
            let Some(src) = tool.clone_source else {
                tool.note = Some("Alt-click where Clone should copy from first.");
                return None;
            };
            [src[0] - at[0], src[1] - at[1]]
        }
        SpotMode::Heal => {
            let frame = preview.frame();
            let ai = preview.ai();
            let skin = ai
                .has(AiSource::Skin)
                .then(|| ai.raster(AiSource::Skin, frame))
                .flatten();
            heal::pick_source(preview.proxy(), frame, at, radius, spots, skin.as_deref())
        }
    };
    tool.note = None;
    Some(Spot {
        at,
        radius,
        offset: offset.map(|v| v.clamp(-1.0, 1.0)),
        mode: tool.mode,
        auto: false,
    })
}

/// Draw the spots (and the clone source) over the photo while the heal tool
/// is on. The spot under the pointer shows where it copies from.
pub fn draw(
    painter: &Painter,
    view: &View,
    canvas: Rect,
    long: f32,
    spots: &[Spot],
    tool: &HealTool,
    hover: Option<[f32; 2]>,
) {
    let to_screen = |p: [f32; 2]| view.image_to_screen(canvas, pos2(p[0] * long, p[1] * long));
    let ring = |c: Pos2, r: f32, col: Color32, w: f32| {
        painter.circle_stroke(c, r, UiStroke::new(w + 1.0, Color32::from_black_alpha(160)));
        painter.circle_stroke(c, r, UiStroke::new(w, col));
    };
    let hovered = hover.and_then(|h| hit(spots, h));
    for (i, s) in spots.iter().enumerate() {
        let r = s.radius * long * view.zoom;
        let c = to_screen(s.at);
        let on = hovered == Some(i) || tool.moving == Some(i);
        let col = match (on, s.auto) {
            (true, _) => Color32::WHITE,
            (false, false) => Color32::from_white_alpha(150),
            (false, true) => Color32::from_white_alpha(70),
        };
        ring(c, r, col, 1.0);
        if on {
            let src = to_screen(s.source());
            painter.line_segment([c, src], UiStroke::new(1.0, Color32::from_white_alpha(120)));
            ring(src, r, Color32::from_rgb(120, 200, 255), 1.0);
        }
    }
    if tool.mode == SpotMode::Clone
        && let Some(src) = tool.clone_source
    {
        let c = to_screen(src);
        let d = 6.0;
        for (a, b) in [
            (pos2(c.x - d, c.y), pos2(c.x + d, c.y)),
            (pos2(c.x, c.y - d), pos2(c.x, c.y + d)),
        ] {
            painter.line_segment([a, b], UiStroke::new(3.0, Color32::from_black_alpha(160)));
            painter.line_segment([a, b], UiStroke::new(1.5, Color32::from_rgb(120, 200, 255)));
        }
    }
}

/// What the Spots section changed.
#[derive(Default)]
pub struct PanelOut {
    /// An undo step to record now.
    pub commit: Option<&'static str>,
    /// One to record once the pointer is released (the size slider).
    pub commit_on_release: Option<&'static str>,
    /// New blemish settings: the caller places the auto spots.
    pub blemishes: Option<Option<AutoBlemishes>>,
}

/// The Spots section of the side panel. `skin`: the photo has a face
/// analysis to find blemishes on.
pub fn panel(ui: &mut egui::Ui, e: &mut Edits, tool: &mut HealTool, skin: bool) -> PanelOut {
    let mut out = PanelOut::default();
    let mut b = e.blemishes();
    let mut on = b.is_some();
    ui.add_enabled_ui(skin, |ui| {
        if ui
            .checkbox(&mut on, "Remove blemishes (beta)")
            .on_hover_text("Finds small dark or red spots on facial skin and heals them; eyes, brows, lips, nostrils and moles are left alone")
            .on_disabled_hover_text("Needs a face: wait for the analysis to finish")
            .changed()
        {
            b = on.then(AutoBlemishes::default);
            out.blemishes = Some(b);
            out.commit = Some(if on { "Remove blemishes" } else { "Remove blemishes off" });
        }
        if let Some(mut s) = b {
            let r = ui.add(egui::Slider::new(&mut s.size, 0.0..=1.0).text("Blemish size"));
            if r.changed() {
                out.blemishes = Some(Some(s));
                out.commit_on_release = Some("Blemish size");
            }
            if ui
                .checkbox(&mut s.moles, "Remove moles too")
                .on_hover_text("Moles are kept by default: they're part of what a face looks like")
                .changed()
            {
                out.blemishes = Some(Some(s));
                out.commit = Some("Remove moles");
            }
        }
    });
    let commit = &mut out.commit;
    ui.horizontal(|ui| {
        ui.label("Spot mode:");
        ui.selectable_value(&mut tool.mode, SpotMode::Heal, "Heal")
            .on_hover_text("Evita picks a nearby source and matches it to the colour around the spot");
        ui.selectable_value(&mut tool.mode, SpotMode::Clone, "Clone")
            .on_hover_text("Copies from the point you Alt-click, as it is: for hair across skin or edges next to an eye or lip");
    });
    if let Some(n) = tool.note {
        ui.label(egui::RichText::new(n).weak());
    }
    let n = e.spots().len();
    ui.horizontal(|ui| {
        ui.label(format!("Spots: {n}"));
        if n > 0 && ui.small_button("Clear all").clicked() {
            e.clear_spots();
            *commit = Some("Clear spots");
        }
    });
    let mut remove = None;
    egui::ScrollArea::vertical()
        .id_salt("spot-list")
        .max_height(140.0)
        .show(ui, |ui| {
            for (i, s) in e.spots().iter().enumerate() {
                ui.horizontal(|ui| {
                    let kind = if s.auto { "Auto" } else { s.mode.label() };
                    ui.label(format!("{kind} {}", i + 1));
                    if ui
                        .small_button("x")
                        .on_hover_text("Delete this spot")
                        .clicked()
                    {
                        remove = Some(i);
                    }
                });
            }
        });
    if let Some(i) = remove {
        e.remove_spot(i);
        *commit = Some("Delete spot");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_finds_the_topmost_spot_under_the_pointer() {
        let s = |x: f32, r: f32| Spot {
            at: [x, 0.5],
            radius: r,
            offset: [0.0, 0.1],
            mode: SpotMode::Heal,
            auto: false,
        };
        let spots = [s(0.5, 0.05), s(0.52, 0.05), s(0.9, 0.01)];
        assert_eq!(hit(&spots, [0.51, 0.5]), Some(1), "the later one is on top");
        assert_eq!(hit(&spots, [0.46, 0.5]), Some(0));
        assert_eq!(hit(&spots, [0.7, 0.5]), None);
    }
}
