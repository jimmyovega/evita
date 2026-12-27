//! The Masks panel (#91) and the adjustments of the selected target.
//!
//! "Whole image" holds the global adjustments; each layer below it has a mask
//! and adjustments of its own. The list shows the top layer first, as in
//! Photoshop and Lightroom: it is applied last and wins where masks overlap
//! (#138), so the list is the layer stack read from the top. Selecting a row shows its adjustments and makes
//! the brush paint on that layer (painting with "Whole image" selected adds a
//! layer). Every action is one undo step.

use crate::edits::{EXPOSURE, Edits, LINE_WIDTH, SKIN, Target, WRINKLES};
use evita_core::edge::{self, Edge};
use evita_core::{AiMasks, AiSource, Combine, EVERYWHERE, LayerId, MaskSource, MaskSpec};

/// What a panel did this frame.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Outcome {
    /// The edits or the overlay changed: render again.
    pub changed: bool,
    /// Record an undo step now.
    pub commit: Option<&'static str>,
    /// Record an undo step once the pointer is released (colour picker).
    pub commit_on_release: Option<&'static str>,
}

impl Outcome {
    fn merge(&mut self, o: Outcome) {
        self.changed |= o.changed;
        self.commit = self.commit.or(o.commit);
        self.commit_on_release = self.commit_on_release.or(o.commit_on_release);
    }

    fn step(&mut self, label: &'static str) {
        self.changed = true;
        self.commit = Some(label);
    }
}

/// Why an AI source shows greyed out until scene analysis provides it.
pub fn ai_missing_reason(s: AiSource) -> &'static str {
    match s {
        AiSource::Subject | AiSource::Background => {
            "Not computed yet: subject and background come from the matte in scene analysis (see Analysis below). Until then this source is empty."
        }
        _ => {
            "Not computed yet, or no face found: skin and face-part masks come from face parsing in scene analysis (see Analysis below). Until then this source is empty."
        }
    }
}

/// What an AI source covers (#133, #152).
pub fn ai_source_help(s: AiSource) -> &'static str {
    match s {
        AiSource::Subject => "The people in the photo, from the matte",
        AiSource::Background => "Everything but the people, from the matte",
        AiSource::Skin => {
            "Skin only, never eyes, brows or lips: face, nose, ears and neck for now; body skin comes with human parsing (#108)"
        }
        AiSource::Brows => "The eyebrows",
        AiSource::Eyes => "The eyes: whites, irises and the lid line, not the skin around them",
        AiSource::Lips => "The lips",
        AiSource::Mouth => "Inside the mouth: teeth and tongue",
        AiSource::Hair => {
            "Hair within the crop around each face (twice the face box). Whole-person hair comes with human parsing (#108)"
        }
    }
}

/// The "+ source" buttons for `sources`; returns the one clicked.
fn source_buttons(
    ui: &mut egui::Ui,
    mask: &MaskSpec,
    ai: &dyn AiMasks,
    sources: &[AiSource],
) -> Option<AiSource> {
    let mut clicked = None;
    for &a in sources {
        // One of each source per mask (#140): the row already there
        // changes how it combines.
        let present = mask.has_ai(a);
        let r = ui.add_enabled(!present, egui::Button::new(format!("+ {}", a.label())));
        let r = if present {
            r.on_disabled_hover_text("Already in this mask")
        } else if ai.has(a) {
            r.on_hover_text(ai_source_help(a))
        } else {
            r.on_hover_text(ai_missing_reason(a))
        };
        if r.clicked() {
            clicked = Some(a);
        }
    }
    clicked
}

/// Layer list, layer actions and the selected layer's mask.
pub fn masks_panel(ui: &mut egui::Ui, e: &mut Edits, show_mask: &mut bool) -> Outcome {
    let mut out = Outcome::default();
    ui.heading("Masks");
    let sel = e.selected();
    if ui
        .selectable_label(sel == Target::Global, "Whole image")
        .clicked()
    {
        e.select(Target::Global);
        out.changed = true;
    }
    let rows: Vec<(LayerId, String, bool, [u8; 3])> = e
        .stack()
        .layers
        .iter()
        .map(|l| (l.id, l.name.clone(), l.visible, l.color))
        .collect();
    egui::ScrollArea::vertical()
        .id_salt("layers")
        .max_height(150.0)
        .show(ui, |ui| {
            // Top of the list = last in render order.
            for (id, name, visible, color) in rows.iter().rev() {
                ui.horizontal(|ui| {
                    let mut vis = *visible;
                    if ui
                        .add(egui::Checkbox::without_text(&mut vis))
                        .on_hover_text("Turn this mask on or off (its adjustments and its tint)")
                        .changed()
                    {
                        e.set_visible(*id, vis);
                        out.step(if vis { "Show mask" } else { "Hide mask" });
                    }
                    let (r, _) =
                        ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().rect_filled(
                        r,
                        2.0,
                        egui::Color32::from_rgb(color[0], color[1], color[2]),
                    );
                    let text = if *visible {
                        egui::RichText::new(name)
                    } else {
                        egui::RichText::new(name).weak()
                    };
                    if ui
                        .selectable_label(sel == Target::Layer(*id), text)
                        .clicked()
                    {
                        e.select(Target::Layer(*id));
                        out.changed = true;
                    }
                });
            }
        });
    let sel_layer = e.selected_layer().map(|l| l.id);
    ui.horizontal_wrapped(|ui| {
        if ui.button("Add mask").clicked() {
            e.add_layer();
            out.step("Add mask");
        }
        let on = sel_layer.is_some();
        let pos = sel_layer.and_then(|id| e.stack().layer_index(id));
        let n = e.stack().layers.len();
        if ui.add_enabled(on, egui::Button::new("Duplicate")).clicked()
            && let Some(id) = sel_layer
        {
            e.duplicate_layer(id);
            out.step("Duplicate mask");
        }
        if ui
            .add_enabled(pos.is_some_and(|i| i + 1 < n), egui::Button::new("Up"))
            .on_hover_text("Move this mask up: applied later, on top where masks overlap")
            .clicked()
            && let Some(id) = sel_layer
        {
            e.move_layer(id, 1);
            out.step("Move mask");
        }
        if ui
            .add_enabled(pos.is_some_and(|i| i > 0), egui::Button::new("Down"))
            .on_hover_text("Move this mask down: applied earlier, under the masks above it")
            .clicked()
            && let Some(id) = sel_layer
        {
            e.move_layer(id, -1);
            out.step("Move mask");
        }
        if ui.add_enabled(on, egui::Button::new("Delete")).clicked()
            && let Some(id) = sel_layer
        {
            e.delete_layer(id);
            out.step("Delete mask");
        }
    });
    if ui
        .checkbox(show_mask, "Show mask (M)")
        .on_hover_text("Tint the checked masks in their colours; the selected one is stronger")
        .changed()
    {
        out.changed = true;
    }
    out
}

/// The selected layer's name, colour and mask sources.
pub fn mask_sources(ui: &mut egui::Ui, e: &mut Edits, ai: &dyn AiMasks) -> Outcome {
    let mut out = Outcome::default();
    let Some(layer) = e.selected_layer().cloned() else {
        return out;
    };
    let id = layer.id;
    ui.heading("Mask");
    ui.horizontal(|ui| {
        ui.label("Name");
        let mut name = layer.name.clone();
        let r = ui.add(egui::TextEdit::singleline(&mut name).desired_width(150.0));
        if r.changed() {
            e.rename_layer(id, &name);
            out.changed = true;
        }
        if r.lost_focus() {
            out.commit = Some("Rename mask");
        }
        let mut c = layer.color;
        if ui
            .color_edit_button_srgb(&mut c)
            .on_hover_text("Overlay colour")
            .changed()
        {
            e.set_color(id, c);
            out.changed = true;
            out.commit_on_release = Some("Mask colour");
        }
    });
    if Edits::is_blemish_layer(&layer) {
        return out; // Its spots aren't limited by a mask.
    }
    let mut remove = None;
    for (i, item) in layer.mask.sources.iter().enumerate() {
        ui.horizontal(|ui| {
            let mut combine = item.combine;
            if i > 0 {
                egui::ComboBox::from_id_salt(("combine", id.0, i))
                    .width(80.0)
                    .selected_text(combine.label())
                    .show_ui(ui, |ui| {
                        for c in [Combine::Add, Combine::Subtract, Combine::Intersect] {
                            ui.selectable_value(&mut combine, c, c.label());
                        }
                    });
                if combine != item.combine
                    && let Some(m) = e.mask_mut(id)
                {
                    m.sources[i].combine = combine;
                    out.step("Mask sources");
                }
            }
            match &item.source {
                MaskSource::Brush(m) => {
                    let n = m.strokes.len();
                    ui.label(format!(
                        "Brush, {n} stroke{}",
                        if n == 1 { "" } else { "s" }
                    ));
                }
                MaskSource::Ai(a) if ai.has(*a) => {
                    ui.label(a.label());
                }
                MaskSource::Ai(a) => {
                    ui.label(egui::RichText::new(format!("{} (no mask yet)", a.label())).weak())
                        .on_hover_text(ai_missing_reason(*a));
                }
            }
            if ui
                .small_button("x")
                .on_hover_text("Remove this source")
                .clicked()
            {
                remove = Some(i);
            }
        });
        if let MaskSource::Ai(a) = item.source {
            out.merge(edge_controls(ui, e, id, i, a, item.edge));
        }
    }
    if let Some(i) = remove
        && let Some(m) = e.mask_mut(id)
    {
        m.sources.remove(i);
        out.step("Mask sources");
    }
    let mut add = None;
    ui.horizontal_wrapped(|ui| {
        add = source_buttons(
            ui,
            &layer.mask,
            ai,
            &[AiSource::Subject, AiSource::Background, AiSource::Skin],
        );
        if layer.mask.brush_index().is_none() && ui.button("+ Brush").clicked() {
            e.ensure_brush(id);
            out.step("Mask sources");
        }
    });
    // Face parts (#152): regions of the same face parsing as Skin.
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Face parts").weak());
        add = add.or(source_buttons(ui, &layer.mask, ai, &AiSource::FACE_PARTS));
    });
    if let Some(a) = add {
        e.add_ai_source(id, a, Combine::Add);
        out.step("Mask sources");
    }
    let mut invert = layer.mask.invert;
    if ui.checkbox(&mut invert, "Invert").changed()
        && let Some(m) = e.mask_mut(id)
    {
        m.invert = invert;
        out.step("Invert mask");
    }
    out
}

/// Exposure and skin smoothing for the selected target.
pub fn adjustments(ui: &mut egui::Ui, e: &mut Edits, ai: &dyn AiMasks) -> Outcome {
    let mut out = Outcome::default();
    let t = e.selected();
    let title = match e.selected_layer() {
        Some(l) => format!("Adjustments: {}", l.name),
        None => "Adjustments: Whole image".to_owned(),
    };
    ui.label(egui::RichText::new(title).strong());
    if e.selected_layer().is_some_and(Edits::is_blemish_layer) {
        let note = "This layer holds blemish spots only. They are listed under the Blemish button.";
        ui.label(egui::RichText::new(note).weak());
        return out;
    }

    ui.heading("Light");
    let mut ev = e.param(t, EXPOSURE, "ev");
    let r = ui.add(
        egui::Slider::new(&mut ev, -3.0..=3.0)
            .text("Exposure")
            .suffix(" EV"),
    );
    if r.changed() {
        e.set_param(t, EXPOSURE, "ev", ev);
        out.changed = true;
    }
    if r.drag_stopped() || (r.changed() && !r.dragged()) {
        out.commit = Some("Exposure");
    }
    if r.double_clicked() {
        e.set_param(t, EXPOSURE, "ev", 0.0);
        out.step("Exposure");
    }

    ui.add_space(8.0);
    ui.heading("Skin smoothing");
    let mut on = e.enabled(t, SKIN);
    if ui.checkbox(&mut on, "On").changed() {
        e.set_enabled(t, SKIN, on);
        out.step("Skin on/off");
    }
    for (name, label, range, step) in [
        ("amount", "Amount", 0.0..=1.0, 0.01),
        ("size", "Blemish size", 2.0..=200.0, 1.0),
        ("texture", "Keep texture", 0.0..=1.0, 0.01),
    ] {
        let mut v = e.param(t, SKIN, name);
        let mut s = egui::Slider::new(&mut v, range).text(label).step_by(step);
        if name == "size" {
            s = s.logarithmic(true).suffix(" px");
        }
        let r = ui.add(s);
        if r.changed() {
            e.set_param(t, SKIN, name, v);
            out.changed = true;
        }
        if r.drag_stopped() || (r.changed() && !r.dragged()) {
            out.commit = Some(label);
        }
    }
    if t == Target::Global {
        out.merge(skin_target(ui, e, ai));
    }
    out
}

/// The settings of a wrinkle layer (#11), shown under the wrinkle brush's
/// button.
pub fn wrinkle_settings(ui: &mut egui::Ui, e: &mut Edits, t: Target) -> Outcome {
    let mut out = Outcome::default();
    let mut on = e.enabled(t, WRINKLES);
    if ui.checkbox(&mut on, "Soften wrinkles").changed() {
        e.set_enabled(t, WRINKLES, on);
        out.step("Wrinkles on/off");
    }
    for (name, label, tip) in [
        (
            "amount",
            "Strength",
            "How much of each line's darkness to take away; 0 changes nothing",
        ),
        (
            "width",
            "Line width",
            "The widest line to soften. Lower it if wider shading changes too; raise it if a deep line barely softens",
        ),
    ] {
        let mut v = e.param(t, WRINKLES, name);
        let s = if name == "width" {
            egui::Slider::new(&mut v, LINE_WIDTH)
                .logarithmic(true)
                .step_by(1.0)
                .suffix(" px")
        } else {
            egui::Slider::new(&mut v, 0.0..=1.0).step_by(0.01)
        };
        let r = ui.add(s.text(label)).on_hover_text(tip);
        if r.changed() {
            e.set_param(t, WRINKLES, name, v);
            out.changed = true;
        }
        if r.drag_stopped() || (r.changed() && !r.dragged()) {
            out.commit = Some(label);
        }
    }
    out
}

/// Where whole-image skin smoothing applies (#139): detected skin, or the
/// whole photo when asked for.
fn skin_target(ui: &mut egui::Ui, e: &mut Edits, ai: &dyn AiMasks) -> Outcome {
    let mut out = Outcome::default();
    let t = Target::Global;
    let mut everywhere = e.param(t, SKIN, EVERYWHERE) >= 0.5;
    if ui
        .checkbox(&mut everywhere, "Everywhere")
        .on_hover_text(
            "Smooth the whole photo, not only detected skin. Walls, clothes and hair lose their shape too",
        )
        .changed()
    {
        // Choosing where doesn't switch smoothing on.
        let was_on = e.enabled(t, SKIN);
        e.set_param(t, SKIN, EVERYWHERE, if everywhere { 1.0 } else { 0.0 });
        e.set_enabled(t, SKIN, was_on);
        out.step("Skin smoothing target");
    }
    let note = if everywhere {
        "Applies to the whole photo."
    } else if ai.has(AiSource::Skin) {
        "Applies to detected skin. To change where, add a mask or paint with the brush (B)."
    } else {
        "No skin detected: smoothing would apply everywhere, so it changes nothing until you tick Everywhere or add a mask."
    };
    ui.label(egui::RichText::new(note).weak());
    out
}

/// Edge controls of one AI source in a mask (#131): they work on the cached
/// analysis, so moving them never re-runs a model.
fn edge_controls(
    ui: &mut egui::Ui,
    e: &mut Edits,
    id: LayerId,
    i: usize,
    source: AiSource,
    edge: Edge,
) -> Outcome {
    let mut out = Outcome::default();
    let title = if edge.is_default() {
        "Edge"
    } else {
        "Edge (adjusted)"
    };
    egui::CollapsingHeader::new(title)
        .id_salt(("edge", id.0, i))
        .show(ui, |ui| {
            let mut ed = edge;
            let mut changed = false;
            let mut released = false;
            for (v, label, range, tip) in [
                (
                    &mut ed.grow,
                    "Grow / shrink",
                    -edge::MAX_GROW..=edge::MAX_GROW,
                    "Move the edge out (right) or in (left), as a share of the photo's long side",
                ),
                (
                    &mut ed.feather,
                    "Feather",
                    0.0..=edge::MAX_FEATHER,
                    "Soften the edge",
                ),
                (
                    &mut ed.threshold,
                    "Threshold",
                    0.0..=edge::MAX_THRESHOLD,
                    "Drop faint, uncertain parts of the mask",
                ),
            ] {
                let mut pct = *v * 100.0;
                let (lo, hi) = (*range.start() * 100.0, *range.end() * 100.0);
                let r = ui
                    .add(egui::Slider::new(&mut pct, lo..=hi).text(label).suffix(" %"))
                    .on_hover_text(tip);
                if r.changed() {
                    *v = pct / 100.0;
                    changed = true;
                }
                released |= r.drag_stopped() || (r.changed() && !r.dragged());
                if r.double_clicked() {
                    *v = 0.0;
                    changed = true;
                    released = true;
                }
            }
            if matches!(source, AiSource::Subject | AiSource::Background) {
                let r = ui.checkbox(&mut ed.people_only, "People only").on_hover_text(
                    "Keep only the parts of the matte with a detected face or body in them: drops reflections and look-alikes",
                );
                if r.changed() {
                    changed = true;
                    released = true;
                }
            }
            if changed && let Some(m) = e.mask_mut(id) {
                m.sources[i].edge = ed;
                out.changed = true;
            }
            if released {
                out.commit = Some("Mask edge");
            }
            if !edge.is_default() && ui.small_button("Reset").clicked()
                && let Some(m) = e.mask_mut(id)
            {
                m.sources[i].edge = Edge::default();
                out.step("Mask edge");
            }
        });
    out
}

/// Both panels for the side bar, in order.
pub fn side(ui: &mut egui::Ui, e: &mut Edits, ai: &dyn AiMasks, show_mask: &mut bool) -> Outcome {
    let mut out = masks_panel(ui, e, show_mask);
    ui.add_space(8.0);
    out.merge(adjustments(ui, e, ai));
    if e.selected_layer().is_some() {
        ui.add_space(8.0);
        if e.selected_layer().is_some_and(Edits::is_wrinkle_layer) {
            // Its mask is the strokes minus the face parts, rarely changed:
            // folded, so the brush tools below stay in reach.
            let r =
                egui::CollapsingHeader::new("Mask details").show(ui, |ui| mask_sources(ui, e, ai));
            if let Some(o) = r.body_returned {
                out.merge(o);
            }
        } else {
            out.merge(mask_sources(ui, e, ai));
        }
    }
    out
}
