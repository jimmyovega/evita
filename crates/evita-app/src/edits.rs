//! One photo's edits as the panels see them: whole-image ops and local layers
//! (#91), with undo history and the selected target.
//!
//! Slider drags and brush strokes change the *live* edits every frame (so the
//! preview follows), and only [`Edits::commit`] records an undo step, so one
//! drag, one stroke or one layer action is one step in History.

use evita_core::{
    AiSource, Combine, EditGraph, EditOp, EditStack, Layer, LayerId, MaskItem, MaskSource,
    MaskSpec, Spot, Stroke, spot::MAX_SPOTS,
};

/// Effects the panels show, in render order within a target.
pub const EXPOSURE: &str = "exposure";
pub const SKIN: &str = "skin.smooth";
pub use evita_effects::WRINKLES;
const ORDER: [&str; 3] = [EXPOSURE, WRINKLES, SKIN];

/// The smallest and largest line width the wrinkle brush sets, in px.
pub const LINE_WIDTH: std::ops::RangeInclusive<f32> = 2.0..=100.0;

/// What the adjustments panel and the brush act on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Target {
    /// The whole-image adjustments.
    #[default]
    Global,
    Layer(LayerId),
}

#[derive(Debug, Clone, Default)]
pub struct Edits {
    graph: EditGraph,
    live: EditStack,
    /// What each undo step did, for the History panel (parallel to the graph's
    /// undo stack).
    labels: Vec<String>,
    redo_labels: Vec<String>,
    /// The selected target (a view setting, not part of history).
    selected: Target,
    /// Restored from disk (#137): History shows where it starts.
    restored: bool,
}

impl Edits {
    /// Edits to render now (live, including an uncommitted drag or stroke).
    pub fn stack(&self) -> &EditStack {
        &self.live
    }

    /// Edits as of the last undo step (what is saved to disk, #137).
    pub fn committed(&self) -> &EditStack {
        self.graph.stack()
    }

    /// Edits restored from disk (#137): they are the starting point, so undo
    /// can't go back past them.
    pub fn restored(stack: EditStack) -> Self {
        Self {
            graph: EditGraph::from_stack(stack.clone()),
            live: stack,
            restored: true,
            ..Self::default()
        }
    }

    /// Whether these edits were restored from disk.
    pub fn was_restored(&self) -> bool {
        self.restored
    }

    pub fn selected(&self) -> Target {
        self.selected
    }

    /// Select a target; a layer that doesn't exist selects the whole image.
    pub fn select(&mut self, t: Target) {
        self.selected = match t {
            Target::Layer(id) if self.live.layer(id).is_none() => Target::Global,
            t => t,
        };
    }

    /// The selected layer, if a layer is selected.
    pub fn selected_layer(&self) -> Option<&Layer> {
        match self.selected {
            Target::Layer(id) => self.live.layer(id),
            Target::Global => None,
        }
    }

    pub fn layer(&self, id: LayerId) -> Option<&Layer> {
        self.live.layer(id)
    }

    fn ops(&self, t: Target) -> Option<&Vec<EditOp>> {
        match t {
            Target::Global => Some(&self.live.ops),
            Target::Layer(id) => self.live.layer(id).map(|l| &l.ops),
        }
    }

    fn ops_mut(&mut self, t: Target) -> Option<&mut Vec<EditOp>> {
        match t {
            Target::Global => Some(&mut self.live.ops),
            Target::Layer(id) => self.live.layer_mut(id).map(|l| &mut l.ops),
        }
    }

    pub fn op(&self, t: Target, effect: &str) -> Option<&EditOp> {
        self.ops(t)?.iter().find(|o| o.effect.0 == effect)
    }

    /// Index of `effect` in the target's ops, adding it with defaults if it
    /// isn't there yet (in panel order). `None` if the layer is gone.
    fn op_index(&mut self, t: Target, effect: &str) -> Option<usize> {
        let ops = self.ops_mut(t)?;
        if let Some(i) = ops.iter().position(|o| o.effect.0 == effect) {
            return Some(i);
        }
        let rank = |e: &str| ORDER.iter().position(|o| *o == e).unwrap_or(ORDER.len());
        let at = ops
            .iter()
            .position(|o| rank(&o.effect.0) > rank(effect))
            .unwrap_or(ops.len());
        ops.insert(at, EditOp::new(effect));
        Some(at)
    }

    /// Current value of a parameter (the effect's default if unset).
    pub fn param(&self, t: Target, effect: &str, name: &str) -> f32 {
        self.op(t, effect)
            .and_then(|o| o.params.get(name).copied())
            .or_else(|| {
                evita_effects::spec(effect)?
                    .params
                    .iter()
                    .find(|p| p.name == name)
                    .map(|p| p.default)
            })
            .unwrap_or(0.0)
    }

    /// Change a parameter live (no undo step until [`Self::commit`]).
    pub fn set_param(&mut self, t: Target, effect: &str, name: &str, value: f32) {
        if let Some(i) = self.op_index(t, effect) {
            self.ops_mut(t).expect("op_index found it")[i]
                .params
                .insert(name.to_owned(), value);
        }
    }

    /// Whether the effect applies: it's in the target's ops and switched on.
    /// (Untouched effects show their defaults but apply nothing.)
    pub fn enabled(&self, t: Target, effect: &str) -> bool {
        self.op(t, effect).is_some_and(|o| o.enabled)
    }

    pub fn set_enabled(&mut self, t: Target, effect: &str, on: bool) {
        if let Some(i) = self.op_index(t, effect) {
            self.ops_mut(t).expect("op_index found it")[i].enabled = on;
        }
    }

    // ---- layers (all live; commit to record) ---------------------------

    /// Add an empty layer (one empty brush source) after the others, so at
    /// the top of the Masks list, and select it.
    pub fn add_layer(&mut self) -> LayerId {
        let id = self.live.next_id();
        self.live
            .layers
            .push(Layer::new(id, format!("Mask {}", id.0)));
        self.selected = Target::Layer(id);
        id
    }

    /// Copy a layer (mask and adjustments) right after it and select the copy.
    pub fn duplicate_layer(&mut self, id: LayerId) -> Option<LayerId> {
        let i = self.live.layer_index(id)?;
        let spots = self.live.layers[i].spots.as_ref().map_or(0, Vec::len);
        if self.spot_count() + spots > MAX_SPOTS {
            return None;
        }
        let new = self.live.next_id();
        let mut copy = self.live.layers[i].clone();
        copy.id = new;
        copy.name = format!("{} copy", copy.name);
        self.live.layers.insert(i + 1, copy);
        self.selected = Target::Layer(new);
        Some(new)
    }

    /// Delete a layer; the selection moves to its neighbour (or the whole
    /// image).
    pub fn delete_layer(&mut self, id: LayerId) {
        let Some(i) = self.live.layer_index(id) else {
            return;
        };
        self.live.layers.remove(i);
        if self.selected == Target::Layer(id) {
            let n = self.live.layers.len();
            self.selected = if n == 0 {
                Target::Global
            } else {
                Target::Layer(self.live.layers[i.min(n - 1)].id)
            };
        }
    }

    pub fn rename_layer(&mut self, id: LayerId, name: &str) {
        if let Some(l) = self.live.layer_mut(id) {
            // Same cap as the project file (bytes), cut at a char boundary.
            let mut n = name.to_owned();
            while n.len() > evita_core::project::MAX_STRING {
                n.pop();
            }
            l.name = n;
        }
    }

    pub fn set_visible(&mut self, id: LayerId, on: bool) {
        if let Some(l) = self.live.layer_mut(id) {
            l.visible = on;
        }
    }

    pub fn set_color(&mut self, id: LayerId, color: [u8; 3]) {
        if let Some(l) = self.live.layer_mut(id) {
            l.color = color;
        }
    }

    /// Move a layer by `delta` places in render order: `+1` is later, which
    /// the Masks list shows as up (the top of the list is applied last).
    pub fn move_layer(&mut self, id: LayerId, delta: isize) {
        let Some(i) = self.live.layer_index(id) else {
            return;
        };
        let j = i as isize + delta;
        if (0..self.live.layers.len() as isize).contains(&j) {
            self.live.layers.swap(i, j as usize);
        }
    }

    /// A layer's mask, to edit sources live.
    pub fn mask_mut(&mut self, id: LayerId) -> Option<&mut MaskSpec> {
        self.live.layer_mut(id).map(|l| &mut l.mask)
    }

    // ---- blemish layers (#151) ------------------------------------------

    /// Whether a layer holds healed and cloned spots.
    pub fn is_blemish_layer(l: &Layer) -> bool {
        l.spots.is_some()
    }

    /// The layer the next spot goes to, if there is one: the selected one if
    /// it is a blemish layer, else the top one.
    pub fn find_blemish_layer(&self) -> Option<LayerId> {
        self.selected_layer()
            .filter(|l| Self::is_blemish_layer(l))
            .or_else(|| {
                let mut top_first = self.live.layers.iter().rev();
                top_first.find(|l| Self::is_blemish_layer(l))
            })
            .map(|l| l.id)
    }

    /// Add an empty blemish layer (live) and select it.
    pub fn add_blemish_layer(&mut self) -> LayerId {
        let layers = self.live.layers.iter();
        let name = match layers.filter(|l| Self::is_blemish_layer(l)).count() {
            0 => "Blemishes".to_owned(),
            n => format!("Blemishes {}", n + 1),
        };
        let id = self.add_layer();
        let l = self.live.layer_mut(id).expect("just added");
        l.name = name;
        l.mask = MaskSpec::default();
        l.spots = Some(Vec::new());
        id
    }

    /// The spots of the layer the blemish tool works on.
    pub fn spots(&self) -> &[Spot] {
        self.find_blemish_layer()
            .and_then(|id| self.live.layer(id)?.spots.as_deref())
            .unwrap_or(&[])
    }

    fn spots_mut(&mut self) -> Option<&mut Vec<Spot>> {
        let id = self.find_blemish_layer()?;
        self.live.layer_mut(id)?.spots.as_mut()
    }

    fn spot_count(&self) -> usize {
        let spots = self.live.layers.iter().filter_map(|l| l.spots.as_ref());
        spots.map(Vec::len).sum()
    }

    /// Add a spot to its layer, which is made if there is none, switched on
    /// and selected (live; the caller commits). `false` at the limit.
    pub fn add_spot(&mut self, s: Spot) -> bool {
        if self.spot_count() >= MAX_SPOTS {
            return false;
        }
        let id = match self.find_blemish_layer() {
            Some(id) => id,
            None => self.add_blemish_layer(),
        };
        self.selected = Target::Layer(id);
        // A spot on a layer that is off would be invisible.
        self.set_visible(id, true);
        self.spots_mut().expect("just made sure").push(s);
        true
    }

    /// Remove spot `i` of the layer the tool works on (live).
    pub fn remove_spot(&mut self, i: usize) {
        if let Some(s) = self.spots_mut().filter(|s| i < s.len()) {
            s.remove(i);
        }
    }

    /// Remove every spot of that layer (live).
    pub fn clear_spots(&mut self) {
        if let Some(s) = self.spots_mut() {
            s.clear();
        }
    }

    /// Move spot `i`'s centre to `at` (long-edge units, clamped to the
    /// photo), keeping its source offset (live).
    pub fn move_spot(&mut self, i: usize, at: [f32; 2], max: [f32; 2]) {
        if let Some(s) = self.spots_mut().and_then(|s| s.get_mut(i)) {
            s.at = [at[0].clamp(0.0, max[0]), at[1].clamp(0.0, max[1])];
            // The source stays on the photo too.
            s.offset = [
                s.offset[0].clamp(-s.at[0], max[0] - s.at[0]),
                s.offset[1].clamp(-s.at[1], max[1] - s.at[1]),
            ];
        }
    }

    /// Add an AI source (by reference) to a layer's mask.
    pub fn add_ai_source(&mut self, id: LayerId, source: AiSource, combine: Combine) {
        if let Some(m) = self.mask_mut(id)
            && m.sources.len() < evita_core::layer::MAX_MASK_SOURCES
        {
            // Below the brush, so painting and erasing act on it (#83).
            m.add_ai(source, combine);
        }
    }

    /// The layer the brush paints into: the selected one, or a new layer if
    /// the whole image or a blemish layer, which has no mask, is selected
    /// (live; the caller commits with the stroke).
    pub fn brush_layer(&mut self) -> LayerId {
        match self.selected {
            Target::Layer(id)
                if self
                    .live
                    .layer(id)
                    .is_some_and(|l| !Self::is_blemish_layer(l)) =>
            {
                id
            }
            _ => self.add_layer(),
        }
    }

    /// Whether a layer belongs to the wrinkle brush (#11).
    pub fn is_wrinkle_layer(l: &Layer) -> bool {
        l.ops.iter().any(|o| o.effect.0 == WRINKLES)
    }

    /// The layer the next wrinkle stroke goes to, if there is one: the
    /// selected one if it is a wrinkle layer, else the top one.
    pub fn find_wrinkle_layer(&self) -> Option<LayerId> {
        self.selected_layer()
            .filter(|l| Self::is_wrinkle_layer(l))
            .or_else(|| {
                let mut top_first = self.live.layers.iter().rev();
                top_first.find(|l| Self::is_wrinkle_layer(l))
            })
            .map(|l| l.id)
    }

    /// The layer the wrinkle brush paints into (#11), selected: the selected
    /// one if it is a wrinkle layer, else the top one there is, else a new one
    /// for a brush `brush_px` wide (live; the caller commits with the stroke).
    pub fn wrinkle_layer(&mut self, brush_px: f32) -> LayerId {
        match self.find_wrinkle_layer() {
            Some(id) => {
                self.selected = Target::Layer(id);
                id
            }
            None => self.add_wrinkle_layer(brush_px),
        }
    }

    /// Add a wrinkle layer (live) and select it. Its line width starts at a
    /// quarter of the brush, and eyes, brows, lips, mouth and hair are taken
    /// out of whatever is painted (empty until the face analysis is done).
    pub fn add_wrinkle_layer(&mut self, brush_px: f32) -> LayerId {
        let n = self
            .live
            .layers
            .iter()
            .filter(|l| Self::is_wrinkle_layer(l));
        let name = match n.count() {
            0 => "Wrinkles".to_owned(),
            n => format!("Wrinkles {}", n + 1),
        };
        let id = self.add_layer();
        let l = self.live.layer_mut(id).expect("just added");
        l.name = name;
        // After the brush, so they are taken out of the strokes.
        l.mask.sources.extend(
            AiSource::FACE_PARTS.map(|a| MaskItem::new(Combine::Subtract, MaskSource::Ai(a))),
        );
        let width = (brush_px / 4.0).round();
        let width = width.clamp(*LINE_WIDTH.start(), *LINE_WIDTH.end());
        self.set_param(Target::Layer(id), WRINKLES, "width", width);
        id
    }

    /// Make sure the layer has a brush source for strokes (live).
    pub fn ensure_brush(&mut self, id: LayerId) {
        if let Some(m) = self.mask_mut(id) {
            m.brush_mut();
        }
    }

    /// Append a finished stroke to the layer's brush source (live).
    pub fn add_stroke(&mut self, id: LayerId, stroke: Stroke) {
        if let Some(m) = self.mask_mut(id) {
            m.brush_mut().strokes.push(stroke);
        }
    }

    // ---- history -------------------------------------------------------

    /// Record the live edits as one undo step labelled `label` (no-op if
    /// nothing changed since the last commit).
    pub fn commit(&mut self, label: &str) {
        if &self.live == self.graph.stack() {
            return;
        }
        let live = self.live.clone();
        self.graph.change(|s| *s = live);
        self.labels.push(label.to_owned());
        self.redo_labels.clear();
    }

    /// Drop uncommitted live changes.
    pub fn revert(&mut self) {
        self.live = self.graph.stack().clone();
        self.select(self.selected);
    }

    pub fn can_undo(&self) -> bool {
        self.graph.can_undo()
    }

    pub fn can_redo(&self) -> bool {
        self.graph.can_redo()
    }

    pub fn undo(&mut self) -> bool {
        self.revert();
        let ok = self.graph.undo();
        if ok {
            if let Some(l) = self.labels.pop() {
                self.redo_labels.push(l);
            }
            self.revert();
        }
        ok
    }

    pub fn redo(&mut self) -> bool {
        self.revert();
        let ok = self.graph.redo();
        if ok {
            if let Some(l) = self.redo_labels.pop() {
                self.labels.push(l);
            }
            self.revert();
        }
        ok
    }

    /// Undo steps, oldest first.
    pub fn history(&self) -> &[String] {
        &self.labels
    }

    /// Redo steps, next first.
    pub fn redo_history(&self) -> impl Iterator<Item = &String> {
        self.redo_labels.iter().rev()
    }

    /// Whether the photo has any committed edits.
    pub fn is_edited(&self) -> bool {
        !self.graph.stack().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Target::Global;

    fn stroke() -> Stroke {
        Stroke {
            erase: false,
            radius: 0.02,
            hardness: 0.5,
            opacity: 1.0,
            points: vec![[0.5, 0.5]],
        }
    }

    /// #151: each spot action is one undo step.
    #[test]
    fn spots_are_undoable_steps() {
        use evita_core::{Spot, SpotMode};
        let s = |x| Spot {
            at: [x, 0.3],
            radius: 0.01,
            offset: [0.05, 0.0],
            mode: SpotMode::Heal,
        };
        let mut e = Edits::default();
        assert!(e.add_spot(s(0.2)));
        e.commit("Heal spot");
        assert!(e.add_spot(s(0.4)));
        e.commit("Heal spot");
        e.move_spot(0, [0.9, 2.0], [1.0, 0.66]);
        e.commit("Move spot");
        assert_eq!(e.spots()[0].at, [0.9, 0.66], "clamped to the photo");
        assert!(
            e.spots()[0].at[0] + e.spots()[0].offset[0] <= 1.0,
            "source too"
        );
        e.remove_spot(1);
        e.commit("Delete spot");
        assert_eq!(e.spots().len(), 1);
        assert!(e.undo() && e.undo());
        assert_eq!(e.spots().len(), 2);
        assert_eq!(e.spots()[0].at, [0.2, 0.3]);
        assert!(e.redo());
        assert_eq!(e.spots()[0].at, [0.9, 0.66]);
        assert_eq!(e.committed().visible_spots(), e.spots());
    }

    #[test]
    fn a_slider_drag_is_one_undo_step() {
        let mut e = Edits::default();
        for v in [0.1, 0.2, 0.3, 0.45] {
            e.set_param(Global, EXPOSURE, "ev", v);
        }
        assert_eq!(e.param(Global, EXPOSURE, "ev"), 0.45);
        assert!(!e.can_undo(), "nothing committed during the drag");
        e.commit("Exposure");
        assert_eq!(e.history(), ["Exposure"]);
        assert!(e.undo());
        assert!(e.stack().is_empty());
        assert_eq!(e.param(Global, EXPOSURE, "ev"), 0.0, "default");
        assert!(e.redo());
        assert_eq!(e.param(Global, EXPOSURE, "ev"), 0.45);
    }

    #[test]
    fn ops_keep_render_order_whatever_is_touched_first() {
        let mut e = Edits::default();
        let l = Target::Layer(e.add_layer());
        for t in [Global, l] {
            e.set_param(t, SKIN, "amount", 0.5);
            e.set_param(t, EXPOSURE, "ev", 1.0);
        }
        let ids: Vec<_> = e.stack().ops.iter().map(|o| o.effect.0.as_str()).collect();
        assert_eq!(ids, [EXPOSURE, SKIN]);
        assert_eq!(e.stack().layers[0].ops.len(), 2);
        // Every op the panels create renders.
        evita_effects::validate(e.stack()).unwrap();
    }

    #[test]
    fn each_layer_has_its_own_adjustments() {
        let mut e = Edits::default();
        let a = e.add_layer();
        let b = e.add_layer();
        assert_eq!(e.selected(), Target::Layer(b), "a new layer is selected");
        e.set_param(Target::Layer(a), EXPOSURE, "ev", 1.0);
        e.set_param(Target::Layer(b), EXPOSURE, "ev", -1.0);
        e.set_param(Global, EXPOSURE, "ev", 0.2);
        assert_eq!(e.param(Target::Layer(a), EXPOSURE, "ev"), 1.0);
        assert_eq!(e.param(Target::Layer(b), EXPOSURE, "ev"), -1.0);
        assert_eq!(e.param(Global, EXPOSURE, "ev"), 0.2);
        assert_eq!(e.layer(a).unwrap().name, "Mask 1");
    }

    #[test]
    fn brushing_on_the_whole_image_adds_a_layer_in_the_same_step() {
        let mut e = Edits::default();
        let id = e.brush_layer();
        e.add_stroke(id, stroke());
        e.commit("Brush");
        assert_eq!(e.history(), ["Brush"]);
        assert_eq!(e.stack().layers.len(), 1);
        assert_eq!(e.selected(), Target::Layer(id));
        assert_eq!(e.layer(id).unwrap().mask.brush().unwrap().strokes.len(), 1);
        // With a layer selected, strokes go to it.
        assert_eq!(e.brush_layer(), id);
        e.undo();
        assert!(e.stack().layers.is_empty());
        assert_eq!(e.selected(), Global, "selection falls back when undone");
    }

    #[test]
    fn every_layer_operation_undoes_and_redoes() {
        let mut e = Edits::default();
        let a = e.add_layer();
        e.set_param(Target::Layer(a), EXPOSURE, "ev", 1.0);
        e.commit("Add mask");
        let b = e.duplicate_layer(a).unwrap();
        e.commit("Duplicate mask");
        e.rename_layer(b, "Sky");
        e.commit("Rename mask");
        e.set_visible(a, false);
        e.commit("Hide mask");
        e.move_layer(b, -1);
        e.commit("Move mask");
        e.set_color(a, [1, 2, 3]);
        e.commit("Mask colour");
        e.add_ai_source(a, AiSource::Subject, Combine::Subtract);
        e.mask_mut(a).unwrap().invert = true;
        e.commit("Mask sources");
        e.delete_layer(b);
        e.commit("Delete mask");
        let end = e.stack().clone();
        assert_eq!(end.layers.len(), 1);
        let n = e.history().len();
        assert_eq!(n, 8);
        let mut seen = vec![end.clone()];
        for _ in 0..n {
            assert!(e.undo());
            seen.push(e.stack().clone());
        }
        assert!(e.stack().is_empty());
        // Every step was a distinct state.
        for (i, s) in seen.iter().enumerate() {
            assert!(!seen[..i].contains(s), "step {i} repeats an earlier state");
        }
        for _ in 0..n {
            assert!(e.redo());
        }
        assert_eq!(e.stack(), &end);
        // Undoing the delete brings the copy back, named and in place.
        e.undo();
        let names: Vec<_> = e.stack().layers.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(names, ["Sky", "Mask 1"]);
        assert_eq!(e.stack().layers[0].id, b);
    }

    #[test]
    fn an_ai_source_is_added_once() {
        let mut e = Edits::default();
        let a = e.add_layer();
        e.commit("Add mask");
        e.add_ai_source(a, AiSource::Background, Combine::Add);
        e.commit("Mask sources");
        e.add_ai_source(a, AiSource::Background, Combine::Add);
        e.commit("Mask sources");
        let m = &e.layer(a).unwrap().mask;
        let n = m
            .sources
            .iter()
            .filter(|s| s.source == evita_core::MaskSource::Ai(AiSource::Background))
            .count();
        assert_eq!(n, 1);
        assert_eq!(e.history().len(), 2, "the second click is no step");
        assert!(m.brush().is_some(), "brush as before");
        e.undo();
        assert!(!e.layer(a).unwrap().mask.has_ai(AiSource::Background));
        e.redo();
        assert!(e.layer(a).unwrap().mask.has_ai(AiSource::Background));
    }

    #[test]
    fn delete_moves_the_selection_to_a_neighbour() {
        let mut e = Edits::default();
        let a = e.add_layer();
        let b = e.add_layer();
        e.select(Target::Layer(a));
        e.delete_layer(a);
        assert_eq!(e.selected(), Target::Layer(b));
        e.delete_layer(b);
        assert_eq!(e.selected(), Global);
        e.select(Target::Layer(a));
        assert_eq!(e.selected(), Global, "a missing layer can't be selected");
    }

    #[test]
    fn untouched_effects_show_as_off() {
        let mut e = Edits::default();
        let l = Target::Layer(e.add_layer());
        assert!(!e.enabled(l, SKIN), "nothing applied yet");
        e.set_param(l, SKIN, "amount", 0.4);
        assert!(e.enabled(l, SKIN));
        e.set_enabled(l, SKIN, false);
        assert!(!e.enabled(l, SKIN));
    }

    #[test]
    fn unchanged_commit_adds_no_step_and_new_change_clears_redo() {
        let mut e = Edits::default();
        e.set_param(Global, EXPOSURE, "ev", 1.0);
        e.commit("a");
        e.commit("b");
        assert_eq!(e.history().len(), 1);
        e.undo();
        assert_eq!(e.redo_history().count(), 1);
        e.set_param(Global, EXPOSURE, "ev", -1.0);
        e.commit("c");
        assert!(!e.can_redo());
        assert_eq!(e.history(), ["c"]);
    }

    #[test]
    fn undo_discards_an_uncommitted_drag() {
        let mut e = Edits::default();
        e.set_param(Global, EXPOSURE, "ev", 1.0);
        e.commit("a");
        e.set_param(Global, EXPOSURE, "ev", 3.0);
        e.undo();
        assert!(e.stack().is_empty());
        e.redo();
        assert_eq!(e.param(Global, EXPOSURE, "ev"), 1.0);
    }

    /// #151: spots go to a layer of their own, made with the first one in the
    /// same undo step; another blemish layer keeps its own; the mask brush
    /// never paints on one.
    #[test]
    fn spots_live_on_their_own_layers() {
        let s = |x: f32| Spot {
            at: [x, 0.3],
            radius: 0.01,
            offset: [0.03, 0.0],
            mode: evita_core::SpotMode::Heal,
        };
        let mut e = Edits::default();
        let mask = e.add_layer();
        e.commit("Add mask");
        assert!(e.add_spot(s(0.2)));
        e.commit("Heal spot");
        assert_eq!(e.history(), ["Add mask", "Heal spot"]);
        let first = e.find_blemish_layer().unwrap();
        assert_ne!(first, mask);
        assert_eq!(e.selected(), Target::Layer(first));
        assert_eq!(e.layer(first).unwrap().name, "Blemishes");
        // From another selection, back to the same layer; switched on again.
        e.select(Target::Layer(mask));
        e.set_visible(first, false);
        assert!(e.stack().visible_spots().is_empty());
        assert!(e.add_spot(s(0.4)));
        assert_eq!(e.find_blemish_layer(), Some(first));
        assert_eq!(e.stack().visible_spots().len(), 2);
        let second = e.add_blemish_layer();
        assert_eq!(e.layer(second).unwrap().name, "Blemishes 2");
        assert!(e.spots().is_empty());
        assert!(e.add_spot(s(0.6)));
        assert_eq!((e.spots().len(), e.stack().visible_spots().len()), (1, 3));
        // Neither brush paints on it.
        assert!(![first, second].contains(&e.brush_layer()));
        e.select(Target::Layer(second));
        assert!(![first, second].contains(&e.wrinkle_layer(60.0)));
        e.delete_layer(second);
        assert_eq!(e.stack().visible_spots().len(), 2);
        evita_effects::validate(e.stack()).unwrap();
    }

    /// #11: the wrinkle brush finds its layer again, never paints on another
    /// kind, and a stroke with the layer it adds is one undo step.
    #[test]
    fn the_wrinkle_brush_paints_on_its_own_layer() {
        let mut e = Edits::default();
        let mask = e.add_layer();
        e.commit("Add mask");
        let id = e.wrinkle_layer(120.0);
        assert_ne!(id, mask, "not on the selected ordinary mask");
        e.add_stroke(id, stroke());
        e.commit("Wrinkle brush");
        assert_eq!(e.history(), ["Add mask", "Wrinkle brush"]);
        assert_eq!(e.selected(), Target::Layer(id));
        assert_eq!(e.param(Target::Layer(id), WRINKLES, "width"), 30.0);
        assert!(e.enabled(Target::Layer(id), WRINKLES));
        // The strokes come first, then the parts are taken out of them.
        let m = &e.layer(id).unwrap().mask;
        assert_eq!(m.brush_index(), Some(0));
        assert_eq!(m.brush().unwrap().strokes.len(), 1);
        for a in AiSource::FACE_PARTS {
            let s = m.sources.iter().find(|s| s.source == MaskSource::Ai(a));
            assert_eq!(s.unwrap().combine, Combine::Subtract, "{a:?}");
        }
        // Back to it from another selection; the selected one wins over it.
        e.select(Target::Layer(mask));
        assert_eq!(e.wrinkle_layer(500.0), id);
        let second = e.add_wrinkle_layer(4000.0);
        assert_eq!(e.param(Target::Layer(second), WRINKLES, "width"), 100.0);
        assert_eq!(e.layer(second).unwrap().name, "Wrinkles 2");
        e.select(Target::Layer(id));
        assert_eq!(e.wrinkle_layer(120.0), id);
        evita_effects::validate(e.stack()).unwrap();
        e.revert();
        assert!(e.undo());
        assert!(e.layer(id).is_none(), "undo takes the layer back too");
    }
}
