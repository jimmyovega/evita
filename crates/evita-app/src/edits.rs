//! One photo's edits as the panels see them: a fixed list of effects, each
//! present in the edit list once it's used, plus undo history.
//!
//! Slider drags and brush strokes change the *live* ops every frame (so the
//! preview follows), and only [`Edits::commit`] records an undo step, so one
//! drag or one stroke is one step in History.

use evita_core::{EditGraph, EditOp, Mask, Stroke};

/// Effects the M2 panels show, in render order.
pub const EXPOSURE: &str = "exposure";
pub const SKIN: &str = "skin.smooth";
const ORDER: [&str; 2] = [EXPOSURE, SKIN];

#[derive(Debug, Clone, Default)]
pub struct Edits {
    graph: EditGraph,
    live: Vec<EditOp>,
    /// What each undo step did, for the History panel (parallel to the graph's
    /// undo stack).
    labels: Vec<String>,
    redo_labels: Vec<String>,
}

impl Edits {
    /// Ops to render now (live, including an uncommitted drag or stroke).
    pub fn ops(&self) -> &[EditOp] {
        &self.live
    }

    pub fn op(&self, effect: &str) -> Option<&EditOp> {
        self.live.iter().find(|o| o.effect.0 == effect)
    }

    /// Index of `effect`, adding it with defaults (skin starts with an empty
    /// mask: paint where to smooth) if it isn't there yet.
    fn op_index(&mut self, effect: &str) -> usize {
        if let Some(i) = self.live.iter().position(|o| o.effect.0 == effect) {
            return i;
        }
        let mut op = EditOp::new(effect);
        if effect == SKIN {
            op.mask = Some(Mask::default());
        }
        let rank = |e: &str| ORDER.iter().position(|o| *o == e).unwrap_or(ORDER.len());
        let at = self
            .live
            .iter()
            .position(|o| rank(&o.effect.0) > rank(effect))
            .unwrap_or(self.live.len());
        self.live.insert(at, op);
        at
    }

    /// Current value of a parameter (the effect's default if unset).
    pub fn param(&self, effect: &str, name: &str) -> f32 {
        self.op(effect)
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
    pub fn set_param(&mut self, effect: &str, name: &str, value: f32) {
        let i = self.op_index(effect);
        self.live[i].params.insert(name.to_owned(), value);
    }

    pub fn enabled(&self, effect: &str) -> bool {
        self.op(effect).is_none_or(|o| o.enabled)
    }

    pub fn set_enabled(&mut self, effect: &str, on: bool) {
        let i = self.op_index(effect);
        self.live[i].enabled = on;
    }

    /// The effect's mask, if it has one (`None` also when it applies everywhere).
    pub fn mask(&self, effect: &str) -> Option<&Mask> {
        self.op(effect).and_then(|o| o.mask.as_ref())
    }

    /// Whether the effect is limited to its brush mask.
    pub fn masked(&self, effect: &str) -> bool {
        self.op(effect).is_none_or(|o| o.mask.is_some())
    }

    /// Switch between "only where painted" and "whole image". Painted strokes
    /// are dropped when switching to whole image (one undo step restores them).
    pub fn set_masked(&mut self, effect: &str, masked: bool) {
        let i = self.op_index(effect);
        let op = &mut self.live[i];
        match (masked, op.mask.is_some()) {
            (true, false) => op.mask = Some(Mask::default()),
            (false, true) => op.mask = None,
            _ => {}
        }
    }

    /// Append a finished stroke to the effect's mask (live).
    pub fn add_stroke(&mut self, effect: &str, stroke: Stroke) {
        let i = self.op_index(effect);
        self.live[i]
            .mask
            .get_or_insert_with(Mask::default)
            .strokes
            .push(stroke);
    }

    /// Record the live ops as one undo step labelled `label` (no-op if nothing
    /// changed since the last commit).
    pub fn commit(&mut self, label: &str) {
        if self.live.as_slice() == self.graph.ops() {
            return;
        }
        let live = self.live.clone();
        self.graph.change(|ops| *ops = live);
        self.labels.push(label.to_owned());
        self.redo_labels.clear();
    }

    /// Drop uncommitted live changes.
    pub fn revert(&mut self) {
        self.live = self.graph.ops().to_vec();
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
            self.live = self.graph.ops().to_vec();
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
            self.live = self.graph.ops().to_vec();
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
        !self.graph.ops().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stroke() -> Stroke {
        Stroke {
            erase: false,
            radius: 0.02,
            hardness: 0.5,
            opacity: 1.0,
            points: vec![[0.5, 0.5]],
        }
    }

    #[test]
    fn a_slider_drag_is_one_undo_step() {
        let mut e = Edits::default();
        for v in [0.1, 0.2, 0.3, 0.45] {
            e.set_param(EXPOSURE, "ev", v);
        }
        assert_eq!(e.param(EXPOSURE, "ev"), 0.45);
        assert!(!e.can_undo(), "nothing committed during the drag");
        e.commit("Exposure");
        assert_eq!(e.history(), ["Exposure"]);
        assert!(e.undo());
        assert!(e.ops().is_empty());
        assert_eq!(e.param(EXPOSURE, "ev"), 0.0, "default");
        assert!(e.redo());
        assert_eq!(e.param(EXPOSURE, "ev"), 0.45);
    }

    #[test]
    fn ops_keep_render_order_whatever_is_touched_first() {
        let mut e = Edits::default();
        e.set_param(SKIN, "amount", 0.5);
        e.set_param(EXPOSURE, "ev", 1.0);
        let ids: Vec<_> = e.ops().iter().map(|o| o.effect.0.as_str()).collect();
        assert_eq!(ids, [EXPOSURE, SKIN]);
        // Every op the panels create renders.
        evita_effects::validate(e.ops()).unwrap();
    }

    #[test]
    fn skin_starts_masked_with_nothing_painted() {
        let mut e = Edits::default();
        assert!(e.masked(SKIN));
        e.set_param(SKIN, "amount", 0.7);
        assert_eq!(e.mask(SKIN), Some(&Mask::default()));
        e.add_stroke(SKIN, stroke());
        e.commit("Brush");
        assert_eq!(e.mask(SKIN).unwrap().strokes.len(), 1);
        e.set_masked(SKIN, false);
        e.commit("Whole image");
        assert!(e.mask(SKIN).is_none());
        e.undo();
        assert_eq!(
            e.mask(SKIN).unwrap().strokes.len(),
            1,
            "undo restores strokes"
        );
    }

    #[test]
    fn unchanged_commit_adds_no_step_and_new_change_clears_redo() {
        let mut e = Edits::default();
        e.set_param(EXPOSURE, "ev", 1.0);
        e.commit("a");
        e.commit("b");
        assert_eq!(e.history().len(), 1);
        e.undo();
        assert_eq!(e.redo_history().count(), 1);
        e.set_param(EXPOSURE, "ev", -1.0);
        e.commit("c");
        assert!(!e.can_redo());
        assert_eq!(e.history(), ["c"]);
    }

    #[test]
    fn undo_discards_an_uncommitted_drag() {
        let mut e = Edits::default();
        e.set_param(EXPOSURE, "ev", 1.0);
        e.commit("a");
        e.set_param(EXPOSURE, "ev", 3.0);
        e.undo();
        assert!(e.ops().is_empty());
        e.redo();
        assert_eq!(e.param(EXPOSURE, "ev"), 1.0);
    }
}
