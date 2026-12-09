//! Non-destructive edit graph with linear undo/redo.
//!
//! An edit is an effect id plus named scalar parameters, and optionally a brush
//! mask (strokes, see [`crate::mask`]) limiting where it applies. Rendering
//! replays the ops in order; pixels are never stored in history.

use crate::mask::Mask;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Stable identifier of an effect, e.g. `"skin.smooth"` or `"reshape.face_slim"`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EffectId(pub String);

impl From<&str> for EffectId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

/// One effect application with its parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditOp {
    pub effect: EffectId,
    #[serde(default, deserialize_with = "finite_params")]
    pub params: BTreeMap<String, f32>,
    #[serde(default = "enabled_default")]
    pub enabled: bool,
    /// Where the op applies. `None` is the whole image; an empty mask is nowhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<Mask>,
}

/// Parameters must be finite `f32`s. JSON numbers too large for `f32` (e.g.
/// `1e40`) would otherwise become infinity, which serde_json writes back as
/// `null`, so a saved project could no longer be opened (fuzz finding, #74).
fn finite_params<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, f32>, D::Error> {
    let params = BTreeMap::<String, f32>::deserialize(d)?;
    if let Some((name, v)) = params.iter().find(|(_, v)| !v.is_finite()) {
        return Err(serde::de::Error::custom(format!(
            "parameter \"{name}\" = {v} is not a finite number"
        )));
    }
    Ok(params)
}

fn enabled_default() -> bool {
    true
}

impl EditOp {
    pub fn new(effect: impl Into<EffectId>) -> Self {
        Self {
            effect: effect.into(),
            params: BTreeMap::new(),
            enabled: true,
            mask: None,
        }
    }

    pub fn with(mut self, name: &str, value: f32) -> Self {
        self.params.insert(name.to_owned(), value);
        self
    }

    pub fn with_mask(mut self, mask: Mask) -> Self {
        self.mask = Some(mask);
        self
    }
}

/// Ordered list of ops plus undo/redo snapshots of that list.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EditGraph {
    ops: Vec<EditOp>,
    #[serde(skip)]
    undo: Vec<Vec<EditOp>>,
    #[serde(skip)]
    redo: Vec<Vec<EditOp>>,
}

impl EditGraph {
    pub fn ops(&self) -> &[EditOp] {
        &self.ops
    }

    /// Apply a change to the op list as one undoable step.
    pub fn change(&mut self, f: impl FnOnce(&mut Vec<EditOp>)) {
        let before = self.ops.clone();
        f(&mut self.ops);
        if self.ops != before {
            self.undo.push(before);
            self.redo.clear();
        }
    }

    pub fn push(&mut self, op: EditOp) {
        self.change(|ops| ops.push(op));
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self) -> bool {
        match self.undo.pop() {
            Some(prev) => {
                self.redo.push(std::mem::replace(&mut self.ops, prev));
                true
            }
            None => false,
        }
    }

    pub fn redo(&mut self) -> bool {
        match self.redo.pop() {
            Some(next) => {
                self.undo.push(std::mem::replace(&mut self.ops, next));
                true
            }
            None => false,
        }
    }

    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(s: &str) -> serde_json::Result<Self> {
        serde_json::from_str(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_redo_cycle() {
        let mut g = EditGraph::default();
        g.push(EditOp::new("skin.smooth").with("amount", 0.5));
        g.push(EditOp::new("reshape.face_slim").with("amount", 0.2));
        assert_eq!(g.ops().len(), 2);
        assert!(g.undo());
        assert_eq!(g.ops().len(), 1);
        assert!(g.redo());
        assert_eq!(g.ops().len(), 2);
        assert!(!g.redo());
    }

    #[test]
    fn new_change_clears_redo() {
        let mut g = EditGraph::default();
        g.push(EditOp::new("a"));
        g.undo();
        g.push(EditOp::new("b"));
        assert!(!g.can_redo());
        assert_eq!(g.ops()[0].effect, EffectId::from("b"));
    }

    #[test]
    fn no_op_change_is_not_recorded() {
        let mut g = EditGraph::default();
        g.change(|_| {});
        assert!(!g.can_undo());
    }

    #[test]
    fn json_round_trip_keeps_ops_only() {
        let mut g = EditGraph::default();
        g.push(EditOp::new("teeth.whiten").with("amount", 0.8));
        let back = EditGraph::from_json(&g.to_json().unwrap()).unwrap();
        assert_eq!(back.ops(), g.ops());
        assert!(!back.can_undo());
    }

    #[test]
    fn mask_round_trips_and_is_omitted_when_absent() {
        use crate::mask::Stroke;
        let plain = EditOp::new("exposure").with("ev", 1.0);
        assert!(!serde_json::to_string(&plain).unwrap().contains("mask"));
        let masked = EditOp::new("skin.smooth").with_mask(Mask {
            strokes: vec![Stroke {
                erase: false,
                radius: 0.05,
                hardness: 0.3,
                opacity: 1.0,
                points: vec![[0.25, 0.5], [0.3, 0.5]],
            }],
        });
        let json = serde_json::to_string(&masked).unwrap();
        assert_eq!(serde_json::from_str::<EditOp>(&json).unwrap(), masked);
    }
}
