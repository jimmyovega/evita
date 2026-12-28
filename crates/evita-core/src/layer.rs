//! Local adjustment layers (#91): global ops plus an ordered list of layers,
//! each with its own mask and its own ops.
//!
//! A layer's mask is a [`MaskSpec`]: sources combined in order with add,
//! subtract or intersect, then optionally inverted. A brush source that adds
//! paints *on top of* the sources before it: its strokes composite onto the
//! mask so far, so its eraser also removes from an AI source (#83). Sources are painted brush
//! strokes ([`crate::mask::Mask`]) or AI masks *by reference* ([`AiSource`]):
//! the pixels of an AI mask come from scene analysis at render time through
//! [`AiMasks`], never from the project file. An AI source that has no mask
//! yet renders as empty.
//!
//! Rendering (in `evita-effects`) applies the global ops to the whole image,
//! then each visible layer in order; every op of a layer is limited by that
//! layer's mask, exactly as an M2 op with a brush mask was.
//!
//! Whole-image skin smoothing applies to detected skin (#139) unless its
//! `everywhere` parameter is set: [`EditStack::for_render`] turns it into a
//! built-in layer masked by [`AiSource::Skin`], so every renderer (preview,
//! export, CLI) limits it the way it limits any layer.
//!
//! Order: `EditStack::layers` is render order, first applied first. The
//! editor lists it from the top, as Photoshop and Lightroom do: the last layer
//! is shown first, is applied last and so wins where masks overlap (#138).

use crate::edge::Edge;
use crate::mask::{Frame, Mask, MaskError};
use crate::spot::Spot;
use crate::{EditOp, project::MAX_STRING};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use thiserror::Error;

/// Most layers on one photo.
pub const MAX_LAYERS: usize = 100;
/// Most sources in one layer's mask.
pub const MAX_MASK_SOURCES: usize = 32;
/// Most brush points across every layer of one photo (bounds the rasterising
/// work an untrusted project can ask for; one mask alone allows
/// [`crate::mask::MAX_POINTS`]).
pub const MAX_PHOTO_POINTS: usize = 1_000_000;

/// Overlay colours given to new layers in turn.
pub const PALETTE: [[u8; 3]; 6] = [
    [255, 40, 40],
    [40, 200, 255],
    [80, 230, 80],
    [255, 190, 30],
    [220, 80, 255],
    [255, 255, 255],
];

#[derive(Debug, Error, PartialEq)]
pub enum LayerError {
    #[error("{0} layers (limit {MAX_LAYERS})")]
    TooManyLayers(usize),
    #[error("layer id {0} is used twice")]
    DuplicateId(u32),
    #[error("layer {id}: mask has {n} sources (limit {MAX_MASK_SOURCES})")]
    TooManySources { id: u32, n: usize },
    #[error("layer {id}: name is {len} bytes (limit {MAX_STRING})")]
    LongName { id: u32, len: usize },
    #[error("brush masks have {0} points in all (limit {MAX_PHOTO_POINTS})")]
    TooManyPoints(usize),
    #[error("layer {id}: a mask source's edge settings are out of range")]
    BadEdge { id: u32 },
    #[error(transparent)]
    Mask(#[from] MaskError),
    #[error(transparent)]
    Spots(#[from] crate::spot::SpotError),
    #[error("layer {id}: a preset can't hold healed or cloned spots")]
    SpotsInPreset { id: u32 },
}

/// Identifies a layer within one photo's edits; stable across reorders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LayerId(pub u32);

/// How a mask source combines with the sources before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Combine {
    /// Union: `m + s - m·s`.
    #[default]
    Add,
    /// Remove: `m · (1 - s)`.
    Subtract,
    /// Keep only the overlap: `m · s`.
    Intersect,
}

impl Combine {
    #[inline]
    pub fn apply(self, m: f32, s: f32) -> f32 {
        match self {
            Combine::Add => m + s - m * s,
            Combine::Subtract => m * (1.0 - s),
            Combine::Intersect => m * s,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Combine::Add => "Add",
            Combine::Subtract => "Subtract",
            Combine::Intersect => "Intersect",
        }
    }
}

/// An AI mask, referenced by kind. Its pixels come from scene analysis
/// (#83 subject/background, #103 skin, #152 face parts), computed per photo
/// and cached.
///
/// Skin and the face parts come from one label map per face (face parsing),
/// so they never overlap: see [`AiSource::is_face_part`] for how adjacent
/// ones combine. Files written before #152 may hold `"face"`, the whole face;
/// it loads as [`LEGACY_FACE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiSource {
    Subject,
    Background,
    /// Skin only: never eyes, brows or lips. Face, nose, ears and neck for
    /// now; body skin with human parsing (#108).
    Skin,
    Brows,
    Eyes,
    Lips,
    /// Inside of the mouth: teeth and tongue.
    Mouth,
    /// Hair within the crop around each face; whole-person hair is #108.
    Hair,
}

/// What a `"face"` source in an older file becomes (#152): the old Face mask
/// was these regions minus the neck, which Skin includes.
pub const LEGACY_FACE: [AiSource; 5] = [
    AiSource::Skin,
    AiSource::Brows,
    AiSource::Eyes,
    AiSource::Lips,
    AiSource::Mouth,
];

impl AiSource {
    pub const ALL: [AiSource; 8] = [
        AiSource::Subject,
        AiSource::Background,
        AiSource::Skin,
        AiSource::Brows,
        AiSource::Eyes,
        AiSource::Lips,
        AiSource::Mouth,
        AiSource::Hair,
    ];

    /// The face parts the editor groups in their own row (#152).
    pub const FACE_PARTS: [AiSource; 5] = [
        AiSource::Brows,
        AiSource::Eyes,
        AiSource::Lips,
        AiSource::Mouth,
        AiSource::Hair,
    ];

    pub fn label(self) -> &'static str {
        match self {
            AiSource::Subject => "Subject",
            AiSource::Background => "Background",
            AiSource::Skin => "Skin",
            AiSource::Brows => "Brows",
            AiSource::Eyes => "Eyes",
            AiSource::Lips => "Lips",
            AiSource::Mouth => "Mouth (teeth)",
            AiSource::Hair => "Hair (near face)",
        }
    }

    /// Skin or a face part: a region of face parsing. These never overlap,
    /// so adjacent ones with the same combine mode act as one source, their
    /// union (see [`MaskSpec::combine_into`]).
    pub fn is_face_part(self) -> bool {
        !matches!(self, AiSource::Subject | AiSource::Background)
    }
}

/// Where a mask source's coverage comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskSource {
    /// Painted strokes.
    Brush(Mask),
    /// An AI mask by reference.
    Ai(AiSource),
}

/// One source of a layer's mask and how it combines with those before it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskItem {
    #[serde(default)]
    pub combine: Combine,
    pub source: MaskSource,
    /// Edge controls (#131); AI sources only, ignored on a brush.
    #[serde(default, skip_serializing_if = "Edge::is_default")]
    pub edge: Edge,
}

impl MaskItem {
    pub fn new(combine: Combine, source: MaskSource) -> Self {
        Self {
            combine,
            source,
            edge: Edge::default(),
        }
    }
}

/// A layer's mask: sources combined in order from nothing, then inverted if
/// asked. No sources selects nothing (everything when inverted).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, from = "file::MaskSpecFile")]
pub struct MaskSpec {
    #[serde(default)]
    pub sources: Vec<MaskItem>,
    #[serde(default)]
    pub invert: bool,
}

/// A mask as files hold it: the current sources plus `"face"` from files
/// written before #152, expanded on load.
mod file {
    use super::{AiSource, Combine, Edge, LEGACY_FACE, Mask, MaskItem, MaskSource, MaskSpec};
    use serde::Deserialize;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct MaskSpecFile {
        #[serde(default)]
        sources: Vec<ItemFile>,
        #[serde(default)]
        invert: bool,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ItemFile {
        #[serde(default)]
        combine: Combine,
        source: SourceFile,
        #[serde(default)]
        edge: Edge,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum SourceFile {
        Brush(Mask),
        Ai(AiFile),
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum AiFile {
        Current(AiSource),
        Legacy(Legacy),
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum Legacy {
        Face,
    }

    impl From<MaskSpecFile> for MaskSpec {
        fn from(f: MaskSpecFile) -> Self {
            let mut sources = Vec::with_capacity(f.sources.len());
            for i in f.sources {
                let item = |source| MaskItem {
                    combine: i.combine,
                    source,
                    edge: i.edge,
                };
                match i.source {
                    SourceFile::Brush(m) => sources.push(item(MaskSource::Brush(m))),
                    SourceFile::Ai(AiFile::Current(a)) => sources.push(item(MaskSource::Ai(a))),
                    // Adjacent, same combine mode and edge: they act as one
                    // source, the old Face mask plus the neck.
                    SourceFile::Ai(AiFile::Legacy(Legacy::Face)) => {
                        sources.extend(LEGACY_FACE.map(|a| item(MaskSource::Ai(a))));
                    }
                }
            }
            MaskSpec {
                sources,
                invert: f.invert,
            }
        }
    }
}

/// Rasters of AI masks for the photo being rendered (from the analysis
/// cache). `None`: not computed (yet), which renders as empty.
pub trait AiMasks {
    /// Whether `source` has a mask for this photo (cheap; the UI greys out
    /// sources that don't).
    fn has(&self, source: AiSource) -> bool;
    /// Coverage 0..1 for the part of the image `frame` covers, `frame.len()`
    /// values, row-major.
    fn raster(&self, source: AiSource, frame: Frame) -> Option<Vec<f32>>;
    /// As [`Self::raster`], keeping only the parts with a person in them
    /// (Subject and Background, #131). By default the same as `raster`.
    fn raster_people(&self, source: AiSource, frame: Frame) -> Option<Vec<f32>> {
        self.raster(source, frame)
    }
}

/// No AI masks available (until scene analysis lands, and in tests).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoAiMasks;

impl AiMasks for NoAiMasks {
    fn has(&self, _: AiSource) -> bool {
        false
    }
    fn raster(&self, _: AiSource, _: Frame) -> Option<Vec<f32>> {
        None
    }
}

/// One mask source rasterised for a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceRaster {
    pub value: Vec<f32>,
    /// Brush sources only: see [`Mask::rasterize_region_with_keep`].
    pub keep: Option<Vec<f32>>,
}

impl SourceRaster {
    pub fn rows(&self) -> SourceRows<'_> {
        SourceRows {
            value: &self.value,
            keep: self.keep.as_deref(),
        }
    }

    /// The same window of both planes.
    pub fn window(&self, range: std::ops::Range<usize>) -> SourceRows<'_> {
        SourceRows {
            value: &self.value[range.clone()],
            keep: self.keep.as_deref().map(|k| &k[range]),
        }
    }
}

/// A window of a [`SourceRaster`] (or rows computed while painting).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceRows<'a> {
    pub value: &'a [f32],
    pub keep: Option<&'a [f32]>,
}

impl MaskSpec {
    /// Whether the mask already holds this AI source.
    pub fn has_ai(&self, source: AiSource) -> bool {
        self.sources
            .iter()
            .any(|s| s.source == MaskSource::Ai(source))
    }

    /// Add an AI source so that a brush source that adds stays after it (the
    /// brush paints on, and erases from, what is below it). A mask holds each
    /// AI source at most once (#140): the same source twice only distorts its
    /// soft edges (add, intersect) or empties the mask (subtract), so adding
    /// one that is already there does nothing and returns `false`.
    pub fn add_ai(&mut self, source: AiSource, combine: Combine) -> bool {
        if self.has_ai(source) {
            return false;
        }
        let item = MaskItem::new(combine, MaskSource::Ai(source));
        match self.brush_index() {
            Some(i) if self.sources[i].combine == Combine::Add => self.sources.insert(i, item),
            _ => self.sources.push(item),
        }
        true
    }

    /// Drop repeated AI sources, keeping the first of each with its combine
    /// mode and the order of the rest (#140; files written before the rule).
    /// Returns how many were dropped.
    pub fn dedup_ai(&mut self) -> usize {
        let before = self.sources.len();
        let mut seen = Vec::new();
        self.sources.retain(|s| match s.source {
            MaskSource::Ai(a) if seen.contains(&a) => false,
            MaskSource::Ai(a) => {
                seen.push(a);
                true
            }
            MaskSource::Brush(_) => true,
        });
        before - self.sources.len()
    }

    /// A mask made of one brush source.
    pub fn from_brush(mask: Mask) -> Self {
        Self {
            sources: vec![MaskItem {
                combine: Combine::Add,
                source: MaskSource::Brush(mask),
                edge: Edge::default(),
            }],
            invert: false,
        }
    }

    /// Index of the brush source new strokes go into: the first one.
    pub fn brush_index(&self) -> Option<usize> {
        self.sources
            .iter()
            .position(|s| matches!(s.source, MaskSource::Brush(_)))
    }

    /// The brush source strokes go into, adding an empty one at the end
    /// (combine: add, so it paints on top of the AI sources) if there is none.
    pub fn brush_mut(&mut self) -> &mut Mask {
        let i = match self.brush_index() {
            Some(i) => i,
            None => {
                self.sources.push(MaskItem {
                    combine: Combine::Add,
                    source: MaskSource::Brush(Mask::default()),
                    edge: Edge::default(),
                });
                self.sources.len() - 1
            }
        };
        match &mut self.sources[i].source {
            MaskSource::Brush(m) => m,
            MaskSource::Ai(_) => unreachable!("brush_index found a brush"),
        }
    }

    pub fn brush(&self) -> Option<&Mask> {
        self.brush_index().map(|i| match &self.sources[i].source {
            MaskSource::Brush(m) => m,
            MaskSource::Ai(_) => unreachable!(),
        })
    }

    pub fn validate(&self, id: u32) -> Result<(), LayerError> {
        if self.sources.len() > MAX_MASK_SOURCES {
            return Err(LayerError::TooManySources {
                id,
                n: self.sources.len(),
            });
        }
        for s in &self.sources {
            if let MaskSource::Brush(m) = &s.source {
                m.validate()?;
            }
            if !s.edge.is_valid() {
                return Err(LayerError::BadEdge { id });
            }
        }
        Ok(())
    }

    fn points(&self) -> usize {
        self.sources
            .iter()
            .map(|s| match &s.source {
                MaskSource::Brush(m) => m.strokes.iter().map(|s| s.points.len()).sum(),
                MaskSource::Ai(_) => 0,
            })
            .sum()
    }

    /// Each source's raster for `frame`; `None` where an AI mask isn't
    /// available (it counts as empty). Brush sources carry their keep plane.
    pub fn source_rasters(&self, frame: Frame, ai: &dyn AiMasks) -> Vec<Option<SourceRaster>> {
        self.sources
            .iter()
            .map(|s| match &s.source {
                MaskSource::Brush(m) => {
                    let (value, keep) = m.rasterize_region_with_keep(frame);
                    Some(SourceRaster {
                        value,
                        keep: Some(keep),
                    })
                }
                MaskSource::Ai(a) => {
                    let e = &s.edge;
                    // The filters need context around the frame (#131).
                    let padded = if e.filters() { e.padded(&frame) } else { frame };
                    let raster = if e.people_only {
                        ai.raster_people(*a, padded)
                    } else {
                        ai.raster(*a, padded)
                    };
                    raster
                        .filter(|r| r.len() == padded.len())
                        .map(|r| {
                            if e.filters() {
                                e.apply(r, &padded, &frame)
                            } else {
                                r
                            }
                        })
                        .map(|value| SourceRaster { value, keep: None })
                }
            })
            .collect()
    }

    /// Combine per-source values into `out` (all the same length; a `None`
    /// source is empty). Works on any matching window of the rasters, e.g. a
    /// few rows while a stroke is painted.
    ///
    /// Adjacent face-part sources (Skin, Brows, Eyes, ...) with the same
    /// combine mode and no edge filters act as one source, their union: the
    /// parts come from one label map and never overlap, so their soft edges
    /// sum to the coverage of the parts together. Combining them one by one
    /// would leave a dip along every border (0.75 where two parts meet half
    /// way), and intersecting them one by one would leave nothing.
    ///
    /// Where face parts are taken out and nothing is left, painted or not, the
    /// value is minus their coverage. That is still "not in the mask" to every
    /// effect, and tells `skin.wrinkles` that this is no skin to match (#11).
    pub fn combine_into(&self, sources: &[Option<SourceRows<'_>>], out: &mut [f32]) {
        assert_eq!(sources.len(), self.sources.len(), "one raster per source");
        out.fill(0.0);
        let mut taken_out: Vec<f32> = Vec::new();
        let mut i = 0;
        while i < self.sources.len() {
            let run = self.part_run(i);
            if run > 1 {
                let combine = self.sources[i].combine;
                let parts: Vec<&[f32]> = sources[i..i + run]
                    .iter()
                    .flatten()
                    .map(|r| {
                        assert_eq!(r.value.len(), out.len(), "source raster size");
                        r.value
                    })
                    .collect();
                if parts.is_empty() {
                    if combine == Combine::Intersect {
                        out.fill(0.0);
                    }
                } else {
                    if combine == Combine::Subtract {
                        taken_out.resize(out.len(), 0.0);
                    }
                    for (k, m) in out.iter_mut().enumerate() {
                        let u: f32 = parts.iter().map(|p| p[k].clamp(0.0, 1.0)).sum();
                        *m = combine.apply(*m, u.min(1.0));
                        if combine == Combine::Subtract {
                            taken_out[k] = taken_out[k].max(u.min(1.0));
                        }
                    }
                }
                i += run;
                continue;
            }
            let (item, r) = (&self.sources[i], &sources[i]);
            i += 1;
            match r {
                // A brush adding: its strokes composite onto the mask so far.
                Some(SourceRows {
                    value,
                    keep: Some(keep),
                }) if item.combine == Combine::Add => {
                    assert_eq!(value.len(), out.len(), "source raster size");
                    assert_eq!(keep.len(), out.len(), "keep plane size");
                    for ((m, &v), &k) in out.iter_mut().zip(*value).zip(*keep) {
                        *m = (k.clamp(0.0, 1.0) * *m + v.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    }
                }
                Some(SourceRows { value: r, .. }) => {
                    assert_eq!(r.len(), out.len(), "source raster size");
                    for (m, &s) in out.iter_mut().zip(*r) {
                        *m = item.combine.apply(*m, s.clamp(0.0, 1.0));
                    }
                }
                // Empty source: add/subtract change nothing; intersect clears.
                None if item.combine == Combine::Intersect => out.fill(0.0),
                None => {}
            }
        }
        if self.invert {
            for m in out.iter_mut() {
                *m = 1.0 - *m;
            }
            return;
        }
        for (m, t) in out.iter_mut().zip(&taken_out) {
            if *m <= 0.0 {
                *m = -t;
            }
        }
    }

    /// How many sources from `i` on combine as one face-part union (1 when
    /// source `i` isn't a face part).
    fn part_run(&self, i: usize) -> usize {
        let is_part = |s: &MaskItem| {
            matches!(s.source, MaskSource::Ai(a) if a.is_face_part()) && !s.edge.filters()
        };
        let first = &self.sources[i];
        if !is_part(first) {
            return 1;
        }
        1 + self.sources[i + 1..]
            .iter()
            .take_while(|s| is_part(s) && s.combine == first.combine)
            .count()
    }

    /// The combined mask for the part of the image `frame` covers.
    pub fn rasterize_region(&self, frame: Frame, ai: &dyn AiMasks) -> Vec<f32> {
        let rasters = self.source_rasters(frame, ai);
        let refs: Vec<Option<SourceRows<'_>>> = rasters
            .iter()
            .map(|r| r.as_ref().map(SourceRaster::rows))
            .collect();
        let mut out = vec![0.0; frame.len()];
        self.combine_into(&refs, &mut out);
        out
    }
}

fn visible_default() -> bool {
    true
}

/// A local adjustment: a mask and the ops limited to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub id: LayerId,
    #[serde(default)]
    pub name: String,
    #[serde(default = "visible_default")]
    pub visible: bool,
    /// Overlay colour for "Show mask" (sRGB).
    #[serde(default = "default_color")]
    pub color: [u8; 3],
    #[serde(default)]
    pub mask: MaskSpec,
    #[serde(default)]
    pub ops: Vec<EditOp>,
    /// Healed and cloned spots (#151), which make this a blemish layer. The
    /// spots of every visible layer render first, before any op, and the mask
    /// doesn't limit them. They belong to the photo: presets never hold them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spots: Option<Vec<Spot>>,
}

fn default_color() -> [u8; 3] {
    PALETTE[0]
}

impl Layer {
    /// An empty layer: no ops, a mask with one empty brush source.
    pub fn new(id: LayerId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            visible: true,
            color: PALETTE[(id.0 as usize).saturating_sub(1) % PALETTE.len()],
            mask: MaskSpec::from_brush(Mask::default()),
            ops: Vec::new(),
            spots: None,
        }
    }

    /// Whether rendering this layer changes anything.
    pub fn renders(&self) -> bool {
        self.visible && self.ops.iter().any(|o| o.enabled)
    }
}

/// One photo's edits: ops over the whole image, then local layers in order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditStack {
    /// Whole-image ops, applied first.
    #[serde(default)]
    pub ops: Vec<EditOp>,
    /// Local layers, applied in order after the global ops.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<Layer>,
}

impl EditStack {
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty() && self.layers.is_empty()
    }

    pub fn layer(&self, id: LayerId) -> Option<&Layer> {
        self.layers.iter().find(|l| l.id == id)
    }

    pub fn layer_mut(&mut self, id: LayerId) -> Option<&mut Layer> {
        self.layers.iter_mut().find(|l| l.id == id)
    }

    pub fn layer_index(&self, id: LayerId) -> Option<usize> {
        self.layers.iter().position(|l| l.id == id)
    }

    /// An id no layer uses yet.
    pub fn next_id(&self) -> LayerId {
        LayerId(self.layers.iter().map(|l| l.id.0).max().unwrap_or(0) + 1)
    }

    /// Every op, global and in layers.
    pub fn all_ops(&self) -> impl Iterator<Item = &EditOp> {
        self.ops
            .iter()
            .chain(self.layers.iter().flat_map(|l| l.ops.iter()))
    }

    /// Check limits, ids and masks (done for every project and preset read).
    pub fn validate(&self) -> Result<(), LayerError> {
        validate_layers(&self.layers)
    }

    /// The healed and cloned spots to render (before everything else): those
    /// of the visible layers, in layer order.
    pub fn visible_spots(&self) -> Vec<Spot> {
        let on = self.layers.iter().filter(|l| l.visible);
        on.flat_map(|l| l.spots.iter().flatten()).copied().collect()
    }
}

/// The skin smoothing effect's id.
pub const SKIN_SMOOTH: &str = "skin.smooth";
/// Its parameter that makes a whole-image op apply everywhere (1) rather than
/// to detected skin (0, the default; #139). Ignored in a layer, whose mask
/// limits it instead.
pub const EVERYWHERE: &str = "everywhere";
/// Ids of the built-in layers [`EditStack::for_render`] adds, counting down
/// from here; user layers count up from 1.
pub const BUILT_IN_LAYER_IDS: u32 = u32::MAX;

/// Whether a whole-image op is skin smoothing limited to detected skin.
pub fn smooths_detected_skin(op: &EditOp) -> bool {
    op.effect.0 == SKIN_SMOOTH && op.params.get(EVERYWHERE).is_none_or(|v| *v < 0.5)
}

impl EditStack {
    /// The stack as renderers see it (#139). Whole-image skin smoothing on
    /// detected skin becomes a built-in layer masked by [`AiSource::Skin`]
    /// (empty until analysis has found skin, so it changes nothing then). The
    /// whole-image ops after it move into an unmasked built-in layer, so the
    /// order of every op is kept. Borrowed unchanged when there is none.
    pub fn for_render(&self) -> Cow<'_, EditStack> {
        let Some(first) = self.ops.iter().position(smooths_detected_skin) else {
            return Cow::Borrowed(self);
        };
        let mut built: Vec<Layer> = Vec::new();
        let mut next = BUILT_IN_LAYER_IDS;
        for op in &self.ops[first..] {
            let skin = smooths_detected_skin(op);
            let extend = built
                .last()
                .is_some_and(|l: &Layer| !skin && !l.mask.has_ai(AiSource::Skin));
            if extend {
                built.last_mut().expect("checked").ops.push(op.clone());
                continue;
            }
            let mut mask = MaskSpec::default();
            if skin {
                mask.add_ai(AiSource::Skin, Combine::Add);
            } else {
                mask.invert = true; // Nothing, inverted: everywhere.
            }
            built.push(Layer {
                id: LayerId(next),
                name: if skin { "Detected skin" } else { "Whole image" }.into(),
                visible: true,
                color: PALETTE[0],
                mask,
                ops: vec![op.clone()],
                spots: None,
            });
            next -= 1;
        }
        Cow::Owned(EditStack {
            ops: self.ops[..first].to_vec(),
            layers: built
                .into_iter()
                .chain(self.layers.iter().cloned())
                .collect(),
        })
    }
}

/// Drop repeated AI sources in every layer's mask ([`MaskSpec::dedup_ai`]);
/// how many were dropped in all.
pub fn dedup_mask_sources(layers: &mut [Layer]) -> usize {
    layers.iter_mut().map(|l| l.mask.dedup_ai()).sum()
}

/// Check a photo's layers: count, unique ids, name lengths, masks.
pub fn validate_layers(layers: &[Layer]) -> Result<(), LayerError> {
    if layers.len() > MAX_LAYERS {
        return Err(LayerError::TooManyLayers(layers.len()));
    }
    let mut ids: Vec<u32> = layers.iter().map(|l| l.id.0).collect();
    ids.sort_unstable();
    if let Some(w) = ids.windows(2).find(|w| w[0] == w[1]) {
        return Err(LayerError::DuplicateId(w[0]));
    }
    let mut points = 0;
    for l in layers {
        if l.name.len() > MAX_STRING {
            return Err(LayerError::LongName {
                id: l.id.0,
                len: l.name.len(),
            });
        }
        l.mask.validate(l.id.0)?;
        points += l.mask.points();
    }
    if points > MAX_PHOTO_POINTS {
        return Err(LayerError::TooManyPoints(points));
    }
    let spots: Vec<Spot> = layers
        .iter()
        .flat_map(|l| l.spots.iter().flatten())
        .copied()
        .collect();
    Ok(crate::spot::validate_spots(&spots)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Stroke;

    fn dot(x: f32, y: f32, r: f32) -> Mask {
        Mask {
            strokes: vec![Stroke {
                erase: false,
                radius: r,
                hardness: 1.0,
                opacity: 1.0,
                points: vec![[x, y]],
            }],
        }
    }

    struct Fixed(Vec<f32>);
    impl AiMasks for Fixed {
        fn has(&self, s: AiSource) -> bool {
            s == AiSource::Subject
        }
        fn raster(&self, s: AiSource, f: Frame) -> Option<Vec<f32>> {
            (s == AiSource::Subject && f.len() == self.0.len()).then(|| self.0.clone())
        }
    }

    /// Mask algebra against a per-pixel reference written independently:
    /// with hard (0/1) sources add is OR, subtract is AND NOT, intersect is
    /// AND, invert is NOT; with soft sources the formulas hold per pixel.
    #[test]
    fn mask_algebra_matches_reference() {
        let (w, h) = (64u32, 40u32);
        let f = Frame::whole(w, h);
        let a = dot(0.3, 0.3, 0.2);
        let b = dot(0.6, 0.3, 0.2);
        // AI "subject": the left half, soft.
        let subj: Vec<f32> = (0..w * h)
            .map(|i| if i % w < w / 2 { 1.0 } else { 0.25 })
            .collect();
        let ai = Fixed(subj.clone());
        let ra = a.rasterize(w, h);
        let rb = b.rasterize(w, h);
        let item = |c, s| MaskItem {
            combine: c,
            source: s,
            edge: Edge::default(),
        };
        for invert in [false, true] {
            for (c2, c3) in [
                (Combine::Add, Combine::Subtract),
                (Combine::Subtract, Combine::Intersect),
                (Combine::Intersect, Combine::Add),
            ] {
                let spec = MaskSpec {
                    sources: vec![
                        item(Combine::Add, MaskSource::Brush(a.clone())),
                        item(c2, MaskSource::Brush(b.clone())),
                        item(c3, MaskSource::Ai(AiSource::Subject)),
                    ],
                    invert,
                };
                let got = spec.rasterize_region(f, &ai);
                for i in 0..(w * h) as usize {
                    let r = |c: Combine, m: f32, s: f32| match c {
                        Combine::Add => 1.0 - (1.0 - m) * (1.0 - s),
                        Combine::Subtract => m - m * s,
                        Combine::Intersect => m * s,
                    };
                    let mut m = ra[i];
                    m = r(c2, m, rb[i]);
                    m = r(c3, m, subj[i]);
                    if invert {
                        m = 1.0 - m;
                    }
                    assert!((got[i] - m).abs() < 1e-6, "{c2:?}/{c3:?}/{invert} at {i}");
                }
            }
        }
        // Hard sources: boolean algebra.
        let both = MaskSpec {
            sources: vec![
                item(Combine::Add, MaskSource::Brush(a.clone())),
                item(Combine::Intersect, MaskSource::Brush(b.clone())),
            ],
            invert: false,
        }
        .rasterize_region(f, &NoAiMasks);
        for i in 0..(w * h) as usize {
            let want = if ra[i] == 1.0 && rb[i] == 1.0 {
                1.0
            } else {
                0.0
            };
            if ra[i].fract() == 0.0 && rb[i].fract() == 0.0 {
                assert_eq!(both[i], want);
            }
        }
    }

    #[test]
    fn missing_ai_source_is_empty() {
        let f = Frame::whole(16, 8);
        let ai_only = MaskSpec {
            sources: vec![MaskItem {
                combine: Combine::Add,
                source: MaskSource::Ai(AiSource::Skin),
                edge: Edge::default(),
            }],
            invert: false,
        };
        assert!(
            ai_only
                .rasterize_region(f, &NoAiMasks)
                .iter()
                .all(|&v| v == 0.0)
        );
        // Intersecting with a missing source selects nothing.
        let mut spec = MaskSpec::from_brush(dot(0.5, 0.5, 0.4));
        spec.sources.push(MaskItem {
            combine: Combine::Intersect,
            source: MaskSource::Ai(AiSource::Subject),
            edge: Edge::default(),
        });
        assert!(
            spec.rasterize_region(f, &NoAiMasks)
                .iter()
                .all(|&v| v == 0.0)
        );
        // Inverted empty spec selects everything.
        let all = MaskSpec {
            sources: vec![],
            invert: true,
        };
        assert!(
            all.rasterize_region(f, &NoAiMasks)
                .iter()
                .all(|&v| v == 1.0)
        );
    }

    /// #83: a brush on top of an AI source. Painting adds to it exactly as
    /// a union would; erasing removes from the AI mask too, and only there.
    #[test]
    fn brush_paints_on_and_erases_from_an_ai_source() {
        let f = Frame::whole(40, 20);
        // Subject: the left half, soft-edged.
        let subject: Vec<f32> = (0..f.len())
            .map(|i| if i % 40 < 20 { 0.9 } else { 0.0 })
            .collect();
        let ai = Fixed(subject.clone());
        let mut spec = MaskSpec::default();
        spec.add_ai(AiSource::Subject, Combine::Add);
        // Paint a dot in the right half.
        spec.brush_mut()
            .strokes
            .push(dot(0.75, 0.25, 0.1).strokes[0].clone());
        let painted = spec.rasterize_region(f, &ai);
        let brush = spec.brush().unwrap().rasterize_region(f);
        for i in 0..f.len() {
            let union = subject[i] + brush[i] - subject[i] * brush[i];
            assert!((painted[i] - union).abs() < 1e-6, "paint is a union at {i}");
        }
        // Erase a dot in the left half: the subject goes there, not elsewhere.
        let mut erase = dot(0.25, 0.25, 0.1).strokes[0].clone();
        erase.erase = true;
        spec.brush_mut().strokes.push(erase);
        let erased = spec.rasterize_region(f, &ai);
        // Units of the long edge (40 px): (0.25, 0.25) is pixel (10, 10).
        let centre = (10 * 40 + 10) as usize;
        assert!(erased[centre] < 0.01, "erased subject: {}", erased[centre]);
        let far = (18 * 40 + 2) as usize;
        assert!(
            (erased[far] - 0.9).abs() < 1e-6,
            "subject kept away from the eraser"
        );
        // The order is kept in the project: strokes plus a reference.
        assert!(matches!(
            spec.sources[0].source,
            MaskSource::Ai(AiSource::Subject)
        ));
        assert_eq!(spec.brush().unwrap().strokes.len(), 2);
    }

    /// A brush that is the first source rasterises exactly as before the
    /// keep plane existed (old projects render unchanged).
    #[test]
    fn a_brush_first_renders_as_its_own_raster() {
        let f = Frame::whole(30, 30);
        let mut m = dot(0.3, 0.3, 0.2);
        let mut e = dot(0.4, 0.4, 0.15).strokes[0].clone();
        e.erase = true;
        e.opacity = 0.5;
        m.strokes.push(e);
        let mut spec = MaskSpec::from_brush(m.clone());
        spec.sources.push(MaskItem {
            combine: Combine::Add,
            source: MaskSource::Ai(AiSource::Subject),
            edge: Edge::default(),
        });
        let subject = vec![0.0; f.len()];
        assert_eq!(
            spec.rasterize_region(f, &Fixed(subject)),
            m.rasterize_region(f)
        );
        let (value, keep) = m.rasterize_region_with_keep(f);
        assert_eq!(value, m.rasterize_region(f));
        assert!(keep.iter().all(|k| (0.0..=1.0).contains(k)));
    }

    #[test]
    fn combining_a_window_matches_the_whole() {
        let f = Frame::whole(50, 30);
        let mut spec = MaskSpec::from_brush(dot(0.3, 0.3, 0.2));
        spec.sources.push(MaskItem {
            combine: Combine::Subtract,
            source: MaskSource::Brush(dot(0.4, 0.3, 0.1)),
            edge: Edge::default(),
        });
        let whole = spec.rasterize_region(f, &NoAiMasks);
        let rs = spec.source_rasters(f, &NoAiMasks);
        let (y0, y1) = (5usize, 17usize);
        let rows: Vec<Option<SourceRows<'_>>> = rs
            .iter()
            .map(|r| r.as_ref().map(|r| r.window(y0 * 50..y1 * 50)))
            .collect();
        let mut out = vec![0.0; (y1 - y0) * 50];
        spec.combine_into(&rows, &mut out);
        assert_eq!(out, whole[y0 * 50..y1 * 50]);
    }

    #[test]
    fn brush_mut_adds_one_brush_source_after_the_ai_sources() {
        let mut spec = MaskSpec {
            sources: vec![MaskItem {
                combine: Combine::Add,
                source: MaskSource::Ai(AiSource::Subject),
                edge: Edge::default(),
            }],
            invert: false,
        };
        spec.brush_mut()
            .strokes
            .push(dot(0.1, 0.1, 0.1).strokes[0].clone());
        spec.brush_mut()
            .strokes
            .push(dot(0.2, 0.1, 0.1).strokes[0].clone());
        assert_eq!(spec.sources.len(), 2);
        assert_eq!(spec.brush_index(), Some(1));
        // An AI source added later goes below the brush.
        spec.add_ai(AiSource::Skin, Combine::Add);
        assert_eq!(spec.brush_index(), Some(2));
        assert_eq!(spec.sources[1].source, MaskSource::Ai(AiSource::Skin));
        assert_eq!(spec.brush().unwrap().strokes.len(), 2);
    }

    #[test]
    fn each_ai_source_at_most_once() {
        let mut spec = MaskSpec::from_brush(Mask::default());
        assert!(spec.add_ai(AiSource::Background, Combine::Add));
        assert!(!spec.add_ai(AiSource::Background, Combine::Add));
        assert!(!spec.add_ai(AiSource::Background, Combine::Subtract));
        assert!(spec.add_ai(AiSource::Subject, Combine::Subtract));
        assert_eq!(spec.sources.len(), 3, "brush, background, subject");

        // Files written before the rule: the first of each is kept, in order.
        let ai = |a, c| MaskItem {
            combine: c,
            source: MaskSource::Ai(a),
            edge: Edge::default(),
        };
        let mut old = MaskSpec {
            sources: vec![
                ai(AiSource::Subject, Combine::Add),
                ai(AiSource::Background, Combine::Subtract),
                ai(AiSource::Subject, Combine::Intersect),
                ai(AiSource::Background, Combine::Add),
                ai(AiSource::Skin, Combine::Add),
                ai(AiSource::Background, Combine::Add),
            ],
            invert: false,
        };
        old.brush_mut();
        assert_eq!(old.dedup_ai(), 3);
        assert_eq!(
            old.sources[..3],
            [
                ai(AiSource::Subject, Combine::Add),
                ai(AiSource::Background, Combine::Subtract),
                ai(AiSource::Skin, Combine::Add),
            ]
        );
        assert_eq!(old.brush_index(), Some(3), "brush untouched");
        assert_eq!(old.dedup_ai(), 0);
    }

    /// #139: whole-image skin smoothing renders through a built-in layer
    /// masked by detected skin; ops after it keep their order, unmasked.
    #[test]
    fn whole_image_skin_smoothing_renders_on_detected_skin() {
        let exposure = EditOp::new("exposure").with("ev", 0.5);
        let skin = EditOp::new(SKIN_SMOOTH).with("amount", 0.6);
        let blur = EditOp::new("blur.box").with("radius", 2.0);
        let user = Layer::new(LayerId(1), "Mask 1");

        let plain = EditStack {
            ops: vec![exposure.clone()],
            layers: vec![user.clone()],
        };
        assert!(matches!(plain.for_render(), Cow::Borrowed(_)));
        let everywhere = EditStack {
            ops: vec![exposure.clone(), skin.clone().with(EVERYWHERE, 1.0)],
            layers: Vec::new(),
        };
        assert!(matches!(everywhere.for_render(), Cow::Borrowed(_)));

        let s = EditStack {
            ops: vec![exposure.clone(), skin.clone(), blur.clone()],
            layers: vec![user.clone()],
        };
        let r = s.for_render();
        assert_eq!(r.ops, [exposure]);
        let ids: Vec<u32> = r.layers.iter().map(|l| l.id.0).collect();
        assert_eq!(ids, [BUILT_IN_LAYER_IDS, BUILT_IN_LAYER_IDS - 1, 1]);
        assert_eq!(r.layers[0].ops, [skin]);
        assert!(r.layers[0].mask.has_ai(AiSource::Skin) && !r.layers[0].mask.invert);
        assert_eq!(r.layers[1].ops, [blur]);
        assert!(r.layers[1].mask.sources.is_empty() && r.layers[1].mask.invert);
        // The unmasked layer covers everything; skin is empty without analysis.
        let f = Frame::whole(3, 2);
        assert!(
            r.layers[1]
                .mask
                .rasterize_region(f, &NoAiMasks)
                .iter()
                .all(|&v| v == 1.0)
        );
        assert!(
            r.layers[0]
                .mask
                .rasterize_region(f, &NoAiMasks)
                .iter()
                .all(|&v| v == 0.0)
        );
        assert_eq!(r.layers[2], user);
    }

    /// #131: an AI source's edge settings change its raster (with context
    /// around a tile) and pick the people-only raster; a brush ignores them.
    #[test]
    fn edge_settings_apply_to_ai_sources() {
        struct Block;
        impl AiMasks for Block {
            fn has(&self, _: AiSource) -> bool {
                true
            }
            fn raster(&self, _: AiSource, f: Frame) -> Option<Vec<f32>> {
                Some(
                    (0..f.len() as u32)
                        .map(|i| f32::from(u8::from((40..60).contains(&(f.x0 + i % f.w)))))
                        .collect(),
                )
            }
            fn raster_people(&self, _: AiSource, f: Frame) -> Option<Vec<f32>> {
                Some(vec![0.0; f.len()])
            }
        }
        let mut spec = MaskSpec::default();
        spec.add_ai(AiSource::Subject, Combine::Add);
        let f = Frame::whole(100, 10);
        let plain = spec.rasterize_region(f, &Block);
        assert_eq!((plain[39], plain[40]), (0.0, 1.0));
        spec.sources[0].edge.grow = 0.05;
        let grown = spec.rasterize_region(f, &Block);
        assert_eq!((grown[34], grown[35]), (0.0, 1.0));
        // A tile far from the block still sees it through the halo.
        let tile = Frame { x0: 60, w: 10, ..f };
        let part = spec.rasterize_region(tile, &Block);
        assert_eq!(part[..10], grown[60..70]);
        spec.sources[0].edge.people_only = true;
        assert!(spec.rasterize_region(f, &Block).iter().all(|&v| v == 0.0));
        // Out-of-range values are refused, as in a bad file.
        spec.sources[0].edge.grow = 1.0;
        assert_eq!(spec.validate(7), Err(LayerError::BadEdge { id: 7 }));
    }

    #[test]
    fn validation() {
        let mut s = EditStack::default();
        s.layers.push(Layer::new(LayerId(1), "a"));
        s.layers.push(Layer::new(LayerId(2), "b"));
        assert_eq!(s.validate(), Ok(()));
        assert_eq!(s.next_id(), LayerId(3));
        s.layers[1].id = LayerId(1);
        assert_eq!(s.validate(), Err(LayerError::DuplicateId(1)));
        s.layers[1].id = LayerId(2);
        s.layers[1].name = "x".repeat(MAX_STRING + 1);
        assert!(matches!(s.validate(), Err(LayerError::LongName { .. })));
        s.layers[1].name.clear();
        s.layers[1].mask.sources = vec![
            MaskItem {
                combine: Combine::Add,
                source: MaskSource::Ai(AiSource::Skin),
                edge: Edge::default(),
            };
            MAX_MASK_SOURCES + 1
        ];
        assert!(matches!(
            s.validate(),
            Err(LayerError::TooManySources { .. })
        ));
    }

    #[test]
    fn json_shape() {
        let mut l = Layer::new(LayerId(3), "Skin");
        l.mask.sources.push(MaskItem {
            combine: Combine::Subtract,
            source: MaskSource::Ai(AiSource::Background),
            edge: Edge::default(),
        });
        let json = serde_json::to_string(&l).unwrap();
        assert!(json.contains(r#""source":{"ai":"background"}"#), "{json}");
        assert!(json.contains(r#""combine":"subtract""#), "{json}");
        assert_eq!(serde_json::from_str::<Layer>(&json).unwrap(), l);
        for bad in [
            r#"{"id":1,"mask":{"sources":[{"source":{"ai":"sky"}}]}}"#,
            r#"{"id":1,"mask":{"sources":[{"combine":"xor","source":{"ai":"skin"}}]}}"#,
            r#"{"id":1,"extra":true}"#,
            r#"{"id":1,"mask":{"sources":[],"inverse":true}}"#,
            r#"{"id":-1}"#,
        ] {
            assert!(serde_json::from_str::<Layer>(bad).is_err(), "{bad}");
        }
    }
}

/// #152: face parts combine as one union, and old `"face"` sources expand.
#[cfg(test)]
mod face_part_tests {
    use super::*;
    use std::collections::HashMap;

    struct Planes(HashMap<AiSource, Vec<f32>>);

    impl AiMasks for Planes {
        fn has(&self, s: AiSource) -> bool {
            self.0.contains_key(&s)
        }
        fn raster(&self, s: AiSource, _: Frame) -> Option<Vec<f32>> {
            self.0.get(&s).cloned()
        }
    }

    const W: u32 = 64;

    /// Skin on the left, Eyes on the right, with a soft border (as a label
    /// map's bilinear coverage has); Subject everywhere.
    fn planes() -> Planes {
        let ramp: Vec<f32> = (0..W).map(|x| (x as f32 + 0.5) / W as f32).collect();
        Planes(HashMap::from([
            (AiSource::Skin, ramp.iter().map(|r| 1.0 - r).collect()),
            (AiSource::Eyes, ramp),
            (AiSource::Subject, vec![1.0; W as usize]),
        ]))
    }

    fn spec(items: &[(Combine, AiSource)]) -> MaskSpec {
        MaskSpec {
            sources: items
                .iter()
                .map(|&(c, a)| MaskItem::new(c, MaskSource::Ai(a)))
                .collect(),
            invert: false,
        }
    }

    fn render(s: &MaskSpec) -> Vec<f32> {
        s.rasterize_region(Frame::whole(W, 1), &planes())
    }

    #[test]
    fn adjacent_parts_add_as_their_union_without_a_seam() {
        use Combine::*;
        let m = render(&spec(&[(Add, AiSource::Skin), (Add, AiSource::Eyes)]));
        assert!(m.iter().all(|v| (v - 1.0).abs() < 1e-6), "{m:?}");
        // Subtracted together they take the whole union away.
        let m = render(&spec(&[
            (Add, AiSource::Subject),
            (Subtract, AiSource::Skin),
            (Subtract, AiSource::Eyes),
        ]));
        // Below 0: not in the mask, and marked as face parts.
        assert!(m.iter().all(|v| (v + 1.0).abs() < 1e-6), "{m:?}");
        // Intersected together they keep the union, not their overlap.
        let m = render(&spec(&[
            (Add, AiSource::Subject),
            (Intersect, AiSource::Skin),
            (Intersect, AiSource::Eyes),
        ]));
        assert!(m.iter().all(|v| (v - 1.0).abs() < 1e-6), "{m:?}");
    }

    #[test]
    fn parts_with_another_mode_or_edge_filters_combine_one_by_one() {
        use Combine::*;
        let mid = W as usize / 2;
        // Skin − Eyes: the eyes leave the mask.
        let m = render(&spec(&[(Add, AiSource::Skin), (Subtract, AiSource::Eyes)]));
        let p = planes();
        let (sk, ey) = (&p.0[&AiSource::Skin], &p.0[&AiSource::Eyes]);
        for x in 0..W as usize {
            assert!((m[x] - sk[x] * (1.0 - ey[x])).abs() < 1e-6);
        }
        assert!(m[W as usize - 1] < 0.02, "eyes left out");
        // An edge filter makes a part its own source again.
        let mut s = spec(&[(Add, AiSource::Skin), (Add, AiSource::Eyes)]);
        s.sources[1].edge.threshold = 0.01;
        let m = render(&s);
        assert!(m[mid] < 0.99, "combined one by one: {}", m[mid]);
        // Subject isn't a face part.
        assert_eq!(s.part_run(0), 1);
        assert_eq!(
            spec(&[(Add, AiSource::Subject), (Add, AiSource::Skin)]).part_run(0),
            1
        );
    }

    #[test]
    fn a_missing_part_counts_as_empty() {
        use Combine::*;
        // Lips aren't in this photo: Skin + Lips is Skin.
        let m = render(&spec(&[(Add, AiSource::Skin), (Add, AiSource::Lips)]));
        let p = planes();
        for (a, b) in m.iter().zip(&p.0[&AiSource::Skin]) {
            assert!((a - b).abs() < 1e-6);
        }
        // Intersecting with parts that are all missing clears the mask.
        let m = render(&spec(&[
            (Add, AiSource::Subject),
            (Intersect, AiSource::Lips),
            (Intersect, AiSource::Mouth),
        ]));
        assert!(m.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn legacy_face_loads_as_skin_and_parts_with_its_settings() {
        let json = r#"{"sources":[
            {"source":{"ai":"subject"}},
            {"combine":"subtract","source":{"ai":"face"},"edge":{"feather":0.01}}
        ],"invert":true}"#;
        let m: MaskSpec = serde_json::from_str(json).unwrap();
        assert!(m.invert);
        assert_eq!(m.sources.len(), 6);
        assert_eq!(m.sources[0].source, MaskSource::Ai(AiSource::Subject));
        for (item, a) in m.sources[1..].iter().zip(LEGACY_FACE) {
            assert_eq!(item.source, MaskSource::Ai(a));
            assert_eq!(item.combine, Combine::Subtract);
            assert_eq!(item.edge.feather, 0.01);
        }
        // Written back, it holds the parts, never "face".
        let back = serde_json::to_string(&m).unwrap();
        assert!(!back.contains("face"), "{back}");
        assert_eq!(serde_json::from_str::<MaskSpec>(&back).unwrap(), m);
    }

    #[test]
    fn unknown_sources_and_fields_are_still_refused() {
        for bad in [
            r#"{"sources":[{"source":{"ai":"nose"}}]}"#,
            r#"{"sources":[{"source":{"ai":"face"},"extra":1}]}"#,
            r#"{"sources":[],"extra":1}"#,
            r#"{"sources":[{"source":{"pen":{}}}]}"#,
        ] {
            assert!(serde_json::from_str::<MaskSpec>(bad).is_err(), "{bad}");
        }
    }
}
