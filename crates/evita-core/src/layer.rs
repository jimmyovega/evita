//! Local adjustment layers (#91): global ops plus an ordered list of layers,
//! each with its own mask and its own ops.
//!
//! A layer's mask is a [`MaskSpec`]: sources combined in order with add,
//! subtract or intersect, then optionally inverted. Sources are painted brush
//! strokes ([`crate::mask::Mask`]) or AI masks *by reference* ([`AiSource`]):
//! the pixels of an AI mask come from scene analysis at render time through
//! [`AiMasks`], never from the project file. An AI source that has no mask
//! yet renders as empty.
//!
//! Rendering (in `evita-effects`) applies the global ops to the whole image,
//! then each visible layer in order; every op of a layer is limited by that
//! layer's mask, exactly as an M2 op with a brush mask was.

use crate::mask::{Frame, Mask, MaskError};
use crate::{EditOp, project::MAX_STRING};
use serde::{Deserialize, Serialize};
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
    #[error(transparent)]
    Mask(#[from] MaskError),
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
/// (#83 subject/background, #103 skin), computed per photo and cached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiSource {
    Subject,
    Background,
    Skin,
}

impl AiSource {
    pub const ALL: [AiSource; 3] = [AiSource::Subject, AiSource::Background, AiSource::Skin];

    pub fn label(self) -> &'static str {
        match self {
            AiSource::Subject => "Subject",
            AiSource::Background => "Background",
            AiSource::Skin => "Skin",
        }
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
}

/// A layer's mask: sources combined in order from nothing, then inverted if
/// asked. No sources selects nothing (everything when inverted).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskSpec {
    #[serde(default)]
    pub sources: Vec<MaskItem>,
    #[serde(default)]
    pub invert: bool,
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

impl MaskSpec {
    /// A mask made of one brush source.
    pub fn from_brush(mask: Mask) -> Self {
        Self {
            sources: vec![MaskItem {
                combine: Combine::Add,
                source: MaskSource::Brush(mask),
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

    /// The brush source strokes go into, adding an empty one at the front
    /// (combine: add) if there is none.
    pub fn brush_mut(&mut self) -> &mut Mask {
        let i = match self.brush_index() {
            Some(i) => i,
            None => {
                self.sources.insert(
                    0,
                    MaskItem {
                        combine: Combine::Add,
                        source: MaskSource::Brush(Mask::default()),
                    },
                );
                0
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
    /// available (it counts as empty).
    pub fn source_rasters(&self, frame: Frame, ai: &dyn AiMasks) -> Vec<Option<Vec<f32>>> {
        self.sources
            .iter()
            .map(|s| match &s.source {
                MaskSource::Brush(m) => Some(m.rasterize_region(frame)),
                MaskSource::Ai(a) => ai.raster(*a, frame).filter(|r| r.len() == frame.len()),
            })
            .collect()
    }

    /// Combine per-source values into `out` (all the same length; a `None`
    /// source is empty). Works on any matching window of the rasters, e.g. a
    /// few rows while a stroke is painted.
    pub fn combine_into(&self, sources: &[Option<&[f32]>], out: &mut [f32]) {
        assert_eq!(sources.len(), self.sources.len(), "one raster per source");
        out.fill(0.0);
        for (item, r) in self.sources.iter().zip(sources) {
            match r {
                Some(r) => {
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
        }
    }

    /// The combined mask for the part of the image `frame` covers.
    pub fn rasterize_region(&self, frame: Frame, ai: &dyn AiMasks) -> Vec<f32> {
        let rasters = self.source_rasters(frame, ai);
        let refs: Vec<Option<&[f32]>> = rasters.iter().map(|r| r.as_deref()).collect();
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
    Ok(())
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

    #[test]
    fn combining_a_window_matches_the_whole() {
        let f = Frame::whole(50, 30);
        let mut spec = MaskSpec::from_brush(dot(0.3, 0.3, 0.2));
        spec.sources.push(MaskItem {
            combine: Combine::Subtract,
            source: MaskSource::Brush(dot(0.4, 0.3, 0.1)),
        });
        let whole = spec.rasterize_region(f, &NoAiMasks);
        let rs = spec.source_rasters(f, &NoAiMasks);
        let (y0, y1) = (5usize, 17usize);
        let rows: Vec<Option<&[f32]>> = rs
            .iter()
            .map(|r| r.as_deref().map(|r| &r[y0 * 50..y1 * 50]))
            .collect();
        let mut out = vec![0.0; (y1 - y0) * 50];
        spec.combine_into(&rows, &mut out);
        assert_eq!(out, whole[y0 * 50..y1 * 50]);
    }

    #[test]
    fn brush_mut_adds_one_brush_source_at_the_front() {
        let mut spec = MaskSpec {
            sources: vec![MaskItem {
                combine: Combine::Add,
                source: MaskSource::Ai(AiSource::Subject),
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
        assert_eq!(spec.brush_index(), Some(0));
        assert_eq!(spec.brush().unwrap().strokes.len(), 2);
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
                source: MaskSource::Ai(AiSource::Skin)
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
