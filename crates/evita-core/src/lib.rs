//! Core types for Evita: linear-light image buffers, color conversion, and the
//! non-destructive edit graph (parameters only, never pixel deltas; whole-image
//! ops plus local layers whose brush masks are stored as strokes), and the project / preset file formats.
#![forbid(unsafe_code)]

pub mod color;
pub mod edge;
pub mod edit;
pub mod image;
pub mod layer;
pub mod mask;
pub mod project;
pub mod replace;
pub mod spot;

pub use edge::Edge;
pub use edit::{EditGraph, EditOp, EffectId};
pub use image::ImageF32;
pub use layer::{
    AiMasks, AiSource, BUILT_IN_LAYER_IDS, Combine, EVERYWHERE, EditStack, LEGACY_FACE, Layer,
    LayerId, MaskItem, MaskSource, MaskSpec, NoAiMasks, SKIN_SMOOTH, SourceRaster, SourceRows,
    smooths_detected_skin,
};
pub use mask::{Mask, Stroke};
pub use project::{Autosave, Preset, Project, ProjectError, ProjectImage, Recovered};
pub use spot::{Spot, SpotMode};
