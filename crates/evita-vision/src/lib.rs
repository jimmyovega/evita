//! Scene analysis (faces, landmarks, parsing, pose, matte), run once per photo
//! and cached (M3, #100). Every slider afterwards is a cheap GPU pass over the
//! cached results.
//!
//! - [`geom`]: coordinate mapping (EXIF orientation, letterbox, aligned crops).
//! - [`preprocess`]: image → model input tensor through one tested warp.
//! - [`mask`]: soft masks stored as u8 at analysis resolution.
//! - [`cache`]: the on-disk analysis cache (docs/security.md T2).
//! - [`runner`]: one model at a time over a batch, with tile and CPU fallback (T8).
#![forbid(unsafe_code)]

pub mod cache;
pub mod geom;
pub mod mask;
pub mod preprocess;
pub mod runner;

pub use cache::{AnalysisCache, CacheKey, Entry, ImageId, Lookup};
pub use geom::{Affine, Letterbox, Orientation, Point, Rect};
pub use mask::MaskPlane;
pub use preprocess::{InputSpec, warp_to_tensor};
pub use runner::{
    AnalyzeError, Analyzed, Analyzer, BatchReport, CancelToken, Photo, RunCtx, Runner, Source,
};
