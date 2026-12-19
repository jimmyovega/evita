//! Scene analysis (faces, landmarks, parsing, pose, matte), run once per photo
//! and cached (M3, #100). Every slider afterwards is a cheap GPU pass over the
//! cached results.
//!
//! - [`face`]: face detection (YuNet): boxes, five keypoints, scores.
//! - [`landmarks`]: 478 face landmarks + iris (MediaPipe Face Landmarker).
//! - [`parsing`]: face and skin parsing, 19 classes (BiSeNet), and the skin mask.
//! - [`matte`]: person matte, soft subject alpha (MODNet).
//! - [`pose`]: whole-body pose, 133 keypoints per person (DWPose).
//! - [`scene`]: all of the above for a batch of photos, one model at a time.
//! - [`ai_masks`]: the cached results as layer-mask sources ([`VisionMasks`]).
//! - [`geom`]: coordinate mapping (EXIF orientation, letterbox, aligned crops).
//! - [`preprocess`]: image → model input tensor through one tested warp.
//! - [`mask`]: soft masks stored as u8 at analysis resolution.
//! - [`cache`]: the on-disk analysis cache (docs/security.md T2).
//! - [`runner`]: one model at a time over a batch, with tile and CPU fallback (T8).
#![forbid(unsafe_code)]

pub mod ai_masks;
pub mod cache;
pub mod face;
pub mod geom;
pub mod landmarks;
pub mod mask;
pub mod matte;
pub mod parsing;
pub mod people;
pub mod pose;
pub mod preprocess;
pub mod refine;
pub mod runner;
pub mod scene;

pub use ai_masks::VisionMasks;
pub use cache::{AnalysisCache, CacheKey, Entry, ImageId, Lookup};
pub use face::{FACE_DETECT_TASK, Face, FaceDetections, FaceDetector, YUNET_MODEL};
pub use geom::{Affine, Letterbox, Orientation, Point, Rect};
pub use landmarks::{
    CROP_SCALE, FaceLandmarker, FaceLandmarks, FaceMesh, Iris, LANDMARKER_MODEL, LANDMARKS_TASK,
    MESH_POINTS, face_crop,
};
pub use mask::MaskPlane;
pub use matte::{MATTE_MODEL, MATTE_TASK, Matte, MatteAnalyzer, PeopleMatte, REF_SIDE, matte_mask};
pub use parsing::{
    FACE, FaceParser, FaceParsing, PARSE_CROP_SCALE, PARSING_MODEL, PARSING_TASK, ParsedFace,
    Region, SKIN, parse_crop, region_mask,
};
pub use pose::{
    POSE_MODEL, POSE_POINTS, POSE_TASK, PersonPose, PersonRegion, PoseEstimator, Poses, VISIBLE,
    person_boxes, pose_crop,
};
pub use preprocess::{InputSpec, box_downscale, warp_to_tensor};
pub use runner::{
    AnalyzeError, Analyzed, Analyzer, BatchReport, CancelToken, Photo, RunCtx, Runner, Source,
};
pub use scene::{
    MIN_PRESENCE, SCENE_MODELS, Scene, SceneReport, Stage, StageLoad, StageRun, analyze_scenes,
    missing_models,
};
