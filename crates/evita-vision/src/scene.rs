//! The whole scene analysis (#106): faces → landmarks → parsing → matte →
//! pose, for a batch of photos.
//!
//! Each stage runs as one runner batch, so its model is loaded once for all
//! the photos and dropped before the next stage: one model in memory at a
//! time. A stage that fails for a photo records a short reason and the later
//! stages that need it are skipped for that photo; the others still run.

use crate::ai_masks::VisionMasks;
use crate::cache::{AnalysisCache, Entry, ImageId};
use crate::face::{FaceDetections, FaceDetector, YUNET_MODEL};
use crate::landmarks::{FaceLandmarker, FaceLandmarks};
use crate::matte::{MATTE_MODEL, Matte, MatteAnalyzer, PeopleMatte};
use crate::parsing::{FaceParser, FaceParsing};
use crate::pose::{PoseEstimator, Poses};
use crate::runner::{
    AnalyzeError, Analyzed, Analyzer, BatchReport, CancelToken, Photo, Runner, Source,
};
use evita_ml::ModelStore;
use std::collections::HashMap;

/// Landmarker presence below this: the mesh isn't usable (a hand, a print,
/// or a profile, which the landmarker isn't made for). Meshes and irises are
/// shown and used only above it.
pub const MIN_PRESENCE: f32 = 0.5;
/// A detection this confident is a face even when its mesh is unsure (a
/// profile), so it keeps its parsing masks (#134). The detector's false
/// positives on the public fixtures (a raised hand) score below it.
pub const SURE_FACE_SCORE: f32 = 0.85;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    Faces,
    Landmarks,
    Parsing,
    Matte,
    Pose,
}

impl Stage {
    pub const ALL: [Stage; 5] = [
        Stage::Faces,
        Stage::Landmarks,
        Stage::Parsing,
        Stage::Matte,
        Stage::Pose,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::Faces => "faces",
            Stage::Landmarks => "landmarks",
            Stage::Parsing => "parsing",
            Stage::Matte => "matte",
            Stage::Pose => "pose",
        }
    }
}

/// One stage's result for one photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageRun {
    pub stage: Stage,
    pub source: Source,
    /// Model loading excluded.
    pub seconds: f64,
}

/// Everything scene analysis found in one photo.
#[derive(Debug, Clone, Default)]
pub struct Scene {
    pub faces: Option<FaceDetections>,
    pub landmarks: Option<FaceLandmarks>,
    pub parsing: Option<Entry<FaceParsing>>,
    pub matte: Option<Entry<Matte>>,
    pub poses: Option<Poses>,
    pub runs: Vec<StageRun>,
    /// Stages without a result, with a short reason.
    pub failures: Vec<(Stage, String)>,
}

impl Scene {
    /// The photo's layer-mask sources (Skin, Subject, Background).
    pub fn masks(&self) -> VisionMasks {
        VisionMasks {
            parsing: self.parsing.clone(),
            landmarks: self.landmarks.clone(),
            min_presence: MIN_PRESENCE,
            matte: self.matte.clone(),
            faces: self.faces.clone(),
            poses: self.poses.clone(),
            ..Default::default()
        }
    }

    /// Analysis time for this photo, model loading excluded.
    pub fn seconds(&self) -> f64 {
        add_up(self.runs.iter().map(|r| r.seconds))
    }
}

/// One stage over the batch.
#[derive(Debug, Clone, PartialEq)]
pub struct StageLoad {
    pub stage: Stage,
    /// Model verification and session creation.
    pub seconds: f64,
    /// Backends that created a session (a CPU entry after a GPU one is a
    /// fallback).
    pub backends: Vec<&'static str>,
}

#[derive(Debug, Clone, Default)]
pub struct SceneReport {
    /// One per photo, in input order.
    pub scenes: Vec<Scene>,
    pub loads: Vec<StageLoad>,
}

impl SceneReport {
    pub fn load_seconds(&self) -> f64 {
        add_up(self.loads.iter().map(|l| l.seconds))
    }
}

/// Sum of seconds that is `0.0`, not `-0.0`, when nothing ran: `f64`'s `Sum`
/// starts from `-0.0`, which the editor showed as "-0.0 s" (v0.3.0-explore).
fn add_up(secs: impl Iterator<Item = f64>) -> f64 {
    secs.fold(0.0, |a, b| a + b)
}

/// Every model the scene analysis uses, in stage order.
pub const SCENE_MODELS: [&str; 5] = [
    crate::face::YUNET_MODEL,
    crate::landmarks::LANDMARKER_MODEL,
    crate::parsing::PARSING_MODEL,
    crate::matte::MATTE_MODEL,
    crate::pose::POSE_MODEL,
];

/// The scene models whose file isn't in the store's cache folder. Checks
/// presence only; [`ModelStore::load`] still verifies the hash.
pub fn missing_models(store: &ModelStore) -> Vec<&'static str> {
    SCENE_MODELS
        .into_iter()
        .filter(|m| !store.path_of(m).is_ok_and(|p| p.is_file()))
        .collect()
}

/// Short, user-facing reason a stage has no result.
fn reason(e: &AnalyzeError) -> String {
    let s = e.to_string();
    let s = s.lines().next().unwrap_or("").trim();
    if s.chars().count() > 160 {
        format!("{}…", s.chars().take(160).collect::<String>())
    } else {
        s.to_owned()
    }
}

/// Run every stage over `photos`. `progress` is called as each stage starts.
pub fn analyze_scenes(
    runner: &Runner,
    store: &ModelStore,
    cache: Option<&AnalysisCache>,
    photos: &[Photo<'_>],
    cancel: &CancelToken,
    mut progress: impl FnMut(Stage),
) -> SceneReport {
    let mut scenes = vec![Scene::default(); photos.len()];
    let mut loads = Vec::new();

    // Runs `a` on the photos `pick` selects; stores each result with `put`.
    #[expect(clippy::too_many_arguments, reason = "a local helper")]
    fn stage<A: Analyzer>(
        st: Stage,
        a: &A,
        ctx: (&Runner, &ModelStore, Option<&AnalysisCache>, &CancelToken),
        photos: &[Photo<'_>],
        scenes: &mut [Scene],
        loads: &mut Vec<StageLoad>,
        pick: impl Fn(&Scene) -> Result<(), String>,
        mut put: impl FnMut(&mut Scene, Entry<A::Meta>),
    ) {
        let (runner, store, cache, cancel) = ctx;
        let mut idx = Vec::new();
        for (i, s) in scenes.iter_mut().enumerate() {
            match pick(s) {
                Ok(()) => idx.push(i),
                Err(why) => s.failures.push((st, why)),
            }
        }
        if idx.is_empty() {
            return;
        }
        let sub: Vec<Photo<'_>> = idx.iter().map(|&i| photos[i]).collect();
        let BatchReport {
            results,
            loads: backends,
            load_seconds,
        } = runner.run_batch(a, store, cache, &sub, cancel);
        loads.push(StageLoad {
            stage: st,
            seconds: load_seconds,
            backends,
        });
        for (i, r) in idx.into_iter().zip(results) {
            let s = &mut scenes[i];
            match r {
                Ok(Analyzed {
                    entry,
                    source,
                    seconds,
                }) => {
                    s.runs.push(StageRun {
                        stage: st,
                        source,
                        seconds,
                    });
                    put(s, entry);
                }
                Err(e) => s.failures.push((st, reason(&e))),
            }
        }
    }

    let ctx = (runner, store, cache, cancel);
    let ids: Vec<ImageId> = photos.iter().map(|p| p.id.clone()).collect();
    let ok = |_: &Scene| Ok(());
    let cancelled = || cancel.is_cancelled();

    progress(Stage::Faces);
    stage(
        Stage::Faces,
        &FaceDetector::default(),
        ctx,
        photos,
        &mut scenes,
        &mut loads,
        ok,
        |s, e| s.faces = Some(e.meta),
    );

    let det_sha = store.sha256_of(YUNET_MODEL).map_err(|e| e.to_string());
    let faces_map = |scenes: &[Scene]| -> HashMap<ImageId, FaceDetections> {
        ids.iter()
            .zip(scenes)
            .filter_map(|(id, s)| Some((id.clone(), s.faces.clone()?)))
            .collect()
    };
    let needs_faces = |s: &Scene| {
        if s.faces.is_some() {
            Ok(())
        } else {
            Err("needs face detection".to_owned())
        }
    };

    if !cancelled()
        && let Ok(sha) = &det_sha
    {
        progress(Stage::Landmarks);
        let a = FaceLandmarker::new(sha, faces_map(&scenes));
        stage(
            Stage::Landmarks,
            &a,
            ctx,
            photos,
            &mut scenes,
            &mut loads,
            needs_faces,
            |s, e| s.landmarks = Some(e.meta),
        );
        progress(Stage::Parsing);
        let landmarks_map: HashMap<ImageId, FaceLandmarks> = ids
            .iter()
            .zip(&scenes)
            .filter_map(|(id, s)| Some((id.clone(), s.landmarks.clone()?)))
            .collect();
        let lm_version = FaceLandmarker::new(sha, HashMap::new()).preproc_version();
        let a = FaceParser::new(sha, faces_map(&scenes)).with_landmarks(lm_version, landmarks_map);
        stage(
            Stage::Parsing,
            &a,
            ctx,
            photos,
            &mut scenes,
            &mut loads,
            needs_faces,
            |s, e| s.parsing = Some(e),
        );
    }

    if !cancelled() {
        progress(Stage::Matte);
        // With the detector: a matte run per person in groups (#131).
        if let Ok(sha) = &det_sha {
            stage(
                Stage::Matte,
                &PeopleMatte::new(sha, faces_map(&scenes)),
                ctx,
                photos,
                &mut scenes,
                &mut loads,
                ok,
                |s, e| s.matte = Some(e),
            );
        } else {
            stage(
                Stage::Matte,
                &MatteAnalyzer,
                ctx,
                photos,
                &mut scenes,
                &mut loads,
                ok,
                |s, e| s.matte = Some(e),
            );
        }
    }

    let matte_sha = store.sha256_of(MATTE_MODEL).map_err(|e| e.to_string());
    if !cancelled()
        && let (Ok(m_sha), Ok(d_sha)) = (&matte_sha, &det_sha)
    {
        progress(Stage::Pose);
        // A photo whose face detection failed still gets poses: the boxes
        // then come from the matte alone.
        let inputs = ids
            .iter()
            .zip(photos.iter().zip(&scenes))
            .filter_map(|(id, (p, s))| {
                let faces = s.faces.clone().unwrap_or(FaceDetections {
                    width: p.image.width(),
                    height: p.image.height(),
                    faces: Vec::new(),
                });
                Some((id.clone(), (s.matte.clone()?, faces)))
            })
            .collect();
        let a = PoseEstimator::new(m_sha, d_sha, inputs);
        stage(
            Stage::Pose,
            &a,
            ctx,
            photos,
            &mut scenes,
            &mut loads,
            |s| {
                if s.matte.is_some() {
                    Ok(())
                } else {
                    Err("needs the matte".to_owned())
                }
            },
            |s, e| s.poses = Some(e.meta),
        );
    }

    // Stages that never ran (cancelled, or a model hash missing).
    for s in &mut scenes {
        for st in Stage::ALL {
            let has = s.runs.iter().any(|r| r.stage == st);
            let failed = s.failures.iter().any(|f| f.0 == st);
            if !has && !failed {
                let why = if cancelled() {
                    "cancelled".to_owned()
                } else {
                    match (st, &det_sha, &matte_sha) {
                        (Stage::Landmarks | Stage::Parsing | Stage::Pose, Err(e), _) => {
                            format!("model unavailable: {e}")
                        }
                        (Stage::Pose, _, Err(e)) => format!("model unavailable: {e}"),
                        _ => "not run".to_owned(),
                    }
                };
                s.failures.push((st, why));
            }
        }
        s.failures.sort_by_key(|f| f.0);
    }

    SceneReport { scenes, loads }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_are_one_short_line() {
        let e = AnalyzeError::Output(format!("first line {}\nsecond", "x".repeat(400)));
        let r = reason(&e);
        assert!(!r.contains('\n'));
        assert!(r.chars().count() <= 161);
        assert!(r.ends_with('…'));
        assert_eq!(reason(&AnalyzeError::Cancelled), "cancelled");
    }

    #[test]
    fn nothing_ran_is_zero_not_negative_zero() {
        assert!(Scene::default().seconds().is_sign_positive());
        assert!(SceneReport::default().load_seconds().is_sign_positive());
        assert_eq!(format!("{:.1}", Scene::default().seconds()), "0.0");
    }

    #[test]
    fn missing_models_lists_what_the_folder_lacks() {
        let manifest =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/manifest.toml");
        let manifest = evita_ml::Manifest::load(&manifest).unwrap();
        let dir = std::env::temp_dir().join(format!("evita-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let store = ModelStore::new(manifest, &dir);
        assert_eq!(missing_models(&store), SCENE_MODELS);
        // Presence only: a placeholder counts as installed here; `load`
        // still rejects it on the hash.
        std::fs::write(store.path_of(crate::face::YUNET_MODEL).unwrap(), b"x").unwrap();
        assert_eq!(missing_models(&store), &SCENE_MODELS[1..]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stage_names_are_stable() {
        let names: Vec<_> = Stage::ALL.iter().map(|s| s.name()).collect();
        assert_eq!(names, ["faces", "landmarks", "parsing", "matte", "pose"]);
    }
}
