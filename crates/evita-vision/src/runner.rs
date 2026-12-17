//! Runs one analysis model over a batch of photos (#100, #40; docs/security.md T8).
//!
//! - **Cache first.** A photo whose result is cached never loads the model.
//! - **One model at a time, model by model.** The caller runs analyser A over
//!   every queued photo, then analyser B. Within a batch the session stays alive
//!   (DirectML session creation costs ~0.35 s, ADR-0002); every session is
//!   dropped when the batch returns, so nothing stays resident afterwards.
//! - **Fallback ladder.** On the GPU backend an out-of-memory error retries with
//!   the analyser's next smaller tile. When the tiles run out, or on any other
//!   GPU failure, the photo runs on the CPU. A lost device (Vega 10 gfx timeout,
//!   DXGI device removed) also sends the rest of the batch to the CPU.
//! - **Cancel** between photos and inside analysers (between tiles). A cancelled
//!   photo is never cached, so no partial entry exists.

use crate::cache::{AnalysisCache, CacheKey, Entry, ImageId, Lookup};
use evita_core::ImageF32;
use evita_ml::{
    BackendKind, FailureKind, InferError, InferenceBackend, ModelStore, Session, VerifiedModel,
};
use serde::{Serialize, de::DeserializeOwned};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use thiserror::Error;

/// A photo to analyse: its content id and the upright decoded pixels.
#[derive(Debug, Clone, Copy)]
pub struct Photo<'a> {
    pub id: &'a ImageId,
    pub image: &'a ImageF32,
}

/// Shared cancel flag; clone it into the UI thread.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
    /// For analysers: `?` this between tiles.
    pub fn check(&self) -> Result<(), AnalyzeError> {
        if self.is_cancelled() {
            Err(AnalyzeError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// What an analyser gets besides the session and the photo.
#[derive(Debug, Clone, Copy)]
pub struct RunCtx<'a> {
    /// Largest tile side to use for this attempt.
    pub tile: u32,
    /// Name of the backend running the session (`cpu`, `directml`, `webgpu`).
    pub backend: &'static str,
    pub cancel: &'a CancelToken,
}

#[derive(Debug, Error)]
pub enum AnalyzeError {
    #[error(transparent)]
    Infer(#[from] InferError),
    #[error("cancelled")]
    Cancelled,
    #[error("model output: {0}")]
    Output(String),
    #[error("model unavailable: {0}")]
    ModelUnavailable(String),
}

impl AnalyzeError {
    pub fn kind(&self) -> FailureKind {
        match self {
            Self::Infer(e) => e.kind(),
            _ => FailureKind::Other,
        }
    }
}

/// One analysis task backed by one model (face detection, parsing, matte, ...).
pub trait Analyzer {
    type Meta: Serialize + DeserializeOwned;
    /// Cache task name, e.g. `face-detect`.
    fn task(&self) -> &str;
    /// Model name in `models/manifest.toml`.
    fn model(&self) -> &str;
    /// Bump when pre- or post-processing changes the result for the same model.
    fn preproc_version(&self) -> u32;
    /// Tile sides to try on the GPU, largest first. The CPU uses the first.
    fn tiles(&self) -> &[u32];
    fn analyze(
        &self,
        session: &mut dyn Session,
        photo: &Photo<'_>,
        ctx: &RunCtx<'_>,
    ) -> Result<Entry<Self::Meta>, AnalyzeError>;
}

/// Where a result came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Cache,
    Computed { backend: &'static str, tile: u32 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Analyzed<T> {
    pub entry: Entry<T>,
    pub source: Source,
}

#[derive(Debug)]
pub struct BatchReport<T> {
    /// One result per photo, in input order.
    pub results: Vec<Result<Analyzed<T>, AnalyzeError>>,
    /// Backend names of every session created, in order (for tests and logs).
    pub loads: Vec<&'static str>,
}

#[derive(Debug)]
pub struct Runner {
    gpu: Option<Box<dyn InferenceBackend>>,
    cpu: Box<dyn InferenceBackend>,
}

impl Runner {
    /// `gpu = None` runs everything on `cpu`.
    pub fn new(gpu: Option<Box<dyn InferenceBackend>>, cpu: Box<dyn InferenceBackend>) -> Self {
        Self { gpu, cpu }
    }

    /// Backend from `EVITA_BACKEND` (CPU by default) with the ONNX Runtime CPU
    /// backend as the fallback.
    pub fn from_env() -> Result<Self, InferError> {
        let kind = BackendKind::from_env()?;
        let cpu = BackendKind::Cpu.create()?;
        let gpu = match kind {
            BackendKind::Cpu => None,
            k => Some(k.create()?),
        };
        Ok(Self::new(gpu, cpu))
    }

    pub fn run_batch<A: Analyzer>(
        &self,
        analyzer: &A,
        store: &ModelStore,
        cache: Option<&AnalysisCache>,
        photos: &[Photo<'_>],
        cancel: &CancelToken,
    ) -> BatchReport<A::Meta> {
        let mut b = Batch {
            runner: self,
            store,
            model: None,
            model_err: None,
            gpu: None,
            gpu_dead: self.gpu.is_none(),
            tile_floor: 0,
            cpu: None,
            loads: Vec::new(),
        };
        let sha = store.sha256_of(analyzer.model());
        let results = photos
            .iter()
            .map(|photo| {
                cancel.check()?;
                let key = match &sha {
                    Ok(sha) => CacheKey {
                        image: photo.id.clone(),
                        task: analyzer.task().into(),
                        model_sha256: sha.clone(),
                        preproc_version: analyzer.preproc_version(),
                    },
                    Err(e) => return Err(AnalyzeError::ModelUnavailable(e.to_string())),
                };
                if let Some(c) = cache
                    && let Lookup::Hit(entry) = c.get(&key)
                {
                    return Ok(Analyzed {
                        entry,
                        source: Source::Cache,
                    });
                }
                let (entry, source) = b.compute(analyzer, photo, cancel)?;
                if let Some(c) = cache
                    && let Err(e) = c.put(&key, &entry)
                {
                    log::warn!("analysis cache: could not store {} result: {e}", key.task);
                }
                Ok(Analyzed { entry, source })
            })
            .collect();
        // `b` drops here with every session: nothing stays resident.
        BatchReport {
            results,
            loads: std::mem::take(&mut b.loads),
        }
    }
}

struct Batch<'r> {
    runner: &'r Runner,
    store: &'r ModelStore,
    model: Option<VerifiedModel>,
    model_err: Option<String>,
    gpu: Option<Box<dyn Session>>,
    /// No GPU, or it failed to load the model or lost its device in this batch.
    gpu_dead: bool,
    /// Tiles before this index ran out of memory earlier in the batch; later
    /// photos start here instead of failing at the same sizes again.
    tile_floor: usize,
    cpu: Option<Box<dyn Session>>,
    loads: Vec<&'static str>,
}

impl Batch<'_> {
    fn model(&mut self, name: &str) -> Result<&VerifiedModel, AnalyzeError> {
        if self.model.is_none() && self.model_err.is_none() {
            match self.store.load(name) {
                Ok(m) => self.model = Some(m),
                Err(e) => self.model_err = Some(e.to_string()),
            }
        }
        match (&self.model, &self.model_err) {
            (Some(m), _) => Ok(m),
            (_, Some(e)) => Err(AnalyzeError::ModelUnavailable(e.clone())),
            _ => unreachable!("model or error set above"),
        }
    }

    fn compute<A: Analyzer>(
        &mut self,
        a: &A,
        photo: &Photo<'_>,
        cancel: &CancelToken,
    ) -> Result<(Entry<A::Meta>, Source), AnalyzeError> {
        self.model(a.model())?;
        let first_tile = a.tiles().first().copied().unwrap_or(0);

        if !self.gpu_dead
            && let Some(backend) = self.runner.gpu.as_deref()
        {
            for (i, &tile) in a.tiles().iter().enumerate().skip(self.tile_floor) {
                if self.gpu.is_none() {
                    let model = self.model.as_ref().expect("loaded above");
                    match backend.load(model) {
                        Ok(s) => {
                            self.loads.push(backend.name());
                            self.gpu = Some(s);
                        }
                        Err(e) => {
                            log::warn!(
                                "analysis: {} could not load {}; using the CPU: {e}",
                                backend.name(),
                                a.model()
                            );
                            self.gpu_dead = true;
                            break;
                        }
                    }
                }
                let session = self.gpu.as_deref_mut().expect("loaded above");
                let ctx = RunCtx {
                    tile,
                    backend: backend.name(),
                    cancel,
                };
                match a.analyze(session, photo, &ctx) {
                    Ok(e) => {
                        return Ok((
                            e,
                            Source::Computed {
                                backend: backend.name(),
                                tile,
                            },
                        ));
                    }
                    Err(AnalyzeError::Cancelled) => return Err(AnalyzeError::Cancelled),
                    Err(e) => {
                        // A failed run may leave the session's arena in any state:
                        // drop it to free GPU memory before retrying.
                        self.gpu = None;
                        match e.kind() {
                            FailureKind::OutOfMemory => {
                                log::info!(
                                    "analysis: {} out of memory at tile {tile}; trying smaller",
                                    a.model()
                                );
                                self.tile_floor = i + 1;
                                continue;
                            }
                            FailureKind::DeviceLost => {
                                log::warn!(
                                    "analysis: GPU device lost; the rest of this batch runs on the CPU"
                                );
                                self.gpu_dead = true;
                            }
                            FailureKind::Other => {
                                log::warn!("analysis: {} failed on the GPU: {e}", a.model());
                            }
                        }
                        break;
                    }
                }
            }
            self.gpu = None;
        }

        cancel.check()?;
        if self.cpu.is_none() {
            let model = self.model.as_ref().expect("loaded above");
            let s = self.runner.cpu.load(model)?;
            self.loads.push(self.runner.cpu.name());
            self.cpu = Some(s);
        }
        let session = self.cpu.as_deref_mut().expect("loaded above");
        let backend = self.runner.cpu.name();
        let ctx = RunCtx {
            tile: first_tile,
            backend,
            cancel,
        };
        let e = a.analyze(session, photo, &ctx)?;
        Ok((
            e,
            Source::Computed {
                backend,
                tile: first_tile,
            },
        ))
    }
}
