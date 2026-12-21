//! Runner lifecycle, fallback and cache behaviour (#100, #40).
//!
//! Real ONNX Runtime (CPU) with a generated model for the cache paths; a
//! scripted fake backend for out-of-memory, device-lost and cancel, which
//! can't be triggered on demand on real hardware.

use evita_core::ImageF32;
use evita_ml::{
    InferError, InferenceBackend, Session, Tensor, TensorSpec, VerifiedModel,
    testmodel::{AffineModel, TestStore},
};
use evita_vision::{
    Affine, AnalysisCache, AnalyzeError, Analyzer, CancelToken, Entry, ImageId, InputSpec,
    MaskPlane, Photo, RunCtx, Runner, Source, warp_to_tensor,
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MeanMeta {
    mean: f32,
}

/// Warps the photo into a `tile x tile` tensor, runs the model, reports the
/// output mean and a mask of the first output channel.
struct MeanAnalyzer {
    model: &'static str,
    tiles: Vec<u32>,
    /// Cancel the token when this analyse call starts (for the cancel test).
    cancel_at: Option<(usize, CancelToken)>,
    seen: AtomicUsize,
}

impl MeanAnalyzer {
    fn new(model: &'static str, tiles: &[u32]) -> Self {
        Self {
            model,
            tiles: tiles.to_vec(),
            cancel_at: None,
            seen: AtomicUsize::new(0),
        }
    }
}

impl Analyzer for MeanAnalyzer {
    type Meta = MeanMeta;
    fn task(&self) -> &str {
        "test-mean"
    }
    fn model(&self) -> &str {
        self.model
    }
    fn preproc_version(&self) -> u32 {
        1
    }
    fn tiles(&self) -> &[u32] {
        &self.tiles
    }
    fn analyze(
        &self,
        session: &mut dyn Session,
        photo: &Photo<'_>,
        ctx: &RunCtx<'_>,
    ) -> Result<Entry<MeanMeta>, AnalyzeError> {
        let n = self.seen.fetch_add(1, Ordering::SeqCst);
        if let Some((at, tok)) = &self.cancel_at
            && *at == n
        {
            tok.cancel();
        }
        ctx.cancel.check()?;
        let t = ctx.tile;
        let spec = InputSpec {
            width: t,
            height: t,
            bgr: false,
            srgb: false,
            range: 1.0,
            mean: [0.0; 3],
            std: [1.0; 3],
            pad: 0.0,
        };
        let scale = f64::from(t) / f64::from(photo.image.width().max(photo.image.height()));
        let x = warp_to_tensor(
            photo.image,
            &Affine::scale_translate(scale, scale, 0.0, 0.0),
            &spec,
        )?;
        let y = session.run(&[x])?.remove(0);
        let d = y.data();
        let mean = d.iter().sum::<f32>() / d.len() as f32;
        let plane = (t * t) as usize;
        let mask = MaskPlane::from_unit_f32(t, t, &d[..plane])
            .map_err(|e| AnalyzeError::Output(e.to_string()))?;
        Ok(Entry {
            meta: MeanMeta { mean },
            planes: vec![mask],
        })
    }
}

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "evita-vision-runner-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn photos(n: usize) -> Vec<(ImageId, ImageF32)> {
    (0..n)
        .map(|i| {
            let mut img = ImageF32::new(24, 16).unwrap();
            for y in 0..16 {
                for x in 0..24 {
                    let v = (x + y + i as u32) as f32 / 64.0;
                    img.set(x, y, [v, v * 0.5, 0.1, 1.0]);
                }
            }
            (ImageId::of_bytes(format!("photo {i}").as_bytes()), img)
        })
        .collect()
}

fn refs(p: &[(ImageId, ImageF32)]) -> Vec<Photo<'_>> {
    p.iter().map(|(id, image)| Photo { id, image }).collect()
}

fn cpu_runner() -> Runner {
    Runner::new(None, evita_ml::BackendKind::Cpu.create().unwrap())
}

#[test]
fn cache_hit_is_identical_and_loads_nothing() {
    let model = AffineModel::default().to_onnx();
    let ts = TestStore::new("vision-cache", &[("mean", &model)]);
    let dir = TempDir::new("cache");
    let cache = AnalysisCache::open(&dir.0).unwrap();
    let a = MeanAnalyzer::new("mean", &[8]);
    let p = photos(3);
    let runner = cpu_runner();
    let tok = CancelToken::default();

    let first = runner.run_batch(&a, &ts.store, Some(&cache), &refs(&p), &tok);
    assert_eq!(first.loads, ["cpu"], "one session for the whole batch");
    let first: Vec<_> = first.results.into_iter().map(Result::unwrap).collect();
    assert!(first.iter().all(|r| r.source
        == Source::Computed {
            backend: "cpu",
            tile: 8
        }));

    let second = runner.run_batch(&a, &ts.store, Some(&cache), &refs(&p), &tok);
    assert!(second.loads.is_empty(), "cache hits never load the model");
    for (f, s) in first.iter().zip(second.results) {
        let s = s.unwrap();
        assert_eq!(s.source, Source::Cache);
        assert_eq!(s.entry, f.entry);
    }
}

#[test]
fn new_model_sha_invalidates() {
    let dir = TempDir::new("sha");
    let cache = AnalysisCache::open(&dir.0).unwrap();
    let a = MeanAnalyzer::new("mean", &[8]);
    let p = photos(1);
    let tok = CancelToken::default();
    let runner = cpu_runner();

    let v1 = AffineModel::default().to_onnx();
    let ts1 = TestStore::new("vision-sha1", &[("mean", &v1)]);
    let r1 = runner.run_batch(&a, &ts1.store, Some(&cache), &refs(&p), &tok);
    let m1 = r1
        .results
        .into_iter()
        .next()
        .unwrap()
        .unwrap()
        .entry
        .meta
        .mean;

    let v2 = AffineModel {
        scale: 3.0,
        ..AffineModel::default()
    }
    .to_onnx();
    let ts2 = TestStore::new("vision-sha2", &[("mean", &v2)]);
    let r2 = runner.run_batch(&a, &ts2.store, Some(&cache), &refs(&p), &tok);
    assert_eq!(r2.loads, ["cpu"], "updated model recomputes");
    let m2 = r2
        .results
        .into_iter()
        .next()
        .unwrap()
        .unwrap()
        .entry
        .meta
        .mean;
    assert_ne!(m1, m2);
}

#[test]
fn missing_model_fails_per_photo_but_serves_hits() {
    let model = AffineModel::default().to_onnx();
    let ts = TestStore::new("vision-missing", &[("mean", &model)]);
    let dir = TempDir::new("missing");
    let cache = AnalysisCache::open(&dir.0).unwrap();
    let a = MeanAnalyzer::new("mean", &[8]);
    let p = photos(2);
    let tok = CancelToken::default();
    let runner = cpu_runner();
    // Cache photo 0 only.
    runner.run_batch(&a, &ts.store, Some(&cache), &refs(&p[..1]), &tok);
    fs::remove_file(ts.dir().join("mean.onnx")).unwrap();

    let r = runner.run_batch(&a, &ts.store, Some(&cache), &refs(&p), &tok);
    assert_eq!(r.results[0].as_ref().unwrap().source, Source::Cache);
    assert!(matches!(
        r.results[1],
        Err(AnalyzeError::ModelUnavailable(_))
    ));

    let unknown = MeanAnalyzer::new("nope", &[8]);
    let r = runner.run_batch(&unknown, &ts.store, Some(&cache), &refs(&p), &tok);
    assert!(
        r.results
            .iter()
            .all(|r| matches!(r, Err(AnalyzeError::ModelUnavailable(_))))
    );
}

// ---- Scripted fake backend ---------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum Fail {
    /// Out of memory when the input side exceeds this.
    OomAbove(usize),
    /// Device lost on this run (counted across all sessions of the backend).
    LostOnRun(usize),
    /// Every run fails with an unclassified error.
    Always,
    Never,
}

#[derive(Debug)]
struct FakeBackend {
    name: &'static str,
    fail: Fail,
    runs: Arc<AtomicUsize>,
    live: Arc<AtomicUsize>,
}

impl FakeBackend {
    fn new(name: &'static str, fail: Fail, live: &Arc<AtomicUsize>) -> Box<Self> {
        Box::new(Self {
            name,
            fail,
            runs: Arc::default(),
            live: live.clone(),
        })
    }
}

#[derive(Debug)]
struct FakeSession {
    backend: &'static str,
    fail: Fail,
    runs: Arc<AtomicUsize>,
    live: Arc<AtomicUsize>,
    specs: Vec<TensorSpec>,
}

impl Drop for FakeSession {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

impl InferenceBackend for FakeBackend {
    fn name(&self) -> &'static str {
        self.name
    }
    fn load(&self, _model: &VerifiedModel) -> Result<Box<dyn Session>, InferError> {
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(FakeSession {
            backend: self.name,
            fail: self.fail,
            runs: self.runs.clone(),
            live: self.live.clone(),
            specs: vec![TensorSpec {
                name: "x".into(),
                shape: vec![None; 4],
            }],
        }))
    }
}

impl Session for FakeSession {
    fn model(&self) -> &str {
        "fake"
    }
    fn inputs(&self) -> &[TensorSpec] {
        &self.specs
    }
    fn outputs(&self) -> &[TensorSpec] {
        &self.specs
    }
    fn run(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>, InferError> {
        let n = self.runs.fetch_add(1, Ordering::SeqCst);
        let side = inputs[0].shape()[3];
        let err = |reason: &str| InferError::Run {
            backend: self.backend,
            model: "fake".into(),
            reason: reason.into(),
        };
        match self.fail {
            Fail::OomAbove(max) if side > max => Err(err("Failed to allocate memory (0x8007000E)")),
            Fail::LostOnRun(k) if n == k => Err(err("DXGI_ERROR_DEVICE_REMOVED 0x887A0005")),
            Fail::Always => Err(err("unsupported operator")),
            _ => Ok(inputs.to_vec()),
        }
    }
}

fn fake_store() -> TestStore {
    TestStore::new(
        "vision-fake",
        &[("mean", b"not parsed by the fake backend")],
    )
}

struct Rig {
    live: Arc<AtomicUsize>,
    runner: Runner,
}

fn rig(gpu: Fail) -> Rig {
    let live = Arc::new(AtomicUsize::new(0));
    let runner = Runner::new(
        Some(FakeBackend::new("fake-gpu", gpu, &live)),
        FakeBackend::new("fake-cpu", Fail::Never, &live),
    );
    Rig { live, runner }
}

#[test]
fn out_of_memory_steps_down_tiles() {
    let ts = fake_store();
    let r = rig(Fail::OomAbove(256));
    let a = MeanAnalyzer::new("mean", &[1024, 512, 256]);
    let p = photos(2);
    let rep = r
        .runner
        .run_batch(&a, &ts.store, None, &refs(&p), &CancelToken::default());
    for res in &rep.results {
        assert_eq!(
            res.as_ref().unwrap().source,
            Source::Computed {
                backend: "fake-gpu",
                tile: 256
            }
        );
    }
    // Photo 1 steps 1024, 512, 256; photo 2 starts at 256 on the same session.
    assert_eq!(rep.loads, ["fake-gpu", "fake-gpu", "fake-gpu"]);
    assert_eq!(r.live.load(Ordering::SeqCst), 0, "no session left resident");
}

#[test]
fn out_of_tiles_falls_back_to_cpu() {
    let ts = fake_store();
    let r = rig(Fail::OomAbove(64));
    let a = MeanAnalyzer::new("mean", &[512, 256]);
    let p = photos(2);
    let rep = r
        .runner
        .run_batch(&a, &ts.store, None, &refs(&p), &CancelToken::default());
    for res in &rep.results {
        assert_eq!(
            res.as_ref().unwrap().source,
            Source::Computed {
                backend: "fake-cpu",
                tile: 512
            }
        );
    }
    // Photo 2 skips the tiles that already failed and goes straight to the CPU.
    assert_eq!(rep.loads, ["fake-gpu", "fake-gpu", "fake-cpu"]);
    assert_eq!(r.live.load(Ordering::SeqCst), 0);
}

#[test]
fn device_lost_sends_rest_of_batch_to_cpu() {
    let ts = fake_store();
    let r = rig(Fail::LostOnRun(1));
    let a = MeanAnalyzer::new("mean", &[64]);
    let p = photos(4);
    let rep = r
        .runner
        .run_batch(&a, &ts.store, None, &refs(&p), &CancelToken::default());
    let sources: Vec<_> = rep
        .results
        .iter()
        .map(|r| r.as_ref().unwrap().source)
        .collect();
    let gpu = Source::Computed {
        backend: "fake-gpu",
        tile: 64,
    };
    let cpu = Source::Computed {
        backend: "fake-cpu",
        tile: 64,
    };
    assert_eq!(sources, [gpu, cpu, cpu, cpu]);
    assert_eq!(
        rep.loads,
        ["fake-gpu", "fake-cpu"],
        "GPU not retried after loss"
    );
    assert_eq!(r.live.load(Ordering::SeqCst), 0);
}

#[test]
fn other_gpu_errors_fall_back_per_photo() {
    let ts = fake_store();
    let r = rig(Fail::Always);
    let a = MeanAnalyzer::new("mean", &[64]);
    let p = photos(2);
    let rep = r
        .runner
        .run_batch(&a, &ts.store, None, &refs(&p), &CancelToken::default());
    assert!(rep.results.iter().all(|r| r.as_ref().unwrap().source
        == Source::Computed {
            backend: "fake-cpu",
            tile: 64
        }));
}

/// MODNet on WebGPU computes a wrong matte without any error (M3 Omarchy
/// gate): the runner never loads it there, while other models still use the
/// GPU.
#[test]
fn a_model_the_gpu_gets_wrong_runs_on_the_cpu() {
    let ts = TestStore::new(
        "vision-wrong",
        &[
            ("modnet_photographic", b"not parsed by the fake backend"),
            ("mean", b"not parsed by the fake backend"),
        ],
    );
    let live = Arc::new(AtomicUsize::new(0));
    let runner = Runner::new(
        Some(FakeBackend::new("webgpu", Fail::Never, &live)),
        FakeBackend::new("fake-cpu", Fail::Never, &live),
    );
    let p = photos(2);
    let modnet = MeanAnalyzer::new("modnet_photographic", &[64]);
    let rep = runner.run_batch(&modnet, &ts.store, None, &refs(&p), &CancelToken::default());
    assert_eq!(rep.loads, ["fake-cpu"], "MODNet never loads on WebGPU");
    let other = MeanAnalyzer::new("mean", &[64]);
    let rep = runner.run_batch(&other, &ts.store, None, &refs(&p), &CancelToken::default());
    assert_eq!(rep.loads, ["webgpu"], "other models still use the GPU");
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[test]
fn cancel_leaves_no_session_and_no_partial_entry() {
    let ts = fake_store();
    let r = rig(Fail::Never);
    let dir = TempDir::new("cancel");
    let cache = AnalysisCache::open(&dir.0).unwrap();
    let tok = CancelToken::default();
    let mut a = MeanAnalyzer::new("mean", &[32]);
    a.cancel_at = Some((1, tok.clone()));
    let p = photos(3);
    let rep = r
        .runner
        .run_batch(&a, &ts.store, Some(&cache), &refs(&p), &tok);
    assert!(rep.results[0].is_ok());
    assert!(matches!(rep.results[1], Err(AnalyzeError::Cancelled)));
    assert!(matches!(rep.results[2], Err(AnalyzeError::Cancelled)));
    assert_eq!(r.live.load(Ordering::SeqCst), 0, "no resident model");
    let files = fs::read_dir(&dir.0).unwrap().count();
    assert_eq!(
        files, 1,
        "only the finished photo is cached, no .part files"
    );
}

/// #40: repeated batches always end with nothing resident.
#[test]
fn fifty_batches_return_to_zero_sessions() {
    let ts = fake_store();
    let r = rig(Fail::OomAbove(128));
    let a = MeanAnalyzer::new("mean", &[256, 128]);
    let p = photos(2);
    for _ in 0..50 {
        let rep = r
            .runner
            .run_batch(&a, &ts.store, None, &refs(&p), &CancelToken::default());
        assert!(rep.results.iter().all(Result::is_ok));
        assert_eq!(r.live.load(Ordering::SeqCst), 0);
    }
}
