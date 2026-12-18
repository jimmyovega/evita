//! Scene analysis in the editor (#106).
//!
//! When a photo opens, one worker thread runs the whole scene analysis on it
//! (faces, landmarks, parsing, matte, pose; one model at a time) and sends the
//! result back. Opening another photo cancels the run. Results go through the
//! analysis cache, so a photo is analysed once; sliders never run a model.
//!
//! Failures never crash the editor: a stage that fails leaves a short reason
//! (shown in the Analysis panel) and the others still run. File names never
//! reach the log; only the photo's hash id does.

use crate::privacy;
use evita_core::ImageF32;
use evita_ml::{Manifest, ModelStore};
use evita_vision::{AnalysisCache, CancelToken, ImageId, Photo, Runner, Scene, Stage};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, mpsc},
    time::Instant,
};

const MANIFEST_REL: &str = "models/manifest.toml";

/// Where a photo's analysis stands.
#[derive(Debug, Clone, Default)]
pub enum State {
    #[default]
    NotStarted,
    Queued,
    Running(Stage),
    Done(Arc<Scene>, Timing),
    /// Analysis could not start (no models, no backend).
    Unavailable(String),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timing {
    /// Analysis time, model loading excluded.
    pub seconds: f64,
    /// Model loading for this run.
    pub load_seconds: f64,
    /// Every stage came from the analysis cache.
    pub cached: bool,
}

impl State {
    pub fn scene(&self) -> Option<&Arc<Scene>> {
        match self {
            State::Done(s, _) => Some(s),
            _ => None,
        }
    }

    /// One line for the status area.
    pub fn summary(&self) -> String {
        match self {
            State::NotStarted => "Analysis: not started".into(),
            State::Queued => "Analysis: starting …".into(),
            State::Running(s) => format!("Analysis: {} …", s.name()),
            State::Done(scene, t) => {
                let faces = scene.faces.as_ref().map_or(0, |f| f.faces.len());
                let people = scene.poses.as_ref().map_or(0, |p| p.people.len());
                let how = if t.cached {
                    "from cache".to_owned()
                } else {
                    format!(
                        "{:.1} s + {:.1} s loading models",
                        t.seconds, t.load_seconds
                    )
                };
                let failed = scene.failures.len();
                let failed = if failed == 0 {
                    String::new()
                } else {
                    format!(", {failed} stage(s) failed")
                };
                format!("Analysis: {faces} face(s), {people} person(s) ({how}){failed}")
            }
            State::Unavailable(why) => format!("Analysis unavailable: {why}"),
        }
    }
}

#[derive(Debug)]
pub enum Update {
    Stage {
        index: usize,
        path: PathBuf,
        stage: Stage,
    },
    Done {
        index: usize,
        path: PathBuf,
        state: State,
    },
}

struct Request {
    index: usize,
    path: PathBuf,
    image: Arc<ImageF32>,
    cancel: CancelToken,
}

/// The analysis worker.
pub struct Analyst {
    /// `None` once dropping.
    tx: Option<mpsc::Sender<Request>>,
    pub rx: mpsc::Receiver<Update>,
    current: Mutex<Option<CancelToken>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

/// Closing the app mid-analysis: cancel the run and wait for the worker to
/// drop its inference sessions. A detached worker still running DirectML
/// when the process exits crashes it (0xc0000005, M3 gate 2026-12-18).
impl Drop for Analyst {
    fn drop(&mut self) {
        if let Some(c) = self.current.lock().map_or(None, |mut c| c.take()) {
            c.cancel();
        }
        self.tx = None;
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

impl std::fmt::Debug for Analyst {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Analyst")
    }
}

/// `models/manifest.toml` in the current folder, the executable's folder, or
/// one of their parents (a dev build runs from `target/release`).
pub fn find_manifest() -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok();
    let exe = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf));
    [cwd, exe]
        .into_iter()
        .flatten()
        .flat_map(|d| d.ancestors().map(Path::to_path_buf).collect::<Vec<_>>())
        .map(|d| d.join(MANIFEST_REL))
        .find(|p| p.is_file())
}

/// The analysis cache folder: `EVITA_ANALYSIS_CACHE`, else the platform's
/// per-user cache folder (`%LOCALAPPDATA%\\Evita\\analysis`,
/// `$XDG_CACHE_HOME/evita/analysis`).
pub fn cache_dir() -> Option<PathBuf> {
    // Tests and gate missions never touch the user's cache: a fresh folder
    // per test process, so every mission computes its analysis.
    #[cfg(test)]
    {
        static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
        return Some(
            DIR.get_or_init(|| {
                let d = std::env::temp_dir()
                    .join(format!("evita-analysis-test-{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&d);
                d
            })
            .clone(),
        );
    }
    #[cfg_attr(test, allow(unreachable_code))]
    if let Some(d) = std::env::var_os("EVITA_ANALYSIS_CACHE") {
        return Some(d.into());
    }
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Evita").join("analysis"))
    } else if let Some(d) = std::env::var_os("XDG_CACHE_HOME") {
        Some(PathBuf::from(d).join("evita").join("analysis"))
    } else {
        std::env::var_os("HOME").map(|d| PathBuf::from(d).join(".cache/evita/analysis"))
    }
}

/// Shown when no AI model is found, locally or in the shared folder.
pub const NOT_INSTALLED: &str = "the AI models aren't installed. Choose Help > Install AI \
     models… (or run evita-models next to evita-app). They go in one folder that every \
     Evita release uses, so this is needed once. Editing works without them.";

/// Help > Install AI models…: start `evita-models` (next to this program) in
/// its own terminal window. The editor itself never downloads anything: it
/// has no network code (#41); the installer is a separate program.
pub fn launch_installer() -> Result<(), String> {
    let name = if cfg!(windows) {
        "evita-models.exe"
    } else {
        "evita-models"
    };
    let tool = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join(name)))
        .filter(|p| p.is_file())
        .ok_or_else(|| {
            format!(
                "{name} isn't next to evita-app. Download the full release zip, which includes it."
            )
        })?;
    privacy::log("starting the model installer");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;
        std::process::Command::new(&tool)
            .creation_flags(CREATE_NEW_CONSOLE)
            .spawn()
            .map(drop)
            .map_err(|e| format!("couldn't start {name}: {e}"))
    }
    #[cfg(not(windows))]
    {
        // A terminal so the progress is visible: the desktop's choice
        // (xdg-terminal-exec, as on Omarchy), then $TERMINAL.
        let mut tried = Vec::new();
        let terminals = ["xdg-terminal-exec".to_owned()]
            .into_iter()
            .chain(std::env::var("TERMINAL").ok().filter(|t| !t.is_empty()));
        for t in terminals {
            let spawned = if t == "xdg-terminal-exec" {
                std::process::Command::new(&t).arg(&tool).spawn()
            } else {
                std::process::Command::new(&t).arg("-e").arg(&tool).spawn()
            };
            match spawned {
                Ok(_) => return Ok(()),
                Err(_) => tried.push(t),
            }
        }
        Err(format!(
            "no terminal found to run {name} in (tried {}). Run it from a terminal: {}",
            tried.join(", "),
            tool.display()
        ))
    }
}

fn check_models(store: &ModelStore) -> Result<(), String> {
    let missing = evita_vision::missing_models(store);
    if missing.len() == evita_vision::SCENE_MODELS.len() {
        return Err(NOT_INSTALLED.to_owned());
    }
    if !missing.is_empty() {
        privacy::log(&format!("models not installed: {}", missing.join(", ")));
    }
    Ok(())
}

struct Engine {
    runner: Runner,
    store: ModelStore,
    cache: Option<AnalysisCache>,
}

fn engine() -> Result<Engine, String> {
    let manifest_path = find_manifest()
        .ok_or_else(|| format!("no model manifest ({MANIFEST_REL}) next to the app"))?;
    let manifest = Manifest::load(&manifest_path).map_err(|e| e.to_string())?;
    let models = manifest_path
        .parent()
        .expect("a file has a parent")
        .join("cache");
    let store = ModelStore::with_shared(manifest, models);
    // No models at all (a release zip ships none, ADR-0004): one message that
    // says what to do, instead of five per-stage failures. Some missing:
    // analysis runs and the panel names the stages without a model.
    check_models(&store)?;
    // DirectML on Windows unless EVITA_BACKEND says otherwise (M3 gate: the
    // editor analysed on the CPU while gate-smoke measured DirectML).
    let runner = Runner::preferred().map_err(|e| e.to_string())?;
    let cache = cache_dir().and_then(|d| match AnalysisCache::open(&d) {
        Ok(c) => Some(c),
        Err(e) => {
            privacy::log(&format!("analysis cache unavailable: {e}"));
            None
        }
    });
    Ok(Engine {
        runner,
        store,
        cache,
    })
}

impl Analyst {
    pub fn new(repaint: egui::Context) -> Self {
        let (tx, rx) = mpsc::channel::<Request>();
        let (utx, urx) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("evita-analysis".into())
            .spawn(move || worker(&rx, &utx, &repaint))
            .expect("spawn analysis thread");
        Self {
            tx: Some(tx),
            rx: urx,
            current: Mutex::new(None),
            worker: Some(worker),
        }
    }

    /// Analyse this photo next; cancels the run in progress.
    pub fn request(&self, index: usize, path: PathBuf, image: Arc<ImageF32>) {
        let cancel = CancelToken::default();
        if let Some(old) = self
            .current
            .lock()
            .expect("analysis lock")
            .replace(cancel.clone())
        {
            old.cancel();
        }
        let Some(tx) = &self.tx else { return };
        let _ = tx.send(Request {
            index,
            path,
            image,
            cancel,
        });
    }
}

fn worker(rx: &mpsc::Receiver<Request>, tx: &mpsc::Sender<Update>, repaint: &egui::Context) {
    let mut ready: Option<Result<Engine, String>> = None;
    while let Ok(mut req) = rx.recv() {
        // Only the newest request matters: the others were cancelled.
        while let Ok(newer) = rx.try_recv() {
            req = newer;
        }
        if req.cancel.is_cancelled() {
            continue;
        }
        // A failed start (no models yet) is retried on the next photo, so
        // models installed while the editor is open are picked up.
        if matches!(ready, Some(Err(_))) {
            ready = None;
        }
        let e = ready.get_or_insert_with(|| {
            let e = engine();
            if let Err(why) = &e {
                privacy::log(&format!("analysis unavailable: {why}"));
            }
            e
        });
        let state = match e {
            Err(why) => State::Unavailable(why.clone()),
            Ok(e) => run(e, &req, tx, repaint),
        };
        if req.cancel.is_cancelled() {
            continue;
        }
        let _ = tx.send(Update::Done {
            index: req.index,
            path: req.path,
            state,
        });
        repaint.request_repaint();
    }
}

fn run(e: &Engine, req: &Request, tx: &mpsc::Sender<Update>, repaint: &egui::Context) -> State {
    let t = Instant::now();
    let bytes = match std::fs::read(&req.path) {
        Ok(b) => b,
        Err(err) => return State::Unavailable(format!("could not read the photo: {}", err.kind())),
    };
    let id = ImageId::of_bytes(&bytes);
    drop(bytes);
    let photo = Photo {
        id: &id,
        image: &req.image,
    };
    let report = evita_vision::analyze_scenes(
        &e.runner,
        &e.store,
        e.cache.as_ref(),
        &[photo],
        &req.cancel,
        |stage| {
            let _ = tx.send(Update::Stage {
                index: req.index,
                path: req.path.clone(),
                stage,
            });
            repaint.request_repaint();
        },
    );
    let load_seconds = report.load_seconds();
    let scene = report.scenes.into_iter().next().unwrap_or_default();
    let timing = Timing {
        seconds: scene.seconds(),
        load_seconds,
        cached: !scene.runs.is_empty()
            && scene
                .runs
                .iter()
                .all(|r| r.source == evita_vision::Source::Cache),
    };
    let backends: Vec<&str> = report
        .loads
        .iter()
        .flat_map(|l| l.backends.iter().copied())
        .collect();
    privacy::log(&format!(
        "analysed {} in {:.2}s (models {:.2}s on {backends:?}, total {:.2}s); failures: {}",
        id.as_str().get(..12).unwrap_or(""),
        timing.seconds,
        timing.load_seconds,
        t.elapsed().as_secs_f64(),
        scene
            .failures
            .iter()
            .map(|(s, why)| format!("{}: {why}", s.name()))
            .collect::<Vec<_>>()
            .join("; ")
    ));
    State::Done(Arc::new(scene), timing)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closing the app during an analysis cancels it and waits for the
    /// worker (M3 gate: a detached DirectML worker crashed the process at
    /// exit). The drop must finish, not hang.
    #[test]
    fn dropping_mid_analysis_joins_the_worker() {
        let a = Analyst::new(egui::Context::default());
        let img = std::sync::Arc::new(evita_core::ImageF32::new(640, 480).unwrap());
        a.request(0, std::path::PathBuf::from("x.jpg"), img);
        let t = std::time::Instant::now();
        drop(a);
        assert!(t.elapsed().as_secs() < 60, "drop took {:?}", t.elapsed());
    }

    #[test]
    fn the_repo_manifest_is_found_from_the_crate_folder() {
        // Tests run in crates/evita-app; the manifest is two folders up.
        let m = find_manifest().expect("manifest found");
        assert!(m.ends_with("models/manifest.toml"));
    }

    /// v0.3.0-explore without models: five truncated per-stage errors and
    /// "-0.0 s". Now one message that says what to do, and no negative zero.
    #[test]
    fn no_models_gives_one_message_that_says_what_to_do() {
        let manifest = find_manifest().expect("manifest found");
        let empty = std::env::temp_dir().join(format!("evita-no-models-{}", std::process::id()));
        let store = ModelStore::new(Manifest::load(&manifest).unwrap(), &empty);
        let why = check_models(&store).expect_err("no models installed");
        let line = State::Unavailable(why).summary();
        assert!(line.starts_with("Analysis unavailable: the AI models aren't installed"));
        assert!(
            line.contains("Install AI models") && line.contains("evita-models"),
            "{line}"
        );
        assert!(!line.contains('\n'), "{line}");

        let scene = Scene::default();
        let done = State::Done(
            Arc::new(Scene::default()),
            Timing {
                seconds: scene.seconds(),
                load_seconds: evita_vision::SceneReport::default().load_seconds(),
                cached: false,
            },
        );
        let line = done.summary();
        assert!(line.contains("(0.0 s + 0.0 s loading models)"), "{line}");
        assert!(!line.contains("-0.0"), "{line}");
    }

    #[test]
    fn summaries_are_one_line() {
        let done = State::Done(
            Arc::new(Scene::default()),
            Timing {
                seconds: 1.234,
                load_seconds: 2.0,
                cached: false,
            },
        );
        for s in [
            State::NotStarted,
            State::Queued,
            State::Running(Stage::Matte),
            done,
            State::Unavailable("no models".into()),
        ] {
            let t = s.summary();
            assert!(!t.contains('\n'), "{t}");
            assert!(t.starts_with("Analysis"), "{t}");
        }
    }
}
