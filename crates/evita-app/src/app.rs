//! The editor window: canvas, panels, filmstrip, shortcuts.

use crate::{
    analysis::{self, Analyst},
    export, masks, overlay,
    overlay::Overlays,
    photo,
    photo::{Job, Loaded, Loader, OpenCache, Output, Photo, Status},
    preview::{DetailView, MaskTint, Preview, Shared, TINT_OTHER, TINT_SELECTED},
    privacy, spots,
    view::View,
};
use egui::{
    Color32, Key, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke as UiStroke, pos2, vec2,
};
use evita_core::{LayerId, Stroke};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

#[cfg(test)]
#[path = "gate_ui.rs"]
mod gate_ui;

/// wgpu validation errors seen since start (logged, not fatal; see #81).
pub(crate) static GPU_ERRORS: AtomicUsize = AtomicUsize::new(0);

/// What the last frame laid out, for the scripted missions (`gate_ui`).
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Probe {
    /// The canvas rectangle.
    pub canvas: Option<Rect>,
    /// Whether the selected thumbnail was fully inside the filmstrip's view.
    pub selected_thumb_visible: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tool {
    Hand,
    Brush,
    Eraser,
    /// Spot heal / clone (#151).
    Heal,
    /// Heals the blemishes inside a painted stroke (#151).
    Blemish,
    /// Softens the lines painted over (#11): paints a wrinkle layer's mask.
    Wrinkle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Compare {
    Off,
    Split,
}

#[derive(Debug)]
struct Brush {
    /// Diameter in full-size image pixels.
    size: f32,
    hardness: f32,
    opacity: f32,
}

/// A stroke being painted.
#[derive(Debug)]
struct Painting {
    stroke: Stroke,
    /// The layer it paints into.
    layer: LayerId,
    last_screen: Pos2,
}

/// What closing waits for once the user answered the export prompt (#141).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CloseWhen {
    /// "Wait and close": the export finishes, then the editor closes.
    ExportDone,
    /// "Cancel export and close": closes as soon as no file is being written.
    Cancelled,
}

/// What to do with a close request (the window's close button or File >
/// Quit) given the export state (#141).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CloseStep {
    /// Close now.
    Close,
    /// Keep the window open (ask, or wait for the export).
    Hold,
}

/// `exporting`: an export runs; `writing`: it is writing its file.
fn close_step(exporting: bool, writing: bool, when: Option<CloseWhen>) -> CloseStep {
    match (exporting, when) {
        (false, _) => CloseStep::Close,
        (true, Some(CloseWhen::Cancelled)) if !writing => CloseStep::Close,
        (true, _) => CloseStep::Hold,
    }
}

#[derive(Debug)]
struct Current {
    index: usize,
    loaded: Arc<Loaded>,
    preview: Preview,
}

pub struct EditorApp {
    gpu: Option<Arc<Shared>>,
    gpu_note: String,
    proxy_px: u32,
    loader: Loader,
    /// Recently opened photos (#88).
    open_cache: OpenCache,
    /// The photo being opened and when it was clicked (for the log).
    opening: Option<(usize, std::time::Instant)>,
    /// A cache hit waiting for the next frame to be shown.
    from_cache: Option<(usize, Arc<Loaded>, [u32; 2])>,
    photos: Vec<Photo>,
    current: Option<Current>,
    selected: Option<usize>,
    view: View,
    tool: Tool,
    brush: Brush,
    painting: Option<Painting>,
    heal: spots::HealTool,
    /// The blemish stroke being painted: its points (long-edge units) and
    /// the last pointer position.
    blemish_stroke: Option<(Vec<[f32; 2]>, Pos2)>,
    compare: Compare,
    split: f32,
    show_mask: bool,
    keep_gps: bool,
    needs_render: bool,
    /// An undo step to record once the pointer is released (colour picker).
    pending_commit: Option<&'static str>,
    /// Scroll the filmstrip to the selected photo on the next frame.
    reveal_selected: bool,
    last_interaction: Instant,
    detail_wanted: Option<DetailView>,
    export_rx: Option<export::Running>,
    /// The "export in progress" prompt shown when closing during an export,
    /// and what the user chose there (#141).
    close_prompt: bool,
    close_when: Option<CloseWhen>,
    /// Saved edits between sessions (#137); `None` without a data folder.
    edits_store: Option<crate::autosave::Store>,
    /// The current photo's committed edits waiting to be saved, and since
    /// when they last changed.
    pending_save: Option<(evita_core::EditStack, Instant)>,
    /// Edit > Revert to original is asking for confirmation.
    revert_prompt: bool,
    /// Shown after the photo's name in the status line once it opens.
    status_note: Option<String>,
    last_export_s: Option<f32>,
    status: String,
    error: Option<String>,
    report: Option<String>,
    probe: Probe,
    /// Last `pixels_per_point` seen, so a scale change is logged once.
    last_ppp: Option<f32>,
    analyst: Analyst,
    pub(crate) overlays: Overlays,
    /// The matte and region overlay texture, keyed by photo, result and
    /// toggles.
    overlay_tex: Option<(OverlayKey, Option<egui::TextureHandle>)>,
}

type OverlayKey = (
    usize,
    usize,
    (bool, [bool; evita_vision::Region::ALL.len()]),
);

impl std::fmt::Debug for EditorApp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EditorApp")
            .field("photos", &self.photos.len())
            .finish_non_exhaustive()
    }
}

impl EditorApp {
    pub fn new(cc: &eframe::CreationContext<'_>, files: Vec<PathBuf>) -> Self {
        let (gpu, gpu_note) = match cc.wgpu_render_state.as_ref() {
            Some(rs) => {
                let info = rs.adapter.get_info();
                let note = format!("{} ({:?})", info.name, info.backend);
                // wgpu's default handler panics on a validation error. Log it
                // (the file shows what failed) and keep the editor running.
                rs.device.on_uncaptured_error(Arc::new(|e| {
                    GPU_ERRORS.fetch_add(1, Ordering::Relaxed);
                    privacy::log(&format!("GPU error: {e}"));
                }));
                let ctx = evita_gpu::GpuContext::from_parts(
                    rs.device.clone(),
                    rs.queue.clone(),
                    info,
                    rs.device.limits(),
                );
                let kernels = evita_gpu::Kernels::new(&ctx);
                (Some(Arc::new(Shared::new(ctx, kernels))), note)
            }
            None => (None, "no GPU".into()),
        };
        privacy::log(&format!("GPU: {gpu_note}"));
        let loader = Loader::new(cc.egui_ctx.clone());
        privacy::log(&format!("decoders: {} threads", loader.threads));
        let proxy_px = proxy_size(gpu.as_deref());
        let mut app = Self {
            gpu,
            gpu_note,
            proxy_px,
            loader,
            open_cache: OpenCache::from_env(),
            opening: None,
            from_cache: None,
            photos: Vec::new(),
            current: None,
            selected: None,
            view: View::default(),
            tool: Tool::Brush,
            brush: Brush {
                size: 120.0,
                hardness: 0.5,
                opacity: 1.0,
            },
            painting: None,
            heal: spots::HealTool::default(),
            blemish_stroke: None,
            compare: Compare::Off,
            split: 0.5,
            show_mask: true,
            keep_gps: false,
            needs_render: false,
            pending_commit: None,
            reveal_selected: false,
            last_interaction: Instant::now(),
            detail_wanted: None,
            export_rx: None,
            close_prompt: false,
            close_when: None,
            edits_store: crate::autosave::Store::open(),
            pending_save: None,
            revert_prompt: false,
            status_note: None,
            last_export_s: None,
            status: "Open photos to start (File > Open, or drop files here).".into(),
            error: None,
            report: None,
            probe: Probe::default(),
            last_ppp: None,
            analyst: Analyst::new(cc.egui_ctx.clone()),
            overlays: Overlays::default(),
            overlay_tex: None,
        };
        app.add_paths(files);
        app
    }

    fn add_paths(&mut self, paths: Vec<PathBuf>) {
        let first_new = self.photos.len();
        for p in paths {
            let list = if p.is_dir() {
                photo::images_in(&p)
            } else {
                vec![p]
            };
            for f in list {
                if !self.photos.iter().any(|x| x.path == f) {
                    self.photos.push(Photo::new(f));
                }
            }
        }
        for i in first_new..self.photos.len() {
            self.loader.push(Job::Thumb {
                index: i,
                path: self.photos[i].path.clone(),
            });
        }
        if self.selected.is_none() && first_new < self.photos.len() {
            self.select(first_new);
        }
    }

    fn select(&mut self, index: usize) {
        if self.selected == Some(index) {
            return;
        }
        self.finish_stroke(true);
        self.save_edits(true);
        self.selected = Some(index);
        self.reveal_selected = true;
        let p = &mut self.photos[index];
        p.status = Status::Loading;
        self.opening = Some((index, std::time::Instant::now()));
        self.status = format!("Opening {} …", p.name);
        if let Some((loaded, dims)) = self.open_cache.get(&p.path) {
            // Shown next frame (it needs the renderer); no decode.
            self.from_cache = Some((index, loaded, dims));
            return;
        }
        self.from_cache = None;
        self.loader.push(Job::Open {
            index,
            path: p.path.clone(),
            proxy_px: self.proxy_px,
        });
    }

    /// Make `loaded` the current photo: preview, analysis, log line.
    fn show(
        &mut self,
        index: usize,
        loaded: Arc<Loaded>,
        dims: [u32; 2],
        renderer: Option<&mut egui_wgpu::Renderer>,
        how: &str,
    ) {
        let Some(p) = self.photos.get_mut(index) else {
            return;
        };
        if let Some((i, clicked)) = self.opening.take_if(|(i, _)| *i == index) {
            debug_assert_eq!(i, index);
            privacy::log(&format!(
                "opened {} {}x{}: {how}, ready {:.2}s",
                p.id,
                dims[0],
                dims[1],
                clicked.elapsed().as_secs_f32()
            ));
        }
        p.status = Status::Ready;
        if p.content.is_none() {
            p.content.clone_from(&loaded.content);
            restore_edits(p, self.edits_store.as_ref(), &mut self.status_note);
        }
        let (Some(sh), Some(r)) = (self.gpu.clone(), renderer) else {
            self.error = Some("No GPU available: the editor needs one to preview.".into());
            return;
        };
        if let Some(old) = self.current.take() {
            old.preview.free();
        }
        let mut preview = Preview::new(sh, r, &loaded.proxy, dims);
        // Analyse once per session; a reopened photo reuses it.
        match &p.analysis {
            analysis::State::Done(scene, _) => {
                preview.set_ai(Arc::new(scene.masks()));
            }
            analysis::State::Unavailable(_) => {}
            _ => {
                p.analysis = analysis::State::Queued;
                self.analyst
                    .request(index, p.path.clone(), Arc::clone(&loaded.full));
            }
        }
        self.status = format!("{} — {}×{}", p.name, dims[0], dims[1]);
        if let Some(note) = self.status_note.take() {
            self.status = format!("{} · {note}", self.status);
        }
        self.current = Some(Current {
            index,
            loaded,
            preview,
        });
        self.view.fit = true;
        self.needs_render = true;
    }

    fn poll_jobs(&mut self, ctx: &egui::Context, renderer: Option<&mut egui_wgpu::Renderer>) {
        let mut renderer = renderer;
        if let Some((index, loaded, dims)) = self.from_cache.take()
            && self.selected == Some(index)
        {
            let how = format!(
                "from cache ({} photos, {} MB)",
                self.open_cache.len(),
                self.open_cache.bytes() >> 20
            );
            self.show(index, loaded, dims, renderer.as_deref_mut(), &how);
        }
        while let Ok(done) = self.loader.rx.try_recv() {
            let Some(p) = self
                .photos
                .get_mut(done.index)
                .filter(|p| p.path == done.path)
            else {
                continue;
            };
            match done.result {
                Ok((out, dims)) => {
                    p.dims = Some(dims);
                    let (thumb, loaded) = match out {
                        Output::Opened(l, t) => (t, Some(l)),
                        Output::Thumb(t) => (t, None),
                    };
                    // A thumbnail from the open replaces the fast one; a late
                    // fast one never replaces an existing thumbnail.
                    if loaded.is_some() || p.thumb.is_none() {
                        p.thumb = Some(ctx.load_texture(
                            format!("thumb-{}", p.id),
                            thumb,
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                    let Some(loaded) = loaded else { continue };
                    let path = p.path.clone();
                    self.open_cache.put(path, Arc::clone(&loaded), dims);
                    if self.selected != Some(done.index) || p.status != Status::Loading {
                        if p.status == Status::Loading {
                            p.status = Status::NotLoaded;
                        }
                        continue;
                    }
                    let how = format!("wait {:.2}s, decode {:.2}s", done.wait, done.seconds);
                    self.show(done.index, loaded, dims, renderer.as_deref_mut(), &how);
                }
                Err(e) => {
                    privacy::log(&format!("could not open {}: {e}", p.id));
                    if self.selected == Some(done.index) {
                        self.status = format!("Could not open {}: {e}", p.name);
                    }
                    p.status = Status::Failed(e);
                }
            }
        }
        while let Ok(u) = self.analyst.rx.try_recv() {
            let (index, path, state) = match u {
                analysis::Update::Stage { index, path, stage } => {
                    (index, path, analysis::State::Running(stage))
                }
                analysis::Update::Done { index, path, state } => (index, path, state),
            };
            let Some(p) = self.photos.get_mut(index).filter(|p| p.path == path) else {
                continue;
            };
            if let analysis::State::Done(scene, _) = &state
                && let Some(cur) = self.current.as_mut().filter(|c| c.index == index)
            {
                cur.preview.set_ai(Arc::new(scene.masks()));
                self.needs_render = true;
            }
            p.analysis = state;
        }
        if let Some(job) = &self.export_rx
            && let Ok(f) = job.rx.try_recv()
        {
            self.export_rx = None;
            self.last_export_s = Some(f.seconds);
            let name = f
                .out
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            match f.result {
                Ok(note) => self.status = format!("Exported {name} ({note}, {:.1} s)", f.seconds),
                Err(e) if e == export::CANCELLED => self.status = "Export cancelled".into(),
                Err(e) => self.error = Some(format!("Export failed: {e}")),
            }
        }
    }

    fn edits(&mut self) -> Option<&mut crate::edits::Edits> {
        let i = self.current.as_ref()?.index;
        Some(&mut self.photos[i].edits)
    }

    fn undo(&mut self) {
        self.finish_stroke(true);
        if let Some(e) = self.edits()
            && e.undo()
        {
            self.needs_render = true;
        }
    }

    fn redo(&mut self) {
        self.finish_stroke(true);
        if let Some(e) = self.edits()
            && e.redo()
        {
            self.needs_render = true;
        }
    }

    fn open_dialog(&mut self) {
        if let Some(files) = rfd::FileDialog::new()
            .add_filter(
                "Images",
                &[
                    "jpg", "jpeg", "png", "tif", "tiff", "webp", "dng", "cr2", "cr3", "nef", "arw",
                    "raf", "rw2", "orf",
                ],
            )
            .pick_files()
        {
            self.add_paths(files);
        }
    }

    fn open_folder_dialog(&mut self) {
        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
            self.add_paths(vec![dir]);
        }
    }

    fn export_dialog(&mut self, ctx: &egui::Context) {
        if self.export_rx.is_some() {
            return;
        }
        let Some(cur) = &self.current else { return };
        let p = &self.photos[cur.index];
        let mut dlg = rfd::FileDialog::new()
            .set_file_name(export::suggested_name(&p.path))
            .add_filter("JPEG", &["jpg"])
            .add_filter("PNG (16-bit)", &["png"])
            .add_filter("TIFF (16-bit)", &["tif"]);
        if let Some(dir) = p.path.parent() {
            dlg = dlg.set_directory(dir);
        }
        let Some(out) = dlg.save_file() else { return };
        self.export_to(ctx, out);
    }

    /// Export the current photo to `out` in the background.
    fn export_to(&mut self, ctx: &egui::Context, out: PathBuf) {
        if self.export_rx.is_some() {
            return;
        }
        let Some(cur) = &self.current else { return };
        let p = &self.photos[cur.index];
        let req = export::Request {
            source: p.path.clone(),
            out,
            full: Arc::clone(&cur.loaded.full),
            exif: cur.loaded.exif.clone(),
            edits: p.edits.stack().clone(),
            keep_gps: self.keep_gps,
            id: p.id.clone(),
            ai: cur.preview.ai_shared(),
        };
        self.status = "Exporting …".into();
        self.export_rx = Some(export::spawn(req, self.gpu.clone(), ctx.clone()));
    }

    /// End the live stroke: commit it (`keep`) or throw it away.
    fn finish_stroke(&mut self, keep: bool) {
        let Some(p) = self.painting.take() else {
            return;
        };
        let Some(cur) = self.current.as_mut() else {
            return;
        };
        crate::logging::debug(|| {
            format!(
                "stroke {} ({} points, erase {})",
                if keep { "kept" } else { "cancelled" },
                p.stroke.points.len(),
                p.stroke.erase
            )
        });
        let e = &mut self.photos[cur.index].edits;
        if keep {
            cur.preview.end_stroke();
            let label = if p.stroke.erase {
                "Erase"
            } else if e
                .layer(p.layer)
                .is_some_and(crate::edits::Edits::is_wrinkle_layer)
            {
                "Wrinkle brush"
            } else {
                "Brush"
            };
            e.add_stroke(p.layer, p.stroke);
            e.commit(label);
        } else {
            cur.preview.cancel_stroke();
            // Also drops a layer the stroke added (painting on Whole image).
            e.revert();
        }
        self.needs_render = true;
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (undo, redo, open, export, fit, one, before_toggle, tool, size, mask, prev, next, esc) =
            ctx.input_mut(|i| {
                let cmd = Modifiers::COMMAND;
                let redo =
                    i.consume_key(cmd | Modifiers::SHIFT, Key::Z) || i.consume_key(cmd, Key::Y);
                (
                    i.consume_key(cmd, Key::Z),
                    redo,
                    i.consume_key(cmd, Key::O),
                    i.consume_key(cmd, Key::E),
                    i.consume_key(Modifiers::NONE, Key::F),
                    i.consume_key(Modifiers::NONE, Key::Num1),
                    i.consume_key(Modifiers::NONE, Key::Backslash),
                    if i.consume_key(Modifiers::NONE, Key::B) {
                        Some(Tool::Brush)
                    } else if i.consume_key(Modifiers::NONE, Key::E) {
                        Some(Tool::Eraser)
                    } else if i.consume_key(Modifiers::NONE, Key::H) {
                        Some(Tool::Hand)
                    } else if i.consume_key(Modifiers::NONE, Key::J) {
                        Some(Tool::Heal)
                    } else if i.consume_key(Modifiers::NONE, Key::K) {
                        Some(Tool::Blemish)
                    } else if i.consume_key(Modifiers::NONE, Key::W) {
                        Some(Tool::Wrinkle)
                    } else {
                        None
                    },
                    if i.consume_key(Modifiers::NONE, Key::OpenBracket) {
                        0.8
                    } else if i.consume_key(Modifiers::NONE, Key::CloseBracket) {
                        1.25
                    } else {
                        1.0
                    },
                    i.consume_key(Modifiers::NONE, Key::M),
                    i.consume_key(Modifiers::NONE, Key::ArrowLeft),
                    i.consume_key(Modifiers::NONE, Key::ArrowRight),
                    i.consume_key(Modifiers::NONE, Key::Escape),
                )
            });
        if undo {
            self.undo();
        }
        if redo {
            self.redo();
        }
        if open {
            self.open_dialog();
        }
        if export {
            self.export_dialog(ctx);
        }
        if fit {
            self.view.fit = true;
        }
        if one {
            self.view.zoom = 1.0 / ctx.pixels_per_point();
            self.view.fit = false;
        }
        if before_toggle {
            self.compare = if self.compare == Compare::Split {
                Compare::Off
            } else {
                Compare::Split
            };
        }
        if let Some(t) = tool {
            self.tool = t;
        }
        self.brush.size = (self.brush.size * size).clamp(2.0, 2000.0);
        if mask {
            self.show_mask = !self.show_mask;
            self.needs_render = true;
        }
        if esc {
            self.finish_stroke(false);
        }
        if let Some(s) = self.selected {
            if prev && s > 0 {
                self.select(s - 1);
            }
            if next && s + 1 < self.photos.len() {
                self.select(s + 1);
            }
        }
    }

    fn menu(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("Open photos…  Ctrl+O").clicked() {
                    self.open_dialog();
                }
                if ui.button("Open folder…").clicked() {
                    self.open_folder_dialog();
                }
                ui.separator();
                let can = self.current.is_some() && self.export_rx.is_none();
                if ui.add_enabled(can, egui::Button::new("Export…  Ctrl+E")).clicked() {
                    self.export_dialog(ui.ctx());
                }
                ui.checkbox(&mut self.keep_gps, "Keep GPS location in exports");
                ui.separator();
                if ui.button("Quit").clicked() {
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            ui.menu_button("Edit", |ui| {
                let (u, r) = self
                    .current
                    .as_ref()
                    .map_or((false, false), |c| {
                        let e = &self.photos[c.index].edits;
                        (e.can_undo(), e.can_redo())
                    });
                if ui.add_enabled(u, egui::Button::new("Undo  Ctrl+Z")).clicked() {
                    self.undo();
                }
                if ui.add_enabled(r, egui::Button::new("Redo  Ctrl+Shift+Z")).clicked() {
                    self.redo();
                }
                ui.separator();
                let edited = self
                    .current
                    .as_ref()
                    .is_some_and(|c| self.photos[c.index].edits.is_edited());
                if ui
                    .add_enabled(edited, egui::Button::new("Revert to original…"))
                    .on_hover_text("Remove every edit of this photo, including the saved ones")
                    .clicked()
                {
                    self.revert_prompt = true;
                }
            });
            ui.menu_button("View", |ui| {
                if ui.button("Fit  F").clicked() {
                    self.view.fit = true;
                }
                if ui.button("100 %  1").clicked() {
                    self.view.zoom = 1.0 / ui.ctx().pixels_per_point();
                    self.view.fit = false;
                }
                let mut split = self.compare == Compare::Split;
                if ui.checkbox(&mut split, "Before / after split  \\").changed() {
                    self.compare = if split { Compare::Split } else { Compare::Off };
                }
                if ui.checkbox(&mut self.show_mask, "Show mask  M").changed() {
                    self.needs_render = true;
                }
            });
            ui.menu_button("Help", |ui| {
                if ui.button("Install AI models…").clicked()
                    && let Err(e) = crate::analysis::launch_installer()
                {
                    self.error = Some(e);
                }
                if ui.button("System report…").clicked() {
                    self.report = Some(privacy::system_report(&self.report_info()));
                }
                ui.label("Shortcuts: B brush · W wrinkle brush · E eraser · H hand · [ ] size · \\ split · M mask · F fit · 1 100% · Left/Right arrows photos · Esc cancel stroke. Hold Space or use the middle button to pan.");
            });
        });
    }

    /// Debug log line when the display scale changes (monitor scale, moving
    /// to another monitor); `cargo xtask gate-hyprland` (#93) reads it.
    fn log_scale_change(&mut self, ctx: &egui::Context) {
        let ppp = ctx.pixels_per_point();
        if self.last_ppp == Some(ppp) {
            return;
        }
        self.last_ppp = Some(ppp);
        let screen = ctx.content_rect().size();
        let last = self
            .current
            .as_ref()
            .and_then(|c| c.preview.last_ms)
            .map_or("-".into(), |ms| format!("{ms:.1}"));
        crate::logging::debug(|| {
            format!(
                "pixels_per_point {ppp:.3}, window {:.0}x{:.0} pt, last preview {last} ms",
                screen.x, screen.y
            )
        });
    }

    /// The masks "Show mask" tints (#138): every checked mask, in render
    /// order so a higher mask in the list is drawn on top, the selected one
    /// stronger. Nothing when Show mask is off.
    fn tints(&self, edits: &crate::edits::Edits) -> Vec<MaskTint> {
        mask_tints(self.show_mask, edits)
    }

    fn report_info(&self) -> privacy::ReportInfo {
        let (adapter, backend) = self.gpu.as_ref().map_or(("none".into(), "-".into()), |g| {
            let i = g.ctx.adapter_info();
            (i.name.clone(), format!("{:?}", i.backend))
        });
        let pv = self.current.as_ref().map(|c| &c.preview);
        privacy::ReportInfo {
            adapter,
            backend,
            proxy: pv.map_or(format!("{} px max", self.proxy_px), |p| {
                format!("{}×{}", p.w, p.h)
            }),
            photos_open: self.photos.len(),
            last_preview_ms: pv.and_then(|p| p.last_ms),
            last_detail_ms: pv.and_then(|p| p.last_detail_ms),
            last_export_s: self.last_export_s,
        }
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        let Some(i) = self.current.as_ref().map(|c| c.index) else {
            ui.label("No photo open.");
            return;
        };
        let mut changed = false;
        let mut commit: Option<&'static str> = None;
        let ai = self.current.as_ref().expect("a photo is open").preview.ai();
        let out = masks::side(ui, &mut self.photos[i].edits, ai, &mut self.show_mask);
        changed |= out.changed;
        commit = commit.or(out.commit);
        if let Some(l) = out.commit_on_release {
            self.pending_commit = Some(l);
        }

        ui.add_space(8.0);
        ui.heading("Brush");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tool, Tool::Brush, "Brush (B)");
            ui.selectable_value(&mut self.tool, Tool::Eraser, "Eraser (E)");
            ui.selectable_value(&mut self.tool, Tool::Hand, "Hand (H)");
            ui.selectable_value(&mut self.tool, Tool::Heal, "Heal (J)")
                .on_hover_text("Click a spot to heal it (brush size); Alt-click sets the Clone source; drag a spot to move it");
        });
        ui.add(
            egui::Slider::new(&mut self.brush.size, 2.0..=2000.0)
                .logarithmic(true)
                .text("Size")
                .suffix(" px"),
        );
        ui.add(egui::Slider::new(&mut self.brush.hardness, 0.0..=1.0).text("Hardness"));
        ui.add(egui::Slider::new(&mut self.brush.opacity, 0.05..=1.0).text("Opacity"));
        let target = match self.photos[i].edits.selected_layer() {
            _ if self.tool == Tool::Wrinkle => "Paints on: a wrinkle mask".to_owned(),
            Some(l) => format!("Paints on: {}", l.name),
            None => "Paints on: a new mask".to_owned(),
        };
        ui.label(egui::RichText::new(target).weak());

        ui.add_space(8.0);
        ui.heading("Skin brushes");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tool, Tool::Blemish, "Blemish brush (K)")
                .on_hover_text("Paint over skin: the blemishes inside the stroke are healed and the skin between them is left alone; eyes, brows, lips and nostrils never are");
            ui.selectable_value(&mut self.tool, Tool::Wrinkle, "Wrinkle brush (W)")
                .on_hover_text("Paint over a line or fold, a little wider than its shadow: it fades into the skin around your stroke, pores stay. Eyes, brows, lips and hair never change. The Eraser (E) takes paint off");
        });
        // The brush's own settings, right under its button (also while its mask
        // is selected, e.g. with the eraser).
        let e = &mut self.photos[i].edits;
        let wrinkles = e.find_wrinkle_layer().filter(|id| {
            self.tool == Tool::Wrinkle || e.selected() == crate::edits::Target::Layer(*id)
        });
        if let Some(id) = wrinkles {
            let name = e.layer(id).map(|l| l.name.clone()).unwrap_or_default();
            ui.label(egui::RichText::new(name).strong());
            let out = masks::wrinkle_settings(ui, e, crate::edits::Target::Layer(id));
            changed |= out.changed;
            commit = commit.or(out.commit);
            if let Some(l) = out.commit_on_release {
                self.pending_commit = Some(l);
            }
        }
        if self.tool == Tool::Wrinkle {
            if wrinkles.is_none() {
                let note = "Paint over the lines to soften. Strength and line width show here after the first stroke.";
                ui.label(egui::RichText::new(note).weak());
            }
            if ui
                .button("New wrinkle mask")
                .on_hover_text("Paint other lines with their own strength and line width")
                .clicked()
            {
                self.photos[i].edits.add_wrinkle_layer(self.brush.size);
                changed = true;
                commit = Some("Add wrinkle mask");
            }
        }
        let out = spots::panel(
            ui,
            &mut self.photos[i].edits,
            &mut self.heal,
            self.tool == Tool::Blemish,
        );
        if out.commit.is_some() {
            changed = true;
        }
        commit = commit.or(out.commit);

        if let Some(label) = commit {
            self.photos[i].edits.commit(label);
        }
        if let Some(label) = self.pending_commit
            && !ui.input(|i| i.pointer.any_down())
        {
            self.pending_commit = None;
            self.photos[i].edits.commit(label);
        }
        if changed {
            self.needs_render = true;
            self.last_interaction = Instant::now();
        }

        ui.add_space(8.0);
        ui.heading("History");
        let e = &self.photos[i].edits;
        let mut undo_to: Option<usize> = None;
        let mut redo_n = 0;
        egui::ScrollArea::vertical()
            .max_height(180.0)
            .show(ui, |ui| {
                let start = if e.was_restored() {
                    "Restored edits"
                } else {
                    "Original"
                };
                if ui
                    .selectable_label(e.history().is_empty(), start)
                    .on_hover_text(if e.was_restored() {
                        "Edits saved in an earlier session (Edit > Revert to original removes them)"
                    } else {
                        "The photo as it was opened"
                    })
                    .clicked()
                {
                    undo_to = Some(0);
                }
                let n = e.history().len();
                for (k, l) in e.history().iter().enumerate() {
                    if ui.selectable_label(k + 1 == n, l).clicked() {
                        undo_to = Some(k + 1);
                    }
                }
                for (k, l) in e.redo_history().enumerate() {
                    if ui
                        .add(egui::Button::selectable(
                            false,
                            egui::RichText::new(l).weak(),
                        ))
                        .clicked()
                    {
                        redo_n = k + 1;
                    }
                }
            });
        if let Some(to) = undo_to {
            let n = self.photos[i].edits.history().len();
            for _ in to..n {
                self.undo();
            }
        }
        for _ in 0..redo_n {
            self.redo();
        }

        // Debug views of the analysis, below the editing controls (#106).
        ui.add_space(8.0);
        let i = self.current.as_ref().map_or(i, |c| c.index);
        overlay::panel(ui, &mut self.overlays, &self.photos[i].analysis);
    }

    fn filmstrip(&mut self, ui: &mut egui::Ui) {
        let mut pick = None;
        let reveal = std::mem::take(&mut self.reveal_selected);
        crate::layout::filmstrip_scroll(ui, |ui| {
            {
                for (k, p) in self.photos.iter().enumerate() {
                    let size = vec2(photo::THUMB_PX as f32 * 0.6, photo::THUMB_PX as f32 * 0.6);
                    let (rect, resp) =
                        ui.allocate_exact_size(size + vec2(0.0, 16.0), Sense::click());
                    let img_rect = Rect::from_min_size(rect.min, size);
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(img_rect, 2.0, Color32::from_gray(30));
                    if let Some(t) = &p.thumb {
                        let ts = t.resolution_vec2();
                        let s = (size.x / ts.x).min(size.y / ts.y);
                        let r = Rect::from_center_size(img_rect.center(), ts * s);
                        painter.image(
                            t.id(),
                            r,
                            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                    let label = match &p.status {
                        // Plain characters: egui's built-in fonts have no ⚠ or ●.
                        Status::Failed(_) => "! cannot open".to_owned(),
                        Status::Loading => "loading…".to_owned(),
                        _ if p.edits.is_edited() => format!("* {}", p.name),
                        _ => p.name.clone(),
                    };
                    painter.text(
                        pos2(rect.min.x + 2.0, rect.max.y - 14.0),
                        egui::Align2::LEFT_TOP,
                        label,
                        egui::FontId::proportional(11.0),
                        Color32::LIGHT_GRAY,
                    );
                    if self.selected == Some(k) {
                        self.probe.selected_thumb_visible =
                            Some(crate::layout::thumb_in_view(ui.clip_rect(), img_rect));
                        painter.rect_stroke(
                            img_rect,
                            2.0,
                            UiStroke::new(2.0, Color32::from_rgb(90, 160, 255)),
                            egui::StrokeKind::Inside,
                        );
                        if reveal {
                            crate::layout::reveal_thumb(&resp);
                        }
                    }
                    let resp = if let Status::Failed(e) = &p.status {
                        resp.on_hover_text(e)
                    } else {
                        resp
                    };
                    if resp.clicked() {
                        pick = Some(k);
                    }
                }
            }
        });
        if let Some(k) = pick {
            self.select(k);
        }
    }

    fn canvas(&mut self, ui: &mut egui::Ui) {
        let (canvas, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        self.probe.canvas = Some(canvas);
        let painter = ui.painter_at(canvas);
        painter.rect_filled(canvas, 0.0, Color32::from_gray(24));
        let Some(cur) = self.current.as_ref() else {
            let msg = match self.selected.map(|s| &self.photos[s].status) {
                Some(Status::Loading) => "Loading …".to_owned(),
                Some(Status::Failed(e)) => format!("Cannot open this photo: {e}"),
                _ => "Open photos with File > Open (Ctrl+O), or drop files or a folder here."
                    .to_owned(),
            };
            painter.text(
                canvas.center(),
                egui::Align2::CENTER_CENTER,
                msg,
                egui::FontId::proportional(16.0),
                Color32::GRAY,
            );
            return;
        };
        let full = vec2(cur.preview.full[0] as f32, cur.preview.full[1] as f32);
        if self.view.fit {
            self.view.fit_to(canvas, full);
        }
        let ppp = ui.ctx().pixels_per_point();

        // ---- zoom & pan ----
        let (scroll, zoom_delta, hover, space) = ui.input(|i| {
            (
                i.smooth_scroll_delta,
                i.zoom_delta(),
                i.pointer.hover_pos(),
                i.key_down(Key::Space),
            )
        });
        if let Some(hp) = hover.filter(|p| canvas.contains(*p)) {
            let wheel = if scroll.y != 0.0 {
                (scroll.y / 200.0).exp()
            } else {
                1.0
            };
            let f = zoom_delta * wheel;
            if (f - 1.0).abs() > 1e-4 {
                self.view.zoom_at(canvas, hp, f);
                self.last_interaction = Instant::now();
            }
        }
        let panning = resp.dragged_by(PointerButton::Middle)
            || resp.dragged_by(PointerButton::Secondary)
            || (resp.dragged_by(PointerButton::Primary) && (self.tool == Tool::Hand || space));
        if panning {
            self.view.pan(resp.drag_delta());
            self.view.clamp_center(full);
            self.last_interaction = Instant::now();
        }

        // ---- painting ----
        let brushing = matches!(self.tool, Tool::Brush | Tool::Eraser | Tool::Wrinkle) && !space;
        let healing = self.tool == Tool::Heal && !space;
        let blemishing = self.tool == Tool::Blemish && !space;
        let can_paint = brushing;
        let long = full.x.max(full.y);
        let (pressed, down, released, pos, alt) = ui.input(|i| {
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_down(),
                i.pointer.primary_released(),
                i.pointer.interact_pos(),
                i.modifiers.alt,
            )
        });
        // ---- spots (#151) ----
        let max = [full.x / long, full.y / long];
        if healing
            && pressed
            && let Some(p) = pos.filter(|p| canvas.contains(*p) && resp.hovered())
        {
            let ip = self.view.screen_to_image(canvas, p);
            let at = [
                (ip.x / long).clamp(0.0, max[0]),
                (ip.y / long).clamp(0.0, max[1]),
            ];
            let pi = cur.index;
            if alt {
                self.heal.clone_source = Some(at);
                self.heal.mode = evita_core::SpotMode::Clone;
                self.heal.note = None;
            } else if let Some(i) = spots::hit(self.photos[pi].edits.spots(), at) {
                self.heal.moving = Some(i);
            } else if let Some(s) = spots::new_spot(
                &mut self.heal,
                &cur.preview,
                self.photos[pi].edits.spots(),
                at,
                self.brush.size / 2.0 / long,
            ) {
                let label = match s.mode {
                    evita_core::SpotMode::Heal => "Heal spot",
                    evita_core::SpotMode::Clone => "Clone spot",
                };
                if self.photos[pi].edits.add_spot(s) {
                    self.photos[pi].edits.commit(label);
                    self.needs_render = true;
                }
            }
            self.last_interaction = Instant::now();
        }
        if let Some(i) = self.heal.moving {
            let pi = cur.index;
            if down && let Some(p) = pos {
                let ip = self.view.screen_to_image(canvas, p);
                self.photos[pi]
                    .edits
                    .move_spot(i, [ip.x / long, ip.y / long], max);
                self.needs_render = true;
            }
            if released || !down {
                self.heal.moving = None;
                self.photos[pi].edits.commit("Move spot");
            }
            self.last_interaction = Instant::now();
        }
        // ---- blemish brush (#151) ----
        if blemishing
            && pressed
            && self.blemish_stroke.is_none()
            && let Some(p) = pos.filter(|p| canvas.contains(*p) && resp.hovered())
        {
            let ip = self.view.screen_to_image(canvas, p);
            self.blemish_stroke = Some((vec![[ip.x / long, ip.y / long]], p));
        }
        if let Some((points, last)) = self.blemish_stroke.as_mut() {
            let radius = (self.brush.size / 2.0 / long).clamp(1e-4, 1.0);
            if down && let Some(p) = pos {
                let step = (radius * long * self.view.zoom * 0.15).max(1.5);
                if (p - *last).length() >= step {
                    let ip = self.view.screen_to_image(canvas, p);
                    points.push([ip.x / long, ip.y / long]);
                    *last = p;
                }
            }
            if released || !down {
                let (points, _) = self.blemish_stroke.take().expect("painting");
                let pi = cur.index;
                let scene = self.photos[pi].analysis.scene().cloned();
                let found = spots::blemish_spots(
                    &cur.loaded.full,
                    &cur.preview,
                    scene.as_deref(),
                    &points,
                    radius,
                    self.heal.blemish,
                    self.photos[pi].edits.spots(),
                );
                let n = self.photos[pi].edits.add_spots(found);
                self.heal.note = Some(match n {
                    0 if scene.is_none() => "No blemishes found there. (The face analysis hasn't finished: until it does, eyes and lips aren't protected.)".into(),
                    0 => "No blemishes found there: try a higher sensitivity.".into(),
                    1 => "Healed 1 blemish.".into(),
                    n => format!("Healed {n} blemishes."),
                });
                if n > 0 {
                    self.photos[pi].edits.commit("Blemish brush");
                    self.needs_render = true;
                }
            }
            self.last_interaction = Instant::now();
        }
        if can_paint
            && pressed
            && self.painting.is_none()
            && let Some(p) = pos.filter(|p| canvas.contains(*p) && resp.hovered())
        {
            let ip = self.view.screen_to_image(canvas, p);
            let stroke = Stroke {
                erase: self.tool == Tool::Eraser,
                radius: (self.brush.size / 2.0 / long).clamp(1e-4, 1.0),
                hardness: self.brush.hardness,
                opacity: self.brush.opacity,
                points: vec![[ip.x / long, ip.y / long]],
            };
            // The selected layer, or a new one when painting on Whole image
            // (recorded with the stroke as one undo step).
            let pi = cur.index;
            let edits = &mut self.photos[pi].edits;
            let layer_id = if self.tool == Tool::Wrinkle {
                edits.wrinkle_layer(self.brush.size)
            } else {
                edits.brush_layer()
            };
            edits.ensure_brush(layer_id);
            // Painting on a mask that is off turns it back on, in the same
            // undo step as the stroke (#138): otherwise the stroke is invisible.
            edits.set_visible(layer_id, true);
            let layer = edits.layer(layer_id).cloned().expect("just made sure");
            let strokes_so_far = layer.mask.brush().map_or(0, |m| m.strokes.len());
            let cur = self.current.as_mut().expect("checked");
            crate::logging::debug(|| {
                format!(
                    "stroke start at ({:.3}, {:.3}), radius {:.4}, erase {}, {} strokes so far",
                    stroke.points[0][0],
                    stroke.points[0][1],
                    stroke.radius,
                    stroke.erase,
                    strokes_so_far
                )
            });
            cur.preview.begin_stroke(&layer, &stroke);
            cur.preview.extend_stroke(&stroke.points);
            self.painting = Some(Painting {
                stroke,
                layer: layer_id,
                last_screen: p,
            });
            self.needs_render = true;
        }
        if let Some(paint) = self.painting.as_mut() {
            if down && let Some(p) = pos {
                let step = (paint.stroke.radius * long * self.view.zoom * 0.15).max(1.5);
                if (p - paint.last_screen).length() >= step {
                    let ip = self.view.screen_to_image(canvas, p);
                    let pt = [ip.x / long, ip.y / long];
                    paint.stroke.points.push(pt);
                    paint.last_screen = p;
                    if let Some(c) = self.current.as_mut() {
                        c.preview.extend_stroke(&[pt]);
                    }
                    self.needs_render = true;
                }
            }
            if released || !down {
                self.finish_stroke(true);
            }
            self.last_interaction = Instant::now();
        }

        let Some(cur) = self.current.as_ref() else {
            return;
        };
        // ---- draw ----
        let img_rect = self.view.image_rect(canvas, full);
        let uv = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
        painter.image(cur.preview.after.id, img_rect, uv, Color32::WHITE);
        let edits = &self.photos[cur.index].edits;
        let tints = self.tints(edits);
        // While painting, keep the last full-size tile even though it is one
        // stroke behind, so the photo stays sharp, and draw the stroke live on
        // top (#136). It renders again once the stroke is done.
        if let Some(d) = &cur.preview.detail
            && detail_current(
                &d.edits,
                &d.tints,
                self.painting.is_some(),
                edits.stack(),
                &tints,
            )
        {
            let r = Rect::from_min_max(
                self.view.image_to_screen(canvas, d.image_rect.min),
                self.view.image_to_screen(canvas, d.image_rect.max),
            );
            painter.image(d.tex.id, r, d.uv, Color32::WHITE);
            if let Some(p) = &self.painting {
                let color = edits.layer(p.layer).map_or([255, 255, 255], |l| l.color);
                draw_live_stroke(
                    &painter.with_clip_rect(r.intersect(canvas)),
                    &self.view,
                    canvas,
                    full.x.max(full.y),
                    &p.stroke,
                    color,
                );
            }
        }
        if self.compare == Compare::Split {
            let x = img_rect.min.x + img_rect.width() * self.split;
            let left = Rect::from_min_max(img_rect.min, pos2(x, img_rect.max.y)).intersect(canvas);
            painter
                .with_clip_rect(left)
                .image(cur.preview.before.id, img_rect, uv, Color32::WHITE);
            let line =
                Rect::from_center_size(pos2(x, canvas.center().y), vec2(8.0, canvas.height()));
            let lr = ui.interact(line, ui.scope_id().with("split"), Sense::drag());
            if lr.dragged() {
                self.split =
                    ((x + lr.drag_delta().x - img_rect.min.x) / img_rect.width()).clamp(0.0, 1.0);
            }
            painter.line_segment(
                [pos2(x, canvas.top()), pos2(x, canvas.bottom())],
                UiStroke::new(2.0, Color32::WHITE),
            );
            painter.text(
                pos2(x - 8.0, canvas.top() + 8.0),
                egui::Align2::RIGHT_TOP,
                "Before",
                egui::FontId::proportional(13.0),
                Color32::WHITE,
            );
            painter.text(
                pos2(x + 8.0, canvas.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "After",
                egui::FontId::proportional(13.0),
                Color32::WHITE,
            );
        }
        // ---- analysis overlays (#106) ----
        if let Some(scene) = self.photos[cur.index].analysis.scene() {
            if self.overlays.any_mask() {
                let key: OverlayKey = (
                    cur.index,
                    Arc::as_ptr(scene) as usize,
                    self.overlays.mask_key(),
                );
                if self.overlay_tex.as_ref().is_none_or(|(k, _)| *k != key) {
                    let t = Instant::now();
                    let tex =
                        overlay::mask_image(scene, &self.overlays, cur.preview.w, cur.preview.h)
                            .map(|img| {
                                ui.ctx().load_texture(
                                    "analysis-overlay",
                                    img,
                                    egui::TextureOptions::LINEAR,
                                )
                            });
                    log::debug!("overlay mask in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
                    self.overlay_tex = Some((key, tex));
                }
                if let Some((_, Some(t))) = &self.overlay_tex {
                    painter.image(t.id(), img_rect, uv, Color32::WHITE);
                }
            }
            overlay::draw(&painter, &self.view, canvas, scene, &self.overlays);
        }
        if let Some((points, _)) = &self.blemish_stroke {
            let width = self.brush.size * self.view.zoom;
            let line: Vec<Pos2> = points
                .iter()
                .map(|p| {
                    self.view
                        .image_to_screen(canvas, pos2(p[0] * long, p[1] * long))
                })
                .collect();
            let col = Color32::from_rgba_unmultiplied(255, 200, 120, 70);
            if let [one] = line[..] {
                painter.circle_filled(one, width / 2.0, col);
            } else {
                painter.add(egui::Shape::line(line, UiStroke::new(width, col)));
            }
        }
        if matches!(self.tool, Tool::Heal | Tool::Blemish) {
            let at = hover
                .filter(|p| canvas.contains(*p))
                .map(|p| self.view.screen_to_image(canvas, p))
                .map(|ip| [ip.x / long, ip.y / long]);
            spots::draw(
                &painter,
                &self.view,
                canvas,
                long,
                self.photos[cur.index].edits.spots(),
                &self.heal,
                at,
            );
        }
        if (brushing || healing || blemishing)
            && let Some(hp) = hover.filter(|p| canvas.contains(*p))
        {
            let r = self.brush.size / 2.0 * self.view.zoom;
            let col = Color32::WHITE;
            painter.circle_stroke(hp, r, UiStroke::new(1.5, Color32::BLACK));
            painter.circle_stroke(hp, r - 1.0, UiStroke::new(1.0, col));
            if self.brush.hardness < 1.0 {
                painter.circle_stroke(
                    hp,
                    r * self.brush.hardness,
                    UiStroke::new(0.5, col.gamma_multiply(0.6)),
                );
            }
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        } else if panning {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        }

        // ---- full-size detail when zoomed past the proxy ----
        let screen_scale = self.view.zoom * ppp;
        self.detail_wanted = DetailView::new(
            self.view.visible(canvas, full),
            full,
            screen_scale,
            cur.preview.scale,
        );

        // Status line in the canvas corner.
        let z = self.view.zoom * ppp * 100.0;
        let ms = cur
            .preview
            .last_ms
            .map_or(String::new(), |m| format!(" · preview {m:.0} ms"));
        painter.text(
            canvas.left_bottom() + vec2(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            format!("{z:.0} %{ms}"),
            egui::FontId::monospace(12.0),
            Color32::from_gray(200),
        );
    }

    fn render_if_needed(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let Some(rs) = frame.wgpu_render_state() else {
            return;
        };
        let Some(cur) = self.current.as_mut() else {
            return;
        };
        let edits = &self.photos[cur.index].edits;
        let tints = mask_tints(self.show_mask, edits);
        if self.needs_render {
            self.needs_render = false;
            let t = std::time::Instant::now();
            // A summary, not the stack: the stack holds every brush point and
            // made debug logs grow by megabytes a minute while painting.
            crate::logging::debug(|| {
                let s = edits.stack();
                let points: usize = s
                    .layers
                    .iter()
                    .filter_map(|l| l.mask.brush())
                    .flat_map(|m| &m.strokes)
                    .map(|st| st.points.len())
                    .sum();
                format!(
                    "preview render start: {} ops, {} layers, {} mask sources, {points} brush points",
                    s.ops.len(),
                    s.layers.len(),
                    s.layers.iter().map(|l| l.mask.sources.len()).sum::<usize>()
                )
            });
            if let Err(e) = cur.preview.render(edits.stack(), &tints) {
                privacy::log(&format!("preview render failed: {e}"));
                self.error = Some(format!("Preview failed: {e}"));
            }
            let (ran, of) = cur.preview.last_stages_run;
            crate::logging::debug(|| {
                format!(
                    "preview render done in {:.1} ms ({ran} of {of} stages)",
                    t.elapsed().as_secs_f64() * 1e3
                )
            });
        }
        // Detail tile. Edits and zoom wait until things have been still for a
        // moment; panning towards the tile's edge doesn't (#167).
        if let Err(e) = cur.preview.poll_detail(&mut rs.renderer.write()) {
            self.error = Some(format!("Detail view failed: {e}"));
        }
        let idle = self.last_interaction.elapsed() > Duration::from_millis(200);
        if let Some(view) = &self.detail_wanted
            && self.painting.is_none()
        {
            let start = match &cur.preview.detail {
                Some(d) if &d.edits == edits.stack() && d.tints == tints => {
                    view.runs_out(d.image_rect) || (idle && view.too_coarse(d.scale))
                }
                _ => idle,
            };
            if start {
                let ctx = ctx.clone();
                cur.preview.start_detail(
                    &cur.loaded.full,
                    edits.stack(),
                    view,
                    &tints,
                    move || ctx.request_repaint(),
                );
            }
        }
    }
}

/// Whether to draw the full-size tile: it matches the edits and tints, or a
/// stroke is in progress (then it is one stroke behind, and the live stroke is
/// drawn over it, #136).
fn detail_current(
    tile_edits: &evita_core::EditStack,
    tile_tints: &[MaskTint],
    painting: bool,
    edits: &evita_core::EditStack,
    tints: &[MaskTint],
) -> bool {
    painting || (tile_edits == edits && tile_tints == tints)
}

/// The stroke being painted, as dabs over the full-size tile (#136): the
/// layer colour for painting, a dark grey for erasing, with the brush
/// hardness as the falloff. `long` is the photo's long edge in pixels (stroke
/// points and radius are relative to it).
fn draw_live_stroke(
    painter: &egui::Painter,
    view: &View,
    canvas: Rect,
    long: f32,
    s: &Stroke,
    color: [u8; 3],
) {
    let r_px = s.radius * long * view.zoom;
    if r_px < 0.5 || s.points.is_empty() {
        return;
    }
    let base = if s.erase {
        Color32::from_gray(40)
    } else {
        Color32::from_rgb(color[0], color[1], color[2])
    };
    let alpha = (TINT_SELECTED * s.opacity).clamp(0.05, 1.0);
    let to = |p: [f32; 2]| view.image_to_screen(canvas, pos2(p[0] * long, p[1] * long));
    let pts: Vec<Pos2> = s.points.iter().map(|&p| to(p)).collect();
    // One band per level (a polyline plus round ends), so translucent paint
    // doesn't pile up where dabs would overlap: a soft rim at the full radius
    // and the hard core inside it.
    let band = |r: f32, c: Color32| {
        if pts.len() > 1 {
            painter.add(egui::Shape::line(pts.clone(), UiStroke::new(2.0 * r, c)));
        }
        for &p in [pts[0], pts[pts.len() - 1]].iter().take(pts.len().min(2)) {
            painter.circle_filled(p, r, c);
        }
    };
    band(r_px, base.gamma_multiply(alpha * 0.35));
    let core = r_px * s.hardness.clamp(0.0, 1.0);
    if core > 0.5 {
        band(core, base.gamma_multiply(alpha * 0.65));
    }
}

impl EditorApp {
    /// Save edits that changed (#137). `force`: every photo's, now (switching
    /// photos, closing); otherwise the current photo's, once its edits have
    /// been still for [`crate::autosave::IDLE_SECS`].
    fn save_edits(&mut self, force: bool) {
        let Some(store) = &self.edits_store else {
            return;
        };
        if !force {
            let Some(cur) = &self.current else { return };
            let p = &self.photos[cur.index];
            let now = p.edits.committed();
            if *now == p.saved {
                self.pending_save = None;
                return;
            }
            match &self.pending_save {
                Some((s, since))
                    if s == now && since.elapsed().as_secs_f32() >= crate::autosave::IDLE_SECS => {}
                Some((s, _)) if s == now => return,
                _ => {
                    self.pending_save = Some((now.clone(), Instant::now()));
                    return;
                }
            }
        }
        self.pending_save = None;
        for p in &mut self.photos {
            let (Some(key), now) = (&p.content, p.edits.committed()) else {
                continue;
            };
            if *now == p.saved {
                continue;
            }
            match store.save(key, now) {
                Ok(bytes) => {
                    crate::logging::debug(|| format!("edits saved for {}: {bytes} bytes", p.id));
                    p.saved = now.clone();
                }
                Err(e) => privacy::log(&format!("could not save the edits of {}: {e}", p.id)),
            }
        }
    }

    /// Edit > Revert to original: asks, then drops every edit of the current
    /// photo, saved ones included (#137).
    fn revert_dialog(&mut self, ctx: &egui::Context) {
        if !self.revert_prompt {
            return;
        }
        let Some(i) = self.current.as_ref().map(|c| c.index) else {
            self.revert_prompt = false;
            return;
        };
        let name = self.photos[i].name.clone();
        let mut answer = None;
        egui::Modal::new(egui::Id::unique("revert-original")).show(ctx, |ui| {
            ui.heading("Revert to original?");
            ui.label(format!(
                "This removes every edit of {name}, including the saved ones. It can't be undone."
            ));
            ui.horizontal(|ui| {
                if ui.button("Revert").clicked() {
                    answer = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    answer = Some(false);
                }
            });
        });
        let Some(yes) = answer else { return };
        self.revert_prompt = false;
        if !yes {
            return;
        }
        self.finish_stroke(false);
        let p = &mut self.photos[i];
        p.edits = crate::edits::Edits::default();
        p.saved = evita_core::EditStack::default();
        if let (Some(store), Some(key)) = (&self.edits_store, &p.content) {
            store.remove(key);
        }
        privacy::log(&format!("reverted {} to the original", p.id));
        self.pending_save = None;
        self.needs_render = true;
        self.status = format!("{name}: reverted to the original");
    }

    /// Closing during an export asks first, then waits or cancels (#141).
    /// With no export running, closing works as before.
    fn handle_close(&mut self, ctx: &egui::Context) {
        let exporting = self.export_rx.is_some();
        let writing = self
            .export_rx
            .as_ref()
            .is_some_and(export::Running::writing);
        let closing = ctx.input(|i| i.viewport().close_requested());
        if closing {
            // Keep the edits, whatever happens next (#137).
            self.finish_stroke(true);
            self.save_edits(true);
        }
        if closing && exporting {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            if self.close_when.is_none() {
                self.close_prompt = true;
            }
        }
        if self.close_when.is_some()
            && close_step(exporting, writing, self.close_when) == CloseStep::Close
        {
            // A cancelled export that hasn't started writing just stops with
            // the process: it leaves no file.
            self.export_rx = None;
            self.close_when = None;
            self.close_prompt = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if !self.close_prompt {
            return;
        }
        let Some(job) = &self.export_rx else {
            self.close_prompt = false;
            return;
        };
        let secs = job.started.elapsed().as_secs();
        let name = job.name.clone();
        let mut choice = None;
        egui::Modal::new(egui::Id::unique("export-close")).show(ctx, |ui| {
            ui.heading("Export in progress");
            ui.label(format!("Exporting {name}… ({secs} s)"));
            match self.close_when {
                Some(CloseWhen::ExportDone) => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Closing when the export is written.");
                    });
                }
                Some(CloseWhen::Cancelled) => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Cancelling: finishing the file write, then closing.");
                    });
                }
                None => {
                    ui.label("Closing now would lose this export.");
                    ui.horizontal(|ui| {
                        if ui.button("Wait and close").clicked() {
                            choice = Some(Some(CloseWhen::ExportDone));
                        }
                        if ui.button("Cancel export and close").clicked() {
                            choice = Some(Some(CloseWhen::Cancelled));
                        }
                        if ui.button("Keep editing").clicked() {
                            choice = Some(None);
                        }
                    });
                }
            }
        });
        match choice {
            Some(Some(w)) => {
                if w == CloseWhen::Cancelled {
                    job.cancel();
                }
                self.close_when = Some(w);
            }
            Some(None) => self.close_prompt = false,
            None => {}
        }
        ctx.request_repaint_after(Duration::from_millis(200));
    }
}

/// Restore a photo's saved edits when it is first opened (#137). Edits made
/// before it finished opening win over the saved ones.
fn restore_edits(
    p: &mut crate::photo::Photo,
    store: Option<&crate::autosave::Store>,
    note: &mut Option<String>,
) {
    use crate::autosave::Loaded;
    let (Some(store), Some(key)) = (store, &p.content) else {
        return;
    };
    match store.load(key) {
        Loaded::None => {}
        _ if p.edits.is_edited() => {}
        Loaded::Edits {
            stack,
            from_previous,
        } => {
            privacy::log(&format!(
                "restored the edits of {}: {} layers{}",
                p.id,
                stack.layers.len(),
                if from_previous {
                    ", from the previous copy"
                } else {
                    ""
                }
            ));
            p.saved = stack.clone();
            p.edits = crate::edits::Edits::restored(stack);
            *note = Some(if from_previous {
                "edits restored (the latest save was damaged; this is the one before)".into()
            } else {
                "edits restored".into()
            });
        }
        Loaded::Unreadable(e) => {
            privacy::log(&format!("saved edits of {} unreadable: {e}", p.id));
            *note = Some("saved edits could not be read".into());
        }
    }
}

/// See [`App::tints`].
pub(crate) fn mask_tints(show: bool, edits: &crate::edits::Edits) -> Vec<MaskTint> {
    if !show {
        return Vec::new();
    }
    let sel = edits.selected_layer().map(|l| l.id);
    edits
        .stack()
        .layers
        .iter()
        .filter(|l| l.visible)
        .map(|l| MaskTint {
            layer: l.id,
            strength: if sel == Some(l.id) {
                TINT_SELECTED
            } else {
                TINT_OTHER
            },
        })
        .collect()
}

/// Proxy long edge: `EVITA_PROXY_PX` or 2048, within what one GPU buffer holds.
fn proxy_size(gpu: Option<&Shared>) -> u32 {
    let want = std::env::var("EVITA_PROXY_PX")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(2048)
        .clamp(256, 4096);
    let cap = gpu.map_or(4096, |g| {
        let l = g.ctx.device.limits();
        let bytes = l.max_storage_buffer_binding_size.min(l.max_buffer_size);
        // Fits for any aspect ratio up to 2:1 at 16 B per pixel.
        (((bytes / 16) as f64 * 2.0).sqrt() as u32).max(256)
    });
    want.min(cap)
}

impl eframe::App for EditorApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.log_scale_change(&ctx);
        {
            let rs = frame.wgpu_render_state();
            let mut guard = rs.map(|r| r.renderer.write());
            // Last frame has been drawn: textures retired during it can go.
            if let (Some(sh), Some(r)) = (&self.gpu, guard.as_deref_mut()) {
                sh.free_retired(r);
            }
            self.poll_jobs(&ctx, guard.as_deref_mut());
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        });
        if !dropped.is_empty() {
            self.add_paths(dropped);
        }
        self.shortcuts(&ctx);

        egui::Panel::top("menu").show(ui, |ui| self.menu(ui));
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("GPU: {}", self.gpu_note));
                    if self.export_rx.is_some() {
                        ui.spinner();
                    }
                });
            });
        });
        egui::Panel::bottom("filmstrip")
            .exact_size(photo::THUMB_PX as f32 * 0.6 + 28.0)
            .show(ui, |ui| self.filmstrip(ui));
        crate::layout::adjust_panel(ui, |ui| self.side_panel(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.canvas(ui));

        self.handle_close(&ctx);
        self.save_edits(false);
        self.revert_dialog(&ctx);

        if let Some(msg) = self.error.clone() {
            egui::Window::new("Problem")
                .collapsible(false)
                .show(&ctx, |ui| {
                    ui.label(msg);
                    if ui.button("OK").clicked() {
                        self.error = None;
                    }
                });
        }
        if let Some(rep) = self.report.clone() {
            let mut open = true;
            egui::Window::new("System report").open(&mut open).show(&ctx, |ui| {
                ui.label("This is everything the report contains. No photos, file names or folders are included.");
                ui.code(&rep);
                if ui.button("Copy to clipboard").clicked() {
                    ctx.copy_text(rep.clone());
                }
            });
            if !open {
                self.report = None;
            }
        }

        self.render_if_needed(&ctx, frame);
        if self.detail_wanted.is_some() || self.painting.is_some() || self.export_rx.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }
}

#[cfg(test)]
mod tint_tests {
    use super::*;
    use crate::edits::{Edits, Target};

    /// Show mask tints every checked mask in render order (the top of the
    /// list last, so on top), the selected one stronger; unchecked masks and
    /// Show mask off tint nothing (#138).
    #[test]
    fn show_mask_tints_every_checked_mask() {
        let mut e = Edits::default();
        let a = e.add_layer();
        let b = e.add_layer();
        let c = e.add_layer();
        let d = e.add_layer();
        e.select(Target::Layer(b));
        let t = mask_tints(true, &e);
        assert_eq!(t.iter().map(|t| t.layer).collect::<Vec<_>>(), [a, b, c, d]);
        assert_eq!(t[1].strength, TINT_SELECTED);
        assert!(
            t.iter()
                .filter(|t| t.layer != b)
                .all(|t| t.strength == TINT_OTHER)
        );

        e.set_visible(b, false);
        let t = mask_tints(true, &e);
        assert_eq!(t.iter().map(|t| t.layer).collect::<Vec<_>>(), [a, c, d]);
        assert!(mask_tints(false, &e).is_empty());

        // Up moves a mask later in render order: its tint is drawn on top.
        e.move_layer(a, 1); // past the unchecked b
        e.move_layer(a, 1);
        let t = mask_tints(true, &e);
        assert_eq!(t.iter().map(|t| t.layer).collect::<Vec<_>>(), [c, a, d]);
    }

    /// Zoomed past the proxy, the full-size tile stays on screen during a
    /// stroke although the edits moved on; otherwise only while it matches
    /// (#136).
    #[test]
    fn detail_tile_stays_while_painting() {
        let mut e = Edits::default();
        let tile = e.stack().clone();
        let id = e.brush_layer();
        e.ensure_brush(id);
        let t = mask_tints(true, &e);
        assert!(detail_current(&tile, &[], true, e.stack(), &t));
        assert!(!detail_current(&tile, &[], false, e.stack(), &t));
        assert!(detail_current(e.stack(), &t, false, e.stack(), &t));
    }

    /// Opening a photo restores its saved edits once (#137); edits made
    /// before it finished opening are kept instead.
    #[test]
    fn opening_restores_saved_edits() {
        let dir = crate::autosave::edits_dir().unwrap().join("open");
        let store = crate::autosave::Store::new(dir);
        let mut saved = Edits::default();
        saved.set_param(Target::Global, crate::edits::EXPOSURE, "ev", 0.5);
        saved.commit("Exposure");
        store.save("k1", saved.committed()).unwrap();

        let mut p = crate::photo::Photo::new(PathBuf::from("a.jpg"));
        p.content = Some("k1".into());
        let mut note = None;
        restore_edits(&mut p, Some(&store), &mut note);
        assert_eq!(p.edits.stack(), saved.committed());
        assert!(p.edits.was_restored() && note.is_some());
        assert_eq!(&p.saved, saved.committed(), "not saved again");

        let mut q = crate::photo::Photo::new(PathBuf::from("b.jpg"));
        q.content = Some("k1".into());
        q.edits
            .set_param(Target::Global, crate::edits::EXPOSURE, "ev", -1.0);
        q.edits.commit("Exposure");
        let before = q.edits.stack().clone();
        restore_edits(&mut q, Some(&store), &mut None);
        assert_eq!(q.edits.stack(), &before, "newer edits win");
    }

    /// Closing during an export (#141): held while asking or waiting; closes
    /// once the export is done, or at once on cancel unless the file is being
    /// written; with no export it closes as before.
    #[test]
    fn close_waits_for_or_cancels_an_export() {
        use CloseStep::{Close, Hold};
        assert_eq!(
            close_step(false, false, None),
            Close,
            "no export: as before"
        );
        assert_eq!(close_step(true, false, None), Hold, "ask first");
        assert_eq!(close_step(true, false, Some(CloseWhen::ExportDone)), Hold);
        assert_eq!(close_step(false, false, Some(CloseWhen::ExportDone)), Close);
        assert_eq!(close_step(true, false, Some(CloseWhen::Cancelled)), Close);
        assert_eq!(
            close_step(true, true, Some(CloseWhen::Cancelled)),
            Hold,
            "never cut a file being written"
        );
    }
}
