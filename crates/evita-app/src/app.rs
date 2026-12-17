//! The editor window: canvas, panels, filmstrip, shortcuts.

use crate::{
    edits::{EXPOSURE, SKIN},
    export, photo,
    photo::{Job, Loaded, Loader, Photo, Status},
    preview::{Preview, Shared},
    privacy,
    view::View,
};
use egui::{
    Color32, Key, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke as UiStroke, pos2, vec2,
};
use evita_core::Stroke;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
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
    last_screen: Pos2,
}

#[derive(Debug)]
struct Current {
    index: usize,
    loaded: Loaded,
    preview: Preview,
}

pub struct EditorApp {
    gpu: Option<Arc<Shared>>,
    gpu_note: String,
    proxy_px: u32,
    loader: Loader,
    photos: Vec<Photo>,
    current: Option<Current>,
    selected: Option<usize>,
    view: View,
    tool: Tool,
    brush: Brush,
    painting: Option<Painting>,
    compare: Compare,
    split: f32,
    show_mask: bool,
    keep_gps: bool,
    needs_render: bool,
    /// Scroll the filmstrip to the selected photo on the next frame.
    reveal_selected: bool,
    last_interaction: Instant,
    detail_wanted: Option<(Rect, f32)>,
    export_rx: Option<mpsc::Receiver<export::Finished>>,
    last_export_s: Option<f32>,
    status: String,
    error: Option<String>,
    report: Option<String>,
    probe: Probe,
    /// Last `pixels_per_point` seen, so a scale change is logged once.
    last_ppp: Option<f32>,
}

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
        let proxy_px = proxy_size(gpu.as_deref());
        let mut app = Self {
            gpu,
            gpu_note,
            proxy_px,
            loader: Loader::new(cc.egui_ctx.clone()),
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
            compare: Compare::Off,
            split: 0.5,
            show_mask: true,
            keep_gps: false,
            needs_render: false,
            reveal_selected: false,
            last_interaction: Instant::now(),
            detail_wanted: None,
            export_rx: None,
            last_export_s: None,
            status: "Open photos to start (File > Open, or drop files here).".into(),
            error: None,
            report: None,
            probe: Probe::default(),
            last_ppp: None,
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
        self.selected = Some(index);
        self.reveal_selected = true;
        let p = &mut self.photos[index];
        p.status = Status::Loading;
        self.loader.push(Job::Open {
            index,
            path: p.path.clone(),
            proxy_px: self.proxy_px,
        });
        self.status = format!("Opening {} …", p.name);
    }

    fn poll_jobs(&mut self, ctx: &egui::Context, renderer: Option<&mut egui_wgpu::Renderer>) {
        let mut renderer = renderer;
        while let Ok(done) = self.loader.rx.try_recv() {
            let Some(p) = self
                .photos
                .get_mut(done.index)
                .filter(|p| p.path == done.path)
            else {
                continue;
            };
            match done.result {
                Ok((loaded, thumb, dims)) => {
                    p.dims = Some(dims);
                    p.thumb = Some(ctx.load_texture(
                        format!("thumb-{}", p.id),
                        thumb,
                        egui::TextureOptions::LINEAR,
                    ));
                    if p.status != Status::Loading || loaded.is_none() {
                        if p.status == Status::NotLoaded {
                            p.status = Status::NotLoaded;
                        }
                        continue;
                    }
                    let loaded = loaded.expect("checked");
                    privacy::log(&format!(
                        "opened {} {}x{} in {:.2}s",
                        p.id, dims[0], dims[1], done.seconds
                    ));
                    if self.selected != Some(done.index) {
                        p.status = Status::NotLoaded;
                        continue;
                    }
                    p.status = Status::Ready;
                    let (Some(sh), Some(r)) = (self.gpu.clone(), renderer.as_deref_mut()) else {
                        self.error =
                            Some("No GPU available: the editor needs one to preview.".into());
                        continue;
                    };
                    if let Some(old) = self.current.take() {
                        old.preview.free();
                    }
                    let preview = Preview::new(sh, r, &loaded.proxy, dims);
                    self.current = Some(Current {
                        index: done.index,
                        loaded,
                        preview,
                    });
                    self.view.fit = true;
                    self.needs_render = true;
                    self.status = format!("{} — {}×{}", p.name, dims[0], dims[1]);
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
        if let Some(rx) = &self.export_rx
            && let Ok(f) = rx.try_recv()
        {
            self.export_rx = None;
            self.last_export_s = Some(f.seconds);
            let name = f
                .out
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            match f.result {
                Ok(note) => self.status = format!("Exported {name} ({note}, {:.1} s)", f.seconds),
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
            ops: p.edits.ops().to_vec(),
            keep_gps: self.keep_gps,
            id: p.id.clone(),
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
        cur.preview.end_stroke();
        let e = &mut self.photos[cur.index].edits;
        if keep {
            let label = if p.stroke.erase { "Erase" } else { "Brush" };
            e.add_stroke(SKIN, p.stroke);
            e.commit(label);
        } else {
            cur.preview.cancel_stroke();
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
                if ui.checkbox(&mut self.show_mask, "Show brush mask  M").changed() {
                    self.needs_render = true;
                }
            });
            ui.menu_button("Help", |ui| {
                if ui.button("System report…").clicked() {
                    self.report = Some(privacy::system_report(&self.report_info()));
                }
                ui.label("Shortcuts: B brush · E eraser · H hand · [ ] size · \\ split · M mask · F fit · 1 100% · Left/Right arrows photos · Esc cancel stroke. Hold Space or use the middle button to pan.");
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
        let e = &mut self.photos[i].edits;

        ui.heading("Light");
        let mut ev = e.param(EXPOSURE, "ev");
        let r = ui.add(
            egui::Slider::new(&mut ev, -3.0..=3.0)
                .text("Exposure")
                .suffix(" EV"),
        );
        if r.changed() {
            e.set_param(EXPOSURE, "ev", ev);
            changed = true;
        }
        if r.drag_stopped() || (r.changed() && !r.dragged()) {
            commit = Some("Exposure");
        }
        if r.double_clicked() {
            e.set_param(EXPOSURE, "ev", 0.0);
            changed = true;
            commit = Some("Exposure");
        }

        ui.add_space(8.0);
        ui.heading("Skin smoothing");
        let mut on = e.enabled(SKIN);
        if ui.checkbox(&mut on, "On").changed() {
            e.set_enabled(SKIN, on);
            changed = true;
            commit = Some("Skin on/off");
        }
        for (name, label, range, step) in [
            ("amount", "Amount", 0.0..=1.0, 0.01),
            ("size", "Blemish size", 2.0..=200.0, 1.0),
            ("texture", "Keep texture", 0.0..=1.0, 0.01),
        ] {
            let mut v = e.param(SKIN, name);
            let mut s = egui::Slider::new(&mut v, range).text(label).step_by(step);
            if name == "size" {
                s = s.logarithmic(true).suffix(" px");
            }
            let r = ui.add(s);
            if r.changed() {
                e.set_param(SKIN, name, v);
                changed = true;
            }
            if r.drag_stopped() || (r.changed() && !r.dragged()) {
                commit = Some(label);
            }
        }
        let mut masked = e.masked(SKIN);
        ui.horizontal(|ui| {
            if ui.radio_value(&mut masked, true, "Where painted").changed()
                | ui.radio_value(&mut masked, false, "Whole image").changed()
            {
                e.set_masked(SKIN, masked);
                changed = true;
                commit = Some("Skin area");
            }
        });
        let strokes = e.mask(SKIN).map_or(0, |m| m.strokes.len());
        if masked {
            ui.label(format!(
                "{strokes} stroke{} painted. Paint over skin with the brush (B); erase with E.",
                if strokes == 1 { "" } else { "s" }
            ));
        }

        ui.add_space(8.0);
        ui.heading("Brush");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tool, Tool::Brush, "Brush (B)");
            ui.selectable_value(&mut self.tool, Tool::Eraser, "Eraser (E)");
            ui.selectable_value(&mut self.tool, Tool::Hand, "Hand (H)");
        });
        ui.add(
            egui::Slider::new(&mut self.brush.size, 2.0..=2000.0)
                .logarithmic(true)
                .text("Size")
                .suffix(" px"),
        );
        ui.add(egui::Slider::new(&mut self.brush.hardness, 0.0..=1.0).text("Hardness"));
        ui.add(egui::Slider::new(&mut self.brush.opacity, 0.05..=1.0).text("Opacity"));
        if ui.checkbox(&mut self.show_mask, "Show mask (M)").changed() {
            changed = true;
        }

        if let Some(label) = commit {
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
                if ui
                    .selectable_label(e.history().is_empty(), "Original")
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
        let brushing = matches!(self.tool, Tool::Brush | Tool::Eraser) && !space;
        let e = &self.photos[cur.index].edits;
        let can_paint = brushing && e.masked(SKIN);
        let long = full.x.max(full.y);
        let (pressed, down, released, pos) = ui.input(|i| {
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_down(),
                i.pointer.primary_released(),
                i.pointer.interact_pos(),
            )
        });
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
            // Touch the op so it exists with its (empty) mask before painting.
            let pi = cur.index;
            let edits = &mut self.photos[pi].edits;
            if edits.op(SKIN).is_none() {
                edits.set_param(SKIN, "amount", edits.param(SKIN, "amount"));
            }
            let mask = edits.mask(SKIN).cloned().unwrap_or_default();
            let cur = self.current.as_mut().expect("checked");
            crate::logging::debug(|| {
                format!(
                    "stroke start at ({:.3}, {:.3}), radius {:.4}, erase {}, {} strokes so far",
                    stroke.points[0][0],
                    stroke.points[0][1],
                    stroke.radius,
                    stroke.erase,
                    mask.strokes.len()
                )
            });
            cur.preview.begin_stroke(SKIN, &mask, &stroke);
            cur.preview.extend_stroke(&stroke.points);
            self.painting = Some(Painting {
                stroke,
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
        let ops = self.photos[cur.index].edits.ops();
        let overlay_on = self.show_mask && self.photos[cur.index].edits.masked(SKIN);
        if let Some(d) = &cur.preview.detail
            && d.ops == ops
            && d.overlay == overlay_on
            && self.painting.is_none()
        {
            let r = Rect::from_min_max(
                self.view.image_to_screen(canvas, d.image_rect.min),
                self.view.image_to_screen(canvas, d.image_rect.max),
            );
            painter.image(d.tex.id, r, d.uv, Color32::WHITE);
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
        if brushing && let Some(hp) = hover.filter(|p| canvas.contains(*p)) {
            let r = self.brush.size / 2.0 * self.view.zoom;
            let col = if can_paint {
                Color32::WHITE
            } else {
                Color32::from_rgb(255, 120, 120)
            };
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
            if !can_paint {
                painter.text(
                    hp + vec2(r + 6.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    "Skin is set to whole image",
                    egui::FontId::proportional(12.0),
                    Color32::from_rgb(255, 120, 120),
                );
            }
        } else if panning {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        }

        // ---- full-size detail when zoomed past the proxy ----
        let screen_scale = self.view.zoom * ppp;
        self.detail_wanted = if screen_scale > cur.preview.scale * 1.2 {
            let vis = self.view.visible(canvas, full);
            let budget = 6.0e6f32;
            let s = screen_scale
                .min(1.0)
                .min((budget / vis.area().max(1.0)).sqrt());
            (vis.area() > 0.0 && s > cur.preview.scale * 1.2).then_some((vis, s))
        } else {
            None
        };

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

    fn render_if_needed(&mut self, frame: &eframe::Frame) {
        let Some(rs) = frame.wgpu_render_state() else {
            return;
        };
        let Some(cur) = self.current.as_mut() else {
            return;
        };
        let edits = &self.photos[cur.index].edits;
        let overlay = (self.show_mask && edits.masked(SKIN)).then_some(SKIN);
        if self.needs_render {
            self.needs_render = false;
            let t = std::time::Instant::now();
            crate::logging::debug(|| format!("preview render start: {:?}", edits.ops()));
            if let Err(e) = cur.preview.render(edits.ops(), overlay) {
                privacy::log(&format!("preview render failed: {e}"));
                self.error = Some(format!("Preview failed: {e}"));
            }
            crate::logging::debug(|| {
                format!(
                    "preview render done in {:.1} ms",
                    t.elapsed().as_secs_f64() * 1e3
                )
            });
        }
        // Detail: once things have been still for a moment.
        let idle = self.last_interaction.elapsed() > Duration::from_millis(200);
        if let Some((region, scale)) = self.detail_wanted
            && idle
            && self.painting.is_none()
        {
            let stale = cur.preview.detail.as_ref().is_none_or(|d| {
                d.ops != edits.ops()
                    || d.overlay != overlay.is_some()
                    || !d.image_rect.expand(1.0).contains_rect(region)
            });
            if stale {
                let mut r = rs.renderer.write();
                let full = Arc::clone(&cur.loaded.full);
                crate::logging::debug(|| {
                    format!("detail render: region {region:?}, scale {scale}")
                });
                if let Err(e) =
                    cur.preview
                        .render_detail(&mut r, &full, edits.ops(), region, scale, overlay)
                {
                    self.error = Some(format!("Detail view failed: {e}"));
                }
            }
        }
    }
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

        self.render_if_needed(frame);
        if self.detail_wanted.is_some() || self.painting.is_some() || self.export_rx.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }
}
