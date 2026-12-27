//! GPU preview of one photo: the edit chain on a resident proxy, written
//! straight into textures the canvas draws (no readback), and a full-size
//! "detail" render of the visible region when zoomed past the proxy.
//!
//! Layer masks (#91) are rasterised on the CPU at proxy size and cached per
//! layer on the GPU, re-rasterised only when that layer's mask changes. While
//! a stroke is painted, only the rows it touched are recombined and
//! re-uploaded.
//!
//! The preview also keeps one checkpoint: the image after the layers before
//! the one being edited, so dragging a slider or painting on layer *k*
//! re-renders only from layer *k* on.

use crate::proxy;
use evita_core::{
    AiMasks, EditOp, EditStack, ImageF32, Layer, LayerId, MaskSource, MaskSpec, NoAiMasks,
    SourceRaster, SourceRows, Spot, Stroke,
    mask::{Frame, PixelRect, StrokeRaster, composite, composite_keep},
};
use evita_effects::{Gpu, Step, heal, layer_rasters, steps};
use evita_gpu::{GpuContext, GpuImage, GpuMask, Kernels, Overlay, wgpu};
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, mpsc},
    time::Instant,
};

/// How strongly "Show mask" tints.
/// "Show mask" tint strength of the selected mask (the one the brush paints
/// on) and of the other checked masks (#138).
pub const TINT_SELECTED: f32 = 0.45;
pub const TINT_OTHER: f32 = 0.25;
const _: () = assert!(TINT_SELECTED > TINT_OTHER);

/// One mask tinted over the preview ("Show mask"). A list of them is drawn in
/// order, so a later one covers an earlier one where they overlap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaskTint {
    pub layer: LayerId,
    pub strength: f32,
}

/// The GPU shared by the canvas, the preview and export (one device).
#[derive(Debug)]
pub struct Shared {
    pub ctx: GpuContext,
    pub kernels: Kernels,
    /// Display textures waiting to be freed at the start of the next frame.
    pub retired: Retired<DisplayTex>,
}

/// Things that must outlive the frame that last drew them.
///
/// M2 exploratory finding ("Missing texture" warnings, a one-frame blank
/// flicker): the canvas painted the old detail texture, then the render
/// step freed it in the same frame, before egui drew the frame. Retired
/// textures are now freed only when the next frame starts.
#[derive(Debug)]
pub struct Retired<T>(std::sync::Mutex<Vec<T>>);

impl<T> Default for Retired<T> {
    fn default() -> Self {
        Self(std::sync::Mutex::new(Vec::new()))
    }
}

impl<T> Retired<T> {
    pub fn push(&self, t: T) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).push(t);
    }

    /// Everything retired so far. Call at the start of a frame only.
    pub fn take(&self) -> Vec<T> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

impl Shared {
    pub fn new(ctx: GpuContext, kernels: Kernels) -> Self {
        Self {
            ctx,
            kernels,
            retired: Retired::default(),
        }
    }

    /// Free textures retired during earlier frames (which egui has drawn).
    pub fn free_retired(&self, renderer: &mut egui_wgpu::Renderer) {
        for t in self.retired.take() {
            renderer.free_texture(&t.id);
        }
    }

    pub fn gpu(&self) -> Gpu<'_> {
        Gpu {
            ctx: &self.ctx,
            kernels: &self.kernels,
        }
    }
}

/// An `Rgba8Unorm` texture our display pass writes and egui samples.
#[derive(Debug)]
pub struct DisplayTex {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    pub id: egui::TextureId,
}

impl DisplayTex {
    fn new(sh: &Shared, renderer: &mut egui_wgpu::Renderer, w: u32, h: u32) -> Self {
        Self::register(sh, renderer, Self::create(sh, w, h))
    }

    /// The texture alone, before egui knows it (any thread).
    fn create(sh: &Shared, w: u32, h: u32) -> wgpu::Texture {
        sh.ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            // COPY_SRC: the scripted missions read the preview back.
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Make a texture from [`create`](Self::create) drawable by egui.
    fn register(sh: &Shared, renderer: &mut egui_wgpu::Renderer, tex: wgpu::Texture) -> Self {
        let view = tex.create_view(&Default::default());
        let id = renderer.register_native_texture(&sh.ctx.device, &view, wgpu::FilterMode::Linear);
        Self {
            _tex: tex,
            view,
            id,
        }
    }

    /// Read the texture back as tightly packed RGBA8 rows (missions only).
    #[cfg(test)]
    pub fn read(&self, sh: &Shared) -> Vec<u8> {
        let (w, h) = (self._tex.width(), self._tex.height());
        let row = (w * 4).div_ceil(256) * 256;
        let dev = &sh.ctx.device;
        let buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview readback"),
            size: u64::from(row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = dev.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self._tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        sh.ctx.queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map preview readback"));
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        let data = slice.get_mapped_range().expect("mapped readback");
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            let s = (y * row) as usize;
            out.extend_from_slice(&data[s..s + (w * 4) as usize]);
        }
        out
    }

    /// Free after this frame is drawn (see [`Retired`]).
    fn retire(self, sh: &Shared) {
        sh.retired.push(self);
    }
}

/// A layer's mask at proxy size: each source's raster (CPU, for live
/// strokes) and the combined raster on the GPU.
struct MaskCache {
    spec: MaskSpec,
    sources: Vec<Option<SourceRaster>>,
    gpu: GpuMask,
}

struct LiveStroke {
    layer: LayerId,
    /// Which of the layer's mask sources the stroke paints into.
    source: usize,
    raster: StrokeRaster,
    erase: bool,
    opacity: f32,
    buf: Vec<f32>,
}

/// A rendered full-resolution (or near) view of part of the image.
#[derive(Debug)]
pub struct Detail {
    pub tex: DisplayTex,
    /// Full-size image rectangle this detail shows.
    pub image_rect: egui::Rect,
    /// Part of the texture that covers `image_rect` (the rest is halo).
    pub uv: egui::Rect,
    /// Edits it was rendered with; drawn only while they still match.
    pub edits: EditStack,
    pub tints: Vec<MaskTint>,
    /// Rendered pixels per full-size pixel.
    pub scale: f32,
}

/// Most pixels a detail tile covers, so it fits the memory budget.
const DETAIL_PIXELS: f32 = 6.0e6;
/// How far the tile reaches past the visible area on each side, as a share of
/// the visible size, when the budget allows (#167).
const DETAIL_MARGIN: f32 = 0.35;

/// What the canvas needs from the detail tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetailView {
    /// Visible part of the image, full-size pixels.
    pub visible: egui::Rect,
    /// Rendered pixels per full-size pixel, at most 1.
    pub scale: f32,
    pub full: egui::Vec2,
}

impl DetailView {
    /// `screen_scale`: screen pixels per full-size pixel. `None` when the
    /// proxy (`proxy_scale`) is sharp enough.
    pub fn new(
        visible: egui::Rect,
        full: egui::Vec2,
        screen_scale: f32,
        proxy_scale: f32,
    ) -> Option<Self> {
        if !visible.is_positive() {
            return None;
        }
        let scale = screen_scale
            .min(1.0)
            .min((DETAIL_PIXELS / visible.area().max(1.0)).sqrt());
        (scale > proxy_scale * 1.2).then_some(Self {
            visible,
            scale,
            full,
        })
    }

    /// The visible area grown by `share` of the full margin, inside the image.
    fn grown(&self, share: f32) -> egui::Rect {
        let rendered = self.visible.area() * self.scale * self.scale;
        // Growing each side by m multiplies the area by (1 + 2m)^2.
        let fits = ((DETAIL_PIXELS / rendered.max(1.0)).sqrt() - 1.0) / 2.0;
        let m = fits.clamp(0.0, DETAIL_MARGIN) * share;
        self.visible
            .expand2(self.visible.size() * m)
            .intersect(egui::Rect::from_min_size(egui::Pos2::ZERO, self.full))
    }

    /// The area to render: the visible part and a margin to pan into.
    pub fn region(&self) -> egui::Rect {
        self.grown(1.0)
    }

    /// Whether a tile showing `rect` is about to run out: half the margin is
    /// used up on some side.
    pub fn runs_out(&self, rect: egui::Rect) -> bool {
        !rect.expand(1.0).contains_rect(self.grown(0.5))
    }

    /// Whether a tile rendered at `tile_scale` is too coarse for this zoom.
    pub fn too_coarse(&self, tile_scale: f32) -> bool {
        self.scale > tile_scale * 1.05
    }
}

/// A detail render on its own thread, so panning stays smooth (#167).
struct DetailJob {
    sh: Arc<Shared>,
    ai: Arc<dyn AiMasks + Send + Sync>,
    full: Arc<ImageF32>,
    edits: EditStack,
    tints: Vec<MaskTint>,
    region: egui::Rect,
    scale: f32,
}

/// What a [`DetailJob`] made; egui doesn't know the texture yet.
struct DetailDone {
    tex: wgpu::Texture,
    image_rect: egui::Rect,
    uv: egui::Rect,
    edits: EditStack,
    tints: Vec<MaskTint>,
    scale: f32,
    ms: f32,
}

/// What one render stage's pixels depend on: the whole-image ops, or a
/// layer's mask and ops (not its name or overlay colour).
#[derive(Debug, Clone, PartialEq)]
enum StageKey {
    Global(Vec<EditOp>),
    Layer(MaskSpec, Vec<EditOp>),
}

/// The image after the first `stages` of a render.
struct Checkpoint {
    stages: Vec<StageKey>,
    img: GpuImage,
}

/// Whether `spec`'s pixels depend on the AI mask sources.
fn uses_ai(spec: &MaskSpec) -> bool {
    spec.sources
        .iter()
        .any(|s| matches!(s.source, MaskSource::Ai(_)))
}

/// The stages of `edits` (those with steps) and the steps each runs.
fn stages(edits: &EditStack, steps: &[Step]) -> Vec<(StageKey, Range<usize>)> {
    let mut out: Vec<(StageKey, Range<usize>)> = Vec::new();
    let mut i = 0;
    while i < steps.len() {
        let layer = steps[i].layer;
        let mut j = i;
        while j < steps.len() && steps[j].layer == layer {
            j += 1;
        }
        let key = match layer {
            None => StageKey::Global(edits.ops.clone()),
            Some(li) => {
                let l = &edits.layers[li];
                StageKey::Layer(l.mask.clone(), l.ops.clone())
            }
        };
        out.push((key, i..j));
        i = j;
    }
    out
}

pub struct Preview {
    sh: Arc<Shared>,
    pub w: u32,
    pub h: u32,
    pub full: [u32; 2],
    /// Proxy pixels per full-size pixel.
    pub scale: f32,
    /// The proxy as decoded, and on the GPU with the spots in `healed`
    /// rendered (#151): spots render first, so they change the source.
    proxy: ImageF32,
    healed: Vec<Spot>,
    src: GpuImage,
    pub before: DisplayTex,
    pub after: DisplayTex,
    masks: HashMap<LayerId, MaskCache>,
    live: Option<LiveStroke>,
    checkpoint: Option<Checkpoint>,
    last_stages: Vec<StageKey>,
    /// AI mask sources for this photo (scene analysis, #106).
    ai: Arc<dyn AiMasks + Send + Sync>,
    pub detail: Option<Detail>,
    detail_rx: Option<mpsc::Receiver<Result<DetailDone, String>>>,
    /// Stages the last render ran (of how many), for timing reports.
    pub last_stages_run: (usize, usize),
    pub last_ms: Option<f32>,
    pub last_detail_ms: Option<f32>,
}

impl std::fmt::Debug for Preview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Preview")
            .field("w", &self.w)
            .field("h", &self.h)
            .field("full", &self.full)
            .finish_non_exhaustive()
    }
}

impl Preview {
    pub fn new(
        sh: Arc<Shared>,
        renderer: &mut egui_wgpu::Renderer,
        proxy: &ImageF32,
        full: [u32; 2],
    ) -> Self {
        let (w, h) = (proxy.width(), proxy.height());
        let src = sh.kernels.upload(&sh.ctx, proxy);
        let before = DisplayTex::new(&sh, renderer, w, h);
        let after = DisplayTex::new(&sh, renderer, w, h);
        let mut enc = sh.ctx.device.create_command_encoder(&Default::default());
        sh.kernels
            .display_into(&sh.ctx, &mut enc, &src, &before.view, &[]);
        sh.ctx.queue.submit([enc.finish()]);
        Self {
            scale: w.max(h) as f32 / full[0].max(full[1]) as f32,
            sh,
            w,
            h,
            full,
            proxy: proxy.clone(),
            healed: Vec::new(),
            src,
            before,
            after,
            masks: HashMap::new(),
            live: None,
            checkpoint: None,
            last_stages: Vec::new(),
            ai: Arc::new(NoAiMasks),
            detail: None,
            detail_rx: None,
            last_stages_run: (0, 0),
            last_ms: None,
            last_detail_ms: None,
        }
    }

    /// Release the textures once the current frame has been drawn.
    pub fn free(self) {
        let sh = Arc::clone(&self.sh);
        self.before.retire(&sh);
        self.after.retire(&sh);
        if let Some(d) = self.detail {
            d.tex.retire(&sh);
        }
    }

    /// The GPU state this preview uses (missions only).
    #[cfg(test)]
    pub fn shared(&self) -> &Shared {
        &self.sh
    }

    pub fn frame(&self) -> Frame {
        Frame::whole(self.w, self.h)
    }

    /// The proxy as decoded, without spots (for choosing heal sources).
    pub fn proxy(&self) -> &ImageF32 {
        &self.proxy
    }

    /// Render `spots` into the source if they changed; every stage then
    /// renders again.
    fn sync_spots(&mut self, spots: &[Spot]) {
        if self.healed == spots {
            return;
        }
        let mut img = self.proxy.clone();
        heal::apply(&mut img, spots, self.frame());
        self.src = self.sh.kernels.upload(&self.sh.ctx, &img);
        self.healed = spots.to_vec();
        self.last_stages.clear();
        self.checkpoint = None;
    }

    /// The AI mask sources this preview renders with.
    pub fn ai(&self) -> &dyn AiMasks {
        &*self.ai
    }

    /// The same, shared (export renders with them too).
    pub fn ai_shared(&self) -> Arc<dyn AiMasks + Send + Sync> {
        Arc::clone(&self.ai)
    }

    /// New AI mask sources (analysis finished): masks that use them are
    /// rasterised again on the next render, and rendering restarts from the
    /// first stage whose mask uses them. Brush-only masks, and the checkpoint
    /// before them, are kept: analysis landing mid-edit must not make the next
    /// slider move re-render every layer (M3 Omarchy gate, layers mission).
    pub fn set_ai(&mut self, ai: Arc<dyn AiMasks + Send + Sync>) {
        self.ai = ai;
        let live = self.live.as_ref().map(|l| l.layer);
        self.masks
            .retain(|id, c| live == Some(*id) || !uses_ai(&c.spec));
        if let Some(first) = self
            .last_stages
            .iter()
            .position(|k| matches!(k, StageKey::Layer(spec, _) if uses_ai(spec)))
        {
            self.last_stages.truncate(first);
            if self
                .checkpoint
                .as_ref()
                .is_some_and(|c| c.stages.len() > first)
            {
                self.checkpoint = None;
            }
        }
        // Also forget a render still running with the old masks.
        self.detail_rx = None;
        if let Some(d) = self.detail.take() {
            d.tex.retire(&self.sh);
        }
    }

    /// Make sure `layer`'s cached mask matches its spec (re-rasterise if not).
    fn sync_mask(&mut self, layer: &Layer) {
        if self
            .masks
            .get(&layer.id)
            .is_some_and(|c| c.spec == layer.mask)
        {
            return;
        }
        let frame = self.frame();
        let sources = layer.mask.source_rasters(frame, &*self.ai);
        let refs: Vec<Option<SourceRows<'_>>> = sources
            .iter()
            .map(|r| r.as_ref().map(SourceRaster::rows))
            .collect();
        let mut raster = vec![0.0; frame.len()];
        layer.mask.combine_into(&refs, &mut raster);
        let gpu = self
            .sh
            .kernels
            .upload_mask(&self.sh.ctx, self.w, self.h, &raster);
        self.masks.insert(
            layer.id,
            MaskCache {
                spec: layer.mask.clone(),
                sources,
                gpu,
            },
        );
    }

    /// Number of layer masks cached (tests).
    #[cfg(test)]
    pub fn cached_masks(&self) -> usize {
        self.masks.len()
    }

    /// Render `edits` into the `after` texture, with each of `tints` tinted on
    /// top in its layer's colour, in order. Re-renders only from the first
    /// stage that changed since the last render (or the layer being painted).
    pub fn render(&mut self, edits: &EditStack, tints: &[MaskTint]) -> Result<(), String> {
        let t = Instant::now();
        let edits = &*edits.for_render();
        let steps = steps(edits, self.scale).map_err(|e| e.to_string())?;
        self.sync_spots(&edits.visible_spots());
        let live_layer = self.live.as_ref().map(|l| l.layer);
        for l in &edits.layers {
            // A live stroke keeps writing into its cached GPU mask; don't
            // replace it underneath.
            if (l.renders() || tints.iter().any(|t| t.layer == l.id)) && live_layer != Some(l.id) {
                self.sync_mask(l);
            }
        }
        // Forget masks of layers that are gone.
        self.masks
            .retain(|id, _| live_layer == Some(*id) || edits.layer(*id).is_some());

        let stages = stages(edits, &steps);
        let keys: Vec<StageKey> = stages.iter().map(|(k, _)| k.clone()).collect();
        let mut changed = keys
            .iter()
            .zip(&self.last_stages)
            .position(|(a, b)| a != b)
            .or((keys.len() != self.last_stages.len())
                .then(|| keys.len().min(self.last_stages.len())));
        if let Some(live) = live_layer
            && let Some(li) = edits.layer_index(live)
            && let Some(si) = stages
                .iter()
                .position(|(_, r)| steps[r.start].layer == Some(li))
        {
            changed = Some(changed.map_or(si, |c| c.min(si)));
        }
        let base = self.checkpoint.take().filter(|c| {
            let n = c.stages.len();
            n <= keys.len() && c.stages[..] == keys[..n] && changed.is_none_or(|ch| n <= ch)
        });
        let start = base.as_ref().map_or(0, |c| c.stages.len());

        let sh = Arc::clone(&self.sh);
        let mut cur: Option<GpuImage> = None;
        let mut saved: Option<Checkpoint> = None;
        for (si, (_, range)) in stages.iter().enumerate().skip(start) {
            if changed == Some(si) && si > start {
                saved = Some(Checkpoint {
                    stages: keys[..si].to_vec(),
                    img: cur.take().expect("rendered a stage since the start"),
                });
            }
            // One submission per stage, so a stage's intermediates can be
            // freed before the next allocates.
            let mut enc = sh.ctx.device.create_command_encoder(&Default::default());
            for step in &steps[range.clone()] {
                let mask = step
                    .layer
                    .and_then(|li| self.masks.get(&edits.layers[li].id))
                    .map(|c| &c.gpu);
                let input = cur
                    .as_ref()
                    .or(saved.as_ref().map(|c| &c.img))
                    .or(base.as_ref().map(|c| &c.img))
                    .unwrap_or(&self.src);
                cur = Some(step.gpu(sh.gpu(), &mut enc, input, mask));
            }
            sh.ctx.queue.submit([enc.finish()]);
        }
        let mut enc = sh.ctx.device.create_command_encoder(&Default::default());
        let out = cur
            .as_ref()
            .or(saved.as_ref().map(|c| &c.img))
            .or(base.as_ref().map(|c| &c.img))
            .unwrap_or(&self.src);
        let ov: Vec<Overlay<'_>> = tints
            .iter()
            .filter_map(|t| {
                let l = edits.layer(t.layer)?;
                let c = self.masks.get(&t.layer)?;
                Some(Overlay {
                    mask: &c.gpu,
                    strength: t.strength,
                    color: l.color,
                })
            })
            .collect();
        sh.kernels
            .display_into(&sh.ctx, &mut enc, out, &self.after.view, &ov);
        sh.ctx.queue.submit([enc.finish()]);
        // Wait, so a fast drag can't queue up frames and the timing is real.
        let _ = sh.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        self.last_stages_run = (stages.len() - start, stages.len());
        self.checkpoint = saved.or(base);
        self.last_stages = keys;
        self.last_ms = Some(t.elapsed().as_secs_f32() * 1000.0);
        Ok(())
    }

    /// Start painting a stroke into `layer`'s brush source (the layer must
    /// already have one: see `Edits::ensure_brush`).
    pub fn begin_stroke(&mut self, layer: &Layer, s: &Stroke) {
        self.sync_mask(layer);
        let Some(source) = layer.mask.brush_index() else {
            return;
        };
        self.live = Some(LiveStroke {
            layer: layer.id,
            source,
            raster: StrokeRaster::new(s, self.frame()),
            erase: s.erase,
            opacity: s.opacity,
            buf: vec![0.0; self.frame().len()],
        });
    }

    /// Extend the live stroke and update the GPU mask rows it touched.
    pub fn extend_stroke(&mut self, points: &[[f32; 2]]) {
        let frame = self.frame();
        let Some(live) = self.live.as_mut() else {
            return;
        };
        let Some(rect) = live.raster.add_points(&mut live.buf, points) else {
            return;
        };
        let Some(cache) = self.masks.get(&live.layer) else {
            return;
        };
        let w = frame.w as usize;
        let rows_range = rect.y0 as usize * w..rect.y1 as usize * w;
        // The brush source's rows (value and keep) with the stroke so far...
        let empty;
        let base = match cache.sources[live.source].as_ref() {
            Some(b) => b,
            None => {
                empty = SourceRaster {
                    value: vec![0.0; frame.len()],
                    keep: Some(vec![1.0; frame.len()]),
                };
                &empty
            }
        };
        let (brush, keep) = live_rows(base, &live.buf, frame, rect, live.erase, live.opacity);
        // ...combined with the other sources' rows.
        let srcs: Vec<Option<SourceRows<'_>>> = cache
            .sources
            .iter()
            .enumerate()
            .map(|(i, r)| {
                if i == live.source {
                    Some(SourceRows {
                        value: &brush,
                        keep: keep.as_deref(),
                    })
                } else {
                    r.as_ref().map(|r| r.window(rows_range.clone()))
                }
            })
            .collect();
        let mut rows = vec![0.0; rows_range.len()];
        cache.spec.combine_into(&srcs, &mut rows);
        self.sh
            .kernels
            .write_mask_rows(&self.sh.ctx, &cache.gpu, rect.y0, &rows);
    }

    /// Finish the live stroke. The caller commits it to the edits; the next
    /// render re-rasterises the mask from the strokes.
    pub fn end_stroke(&mut self) {
        self.live = None;
    }

    /// Abandon the live stroke and forget the cached mask it drew into.
    pub fn cancel_stroke(&mut self) {
        if let Some(l) = self.live.take() {
            self.masks.remove(&l.layer);
        }
    }

    /// Start rendering `view` of `full` on another thread, unless a render
    /// is already running. [`poll_detail`](Self::poll_detail) picks it up.
    pub fn start_detail(
        &mut self,
        full: &Arc<ImageF32>,
        edits: &EditStack,
        view: &DetailView,
        tints: &[MaskTint],
        wake: impl FnOnce() + Send + 'static,
    ) {
        if self.detail_rx.is_some() {
            return;
        }
        let job = DetailJob {
            sh: Arc::clone(&self.sh),
            ai: Arc::clone(&self.ai),
            full: Arc::clone(full),
            edits: edits.clone(),
            tints: tints.to_vec(),
            region: view.region(),
            scale: view.scale,
        };
        let (tx, rx) = mpsc::channel();
        self.detail_rx = Some(rx);
        std::thread::spawn(move || {
            // The photo may have been closed meanwhile: nobody listens then.
            let _ = tx.send(job.run());
            wake();
        });
    }

    /// Show a finished detail render, if there is one.
    pub fn poll_detail(&mut self, renderer: &mut egui_wgpu::Renderer) -> Result<(), String> {
        let Some(rx) = &self.detail_rx else {
            return Ok(());
        };
        let done = match rx.try_recv() {
            Err(mpsc::TryRecvError::Empty) => return Ok(()),
            Err(mpsc::TryRecvError::Disconnected) => Err("the renderer stopped".into()),
            Ok(r) => r,
        };
        self.detail_rx = None;
        let d = done?;
        let tex = DisplayTex::register(&self.sh, renderer, d.tex);
        // The canvas may have painted the old tile this frame: free it later.
        if let Some(old) = self.detail.take() {
            old.tex.retire(&self.sh);
        }
        self.detail = Some(Detail {
            tex,
            image_rect: d.image_rect,
            uv: d.uv,
            edits: d.edits,
            tints: d.tints,
            scale: d.scale,
        });
        self.last_detail_ms = Some(d.ms);
        Ok(())
    }
}

impl DetailJob {
    /// Render `region` (full-size pixels) of `full` with the edits for 1:1 viewing,
    /// at `scale` â‰¤ 1 rendered pixels per full pixel.
    fn run(self) -> Result<DetailDone, String> {
        let Self {
            sh,
            ai,
            full,
            edits: wanted,
            tints,
            region,
            scale,
        } = self;
        let t = Instant::now();
        let edits = &*wanted.for_render();
        let steps = steps(edits, scale).map_err(|e| e.to_string())?;
        let (fw, fh) = (full.width() as f32, full.height() as f32);
        // Context for the ops' blurs, and for spots whose source lies outside.
        let spots = edits.visible_spots();
        let halo_full = (steps.iter().map(|s| s.halo()).sum::<u32>() as f32 / scale).ceil()
            + (heal::reach(&spots) * fw.max(fh)).ceil();
        let input = region.expand(halo_full).intersect(egui::Rect::from_min_max(
            egui::Pos2::ZERO,
            egui::pos2(fw, fh),
        ));
        let (ix, iy) = (input.min.x.floor() as u32, input.min.y.floor() as u32);
        let iw = (input.max.x.ceil() as u32 - ix).max(1);
        let ih = (input.max.y.ceil() as u32 - iy).max(1);
        // Crop at full size, then shrink if this view needs less.
        let mut crop = ImageF32::new(iw, ih).map_err(|e| e.to_string())?;
        {
            let (src, dst, fw) = (full.pixels(), crop.pixels_mut(), full.width() as usize);
            for y in 0..ih as usize {
                let s = ((iy as usize + y) * fw + ix as usize) * 4;
                dst[y * iw as usize * 4..(y + 1) * iw as usize * 4]
                    .copy_from_slice(&src[s..s + iw as usize * 4]);
            }
        }
        let crop = if scale < 0.999 {
            proxy::downscale(&crop, ((iw.max(ih)) as f32 * scale).round().max(1.0) as u32)
        } else {
            crop
        };
        let (cw, ch) = (crop.width(), crop.height());
        let s = cw as f32 / iw as f32;
        let frame = Frame {
            full_w: (fw * s).round() as u32,
            full_h: (fh * s).round() as u32,
            x0: (ix as f32 * s).round() as u32,
            y0: (iy as f32 * s).round() as u32,
            w: cw,
            h: ch,
        };
        let mut crop = crop;
        heal::apply(&mut crop, &spots, frame);
        let (k, ctx) = (&sh.kernels, &sh.ctx);
        let src = k.upload(ctx, &crop);
        let mut rasters = layer_rasters(edits, &steps, frame, &*ai);
        // Tinted layers may have no steps yet (nothing adjusted).
        let tinted: Vec<(usize, f32)> = tints
            .iter()
            .filter_map(|t| Some((edits.layer_index(t.layer)?, t.strength)))
            .collect();
        for &(li, _) in &tinted {
            if rasters[li].is_none() {
                rasters[li] = Some(edits.layers[li].mask.rasterize_region(frame, &*ai));
            }
        }
        let masks: Vec<Option<GpuMask>> = rasters
            .iter()
            .map(|r| r.as_ref().map(|r| k.upload_mask(ctx, cw, ch, r)))
            .collect();
        let mut cur: Option<GpuImage> = None;
        for (_, range) in stages(edits, &steps) {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            for step in &steps[range] {
                let input = cur.as_ref().unwrap_or(&src);
                let m = step.layer.and_then(|li| masks[li].as_ref());
                cur = Some(step.gpu(sh.gpu(), &mut enc, input, m));
            }
            ctx.queue.submit([enc.finish()]);
        }
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let out = cur.as_ref().unwrap_or(&src);
        let tex = DisplayTex::create(&sh, cw, ch);
        let tex_view = tex.create_view(&Default::default());
        let ov: Vec<Overlay<'_>> = tinted
            .iter()
            .filter_map(|&(li, strength)| {
                Some(Overlay {
                    mask: masks[li].as_ref()?,
                    strength,
                    color: edits.layers[li].color,
                })
            })
            .collect();
        k.display_into(ctx, &mut enc, out, &tex_view, &ov);
        ctx.queue.submit([enc.finish()]);
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        let in_rect = egui::Rect::from_min_size(
            egui::pos2(ix as f32, iy as f32),
            egui::vec2(iw as f32, ih as f32),
        );
        let core = region.intersect(in_rect);
        let uv = egui::Rect::from_min_max(
            ((core.min - in_rect.min) / in_rect.size()).to_pos2(),
            ((core.max - in_rect.min) / in_rect.size()).to_pos2(),
        );
        Ok(DetailDone {
            tex,
            image_rect: core,
            uv,
            edits: wanted,
            tints,
            scale,
            ms: t.elapsed().as_secs_f32() * 1000.0,
        })
    }
}

/// Rows `rect.y0..rect.y1` of the mask as it looks with the live stroke so far:
/// the committed mask (`base`) with the stroke's coverage (`stroke`)
/// composited over whole rows. (Whole rows, not just the columns this segment
/// touched: earlier segments of the same stroke may share those rows.)
/// The brush source's rows `rect` covers with the live stroke composited:
/// its value and, if it has one, its keep plane.
fn live_rows(
    base: &SourceRaster,
    stroke: &[f32],
    frame: Frame,
    rect: PixelRect,
    erase: bool,
    opacity: f32,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let w = frame.w as usize;
    let (y0, y1) = (rect.y0 as usize, rect.y1 as usize);
    let mut rows = base.value[y0 * w..y1 * w].to_vec();
    let local = Frame {
        h: rect.y1 - rect.y0,
        ..frame
    };
    let r = PixelRect {
        x0: 0,
        y0: 0,
        x1: frame.w,
        y1: rect.y1 - rect.y0,
    };
    composite(&mut rows, &stroke[y0 * w..y1 * w], local, r, erase, opacity);
    let keep = base.keep.as_ref().map(|k| {
        let mut k = k[y0 * w..y1 * w].to_vec();
        composite_keep(&mut k, &stroke[y0 * w..y1 * w], local, r, opacity);
        k
    });
    (rows, keep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use evita_core::Mask;

    /// Regression for the "Missing texture" flicker: a texture retired
    /// during a frame stays alive until the next frame takes it.
    /// The detail tile reaches past the visible area, stays inside the photo
    /// and the memory budget, and asks for more before it runs out (#167).
    #[test]
    fn detail_tile_has_a_margin_to_pan_into() {
        use egui::{Rect, pos2, vec2};
        let full = vec2(6000.0, 4000.0);
        let vis = Rect::from_min_size(pos2(2000.0, 1500.0), vec2(1200.0, 800.0));
        let v = DetailView::new(vis, full, 1.0, 0.34).unwrap();
        let tile = v.region();
        assert!((tile.width() - 1200.0 * 1.7).abs() < 1.0, "{tile:?}");
        assert!(tile.area() <= DETAIL_PIXELS);
        assert!(!v.runs_out(tile));
        let moved = |dx: f32| DetailView {
            visible: vis.translate(vec2(dx, 0.0)),
            ..v
        };
        assert!(!moved(150.0).runs_out(tile), "still inside the margin");
        assert!(moved(300.0).runs_out(tile), "asks before the edge shows");
        assert!(tile.contains_rect(moved(300.0).visible));

        // In a corner the margin stops at the photo's edge, and that's enough.
        let corner = DetailView {
            visible: Rect::from_min_size(egui::Pos2::ZERO, vec2(1200.0, 800.0)),
            ..v
        };
        assert!(!corner.runs_out(corner.region()));
        // A huge screen: no margin over budget, and no endless re-rendering.
        let all = Rect::from_min_size(egui::Pos2::ZERO, full);
        let big = DetailView::new(all.shrink(500.0), full, 1.0, 0.34).unwrap();
        assert!(big.region().area() * big.scale * big.scale <= DETAIL_PIXELS * 1.01);
        assert!(!big.runs_out(big.region()));
        // The proxy is enough when zoomed out.
        assert!(DetailView::new(all, full, 0.3, 0.34).is_none());
    }

    /// Zooming in further replaces a tile rendered for a lower zoom, although
    /// it still covers the visible area (#167).
    #[test]
    fn zooming_in_needs_a_finer_tile() {
        use egui::{Rect, pos2, vec2};
        let vis = Rect::from_min_size(pos2(2000.0, 1500.0), vec2(1200.0, 800.0));
        let v = DetailView::new(vis, vec2(6000.0, 4000.0), 1.0, 0.34).unwrap();
        assert!(v.too_coarse(0.5));
        assert!(!v.too_coarse(1.0));
    }

    #[test]
    fn retired_textures_outlive_the_frame_that_drew_them() {
        let bin = Retired::default();
        let alive = Arc::new(());
        // Frame N: the canvas paints it, then the render step replaces it.
        bin.push(Arc::clone(&alive));
        assert_eq!(Arc::strong_count(&alive), 2, "freed during frame N");
        // Frame N+1 starts: now it may go.
        let freed = bin.take();
        assert_eq!(freed.len(), 1);
        drop(freed);
        assert_eq!(Arc::strong_count(&alive), 1);
        assert!(bin.take().is_empty(), "each texture is freed once");
    }

    fn stroke(erase: bool, points: Vec<[f32; 2]>) -> Stroke {
        Stroke {
            erase,
            radius: 0.08,
            hardness: 0.4,
            opacity: 0.7,
            points,
        }
    }

    /// Painting live, a few points at a time, must end up exactly where a
    /// full re-rasterisation of the committed strokes does.
    #[test]
    fn live_stroke_rows_match_full_rasterisation() {
        let frame = Frame::whole(96, 64);
        let first = stroke(false, vec![[0.2, 0.2], [0.6, 0.4]]);
        let base_mask = Mask {
            strokes: vec![first.clone()],
        };
        let (value, keep) = base_mask.rasterize_region_with_keep(frame);
        let base = SourceRaster {
            value,
            keep: Some(keep),
        };
        for erase in [false, true] {
            let pts = vec![[0.1, 0.5], [0.3, 0.45], [0.5, 0.3], [0.8, 0.2], [0.9, 0.55]];
            let s = stroke(erase, pts.clone());
            let mut gpu_view = base.value.clone();
            let mut keep_view = base.keep.clone().unwrap();
            let mut raster = StrokeRaster::new(&s, frame);
            let mut buf = vec![0.0; frame.len()];
            for chunk in pts.chunks(2) {
                if let Some(rect) = raster.add_points(&mut buf, chunk) {
                    let (rows, keep) = live_rows(&base, &buf, frame, rect, s.erase, s.opacity);
                    let w = frame.w as usize;
                    let range = rect.y0 as usize * w..rect.y1 as usize * w;
                    gpu_view[range.clone()].copy_from_slice(&rows);
                    keep_view[range].copy_from_slice(&keep.unwrap());
                }
            }
            let (want, want_keep) = Mask {
                strokes: vec![first.clone(), s],
            }
            .rasterize_region_with_keep(frame);
            let worst_keep = keep_view
                .iter()
                .zip(&want_keep)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst_keep < 1e-5,
                "erase={erase}: live keep differs by {worst_keep}"
            );
            let worst = gpu_view
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-5, "erase={erase}: live differs by {worst}");
            assert_ne!(gpu_view, base.value, "the stroke changed nothing");
        }
    }
}
