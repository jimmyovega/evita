//! GPU preview of one photo: the edit chain on a resident proxy, written
//! straight into textures the canvas draws (no readback), and a full-size
//! "detail" render of the visible region when zoomed past the proxy.
//!
//! Masks are rasterised on the CPU at proxy size and cached per effect on the
//! GPU. While a stroke is painted, only the rows it touched are re-uploaded.

use crate::proxy;
use evita_core::{
    EditOp, ImageF32, Mask, Stroke,
    mask::{Frame, PixelRect, StrokeRaster, composite},
};
use evita_effects::{Gpu, steps};
use evita_gpu::{GpuContext, GpuImage, GpuMask, Kernels, wgpu};
use std::{collections::HashMap, sync::Arc, time::Instant};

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
    pub size: [u32; 2],
}

impl DisplayTex {
    fn new(sh: &Shared, renderer: &mut egui_wgpu::Renderer, w: u32, h: u32) -> Self {
        let tex = sh.ctx.device.create_texture(&wgpu::TextureDescriptor {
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
        });
        let view = tex.create_view(&Default::default());
        let id = renderer.register_native_texture(&sh.ctx.device, &view, wgpu::FilterMode::Linear);
        Self {
            _tex: tex,
            view,
            id,
            size: [w, h],
        }
    }

    /// Read the texture back as tightly packed RGBA8 rows (missions only).
    #[cfg(test)]
    pub fn read(&self, sh: &Shared) -> Vec<u8> {
        let [w, h] = self.size;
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

struct MaskCache {
    mask: Mask,
    raster: Vec<f32>,
    gpu: GpuMask,
}

struct LiveStroke {
    effect: String,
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
    /// Ops it was rendered with; drawn only while they still match.
    pub ops: Vec<EditOp>,
    pub overlay: bool,
}

pub struct Preview {
    sh: Arc<Shared>,
    pub w: u32,
    pub h: u32,
    pub full: [u32; 2],
    /// Proxy pixels per full-size pixel.
    pub scale: f32,
    src: GpuImage,
    pub before: DisplayTex,
    pub after: DisplayTex,
    masks: HashMap<String, MaskCache>,
    live: Option<LiveStroke>,
    pub detail: Option<Detail>,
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
            .display_into(&sh.ctx, &mut enc, &src, &before.view, None);
        sh.ctx.queue.submit([enc.finish()]);
        Self {
            scale: w.max(h) as f32 / full[0].max(full[1]) as f32,
            sh,
            w,
            h,
            full,
            src,
            before,
            after,
            masks: HashMap::new(),
            live: None,
            detail: None,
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

    fn frame(&self) -> Frame {
        Frame::whole(self.w, self.h)
    }

    /// Make sure `effect`'s cached mask is `mask` (re-rasterise if it changed).
    fn sync_mask(&mut self, effect: &str, mask: &Mask) {
        if self.masks.get(effect).is_some_and(|c| &c.mask == mask) {
            return;
        }
        let raster = mask.rasterize_region(self.frame());
        let gpu = self
            .sh
            .kernels
            .upload_mask(&self.sh.ctx, self.w, self.h, &raster);
        self.masks.insert(
            effect.to_owned(),
            MaskCache {
                mask: mask.clone(),
                raster,
                gpu,
            },
        );
    }

    /// Render `ops` into the `after` texture. With `overlay`, that effect's
    /// mask is tinted on top.
    pub fn render(&mut self, ops: &[EditOp], overlay: Option<&str>) -> Result<(), String> {
        let t = Instant::now();
        let steps = steps(ops, self.scale).map_err(|e| e.to_string())?;
        let enabled: Vec<&EditOp> = ops.iter().filter(|o| o.enabled).collect();
        for op in ops {
            if let Some(m) = &op.mask {
                // A live stroke keeps writing into the cached GPU mask; don't
                // replace it underneath.
                if self.live.as_ref().is_none_or(|l| l.effect != op.effect.0) {
                    self.sync_mask(&op.effect.0, m);
                }
            }
        }
        let sh = Arc::clone(&self.sh);
        let mut enc = sh.ctx.device.create_command_encoder(&Default::default());
        let mut cur: Option<GpuImage> = None;
        for (op, step) in enabled.iter().zip(&steps) {
            let mask = op
                .mask
                .as_ref()
                .and_then(|_| self.masks.get(&op.effect.0))
                .map(|c| &c.gpu);
            let input = cur.as_ref().unwrap_or(&self.src);
            cur = Some(step.gpu(sh.gpu(), &mut enc, input, mask));
        }
        let out = cur.as_ref().unwrap_or(&self.src);
        let ov = overlay
            .and_then(|e| {
                ops.iter()
                    .find(|o| o.effect.0 == e)
                    .and_then(|o| o.mask.as_ref())
                    .and(self.masks.get(e))
            })
            .map(|c| (&c.gpu, 0.45));
        sh.kernels
            .display_into(&sh.ctx, &mut enc, out, &self.after.view, ov);
        sh.ctx.queue.submit([enc.finish()]);
        // Wait, so a fast drag can't queue up frames and the timing is real.
        let _ = sh.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        self.last_ms = Some(t.elapsed().as_secs_f32() * 1000.0);
        Ok(())
    }

    /// Start painting a stroke into `effect`'s mask (which must be `mask`).
    pub fn begin_stroke(&mut self, effect: &str, mask: &Mask, s: &Stroke) {
        self.sync_mask(effect, mask);
        self.live = Some(LiveStroke {
            effect: effect.to_owned(),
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
        let Some(cache) = self.masks.get(&live.effect) else {
            return;
        };
        let rows = live_rows(
            &cache.raster,
            &live.buf,
            frame,
            rect,
            live.erase,
            live.opacity,
        );
        self.sh
            .kernels
            .write_mask_rows(&self.sh.ctx, &cache.gpu, rect.y0, &rows);
    }

    /// Finish the live stroke. The caller commits it to the edit list; the
    /// next render re-rasterises the mask from the strokes.
    pub fn end_stroke(&mut self) {
        self.live = None;
    }

    /// Abandon the live stroke and forget the cached mask it drew into.
    pub fn cancel_stroke(&mut self) {
        if let Some(l) = self.live.take() {
            self.masks.remove(&l.effect);
        }
    }

    /// Render `region` (full-size pixels) of `full` with `ops` for 1:1 viewing,
    /// at `scale` ≤ 1 rendered pixels per full pixel.
    pub fn render_detail(
        &mut self,
        renderer: &mut egui_wgpu::Renderer,
        full: &ImageF32,
        ops: &[EditOp],
        region: egui::Rect,
        scale: f32,
        overlay: Option<&str>,
    ) -> Result<(), String> {
        let t = Instant::now();
        let steps = steps(ops, scale).map_err(|e| e.to_string())?;
        let halo_full = (steps.iter().map(|s| s.halo()).sum::<u32>() as f32 / scale).ceil();
        let (fw, fh) = (full.width() as f32, full.height() as f32);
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
        let sh = Arc::clone(&self.sh);
        let (k, ctx) = (&sh.kernels, &sh.ctx);
        let src = k.upload(ctx, &crop);
        let enabled: Vec<&EditOp> = ops.iter().filter(|o| o.enabled).collect();
        let masks: Vec<Option<(String, GpuMask)>> = enabled
            .iter()
            .map(|o| {
                o.mask.as_ref().map(|m| {
                    let r = m.rasterize_region(frame);
                    (o.effect.0.clone(), k.upload_mask(ctx, cw, ch, &r))
                })
            })
            .collect();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let mut cur: Option<GpuImage> = None;
        for (step, m) in steps.iter().zip(&masks) {
            let input = cur.as_ref().unwrap_or(&src);
            cur = Some(step.gpu(sh.gpu(), &mut enc, input, m.as_ref().map(|(_, g)| g)));
        }
        let out = cur.as_ref().unwrap_or(&src);
        let tex = match self.detail.take() {
            Some(d) if d.tex.size == [cw, ch] => d.tex,
            Some(d) => {
                // The canvas already painted it this frame: free it later.
                d.tex.retire(&sh);
                DisplayTex::new(&sh, renderer, cw, ch)
            }
            None => DisplayTex::new(&sh, renderer, cw, ch),
        };
        let ov = overlay.and_then(|e| {
            masks
                .iter()
                .flatten()
                .find(|(id, _)| id == e)
                .map(|(_, g)| (g, 0.45))
        });
        k.display_into(ctx, &mut enc, out, &tex.view, ov);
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
        self.detail = Some(Detail {
            tex,
            image_rect: core,
            uv,
            ops: ops.to_vec(),
            overlay: overlay.is_some(),
        });
        self.last_detail_ms = Some(t.elapsed().as_secs_f32() * 1000.0);
        Ok(())
    }
}

/// Rows `rect.y0..rect.y1` of the mask as it looks with the live stroke so far:
/// the committed mask (`base`) with the stroke's coverage (`stroke`)
/// composited over whole rows. (Whole rows, not just the columns this segment
/// touched: earlier segments of the same stroke may share those rows.)
fn live_rows(
    base: &[f32],
    stroke: &[f32],
    frame: Frame,
    rect: PixelRect,
    erase: bool,
    opacity: f32,
) -> Vec<f32> {
    let w = frame.w as usize;
    let (y0, y1) = (rect.y0 as usize, rect.y1 as usize);
    let mut rows = base[y0 * w..y1 * w].to_vec();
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
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression for the "Missing texture" flicker: a texture retired
    /// during a frame stays alive until the next frame takes it.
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
        let base = base_mask.rasterize_region(frame);
        for erase in [false, true] {
            let pts = vec![[0.1, 0.5], [0.3, 0.45], [0.5, 0.3], [0.8, 0.2], [0.9, 0.55]];
            let s = stroke(erase, pts.clone());
            let mut gpu_view = base.clone();
            let mut raster = StrokeRaster::new(&s, frame);
            let mut buf = vec![0.0; frame.len()];
            for chunk in pts.chunks(2) {
                if let Some(rect) = raster.add_points(&mut buf, chunk) {
                    let rows = live_rows(&base, &buf, frame, rect, s.erase, s.opacity);
                    let w = frame.w as usize;
                    gpu_view[rect.y0 as usize * w..rect.y1 as usize * w].copy_from_slice(&rows);
                }
            }
            let want = Mask {
                strokes: vec![first.clone(), s],
            }
            .rasterize_region(frame);
            let worst = gpu_view
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-5, "erase={erase}: live differs by {worst}");
            assert_ne!(gpu_view, base, "the stroke changed nothing");
        }
    }
}
