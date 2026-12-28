//! GPU-resident images and kernels recorded into a caller's command encoder.
//!
//! Nothing here waits on the GPU except [`Kernels::read_back`]. The editor
//! records a whole edit chain plus the display pass into one encoder per
//! frame; export does the same per tile and reads back only the tile's core.
//! Each `*_into` call allocates its output buffer; wgpu frees buffers once the
//! GPU is done with them, so dropping intermediates right away is fine.

use crate::{GpuContext, GpuError, Kernels, Params, map_read, tile::Rect};
use evita_core::ImageF32;
use wgpu::util::DeviceExt;

/// RGBA f32 image in a GPU storage buffer.
#[derive(Debug)]
pub struct GpuImage {
    buf: wgpu::Buffer,
    width: u32,
    height: u32,
}

impl GpuImage {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    fn bytes(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * 16
    }
}

/// One f32 mask value per pixel in a GPU storage buffer.
#[derive(Debug)]
pub struct GpuMask {
    buf: wgpu::Buffer,
    width: u32,
    height: u32,
}

impl GpuMask {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }
}

/// A mask tinted over the display: which mask, how strongly (0..1) and in
/// what colour (sRGB).
#[derive(Debug, Clone, Copy)]
pub struct Overlay<'a> {
    pub mask: &'a GpuMask,
    pub strength: f32,
    pub color: [u8; 3],
}

/// Skin smoothing in pixels of the buffer it runs on (already scaled for a
/// preview proxy).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinParams {
    /// 0..1: how much of the mid band (blemishes, unevenness) to remove.
    pub amount: f32,
    /// 0..1: how much fine texture (pores) to keep; 1 keeps all of it.
    pub texture: f32,
    /// Gaussian sigma separating fine texture from the mid band.
    pub sigma_fine: f32,
    /// Gaussian sigma separating the mid band from the base tone.
    pub sigma_coarse: f32,
}

impl SkinParams {
    /// Pixels of context a tile needs around its core: three box passes of the
    /// coarse blur.
    pub fn halo(&self) -> u32 {
        3 * box_radius(self.sigma_coarse)
    }
}

/// Wrinkle softening in pixels of the buffer it runs on (already scaled for a
/// preview proxy).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineParams {
    /// 0..1: how far to fade what is painted into the skin around it.
    pub amount: f32,
    /// The widest line or fold to take away.
    pub width: f32,
    /// Detail finer than this sigma is texture (pores, grain).
    pub keep: f32,
}

impl LineParams {
    /// Sigma that separates shading from the coarsest texture. It stops
    /// growing with the width: pores are as big beside a fold as beside a line.
    pub fn sigma_mid(&self) -> f32 {
        (self.width / 8.0).clamp(1.5 * self.keep, 4.0 * self.keep)
    }

    /// Sigma of the average of the painted skin that sources must resemble.
    pub fn sigma_near(&self) -> f32 {
        self.width * 2.0 / 3.0
    }

    /// Sigmas the skin around the stroke is gathered at, narrow first. Close
    /// to the stroke's edge the narrow ones decide, so no seam shows there.
    pub fn sigmas_fill(&self) -> [f32; 4] {
        [1.0 / 6.0, 1.0 / 3.0, 2.0 / 3.0, 4.0 / 3.0].map(|k| k * self.width)
    }

    /// How many times smaller the fill is worked out: its narrowest sigma
    /// stays at 2.5 cells or more. At most [`Self::MAX_SHRINK`].
    pub fn shrink(&self) -> u32 {
        match self.width {
            60.0.. => 4,
            30.0.. => 2,
            _ => 1,
        }
    }

    /// Tiles that start at a multiple of this share their cells, so they show
    /// no seams.
    pub const MAX_SHRINK: u32 = 4;

    /// Pixels of context a tile needs around its core.
    pub fn halo(&self) -> u32 {
        // The fill is gathered twice (see `fill_missed`), on cells of `k` px;
        // averaging into cells and back takes up to a cell each time.
        let k = self.shrink();
        let small = |sigma: f32| box_radius(sigma / k as f32);
        3 * box_radius(self.sigma_mid())
            + k * (3 * small(self.sigma_near()) + 6 * small(self.sigmas_fill()[3]) + 4)
    }
}

/// Box radius whose three passes approximate a Gaussian of `sigma`
/// (variance of n boxes of width 2r+1 is n((2r+1)² − 1)/12).
pub fn box_radius(sigma: f32) -> u32 {
    if sigma.is_nan() || sigma <= 0.0 {
        return 0;
    }
    (((4.0 * sigma * sigma + 1.0).sqrt() - 1.0) / 2.0).round() as u32
}

/// A buffer binding for [`Kernels::dispatch`].
enum Res<'a> {
    Buf(&'a wgpu::Buffer),
    View(&'a wgpu::TextureView),
}

impl Kernels {
    /// Copy an image to the GPU.
    pub fn upload(&self, ctx: &GpuContext, img: &ImageF32) -> GpuImage {
        self.upload_raw(ctx, img.width(), img.height(), img.pixels())
    }

    /// Copy `w × h` RGBA f32 pixels to the GPU.
    pub fn upload_raw(&self, ctx: &GpuContext, w: u32, h: u32, rgba: &[f32]) -> GpuImage {
        assert_eq!(rgba.len(), w as usize * h as usize * 4, "pixel count");
        let buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("image"),
                contents: bytemuck::cast_slice(rgba),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        GpuImage {
            buf,
            width: w,
            height: h,
        }
    }

    /// Copy a `w × h` mask to the GPU.
    pub fn upload_mask(&self, ctx: &GpuContext, w: u32, h: u32, values: &[f32]) -> GpuMask {
        assert_eq!(values.len(), w as usize * h as usize, "mask size");
        let buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mask"),
                contents: bytemuck::cast_slice(values),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        GpuMask {
            buf,
            width: w,
            height: h,
        }
    }

    /// Overwrite rows `y0..y0 + rows` of a mask (`values` holds whole rows), e.g.
    /// the part a brush stroke just touched.
    pub fn write_mask_rows(&self, ctx: &GpuContext, mask: &GpuMask, y0: u32, values: &[f32]) {
        let w = mask.width as usize;
        assert!(values.len().is_multiple_of(w), "whole rows");
        assert!(
            y0 as usize + values.len() / w <= mask.height as usize,
            "rows in range"
        );
        let offset = u64::from(y0) * u64::from(mask.width) * 4;
        ctx.queue
            .write_buffer(&mask.buf, offset, bytemuck::cast_slice(values));
    }

    fn new_image(&self, ctx: &GpuContext, w: u32, h: u32) -> GpuImage {
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("image"),
            size: u64::from(w) * u64::from(h) * 16,
            // COPY_DST: a zero-radius blur is a buffer copy into this image.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        GpuImage {
            buf,
            width: w,
            height: h,
        }
    }

    /// Record one dispatch covering `params.core_w × core_h`.
    fn dispatch(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        params: Params,
        bindings: &[(u32, Res<'_>)],
    ) {
        let param_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::cast_slice(&params.words()),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = bindings
            .iter()
            .map(|(binding, r)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: match r {
                    Res::Buf(b) => b.as_entire_binding(),
                    Res::View(v) => wgpu::BindingResource::TextureView(v),
                },
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: param_buf.as_entire_binding(),
        });
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(params.core_w.div_ceil(8), params.core_h.div_ceil(8), 1);
    }

    /// A one-input, one-output pass over the whole image.
    fn simple(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        src: &GpuImage,
        params: Params,
    ) -> GpuImage {
        let dst = self.new_image(ctx, src.width, src.height);
        self.dispatch(
            ctx,
            enc,
            pipeline,
            params,
            &[(0, Res::Buf(&src.buf)), (1, Res::Buf(&dst.buf))],
        );
        dst
    }

    /// RGB × 2^`ev`. Matches [`crate::cpu::exposure`].
    pub fn exposure_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        ev: f32,
    ) -> GpuImage {
        let p = Params {
            value: ev.exp2(),
            ..Params::whole(src.width, src.height)
        };
        self.simple(ctx, enc, &self.exposure, src, p)
    }

    /// One dispatch from `src` into an existing `dst` of the same size.
    fn pass(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        src: &GpuImage,
        dst: &GpuImage,
        params: Params,
    ) {
        self.dispatch(
            ctx,
            enc,
            pipeline,
            params,
            &[(0, Res::Buf(&src.buf)), (1, Res::Buf(&dst.buf))],
        );
    }

    /// `passes` box blurs of `radius` from `src` into `out`, ping-ponging
    /// through `tmp`, so a Gaussian needs two buffers instead of six (VRAM:
    /// 4 GB on Windows, ~1.5 GB on the Vega 10).
    #[allow(clippy::too_many_arguments)]
    fn box_passes(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        tmp: &GpuImage,
        out: &GpuImage,
        radius: u32,
        passes: u32,
    ) {
        if radius == 0 {
            enc.copy_buffer_to_buffer(&src.buf, 0, &out.buf, 0, src.bytes());
            return;
        }
        let p = Params {
            radius,
            ..Params::whole(src.width, src.height)
        };
        for i in 0..passes {
            let from = if i == 0 { src } else { out };
            self.pass(ctx, enc, &self.box_blur_h, from, tmp, p);
            self.pass(ctx, enc, &self.box_blur_v, tmp, out, p);
        }
    }

    /// Box blur, clamp-to-edge. Matches [`crate::cpu::box_blur`].
    pub fn box_blur_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        radius: u32,
    ) -> GpuImage {
        let tmp = self.new_image(ctx, src.width, src.height);
        let out = self.new_image(ctx, src.width, src.height);
        self.box_passes(ctx, enc, src, &tmp, &out, radius, 1);
        out
    }

    /// Three box blurs approximating a Gaussian. Matches [`crate::cpu::gaussian`].
    pub fn gaussian_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        sigma: f32,
    ) -> GpuImage {
        let tmp = self.new_image(ctx, src.width, src.height);
        let out = self.new_image(ctx, src.width, src.height);
        self.box_passes(ctx, enc, src, &tmp, &out, box_radius(sigma), 3);
        out
    }

    /// Frequency-separation skin smoothing. Matches [`crate::cpu::skin_smooth`].
    pub fn skin_smooth_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        mask: Option<&GpuMask>,
        sp: SkinParams,
    ) -> GpuImage {
        let (w, h) = (src.width, src.height);
        if let Some(m) = mask {
            assert_eq!((m.width, m.height), (w, h), "mask matches the image");
        }
        let mask_buf = mask.map_or(&self.no_mask, |m| &m.buf);
        let p = Params {
            value: sp.amount,
            value2: sp.texture,
            flags: u32::from(mask.is_some()),
            ..Params::whole(w, h)
        };
        let packed = self.new_image(ctx, w, h);
        self.dispatch(
            ctx,
            enc,
            &self.skin_pack,
            p,
            &[
                (0, Res::Buf(&src.buf)),
                (1, Res::Buf(&packed.buf)),
                (3, Res::Buf(mask_buf)),
            ],
        );
        // Five buffers in all: packed, one shared scratch, the two blurs, out.
        let tmp = self.new_image(ctx, w, h);
        let gf = self.new_image(ctx, w, h);
        let gc = self.new_image(ctx, w, h);
        let rf = box_radius(sp.sigma_fine);
        let rc = box_radius(sp.sigma_coarse);
        self.box_passes(ctx, enc, &packed, &tmp, &gf, rf, 3);
        self.box_passes(ctx, enc, &packed, &tmp, &gc, rc, 3);
        drop(tmp);
        let dst = self.new_image(ctx, w, h);
        self.dispatch(
            ctx,
            enc,
            &self.skin_combine,
            p,
            &[
                (0, Res::Buf(&src.buf)),
                (1, Res::Buf(&dst.buf)),
                (3, Res::Buf(mask_buf)),
                (4, Res::Buf(&gf.buf)),
                (5, Res::Buf(&gc.buf)),
            ],
        );
        dst
    }

    /// Fade what is painted into the skin around it, texture kept. Matches
    /// [`crate::cpu::soften_lines`].
    pub fn soften_lines_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        mask: Option<&GpuMask>,
        lp: LineParams,
    ) -> GpuImage {
        let (w, h) = (src.width, src.height);
        if let Some(m) = mask {
            assert_eq!((m.width, m.height), (w, h), "mask matches the image");
        }
        let mask_buf = mask.map_or(&self.no_mask, |m| &m.buf);
        let p = Params {
            value: lp.amount,
            flags: u32::from(mask.is_some()),
            ..Params::whole(w, h)
        };
        let k = lp.shrink();
        let (sw, sh) = (w.div_ceil(k), h.div_ceil(k));
        let reduce = |enc: &mut wgpu::CommandEncoder, src: &GpuImage| {
            let dst = self.new_image(ctx, sw, sh);
            let p = Params {
                core_w: sw,
                core_h: sh,
                radius: k,
                ..Params::whole(w, h)
            };
            self.pass(ctx, enc, &self.fill_reduce, src, &dst, p);
            dst
        };
        let tmp = self.new_image(ctx, w, h);
        let blur = |enc: &mut wgpu::CommandEncoder, sigma: f32| {
            let out = self.new_image(ctx, w, h);
            self.box_passes(ctx, enc, src, &tmp, &out, box_radius(sigma), 3);
            out
        };
        let small_tmp = self.new_image(ctx, sw, sh);
        let small_blur = |enc: &mut wgpu::CommandEncoder, src: &GpuImage, sigma: f32| {
            let out = self.new_image(ctx, sw, sh);
            let r = box_radius(sigma / k as f32);
            self.box_passes(ctx, enc, src, &small_tmp, &out, r, 3);
            out
        };
        let fine = blur(enc, lp.keep);
        let mid = blur(enc, lp.sigma_mid());
        let packed = self.new_image(ctx, w, h);
        self.dispatch(
            ctx,
            enc,
            &self.skin_pack,
            p,
            &[
                (0, Res::Buf(&mid.buf)),
                (1, Res::Buf(&packed.buf)),
                (3, Res::Buf(mask_buf)),
            ],
        );
        let near = reduce(enc, &packed);
        let near = small_blur(enc, &near, lp.sigma_near());
        self.dispatch(
            ctx,
            enc,
            &self.fill_sources,
            Params { radius: k, ..p },
            &[
                (0, Res::Buf(&mid.buf)),
                (1, Res::Buf(&packed.buf)),
                (3, Res::Buf(mask_buf)),
                (4, Res::Buf(&near.buf)),
                (5, Res::Buf(&src.buf)),
            ],
        );
        let sources = reduce(enc, &packed);
        // Widest first. `base` is the fill to correct, if there is one yet.
        let gather = |enc: &mut wgpu::CommandEncoder, from: &GpuImage, base: Option<&GpuImage>| {
            let mut fill: Option<GpuImage> = None;
            for sigma in lp.sigmas_fill().into_iter().rev() {
                let around = small_blur(enc, from, sigma);
                let dst = self.new_image(ctx, sw, sh);
                let first = if fill.is_none() { 4 } else { 0 };
                let under = fill.as_ref().or(base).unwrap_or(&near);
                self.dispatch(
                    ctx,
                    enc,
                    &self.fill_pull,
                    Params {
                        flags: first | if base.is_some() { 8 } else { 0 },
                        ..Params::whole(sw, sh)
                    },
                    &[
                        (0, Res::Buf(&under.buf)),
                        (1, Res::Buf(&dst.buf)),
                        (4, Res::Buf(&around.buf)),
                        (5, Res::Buf(&base.unwrap_or(&near).buf)),
                    ],
                );
                fill = Some(dst);
            }
            fill.expect("four sigmas")
        };
        let average = gather(enc, &sources, None);
        let missed = self.new_image(ctx, sw, sh);
        self.dispatch(
            ctx,
            enc,
            &self.fill_missed,
            Params::whole(sw, sh),
            &[
                (0, Res::Buf(&sources.buf)),
                (1, Res::Buf(&missed.buf)),
                (4, Res::Buf(&average.buf)),
            ],
        );
        let fill = gather(enc, &missed, Some(&average));
        let dst = self.new_image(ctx, w, h);
        self.dispatch(
            ctx,
            enc,
            &self.soften_lines,
            Params { radius: k, ..p },
            &[
                (0, Res::Buf(&src.buf)),
                (1, Res::Buf(&dst.buf)),
                (3, Res::Buf(mask_buf)),
                (4, Res::Buf(&fine.buf)),
                (5, Res::Buf(&mid.buf)),
                (7, Res::Buf(&fill.buf)),
                (8, Res::Buf(&near.buf)),
            ],
        );
        dst
    }

    /// `mix(orig, effect, mask)`: limits an effect to a mask. Matches
    /// [`crate::cpu::mask_blend`].
    pub fn blend_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        orig: &GpuImage,
        effect: &GpuImage,
        mask: &GpuMask,
    ) -> GpuImage {
        let (w, h) = (orig.width, orig.height);
        assert_eq!((effect.width, effect.height), (w, h));
        assert_eq!((mask.width, mask.height), (w, h));
        let dst = self.new_image(ctx, w, h);
        let p = Params {
            flags: 1,
            ..Params::whole(w, h)
        };
        self.dispatch(
            ctx,
            enc,
            &self.mask_blend,
            p,
            &[
                (0, Res::Buf(&orig.buf)),
                (1, Res::Buf(&dst.buf)),
                (3, Res::Buf(&mask.buf)),
                (4, Res::Buf(&effect.buf)),
            ],
        );
        dst
    }

    /// Write `src` (linear) into an `Rgba8Unorm` storage texture of the same
    /// size, sRGB-encoded, for display. Each of `overlays` is tinted on top in
    /// its colour, in order, so a later one covers an earlier one where they
    /// overlap (#138).
    pub fn display_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        target: &wgpu::TextureView,
        overlays: &[Overlay<'_>],
    ) {
        for o in overlays {
            assert_eq!((o.mask.width, o.mask.height), (src.width, src.height));
        }
        // All but the last are tinted into the image first; the display pass
        // tints the last.
        let (last, rest) = match overlays.split_last() {
            Some((l, r)) => (Some(*l), r),
            None => (None, &[][..]),
        };
        let mut tinted: Option<GpuImage> = None;
        for o in rest {
            let input = tinted.as_ref().unwrap_or(src);
            let dst = self.new_image(ctx, src.width, src.height);
            let p = Params {
                value: o.strength,
                color: u32::from_le_bytes([o.color[0], o.color[1], o.color[2], 255]),
                ..Params::whole(src.width, src.height)
            };
            self.dispatch(
                ctx,
                enc,
                &self.tint,
                p,
                &[
                    (0, Res::Buf(&input.buf)),
                    (1, Res::Buf(&dst.buf)),
                    (3, Res::Buf(&o.mask.buf)),
                ],
            );
            tinted = Some(dst);
        }
        let src = tinted.as_ref().unwrap_or(src);
        let overlay = last;
        let p = Params {
            value: overlay.map_or(0.0, |o| o.strength),
            flags: if overlay.is_some() { 2 } else { 0 },
            color: overlay.map_or(0, |o| {
                u32::from_le_bytes([o.color[0], o.color[1], o.color[2], 255])
            }),
            ..Params::whole(src.width, src.height)
        };
        let mask = overlay.map_or(&self.no_mask, |o| &o.mask.buf);
        self.dispatch(
            ctx,
            enc,
            &self.to_display,
            p,
            &[
                (0, Res::Buf(&src.buf)),
                (3, Res::Buf(mask)),
                (6, Res::View(target)),
            ],
        );
    }

    /// Submit `enc` and read back the `core` rectangle of `src`.
    pub fn read_back(
        &self,
        ctx: &GpuContext,
        mut enc: wgpu::CommandEncoder,
        src: &GpuImage,
        core: Rect,
    ) -> Result<Vec<f32>, GpuError> {
        assert!(core.x + core.w <= src.width && core.y + core.h <= src.height);
        let out_bytes = core.area() * 16;
        let read_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let row = u64::from(core.w) * 16;
        if core.x == 0 && core.w == src.width {
            let off = u64::from(core.y) * row;
            enc.copy_buffer_to_buffer(&src.buf, off, &read_buf, 0, out_bytes);
        } else {
            for r in 0..core.h {
                let off = (u64::from(core.y + r) * u64::from(src.width) + u64::from(core.x)) * 16;
                enc.copy_buffer_to_buffer(&src.buf, off, &read_buf, u64::from(r) * row, row);
            }
        }
        ctx.queue.submit([enc.finish()]);
        map_read(ctx, &read_buf)
    }

    /// Submit `enc` and read the whole image back.
    pub fn download(
        &self,
        ctx: &GpuContext,
        enc: wgpu::CommandEncoder,
        src: &GpuImage,
    ) -> Result<ImageF32, GpuError> {
        let core = Rect {
            x: 0,
            y: 0,
            w: src.width,
            h: src.height,
        };
        let data = self.read_back(ctx, enc, src, core)?;
        Ok(ImageF32::from_raw(src.width, src.height, data).expect("size matches"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_radius_matches_the_sigma_it_approximates() {
        assert_eq!(box_radius(0.0), 0);
        assert_eq!(box_radius(f32::NAN), 0);
        for sigma in [1.0f32, 2.5, 8.0, 40.0] {
            let r = box_radius(sigma) as f32;
            let var = ((2.0 * r + 1.0).powi(2) - 1.0) / 4.0;
            // Whole-pixel radii: within half a box step of the target.
            assert!(
                (var.sqrt() - sigma).abs() < 0.5f32.max(sigma * 0.1),
                "{sigma}: r {r}"
            );
        }
    }
}
