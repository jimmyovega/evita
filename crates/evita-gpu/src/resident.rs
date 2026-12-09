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
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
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

    /// Box blur, clamp-to-edge. Matches [`crate::cpu::box_blur`].
    pub fn box_blur_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        radius: u32,
    ) -> GpuImage {
        let p = Params {
            radius,
            ..Params::whole(src.width, src.height)
        };
        if radius == 0 {
            // Still a new buffer, so callers can treat every result the same.
            let dst = self.new_image(ctx, src.width, src.height);
            enc.copy_buffer_to_buffer(&src.buf, 0, &dst.buf, 0, src.bytes());
            return dst;
        }
        let h = self.simple(ctx, enc, &self.box_blur_h, src, p);
        self.simple(ctx, enc, &self.box_blur_v, &h, p)
    }

    /// Three box blurs approximating a Gaussian. Matches [`crate::cpu::gaussian`].
    pub fn gaussian_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        sigma: f32,
    ) -> GpuImage {
        let r = box_radius(sigma);
        let a = self.box_blur_into(ctx, enc, src, r);
        let b = self.box_blur_into(ctx, enc, &a, r);
        self.box_blur_into(ctx, enc, &b, r)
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
        let gf = self.gaussian_into(ctx, enc, &packed, sp.sigma_fine);
        let gc = self.gaussian_into(ctx, enc, &packed, sp.sigma_coarse);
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
    /// size, sRGB-encoded, for display.
    pub fn display_into(
        &self,
        ctx: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        src: &GpuImage,
        target: &wgpu::TextureView,
    ) {
        self.dispatch(
            ctx,
            enc,
            &self.to_display,
            Params::whole(src.width, src.height),
            &[(0, Res::Buf(&src.buf)), (6, Res::View(target))],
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
