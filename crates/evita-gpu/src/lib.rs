//! wgpu context, tiled execution, and WGSL compute kernels.
//!
//! Backends: D3D12 on Windows, Vulkan (RADV) on Linux. `WGPU_BACKEND` and
//! `WGPU_ADAPTER_NAME` override the choice (wgpu's own variables). Without a
//! hardware GPU, the system's software adapter (WARP / lavapipe) is used if
//! present; `EVITA_GPU_SOFTWARE=1` forces it (CI).
//!
//! Two ways to run kernels:
//! - **tiled** (`exposure`, `box_blur`): the image stays on the CPU and tiles
//!   stream through the GPU, one op at a time (M1);
//! - **resident** ([`GpuImage`], the `*_into` methods in [`resident`]): buffers
//!   stay on the GPU and passes are recorded into one command encoder. The
//!   editor preview runs whole edit chains this way, and export runs the chain
//!   per tile with a halo.
#![forbid(unsafe_code)]

pub mod cpu;
pub mod resident;
pub mod tile;

pub use resident::{GpuImage, GpuMask, LineParams, Overlay, SkinParams, box_radius};

use evita_core::ImageF32;
use std::sync::mpsc;
use thiserror::Error;
use tile::{Tile, tiles};
use wgpu::util::DeviceExt;

pub use wgpu;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no GPU adapter available (also tried the software fallback): {0}")]
    NoAdapter(String),
    #[error("could not open the GPU device: {0}")]
    Device(String),
    #[error("GPU readback failed: {0}")]
    Readback(String),
    #[error("GPU device lost or out of memory: {0}")]
    Lost(String),
}

/// The GPU device and queue, plus what the adapter reported.
#[derive(Debug)]
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
}

impl GpuContext {
    /// Open the high-performance GPU, falling back to a software adapter.
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    pub async fn new_async() -> Result<Self, GpuError> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        if std::env::var_os("WGPU_BACKEND").is_none() {
            desc.backends = default_backends();
        }
        let instance = wgpu::Instance::new(desc);
        let software = software_forced();
        let mut opts = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: software,
            ..Default::default()
        };
        let adapter = match instance.request_adapter(&opts).await {
            Ok(a) => a,
            Err(first) => {
                opts.force_fallback_adapter = true;
                instance
                    .request_adapter(&opts)
                    .await
                    .map_err(|e| GpuError::NoAdapter(format!("{first}; fallback: {e}")))?
            }
        };
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("evita"),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::Device(e.to_string()))?;
        Ok(Self {
            device,
            queue,
            info: adapter.get_info(),
            limits,
        })
    }

    /// Wrap a device someone else opened (the editor shares eframe's device,
    /// one device per process). `limits` must be what the device was created with.
    pub fn from_parts(
        device: wgpu::Device,
        queue: wgpu::Queue,
        info: wgpu::AdapterInfo,
        limits: wgpu::Limits,
    ) -> Self {
        Self {
            device,
            queue,
            info,
            limits,
        }
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    /// True for WARP, lavapipe and other CPU-emulated adapters.
    pub fn is_software(&self) -> bool {
        self.info.device_type == wgpu::DeviceType::Cpu
    }

    /// Largest square tile whose input buffer fits one storage binding, capped at
    /// 2048 px so a tile (in + out, 16 B/px each) stays under ~128 MiB.
    pub fn max_tile(&self, halo: u32) -> u32 {
        let max_bytes = self
            .limits
            .max_storage_buffer_binding_size
            .min(self.limits.max_buffer_size);
        let side = ((max_bytes / 16) as f64).sqrt() as u32;
        side.saturating_sub(2 * halo).clamp(64, 2048)
    }
}

/// True when `EVITA_GPU_SOFTWARE=1` asks for the software adapter (CI, tests).
/// Otherwise callers should render on the CPU rather than on a software adapter,
/// which is much slower than the CPU kernels.
pub fn software_forced() -> bool {
    std::env::var("EVITA_GPU_SOFTWARE").is_ok_and(|v| v == "1")
}

/// D3D12 on Windows (the native API; also what DirectML uses), Vulkan elsewhere.
fn default_backends() -> wgpu::Backends {
    if cfg!(windows) {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::VULKAN
    }
}

/// The compiled kernels. Build once per context and reuse.
#[derive(Debug)]
pub struct Kernels {
    exposure: wgpu::ComputePipeline,
    box_blur_h: wgpu::ComputePipeline,
    box_blur_v: wgpu::ComputePipeline,
    skin_pack: wgpu::ComputePipeline,
    skin_combine: wgpu::ComputePipeline,
    fill_reduce: wgpu::ComputePipeline,
    fill_sources: wgpu::ComputePipeline,
    fill_pull: wgpu::ComputePipeline,
    fill_missed: wgpu::ComputePipeline,
    soften_lines: wgpu::ComputePipeline,
    to_display: wgpu::ComputePipeline,
    tint: wgpu::ComputePipeline,
    mask_blend: wgpu::ComputePipeline,
    /// Bound in place of an absent mask.
    no_mask: wgpu::Buffer,
}

impl Kernels {
    pub fn new(ctx: &GpuContext) -> Self {
        let module = ctx
            .device
            .create_shader_module(wgpu::include_wgsl!("kernels.wgsl"));
        let pipeline = |entry: &str| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        Self {
            exposure: pipeline("exposure"),
            box_blur_h: pipeline("box_blur_h"),
            box_blur_v: pipeline("box_blur_v"),
            skin_pack: pipeline("skin_pack"),
            skin_combine: pipeline("skin_combine"),
            fill_reduce: pipeline("fill_reduce"),
            fill_sources: pipeline("fill_sources"),
            fill_pull: pipeline("fill_pull"),
            fill_missed: pipeline("fill_missed"),
            soften_lines: pipeline("soften_lines"),
            to_display: pipeline("to_display"),
            tint: pipeline("tint"),
            mask_blend: pipeline("mask_blend"),
            no_mask: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("no-mask"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        }
    }

    /// RGB × 2^`ev`. Matches [`cpu::exposure`].
    pub fn exposure(
        &self,
        ctx: &GpuContext,
        img: &ImageF32,
        ev: f32,
    ) -> Result<ImageF32, GpuError> {
        let k = ev.exp2();
        run_tiled(ctx, img, 0, ctx.max_tile(0), |t| {
            vec![Pass {
                pipeline: &self.exposure,
                params: Params::core(t, 0, k),
            }]
        })
    }

    /// Box blur, clamp-to-edge. Matches [`cpu::box_blur`].
    pub fn box_blur(
        &self,
        ctx: &GpuContext,
        img: &ImageF32,
        radius: u32,
    ) -> Result<ImageF32, GpuError> {
        self.box_blur_tiled(ctx, img, radius, ctx.max_tile(radius))
    }

    /// Box blur with an explicit tile size (tests use tiny tiles to force seams).
    pub fn box_blur_tiled(
        &self,
        ctx: &GpuContext,
        img: &ImageF32,
        radius: u32,
        tile: u32,
    ) -> Result<ImageF32, GpuError> {
        if radius == 0 {
            return Ok(img.clone());
        }
        run_tiled(ctx, img, radius, tile, |t| {
            let (in_w, in_h) = (t.input.w, t.input.h);
            let (core_x, core_y) = (t.core.x - t.input.x, t.core.y - t.input.y);
            vec![
                // Along x, for every input row but only the core's columns.
                Pass {
                    pipeline: &self.box_blur_h,
                    params: Params {
                        in_w,
                        in_h,
                        core_x,
                        core_y: 0,
                        core_w: t.core.w,
                        core_h: in_h,
                        radius,
                        ..Params::default()
                    },
                },
                // Along y over that (core_w × in_h) result, keeping the core rows.
                Pass {
                    pipeline: &self.box_blur_v,
                    params: Params {
                        in_w: t.core.w,
                        in_h,
                        core_x: 0,
                        core_y,
                        core_w: t.core.w,
                        core_h: t.core.h,
                        radius,
                        ..Params::default()
                    },
                },
            ]
        })
    }
}

/// Mirrors `Params` in kernels.wgsl. Each pass reads an `in_w × in_h` buffer and
/// writes a `core_w × core_h` one starting at (`core_x`, `core_y`) of its input.
#[derive(Debug, Clone, Copy, Default)]
struct Params {
    in_w: u32,
    in_h: u32,
    core_x: u32,
    core_y: u32,
    core_w: u32,
    core_h: u32,
    radius: u32,
    value: f32,
    value2: f32,
    flags: u32,
    /// Overlay colour, sRGB rgba8 packed (r in the low byte).
    color: u32,
}

impl Params {
    /// A single pass from the tile's input region to its core.
    fn core(t: &Tile, radius: u32, value: f32) -> Self {
        Self {
            in_w: t.input.w,
            in_h: t.input.h,
            core_x: t.core.x - t.input.x,
            core_y: t.core.y - t.input.y,
            core_w: t.core.w,
            core_h: t.core.h,
            radius,
            value,
            ..Self::default()
        }
    }

    /// A pass over a whole `w × h` buffer (core = input).
    fn whole(w: u32, h: u32) -> Self {
        Self {
            in_w: w,
            in_h: h,
            core_w: w,
            core_h: h,
            ..Self::default()
        }
    }

    fn words(&self) -> [u32; 12] {
        [
            self.in_w,
            self.in_h,
            self.core_x,
            self.core_y,
            self.core_w,
            self.core_h,
            self.radius,
            self.value.to_bits(),
            self.value2.to_bits(),
            self.flags,
            self.color,
            0,
        ]
    }
}

/// One dispatch. A tile runs its passes in order, each reading the previous
/// pass's output (the first reads the tile's input region).
struct Pass<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    params: Params,
}

/// Run the passes from `passes` over `img` tile by tile and stitch the cores
/// together. The last pass must output exactly the tile's core.
fn run_tiled<'a>(
    ctx: &GpuContext,
    img: &ImageF32,
    halo: u32,
    tile: u32,
    passes: impl Fn(&Tile) -> Vec<Pass<'a>>,
) -> Result<ImageF32, GpuError> {
    let (w, h) = (img.width(), img.height());
    let mut out = ImageF32::new(w, h).expect("non-zero size: same as input");
    for t in tiles(w, h, tile, halo) {
        let core = run_tile(ctx, img, &t, &passes(&t))?;
        let dst = out.pixels_mut();
        for row in 0..t.core.h {
            let d = (((t.core.y + row) * w + t.core.x) * 4) as usize;
            let s = (row * t.core.w * 4) as usize;
            let n = (t.core.w * 4) as usize;
            dst[d..d + n].copy_from_slice(&core[s..s + n]);
        }
    }
    Ok(out)
}

fn run_tile(
    ctx: &GpuContext,
    img: &ImageF32,
    t: &Tile,
    passes: &[Pass<'_>],
) -> Result<Vec<f32>, GpuError> {
    let dev = &ctx.device;
    let (iw, src) = (img.width(), img.pixels());
    // Gather the input region into a contiguous buffer.
    let mut input = Vec::with_capacity((t.input.area() * 4) as usize);
    for row in 0..t.input.h {
        let s = (((t.input.y + row) * iw + t.input.x) * 4) as usize;
        input.extend_from_slice(&src[s..s + (t.input.w * 4) as usize]);
    }
    let last = passes.last().expect("at least one pass").params;
    debug_assert_eq!((last.core_w, last.core_h), (t.core.w, t.core.h));
    let out_bytes = t.core.area() * 16;

    let mut src_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile-in"),
        contents: bytemuck::cast_slice(&input),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mut enc = dev.create_command_encoder(&Default::default());
    for p in passes {
        let dst_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile-out"),
            size: u64::from(p.params.core_w) * u64::from(p.params.core_h) * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let param_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile-params"),
            contents: bytemuck::cast_slice(&p.params.words()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile"),
            layout: &p.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: param_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(p.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(p.params.core_w.div_ceil(8), p.params.core_h.div_ceil(8), 1);
        }
        // The next pass reads this one's output.
        src_buf = dst_buf;
    }
    let read_buf = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile-readback"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(&src_buf, 0, &read_buf, 0, out_bytes);
    ctx.queue.submit([enc.finish()]);

    map_read(ctx, &read_buf)
}

/// Wait for the queue, then copy a MAP_READ buffer out as f32s.
fn map_read(ctx: &GpuContext, read_buf: &wgpu::Buffer) -> Result<Vec<f32>, GpuError> {
    let dev = &ctx.device;
    let slice = read_buf.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    dev.poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| GpuError::Lost(e.to_string()))?;
    rx.recv()
        .map_err(|e| GpuError::Readback(e.to_string()))?
        .map_err(|e| GpuError::Readback(e.to_string()))?;
    let data = {
        let view = slice
            .get_mapped_range()
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        bytemuck::cast_slice::<u8, f32>(&view).to_vec()
    };
    read_buf.unmap();
    Ok(data)
}
