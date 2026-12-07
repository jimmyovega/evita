//! wgpu context, tiled execution, and WGSL compute kernels.
//!
//! Backends: D3D12 on Windows, Vulkan (RADV) on Linux. `WGPU_BACKEND` and
//! `WGPU_ADAPTER_NAME` override the choice (wgpu's own variables). Without a
//! hardware GPU, the system's software adapter (WARP / lavapipe) is used if
//! present; `EVITA_GPU_SOFTWARE=1` forces it (CI).
//!
//! M1 keeps images on the CPU and streams tiles through the GPU; GPU-resident
//! textures shared with the egui canvas come with M2.
#![forbid(unsafe_code)]

pub mod cpu;
pub mod tile;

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
        let software = std::env::var("EVITA_GPU_SOFTWARE").is_ok_and(|v| v == "1");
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
    box_blur: wgpu::ComputePipeline,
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
            box_blur: pipeline("box_blur"),
        }
    }

    /// RGB × 2^`ev`. Matches [`cpu::exposure`].
    pub fn exposure(
        &self,
        ctx: &GpuContext,
        img: &ImageF32,
        ev: f32,
    ) -> Result<ImageF32, GpuError> {
        run_tiled(ctx, &self.exposure, img, 0, 0, ev.exp2(), ctx.max_tile(0))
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
        run_tiled(ctx, &self.box_blur, img, radius, radius, 0.0, tile)
    }
}

/// Run `pipeline` over `img` tile by tile and stitch the cores together.
fn run_tiled(
    ctx: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    img: &ImageF32,
    halo: u32,
    radius: u32,
    value: f32,
    tile: u32,
) -> Result<ImageF32, GpuError> {
    let (w, h) = (img.width(), img.height());
    let mut out = ImageF32::new(w, h).expect("non-zero size: same as input");
    for t in tiles(w, h, tile, halo) {
        let core = run_tile(ctx, pipeline, img, &t, radius, value)?;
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
    pipeline: &wgpu::ComputePipeline,
    img: &ImageF32,
    t: &Tile,
    radius: u32,
    value: f32,
) -> Result<Vec<f32>, GpuError> {
    let dev = &ctx.device;
    let (iw, src) = (img.width(), img.pixels());
    // Gather the input region into a contiguous buffer.
    let mut input = Vec::with_capacity((t.input.area() * 4) as usize);
    for row in 0..t.input.h {
        let s = (((t.input.y + row) * iw + t.input.x) * 4) as usize;
        input.extend_from_slice(&src[s..s + (t.input.w * 4) as usize]);
    }
    let params: [u32; 8] = [
        t.input.w,
        t.input.h,
        t.core.x - t.input.x,
        t.core.y - t.input.y,
        t.core.w,
        t.core.h,
        radius,
        value.to_bits(),
    ];
    let out_bytes = t.core.area() * 16;

    let src_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile-in"),
        contents: bytemuck::cast_slice(&input),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let dst_buf = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile-out"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let param_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile-params"),
        contents: bytemuck::cast_slice(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let read_buf = dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile-readback"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tile"),
        layout: &pipeline.get_bind_group_layout(0),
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

    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(t.core.w.div_ceil(8), t.core.h.div_ceil(8), 1);
    }
    enc.copy_buffer_to_buffer(&dst_buf, 0, &read_buf, 0, out_bytes);
    ctx.queue.submit([enc.finish()]);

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
