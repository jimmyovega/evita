//! Evita desktop editor (egui + wgpu, ADR-0001).
//!
//! `evita-app [photos or folders…]` opens them in the filmstrip.
#![forbid(unsafe_code)]

mod app;
mod edits;
mod export;
mod layout;
mod logging;
mod masks;
mod photo;
mod preview;
mod privacy;
mod proxy;
mod view;

use evita_gpu::wgpu;
use std::sync::Arc;

// Linked so the dependency graph stays exercised; analysis arrives in M3.
use evita_vision as _;
// Only here to choose winit features (see Cargo.toml).
use winit as _;

fn main() -> eframe::Result {
    let files: Vec<std::path::PathBuf> = std::env::args_os().skip(1).map(Into::into).collect();
    if files.iter().any(|f| f == "--version" || f == "-V") {
        println!("evita-app {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if files.iter().any(|f| f == "--help" || f == "-h") {
        println!(
            "evita-app {}: portrait editor.\n\nUsage: evita-app [PHOTOS OR FOLDERS…]\n\n\
             Environment: EVITA_PROXY_PX (preview size, default 2048), WGPU_BACKEND, WGPU_ADAPTER_NAME,\n\
             EVITA_LOG=debug (verbose log), EVITA_LOG_DIR (log folder).\n\n\
             Log folder: {}",
            env!("CARGO_PKG_VERSION"),
            logging::log_dir().map_or("(none)".into(), |d| d.display().to_string())
        );
        return Ok(());
    }
    if let Some(p) = logging::init() {
        eprintln!("[evita] log file: {}", p.display());
    }
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    if std::env::var_os("WGPU_BACKEND").is_none() {
        setup.instance_descriptor.backends = if cfg!(windows) {
            wgpu::Backends::DX12
        } else {
            wgpu::Backends::VULKAN
        };
    }
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    // Ask for the adapter's real limits: the image pipeline needs big buffers.
    setup.device_descriptor = Arc::new(|adapter: &wgpu::Adapter| wgpu::DeviceDescriptor {
        label: Some("evita"),
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        ..Default::default()
    });
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Evita")
            .with_app_id("evita")
            .with_inner_size([1400.0, 900.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native(
        "Evita",
        options,
        Box::new(|cc| Ok(Box::new(app::EditorApp::new(cc, files)))),
    )
}
