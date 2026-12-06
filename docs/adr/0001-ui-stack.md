# ADR-0001: UI stack — egui + wgpu

Status: accepted (M0)

## Context
The editor needs a GPU canvas for 24–50 MP images, interactive sliders at ≥30 fps, and must run on Windows (D3D12) and Hyprland/Wayland (Vulkan, AMD).

## Decision
egui/eframe on the wgpu backend, sharing one `wgpu::Device` between the UI and the image pipeline.

## Consequences
- Zero-copy display of processed textures; one GPU abstraction across both OSes.
- Utilitarian look by default; custom styling needed for a polished feel.
- UI tests via `egui_kittest` (AccessKit) are available.

Alternatives rejected: Tauri (extra WebView process and frame transfer), Slint (smaller ecosystem, licensing check).
