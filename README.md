# Evita

AI portrait retouching for personal use — skin, face & body reshape, eyes/teeth/hair/makeup, clothes & background — built in Rust (wgpu + egui + ONNX Runtime).

Status: **M0 — Foundations**. See `docs/roadmap.md`.

## Build
```powershell
cargo build --workspace
cargo test --workspace
cargo run -p evita-cli -- info
```
Windows needs Visual Studio Build Tools with the C++ tools and a Windows SDK. Linux (Arch/Omarchy): `sudo pacman -S rustup base-devel vulkan-icd-loader` then `rustup default stable`.

## Models
Weights are not stored in git. `cargo xtask fetch-models` downloads the pinned models listed in `models/manifest.toml`.
