# Evita

AI portrait retouching for personal use — skin, face & body reshape, eyes/teeth/hair/makeup, clothes & background — built in Rust (wgpu + egui + ONNX Runtime).

Status: **M1 — Core engine + backend spikes** (Windows track signed off; Linux track in progress). See `docs/roadmap.md`.

## Build
```powershell
cargo build --workspace
cargo test --workspace
cargo run -p evita-cli -- info
```
Windows needs Visual Studio Build Tools with the C++ tools and a Windows SDK. Linux (Arch/Omarchy, AMD): `sudo pacman -S rustup base-devel vulkan-icd-loader vulkan-radeon vulkan-tools` then `rustup default stable`. Check that `vulkaninfo --summary` lists the Radeon GPU.

## Models
Weights are not stored in git. `cargo xtask fetch-models` downloads the pinned models listed in `models/manifest.toml`.

## Repo tasks (`cargo xtask …`)
| Command | What it does |
|---|---|
| `fetch-models` / `verify-models` | Download the pinned models into `models/cache/` / re-check their SHA-256 |
| `fetch-fixtures` | Download the shared test portraits into `tests/fixtures/cache/` |
| `gate-smoke [--keep]` | Run `evita apply` on GPU and CPU over every photo in `tests/fixtures/cache/` and `tests/fixtures/private/`, then print a summary table for the exploratory charter. Local only; outputs go to a temp folder and are deleted unless `--keep` |
| `check-unsafe` / `unsafe-crates` | Enforce the unsafe-code policy / list the crates allowed `unsafe` |

At each milestone gate, run `cargo xtask gate-smoke` first on both machines (see `docs/test-plan.md` → Milestone exit gate).
