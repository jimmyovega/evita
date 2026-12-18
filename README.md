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
Weights are not stored in git or in the release zips: each computer downloads and installs its own, once.

- **From a release zip:** run `evita-models` in the unzipped folder (or Help > Install AI models… in the editor). It downloads every model pinned in `models/manifest.toml` (about 170 MB), checks each one's SHA-256, and puts them in one per-user folder that every Evita release reads: `%LOCALAPPDATA%\Evita\models` on Windows, `~/.local/share/evita/models` on Linux (`EVITA_MODELS_DIR` overrides). Two models aren't published as ONNX by their authors, so they're converted on your computer: face parsing (BiSeNet, PyTorch) and face landmarks (MediaPipe, TensorFlow). That needs Python 3.9–3.12; the pinned packages go into temporary environments that are removed afterwards. `evita-models --verify` re-checks what is installed.
- **From source:** `cargo xtask fetch-models` does the same into `models/cache/`, which is checked before the shared folder.

## Repo tasks (`cargo xtask …`)
| Command | What it does |
|---|---|
| `fetch-models` / `verify-models` | Download and convert the pinned models into `models/cache/` / re-check their SHA-256 (`--skip-convert`: leave local-only conversions out, as CI does) |
| `fetch-fixtures` | Download the shared test portraits into `tests/fixtures/cache/` |
| `gate-smoke [--keep]` | Run `evita apply` on GPU and CPU over every photo in `tests/fixtures/cache/` and `tests/fixtures/private/`, then print a summary table for the exploratory charter. Local only; outputs go to a temp folder and are deleted unless `--keep` |
| `check-unsafe` / `unsafe-crates` | Enforce the unsafe-code policy / list the crates allowed `unsafe` |

At each milestone gate, run `cargo xtask gate-smoke` first on both machines (see `docs/test-plan.md` → Milestone exit gate).
