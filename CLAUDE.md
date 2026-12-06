# Evita — guidance for Claude sessions

Personal-use AI portrait retouching app (Evoto-like feature set), written in Rust.
Targets: Windows 11 laptop (RTX 3050 Ti, 4 GB VRAM, 16 GB RAM) and an Omarchy (Arch + Hyprland/Wayland) machine with an AMD GPU.

## Ground rules
- **Clean-room.** Nothing from Evoto's binaries, models, shaders, configs, or assets goes into this repo. Only its public feature set informs design (see `docs/research/evoto-feature-taxonomy.md`). Never decrypt `resources/pixcook` or `effect.json` files.
- **Models are not committed.** Add them to `models/manifest.toml` (license recorded), publish as Release assets (tag `models-v1`), pin `sha256`, fetch with `cargo xtask fetch-models`.
- **4 GB VRAM budget.** Load models one at a time, fp16 where safe, tile large images.
- **Architecture principle:** run AI analysis once per photo, cache it; every slider is a cheap GPU pass over cached masks/landmarks.

## Layout
- `crates/evita-core` image buffers, color, edit graph/undo, project file
- `crates/evita-gpu` wgpu + WGSL kernels · `evita-ml` inference + manifest · `evita-vision` scene analysis
- `crates/evita-effects` effects · `evita-io` decode/encode · `evita-app` egui UI · `evita-cli` (`evita` binary)
- `xtask/` repo automation · `docs/adr/` decisions · `docs/test-plan.md` · `docs/explore/` exploratory charters

## Commands
- Windows: build from **PowerShell**, not Git Bash (Git Bash's `/usr/bin/link` shadows MSVC `link.exe`).
- `cargo fmt --all` · `cargo clippy --workspace --all-targets -- -D warnings` · `cargo test --workspace`
- `cargo run -p evita-cli -- info` · `cargo xtask fetch-models`

## Process
- Milestones M0–M9 are GitHub Milestones; each feature is an issue with acceptance criteria.
- **Every milestone ends with an exploratory-testing gate** (see `docs/test-plan.md` §Milestone exit gate). Do not start the next milestone until the user signs off.
- Bugs found in exploration get a regression test before they are closed.
- Cloud sessions (no GPU/display/Windows): CPU-only crates, tests, docs, CI. GPU/GUI/perf work happens on the local machines.
