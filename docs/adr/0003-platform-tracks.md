# ADR-0003: Parallel Windows and Linux development

Status: accepted (2026-12-06).

## Context
Two machines are available to develop on, and the user wants both working at once: the Windows laptop (RTX 3050 Ti) and the Omarchy ZenBook (Vega 10 iGPU). Most of Evita runs the same on both: buffers, color, edit graph, WGSL shaders run through wgpu, effects, scene analysis, the egui UI and the CLI. What differs is inference (DirectML/CUDA vs Vulkan or CPU, see ADR-0002), the GPU memory budget, windowing details (Wayland/Hyprland) and packaging.

## Decision
**One repo, one `main`, two platform tracks.** We don't keep long-lived `windows` and `linux` branches.

| Track | Machine | Owns |
|---|---|---|
| `windows` | Windows laptop | Shared features first (faster builds), DirectML/CUDA backend, 4 GB profile, MSI packaging, Windows performance |
| `linux` | Omarchy ZenBook | ncnn-Vulkan / WebGPU / CPU backends, ~1.5 GB shared-memory profile, Wayland/Hyprland, PKGBUILD + `.desktop`, Linux performance, checking each shared feature on Vega 10 |
| `shared` | either | Platform-neutral crates; any track may fix a shared bug in a small PR |

### Branches and merging
- Short-lived branches: `win/<topic>`, `linux/<topic>`, `shared/<topic>`. Merge to `main` by PR within a day or two.
- `git pull` at the start of every session; rebase before opening a PR.
- A PR merges only when Linux CI and Windows CI both pass. (GitHub's free plan can't enforce this on a private repo, so it's a convention.) *Amended 2026-12-15/17:* CI is opt-in per PR by label (`docs/ci-policy.md`); a PR merges once the CI it opted into passes. The repo is public since 2026-12-17; required status checks aren't used because skipped opt-in runs would block merges.
- Don't change a shared crate's public API inside a platform branch. Do it in a `shared/` PR first.

### Platform code
- Platform-specific code lives behind traits (`InferenceBackend`, the GPU memory profile) with implementations selected by `#[cfg(target_os = ...)]` and target-specific dependencies in `Cargo.toml` (`[target.'cfg(windows)'.dependencies]`).
- No `cfg` scattered through effects or UI code; if an effect needs a platform difference, the difference goes in `evita-gpu` or `evita-ml`.
- Linux CI also type-checks the Windows target (`cargo check --target x86_64-pc-windows-msvc`), so Windows breakage shows up on every push without spending Windows minutes.

### Milestones and gates
- One milestone sequence. Each milestone's issues carry `platform:windows`, `platform:linux` or `shared`.
- A milestone gate passes only when both tracks have run their charter missions on their own machine.
- The Linux track may trail by part of a milestone, but not across a gate.

### Coordination
- The Notion hub's Status table has one row per track; each session updates its own row before it ends.
- Lessons, test runs and benchmarks in Notion carry a Track value.
- Each machine's Claude session determines its track from the OS it runs on (see `CLAUDE.md`).

## Consequences
- Shared work is merged once and tested on both GPUs, so the port can't drift into a fork.
- Two sessions can still edit the same shared file. Small PRs and frequent pulls keep conflicts small.
- Windows CI now runs on every PR, which uses free minutes at 2×. Watch usage; self-hosted runners on the two laptops are the fallback.
