# Evita — guidance for Claude sessions

Personal-use AI portrait retouching app (Evoto-like feature set), written in Rust.
Targets:
- **Windows:** Ryzen 9 5900HX laptop, RTX 3050 Ti (4 GB VRAM), 16 GB RAM.
- **Linux:** ZenBook UX434DA running Omarchy (Arch, Hyprland/Wayland, kernel 7.x), Ryzen 7 3700U (4c/8t), **Radeon Vega 10 iGPU (gfx902, shared memory)**, 13.6 GB RAM, 1920×1080 display, btrfs.
  ROCm/MIGraphX don't support this GPU. Use Vulkan (RADV) for both rendering and inference; the CPU is the fallback.

## Start here: project hub in Notion
Status, the full plan, the handoff guide, benchmarks, test runs and lessons learned live in the user's Notion page **Evita**: https://app.notion.com/p/42e3c01a5a498173a9c9cd8c0ae76aad (private; needs the Notion connector).
- Read the hub's **Status** table and **Evita Lessons** before starting work.
- Before ending a session, update **Status** (date, milestone, last commit, blockers, next step). Add rows to **Evita Test Runs**, **Evita Benchmarks** and **Evita Lessons** as they happen.
- Code-adjacent docs (ADRs, test plan, charters) stay in this repo. Without Notion access, use `docs/roadmap.md`, `docs/explore/` and GitHub issues, and tell the user Notion wasn't updated.

## Platform tracks (ADR-0003)
Development runs in parallel on two machines, sharing one `main`. Work out your track from the OS you're running on:
- **Windows → `windows` track:** shared features first, DirectML/CUDA backend, Windows packaging and performance.
- **Linux (Omarchy) → `linux` track:** Vulkan/CPU inference backends, Wayland/Hyprland, PKGBUILD, Linux performance, and checking every shared feature on Vega 10.
- **Cloud session → no platform track:** `shared` CPU work only.

Rules:
- `git pull` at the start of every session. Branch as `win/…`, `linux/…` or `shared/…`, and merge to `main` by PR within a day or two, once the CI the PR opted into passes.
- **CI is opt-in per PR** (user decision, 2026-12-15; `docs/ci-policy.md`). The repo is public since 2026-12-17, so Actions minutes are free, but opt-in stays: every PR gets a judgement call. Add the `linux-ci` label to any PR that changes code, dependencies or workflows. Add `windows-ci` only when the policy's criteria apply: Windows-specific code, paths or file system, GPU/UI/inference dependency bumps, packaging, or the last PR before a gate. When unsure, add it. Every PR description says why for both (`.github/pull_request_template.md`). The photo guard always runs. Don't turn the UI missions back on in CI (`GATE_UI_CI`) without asking.
- **Public repo.** Workflows can run on PRs from forks: never add a self-hosted runner, never expose secrets to `pull_request` workflows, and keep private-folder names and file names out of CI logs, artifacts and Releases.
- Pick issues labeled for your track or `shared`. Change a shared crate's public API only in a `shared/` PR.
- Platform code goes behind traits in `evita-gpu`/`evita-ml` with `cfg(target_os)` and target-specific dependencies, never scattered through effects or UI.
- Update only your track's row in the Notion Status table, and set Track on the Notion rows you add.

## Ground rules
- **Clean-room.** Nothing from Evoto's binaries, models, shaders, configs, or assets goes into this repo. Only its public feature set informs design (see `docs/research/evoto-feature-taxonomy.md`). Never decrypt `resources/pixcook` or `effect.json` files.
- **Private photos never leave the machine.** The user's own photos live in `tests/fixtures/private/` (git-ignored) on each machine. Never commit, push, upload, attach, or send them (or crops, thumbnails, contact sheets or models trained on them) to GitHub, Releases, CI, Notion, artifacts or cloud sessions. Use them only in local runs, and report only aggregate numbers. No photo file of any kind is committed: the `.githooks/pre-commit` hook and CI both reject them.
- **Models are not committed.** Add them to `models/manifest.toml` with the licence, `redistribute` and `hosting` (ADR-0004), pin `sha256`, fetch with `cargo xtask fetch-models` (release zips ship none: users run `evita-models`, which installs into the shared per-user folder; ADR-0004 addendum). Evita publishes no models (user decision 2026-12-18; `models-v1` removed): every model is fetched from its upstream publisher or converted on each computer (`hosting = "convert"`, with a byte-reproducible converter and a pinned `models/convert/<name>.requirements.txt`).
- **Memory budgets.** Windows: 4 GB VRAM. Linux iGPU: VRAM is carved out of system RAM, so plan for about 1.5 GB of GPU memory. Load models one at a time, use fp16 where safe (Vega supports packed fp16), and tile large images.
- **Architecture principle:** run AI analysis once per photo, cache it; every slider is a cheap GPU pass over cached masks/landmarks.

## Layout
- `crates/evita-core` image buffers, color, edit graph/undo, project file
- `crates/evita-gpu` wgpu + WGSL kernels · `evita-ml` inference + manifest · `evita-vision` scene analysis
- `crates/evita-effects` effects · `evita-io` decode/encode · `evita-app` egui UI · `evita-cli` (`evita` binary)
- `xtask/` repo automation · `docs/adr/` decisions · `docs/test-plan.md` · `docs/security.md` threat model · `docs/explore/` exploratory charters

## Commands
- Windows: build from **PowerShell**, not Git Bash (Git Bash's `/usr/bin/link` shadows MSVC `link.exe`).
- `cargo fmt --all` · `cargo clippy --workspace --all-targets -- -D warnings` · `cargo test --workspace`
- `cargo run -p evita-cli -- info` · `cargo xtask fetch-models` · `cargo xtask fetch-fixtures`
- `cargo xtask gate-smoke`: run first at every milestone gate, on each machine. It prints an aggregate table (types, sizes, timings, GPU vs CPU) to paste into the charter's session notes. The "local only" file-name list it prints to stderr must never be pasted or committed.
- `cargo xtask gate-ui [--photos tests/fixtures/private]`: run second at every gate. It drives the real editor through the scripted missions on this machine's GPU and prints a pass/fail and timing table for the charter (aggregates only). Without private photos on the machine it uses the public fixtures in `tests/fixtures/cache` and says so in the header.
- Once per clone: `git config core.hooksPath .githooks` (blocks committing photo files)

## Process
- Milestones M0–M9 are GitHub Milestones; each feature is an issue with acceptance criteria.
- **Every milestone ends with an exploratory-testing gate** (see `docs/test-plan.md` §Milestone exit gate). Do not start the next milestone until the user signs off.
- **Linux-track gates are automated from M2 on** (user decision, 2026-12-14). The Omarchy session runs `gate-smoke`, `gate-ui --photos tests/fixtures/private`, `gate-hyprland` (#93) and a log review. It then writes the aggregate report into the charter and Notion, flagging anything only eyes can judge. The user signs off from that report; don't wait for a hands-on Linux session.
- Bugs found in exploration get a regression test before they are closed.
- Cloud sessions (no GPU/display/Windows): CPU-only crates, tests, docs, CI. GPU/GUI/perf work happens on the local machines.
