# Roadmap

Every milestone ends with the **exploratory-testing gate** (`docs/test-plan.md`). The next milestone starts only after sign-off.

| # | Milestone | Highlights |
|---|---|---|
| M0 | Foundations | toolchain, workspace, CI, model manifest, fixtures, test plan |
| M1 | Core engine + backend spikes | image IO incl. RAW, linear pipeline, wgpu + tiling, edit graph, CLI `apply`; ADR-0002 inference backend (DirectML on Windows; ncnn-Vulkan vs ORT-WebGPU vs CPU on the Vega 10 iGPU) |
| M2 | Editor shell + first look | egui canvas zoom/pan, preview proxy, before/after, history, sliders, brushes, filmstrip, Hyprland check; **brush-masked skin smoothing** (frequency separation with texture kept, pulled forward from M4) so the M2 gate is the first hands-on retouching test |
| M3 | Scene analysis | face detect, 478 landmarks + iris, face parsing, pose, human parsing, matte; per-image cache; debug overlay |
| M4 | Skin retouching | AI skin mask drives the M2 smoothing automatically; blemish/acne, wrinkles/eye bags/neck lines, shine, tone unify, body skin |
| M5 | Face & body reshape | liquify brush, landmark face sculpt, eye size, body slim / pose refine, background-protect repair |
| M6 | Eyes, teeth, hair, makeup | brighten/whiten, iris, red-eye, teeth, stray hair, gloss/color, makeup |
| M7 | Clothes & background | wrinkle removal, lint/stain, edge smoothing, background clean/replace/blur, matte refine |
| M8 | Workflow & performance | presets, sync across photos, batch export, VRAM hardening, optional worker process |
| M9 | Packaging & release | Windows zip/MSI, Arch PKGBUILD + .desktop, tagged CI releases |

## Security and model integration by milestone
Threat model: `docs/security.md` (T1–T8). Required tests: `docs/test-plan.md` §Security and §Model integration. Each milestone's gate checks its rows before sign-off.

| # | Security | Model integration |
|---|---|---|
| M1 | Supply chain in CI: `cargo deny` + `cargo audit` (#31). Decode limits (#32) and decoder fuzzing (#33), because image IO lands here. Project-file hardening (#34). Unsafe-code policy + Miri (#35). Model files verified before load (#36) | Test harness behind `InferenceBackend`, CPU in CI (#37); the M1 backend spike runs through it |
| M2 | Privacy before the first gate with your own photos: no network in the app, logs and report bundles free of photos and private paths, strip-GPS export (#41) | — |
| M3 | Analysis cache can't be poisoned (part of #40) | Per-model contract and coordinate-mapping tests (#38), backend parity incl. Vega 10 (#39), lifecycle / out-of-memory / cache (#40) |
| M4–M7 | Threat-model review whenever a new model, format or native dependency is added | **Standing rule:** every new model (blemish, inpainting, matting, makeup...) goes through the #37 harness and the #38–#40 checks before its feature merges |
| M8 | Fuzzers run nightly on the self-hosted runner; soak test also watches for leaks across load/unload; the optional worker process isolates native inference crashes (T4) | Batch export exercises the full model chain on the fixture set + `private/` locally |
| M9 | Release integrity: published `SHA256SUMS`, final `cargo deny`, packaged binaries checked for no network access and no VC++ runtime (#44) | Release smoke test runs every model on both machines from the packaged build |

## Early hands-on
- **Editor mockup** (no code, layout and workflow only): https://claude.ai/artifact/Ltf6chYMi3j7bqxcCkdnit, a private Claude artifact. Every slider carries the milestone that adds it.
- **M2 gate, first look:** open your own photos, paint a skin mask, smooth with texture kept, compare before/after, undo, export. This is the first check that retouching quality is heading the right way.
- **M3 gate:** see the AI analysis on your photos (face boxes, landmarks, skin/hair/clothes masks).
- **M4 gate:** smoothing follows the AI skin mask; blemishes and wrinkles.

## Performance targets
| Metric | Windows (RTX 3050 Ti) | Linux (Vega 10 iGPU) |
|---|---|---|
| Slider preview | ≥30 fps at ≤2560 px proxy | ≥24 fps at ≤1600 px proxy |
| Scene analysis per 24 MP photo | ≤1.5 s | ≤6 s |
| Export, skin + reshape, 24 MP | ≤3 s | ≤12 s |
| GPU memory | ≤3 GB | ≤1.5 GB |
| Process RAM | ≤4 GB | ≤3 GB |

The Linux targets are first estimates, to be revised after the M1 spikes.
