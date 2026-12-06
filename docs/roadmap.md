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
