# Roadmap

Every milestone ends with the **exploratory-testing gate** (`docs/test-plan.md`). The next milestone starts only after sign-off.

| # | Milestone | Highlights |
|---|---|---|
| M0 | Foundations | toolchain, workspace, CI, model manifest, fixtures, test plan |
| M1 | Core engine + backend spikes | image IO incl. RAW, linear pipeline, wgpu + tiling, edit graph, CLI `apply`; ADR-0001 inference backend (DirectML on Windows; MIGraphX vs CPU vs ncnn-Vulkan on AMD Linux) |
| M2 | Editor shell | egui canvas zoom/pan, preview proxy, before/after, history, sliders, brushes, filmstrip, Hyprland check |
| M3 | Scene analysis | face detect, 478 landmarks + iris, face parsing, pose, human parsing, matte; per-image cache; debug overlay |
| M4 | Skin retouching | frequency separation, blemish/acne, wrinkles/eye bags/neck lines, shine, tone unify, body skin |
| M5 | Face & body reshape | liquify brush, landmark face sculpt, eye size, body slim / pose refine, background-protect repair |
| M6 | Eyes, teeth, hair, makeup | brighten/whiten, iris, red-eye, teeth, stray hair, gloss/color, makeup |
| M7 | Clothes & background | wrinkle removal, lint/stain, edge smoothing, background clean/replace/blur, matte refine |
| M8 | Workflow & performance | presets, sync across photos, batch export, VRAM hardening, optional worker process |
| M9 | Packaging & release | Windows zip/MSI, Arch PKGBUILD + .desktop, tagged CI releases |

## Performance targets (RTX 3050 Ti)
Preview ≥30 fps at ≤2560 px proxy · analysis ≤1.5 s / 24 MP · export (skin + reshape) ≤3 s / 24 MP · VRAM ≤3 GB · RAM ≤4 GB.
