# Test plan

## Layers
| Layer | Tooling | Runs where |
|---|---|---|
| Unit / property | `cargo test`, `proptest` — invariants: strength 0 = identity, warps invertible near identity, masks in [0,1], color round-trips | CI (Linux + Windows), cloud sessions |
| Analysis accuracy | face count, landmark NME vs annotations, mask IoU thresholds on fixtures | local GPU, self-hosted runner |
| Golden images | per effect × fixture, compare with SSIM/PSNR + LPIPS tolerances; texture-retention score inside skin mask; halo/seam detector on mask edges | CI on lavapipe (software Vulkan), local GPU |
| Performance | `criterion` per kernel; `evita bench` pipeline JSON trend; fail on >10 % regression | self-hosted `gpu` runner (laptop) |
| End-to-end CLI | `evita apply` every effect + presets over the fixture set | CI |
| End-to-end UI | `egui_kittest` (AccessKit clicks + snapshots): open → analyze → slider → undo → export | CI (Linux), local |
| Fuzzing | `cargo-fuzz` on decoders and project-file parser | local / nightly |
| Soak | 500-photo batch export, VRAM/RAM sampling, `dhat` heap profile | local, before M8/M9 gates |
| Concurrency | cancel mid-analysis, UI responsiveness, `loom` on the worker queue | CI |
| Determinism | CPU backend bit-identical; GPU within tolerance | CI + local |
| Recovery | kill during edit → autosave restores project | local |
| Accessibility / HiDPI | keyboard paths, AccessKit labels, 1.25×/1.5×/2× scaling on Windows and Hyprland | exploratory |
| Low-end GPU path | Vega 10 iGPU: shared-memory pressure, Vulkan device loss, CPU fallback, smaller proxy and tile sizes, thermals on long batches | Omarchy, every gate |

## Fixture set (`tests/fixtures/`)
~20–40 portraits covering Fitzpatrick I–VI, ages, genders, beards/stubble, freckles, tattoos, makeup, glasses, hats, profile/occluded faces, group shots, full body, low light, high-ISO noise, 50 MP RAW, tiny images, odd aspect ratios.
Quality metrics are reported **per group** to catch bias. Private/personal photos go in `tests/fixtures/private/` (git-ignored).

## Milestone exit gate (after every milestone)
1. **Demo build** — CI publishes pre-release `v0.<M>.0-explore` (Windows zip + Linux tarball) with a "What to try" note.
2. **Charter-based exploratory session** — follow `docs/explore/M<n>.md` (from `TEMPLATE.md`) on Windows and Omarchy; include a side-by-side visual comparison with Evoto (licensed copy; nothing copied).
3. **Capture findings** — GitHub issues labelled `exploratory` (template provided) with severity, steps, crops, and the in-app report bundle.
4. **Test-gap review** — each exploratory bug gets a regression test; new edge cases appended below under "Added after M<n>".
5. **Retro & sign-off** — perf vs targets, reprioritise next milestone, update ADRs/CLAUDE.md, user signs off.

## Added after milestones
_(append "### Added after M<n>" sections here)_
