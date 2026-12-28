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
| Security | `cargo deny` (RustSec advisories), decode limits, path confinement, model-pin checks, `forbid(unsafe_code)` + Miri; see §Security | CI (every PR + weekly), local fuzzing |
| Model integration | per-model contract tests, backend parity, failure/fallback, lifecycle and cache; see §Model integration | CI (CPU backend), local GPU / self-hosted runner |
| Soak | 500-photo batch export, VRAM/RAM sampling, `dhat` heap profile | local, before M8/M9 gates |
| Concurrency | cancel mid-analysis, UI responsiveness, `loom` on the worker queue | CI |
| Determinism | CPU backend bit-identical; GPU within tolerance | CI + local |
| Recovery | kill during edit → autosave restores project; edits come back after a restart, a corrupt latest save falls back to the previous one (#137: `evita-app` `autosave` tests, `app::tint_tests::opening_restores_saved_edits`) | local |
| Accessibility / HiDPI | keyboard paths, AccessKit labels, 1.25×/1.5×/2× scaling on Windows and Hyprland | exploratory |
| Low-end GPU path | Vega 10 iGPU: shared-memory pressure, Vulkan device loss, CPU fallback, smaller proxy and tile sizes, thermals on long batches | Omarchy, every gate |

## Security
Threat model: `docs/security.md` (T1–T8). Required before the matching feature ships:
- **Supply chain (T5):** `cargo deny check` (RustSec advisories, the same database as `cargo audit`; licences; bans; sources) in the `security` workflow on every PR, on main, and weekly. A new advisory fails the build until it's fixed or explicitly ignored with a reason in `deny.toml`.
- **Decoders (T1):** one `cargo-fuzz` target per decoder (JPEG, PNG, TIFF, RAW, EXIF, ICC). Runs locally and nightly on the self-hosted runner. Every crash input is minimised and committed as a regression test (crash inputs are synthetic, never photos).
- **Decode limits (T1, T8):** files whose header declares more than the configured pixel or memory budget are rejected before allocation. Test with crafted headers (e.g. 100,000 × 100,000 px).
- **Project, preset and cache files (T2):** fuzz the parsers; reject unknown versions cleanly; path-traversal tests (`../`, absolute paths, symlinks) on every path read from a file; the cache is invalidated when the image hash or model sha256 changes.
- **Model files (T3):** a tampered (one byte flipped) or truncated model is refused before any native code parses it; error names the model and the remedy.
- **Unsafe code (T4):** every crate except the FFI crates has `#![forbid(unsafe_code)]` (`cargo xtask check-unsafe` in CI). Crates containing `unsafe` run their unit tests under Miri in CI.
- **Privacy (T7):** the app binary links no HTTP client and makes no network calls (CI check on the dependency tree); the report bundle and logs contain no photo pixels or private-folder paths; the "strip location (GPS)" option is tested on export.
- **Panics:** `evita` CLI and decoders return errors, never panic, on any fuzz corpus input (`cargo test` runs the corpus).

## Model integration
Covers the seam between Evita and each model behind the `InferenceBackend` trait. CPU variants run in Linux CI (small or quantised models cached by manifest hash); GPU variants run locally and on the self-hosted runner, and on Omarchy for the Vega 10 path.
- **Contract (per model):** the manifest's input spec (shape, dtype, layout, RGB vs BGR, mean/std, value range) matches what the preprocessing code produces; output shapes and ranges are validated. A golden input gives the stored output within tolerance.
- **Coordinate mapping:** EXIF orientation (all 8), letterbox or resize, crop-to-face, then mapping back. Landmarks and boxes land on the original image within a pixel tolerance, on portrait and landscape images.
- **Backend parity:** CPU vs DirectML/CUDA vs Vulkan (ncnn or ORT WebGPU), and fp16 vs fp32, agree within per-model tolerances (landmark NME, mask IoU).
- **Failure and fallback:** model missing, corrupt, wrong version or wrong pin, GPU device lost, out of memory. Each shows a clear error or falls back (smaller tiles, then CPU), and the app keeps running.
- **Lifecycle:** models load one at a time; after unload, GPU and process memory return to baseline within tolerance (checked over 50 load/unload cycles); cancelling mid-inference is clean; no model stays resident after analysis.
- **Analysis cache:** a hit returns identical results; changing the image or any model sha256 invalidates it; a corrupted cache file is discarded, not trusted.
- **Edge inputs:** no face, 10+ faces, a 64 px image, a 50 MP image (tiled), monochrome, heavy noise.

### Model tolerances and where they are checked (#38–#40)
Every threshold lives in `crates/evita-vision/tests/common/tolerance.rs`, so both machines and every backend use the same numbers.

| Model | Metric | Orientation | Golden | GPU vs CPU | fp16 vs fp32 | fp16 verdict (Windows, 2026-12-18) | fp16 on Vega 10 WebGPU (2026-12-21) |
|---|---|---|---|---|---|---|---|
| YuNet faces | box IoU / keypoint px | (8 orientations within 2 px) | IoU ≥ 0.99, ≤ 0.5 px | IoU ≥ 0.95, ≤ 2 px | IoU ≥ 0.95, ≤ 2 px | fp32 only: DirectML keypoints move 8.3 px (0.2 MB model) | fp32 only: keypoints move 8.2 px, IoU 0.962 |
| Face landmarks | NME | < 0.01 | < 0.005 | < 0.001 | < 0.005 | fp32 only: DirectML NME 0.012 (4 MB model) | fp32 only: NME 0.022 |
| BiSeNet parsing | same-label pixels; skin IoU | skin IoU > 0.97 | label grid | mean > 0.995, worst > 0.98 | mean > 0.99, worst > 0.97 | **fp16 OK**: 0.9994 / 0.9981 on DirectML (50 → 25 MB) | **fp16 OK**: 0.9989 / 0.9961 |
| MODNet matte | alpha IoU / mean diff | > 0.97 / < 0.03 | > 0.98 / < 0.03 | > 0.99 / < 0.005 | > 0.99 / < 0.01 | **fp16 OK**: 0.9963 / 0.0016 on DirectML (24 → 12 MB) | not measured: MODNet runs on the CPU under WebGPU (a wrong Conv in the EP, #157) |
| DWPose | error / person height | < 0.01 | < 0.005 | < 0.002 | < 0.005, same person count | fp32 only: on DirectML the person split changes on 1 of 29 photos | fp32 only: same person counts, error 0.024 of height |

How to run each check:
- Contract, golden, orientation and edge inputs: `cargo test -p evita-vision` (skips without `cargo xtask fetch-models` / `fetch-fixtures`). The pipeline edge inputs are in `tests/scene_edges.rs`. Its 50 MP case is opt-in: `cargo test --release -p evita-vision --test scene_edges -- --ignored`.
- GPU parity: the same tests with `EVITA_BACKEND=directml` (Windows) or `webgpu` (Linux).
- fp16: make the local copies with `models/convert/fp16.py`. They are never published, since some licences forbid it. Then run the `fp16_matches_fp32` tests (opt-in): `cargo test --release -p evita-vision fp16 -- --ignored --nocapture`, with `EVITA_BACKEND` set to cover the GPU too. A model marked fp16 OK fails the test if it drifts. A model marked fp32-only is only reported. The Linux track checks WebGPU on the Vega 10, where fp16 matters most.
- Lifecycle memory: `cargo test --release -p evita-vision --test lifecycle -- --ignored --nocapture`, with `EVITA_BACKEND` set. It runs 50 load–analyse–unload batches per model. Process memory may grow at most 64 MB and GPU memory at most 64 MB, read from the Windows GPU counters or the Linux DRM fdinfo (VRAM + GTT). DirectML's process memory climbs about 100 MB over the first ~50 session creations (driver caches) and then stays flat, so GPU runs warm up for 50 batches first. RTX 3050 Ti results: +6 MB process, 0 MB GPU after unload.

## Fixture set (`tests/fixtures/`)
~20–40 portraits covering Fitzpatrick I–VI, ages, genders, beards/stubble, freckles, tattoos, makeup, glasses, hats, profile/occluded faces, group shots, full body, low light, high-ISO noise, 50 MP RAW, tiny images, odd aspect ratios.
Quality metrics are reported **per group** to catch bias. Private/personal photos go in `tests/fixtures/private/` (git-ignored).

## Milestone exit gate (after every milestone)
1. **Demo build** — CI publishes pre-release `v0.<M>.0-explore` (Windows zip + Linux tarball) with a "What to try" note.
2. **Charter-based exploratory session** — first run `cargo xtask gate-smoke` and `cargo xtask gate-ui` on each machine and paste their tables into the charter's session notes; then follow `docs/explore/M<n>.md` (from `TEMPLATE.md`), including a side-by-side visual comparison with Evoto (licensed copy; nothing copied).
   - **Windows track:** the user runs the missions by hand.
   - **Linux track, from M2 on: automated.** A Claude session on Omarchy:
     1. pulls `main`;
     2. runs `gate-smoke`, then `gate-ui --photos tests/fixtures/private` and `gate-hyprland` (#93);
     3. reviews the app logs;
     4. writes an aggregate report in the charter's session notes and in Notion (counts, timings and pass/fail only; never file names or pixels).

     It flags anything a script can't judge as **needs your eyes**. The user signs off from the report, without a hands-on session.
3. **Capture findings** — GitHub issues labelled `exploratory` (template provided) with severity, steps, crops, and the in-app report bundle.
4. **Test-gap review** — each exploratory bug gets a regression test; new edge cases appended below under "Added after M<n>".
5. **Retro & sign-off** — perf vs targets, reprioritise next milestone, update ADRs/CLAUDE.md, user signs off.

## Added after milestones
_(append "### Added after M<n>" sections here)_

### Added after M1
From the Windows M1 exploratory session (`docs/explore/M1.md`). Regression tests for #57–#61 landed in #63. The rest turns the session's manual checks into automated ones, so later gates spend their time on what only eyes can judge.

**CI, synthetic images only** (implemented in `crates/evita-io/tests/colour_oracle.rs` and `crates/evita-cli/tests/gate_checks.rs`):
- **Colour oracle:** decode synthetic Adobe RGB (1998) and Display P3 images, including out-of-gamut colours, and compare with a reference computed independently in the test from each space's published primaries, white point and tone curve (no CMS library). Tolerance: ≤ 1/255 on 16-bit output, with no per-channel bias.
- **Export headers:** `--format png` writes 16-bit RGB with an sRGB `iCCP` chunk; `--format png8` writes 8-bit; `--format tiff` writes 16 bits per sample. Read from the file bytes, not through a decoder that may convert.
- **Exposure extremes:** `--exposure 10` and `-10` match the analytic ×2^EV result per pixel; true black stays black; no wrap-around.
- **Formats:** a tiny synthetic WebP decodes and exports (#62); an unsupported format (GIF) fails with "not a supported image format", names the supported ones, exits 1 and writes nothing.
- **Render-path parity end to end:** the CLI's GPU, `--cpu` and forced-software outputs for the same input agree within 1/255.
- **Radius independence:** every neighbourhood kernel gets a cost check like `blur_cost_does_not_grow_with_radius`.

**Local only, real photos (`cargo xtask gate-smoke`, in `xtask/src/gate_smoke.rs`; add `--keep` to keep the outputs for viewing):**
- Runs `evita apply` over `tests/fixtures/cache/` and `tests/fixtures/private/` with GPU and `--cpu`.
- Prints an aggregate table: file types and sizes, colour profile names, timings per path, adapter name, failures, and output header checks.
- Writes outputs outside the repo and records nothing about image content. Never runs in CI.
- Run at the start of every gate on both machines; paste the table into the charter's session notes.

**Stays manual (exploratory):** visual judgement against the originals, battery and power states, driver and hardware quirks, and the side-by-side comparison with Evoto from M2 on.

### Added after M2
From the Windows M2 session (`docs/explore/M2.md`). Regression tests for #81, #82 and #87 landed with their fixes.

**Scripted missions (`cargo xtask gate-ui`, #84; in `crates/evita-app/src/gate_ui.rs`):**
- They drive the real `EditorApp` through egui_kittest: clicks, slider drags, brush strokes and keys, with no window, on a wgpu device.
- `cargo test` runs them on a software adapter (WARP/lavapipe) with synthetic photos. `EVITA_GATE_UI=skip` turns them off.
- In CI, the repository variable `GATE_UI_CI` picks where they run: `both`, `linux`, `windows` or `none`. Unset means `linux`, because on Windows's WARP they add about 6 min. It's set to `none` since 2026-12-15, when Actions minutes ran out. Minutes are free since the repo went public (2026-12-17), but turning the missions back on is the user's call (see `docs/ci-policy.md`, which also covers when CI runs at all). Set it with `gh variable set GATE_UI_CI --body both` (or in the repo's Settings → Secrets and variables → Actions → Variables); no commit needed.
- `cargo xtask gate-ui` always runs them, in release on the machine's GPU, and prints a table for the charter. `--photos <folder>` runs the big-folder mission on your own photos (aggregates only); `--software` matches CI.

| Mission | Checks | Catches |
|---|---|---|
| layout | every slider swept end to end; the canvas never moves | #82 |
| preview-scale | blemish size 2 px at a small proxy scale; no GPU validation error, no error dialog | #81 |
| history | 20 edits, undo ×10, a new edit clears redo, History clicks, per-photo history across switching, Ctrl+Z mid-stroke | Mission 3 |
| brush | slow, fast, dab, erase and 100 % strokes on Whole image (adds one mask); painted size = brush size; the live preview equals the committed stroke | #80 |
| export-gps | GPS stripped by default and kept when ticked; the edit is in the export; no leftover files; System report has no paths | Mission 5 |
| big-folder | thumbnails, click-to-ready times, the filmstrip follows the arrow keys | #87, #88 timings |
| layers | add two masks (button and brush), paint, a different exposure on each; each changes only its own area; delete restores the area exactly; undo/redo of the delete; 10 masks: preview time when the last or the first mask changes, and how many stages re-render | #91 timings |
| heal | three planted spots, one click each with the blemish tool: each spot is where and as big as the click, on a layer of its own that switches off; dragging heals one spot and paints no line; clone, move, undo, export and project file | #151 |
| blemishes | four red spots planted on the public portrait's skin don't show after a click each; preview matches export | #151 |
| wrinkles | two planted dark lines: painting one with the wrinkle brush softens it and changes nothing outside the stroke; strength 0 is exact; its settings sit right under the brush button; erase, undo, export and project file; on the public portrait, a stroke over the whole face leaves eyes, brows, lips and hair as they are and the skin's mean colour within 6/255; slider time | #11 (fails without the face-part protection) |

Each mission was checked against its bug: putting #80, #81, #82 or #87 back makes it fail.

**Hyprland window checks (`cargo xtask gate-hyprland`, #93; in `xtask/src/gate_hyprland.rs`):** Linux only, inside a Hyprland session; Mission 6 of the charter.
- Launches the release editor on a synthetic photo with `EVITA_LOG=debug` and a temporary log folder, finds its window (app id `evita`) with `hyprctl -j clients`.
- Tile → float → resize 800×600, 1200×800, 1600×950 → fullscreen → back → tile, checking the window geometry after each step.
- Monitor scale 1×, 1.25×, 1.5×: the app must log the matching `pixels_per_point` (with the last preview time) and its window must fit the monitor. The original monitor line is always restored: on return, panic, Ctrl+C or SIGTERM (not SIGKILL: then `hyprctl reload`).
- The app must stay alive, and its log must have no panic, `GPU error` or `Missing texture` line.
- `--screenshots` saves `grim` shots of the window under `target/gate-hyprland/` (synthetic photo only, never committed).
- Speaks both the Lua (0.55+, `hyprctl eval`) and the older `keyword` syntax.
- Not automated: drag and drop from the file manager and the portal open/save dialogs.

**Not yet scripted:**
- Quitting with an export running.
- Pen pressure.
- Preview-vs-export pixel agreement (GPU = CPU parity is already in CI).
