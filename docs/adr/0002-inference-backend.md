# ADR-0002: Inference backend

Status: accepted 2026-12-08, provisionally per platform: DirectML on Windows, ONNX Runtime WebGPU (tiled) on Linux, ONNX Runtime CPU as the fallback on both. Re-checked with real models in M3.

## Hardware
- **Windows:** RTX 3050 Ti Laptop, 4 GB VRAM, D3D12 / CUDA.
- **Linux:** Radeon Vega 10 iGPU (Raven Ridge, gfx902) in a Ryzen 7 3700U, with shared memory and Vulkan through Mesa RADV. **ROCm/MIGraphX aren't supported on gfx902**, so they're ruled out.

## Candidates
| Platform | Primary | Alternatives to measure |
|---|---|---|
| Windows | `ort` with the DirectML EP | `ort` with CUDA EP; ONNX Runtime WebGPU EP (Dawn on D3D12) |
| Linux | **ncnn with Vulkan** (proven on RADV/Vega, fp16 packed math) | ONNX Runtime WebGPU EP (Dawn on Vulkan); `ort` CPU (4c/8t, slow baseline) |

A WebGPU-based EP would give one inference path on both machines, so it's worth measuring even if it isn't the default.

## Measurements (per model, both machines)
- load time
- latency at target resolution
- peak GPU memory, and on the iGPU the system RAM it borrows
- numerical drift against the CPU reference
- conversion effort (ONNX → ncnn via pnnx)

## Decision rule
Choose a default per platform behind the `InferenceBackend` trait. A model that fails on the Linux GPU path falls back to CPU, with a timing warning in the UI.

## Progress
- **2026-12-06, CPU reference backend (#37):** `evita_ml::InferenceBackend` / `Session` traits, with `ort` 2.0.0-rc.15 on the ONNX Runtime CPU EP as the reference on both machines. Backends take a `VerifiedModel` (SHA-256-checked bytes, #36) and load from memory. `EVITA_BACKEND` selects the backend (`cpu` default; `directml`, `cuda`, `ncnn` return a clear "not built yet" error until their spikes land). The model-integration tests in `crates/evita-ml/tests/model_integration.rs` use a generated ONNX model, so they need no download and no committed weights.
- **Consequence: Windows CRT.** The prebuilt ONNX Runtime is built against the dynamic C runtime (/MD), and ort-sys offers no static-CRT build, so `+crt-static` (M0 issue #3) was removed. The Windows release zip now carries the VC++ runtime DLLs and `DirectML.dll` app-local, and `release.yml` fails if a binary imports one that isn't bundled.
- The Windows ort-sys download already includes the DirectML EP, so the DirectML spike needs no extra download.

### DirectML spike, Windows (2026-12-06)
`EVITA_BACKEND=directml` = ONNX Runtime 1.31 DirectML EP (registration fails loudly if there's no usable D3D12 GPU; memory pattern off, sequential execution). The model-integration harness passes all 8 tests on it.

Benchmark: `cargo run -p evita-ml --release --example backend_bench -- <size> <channels> <layers> <runs>`, a generated stack of 3×3 conv + ReLU layers, fp32, batch 1. RTX 3050 Ti Laptop (driver 616.92, P0; power source not recorded) vs Ryzen 9 5900HX CPU EP:

| Input | Channels × layers | GFLOP/run | CPU median | DirectML median | Speed-up | DML load | DML first run | Max drift vs CPU | GPU mem above baseline |
|---|---|---|---|---|---|---|---|---|---|
| 512² | 32 × 8 | 29.9 | 104.5 ms | 11.9 ms | 8.8× | 287 ms | 130 ms | 4.7e-9 | ~120 MiB |
| 1024² | 32 × 8 | 119.6 | 442.3 ms | 45.3 ms | 9.8× | 394 ms | 205 ms | 4.0e-9 | ~340 MiB |
| 2048² | 32 × 8 | 478.4 | 1830.8 ms | 218.6 ms | 8.4× | 364 ms | 444 ms | 3.7e-9 | ~1.2 GiB |
| 1024² | 64 × 12 | 780.3 | 2771.2 ms | 150.3 ms | 18.4× | 366 ms | 328 ms | 2.8e-9 | ~590 MiB |

Findings:
- DirectML gives a 9–18× speed-up over the CPU EP; heavier layers favour the GPU more. Drift against CPU is about 1e-9 at fp32, far inside any tolerance we'd set.
- Creating a session costs about 0.3–0.4 s, and the first run adds 0.1–0.45 s of shader compilation. With load-one-model-at-a-time this matters: analysis should keep a session alive across a batch of photos rather than reload per photo, and the UI shouldn't block on it.
- GPU memory returns to baseline after the session is dropped, which fits the per-model load/unload plan. A 2048² activation stack at 32 channels already needs about 1.2 GiB, so tiling stays necessary for 24–50 MP inputs within the 3 GB VRAM target.
- Numbers come from `nvidia-smi` device totals (other processes share the GPU), so memory figures are approximate.

**Provisional Windows default: DirectML** (pending real models in M3). CUDA EP not measured: it needs the separate CUDA download variant and the CUDA runtime, and DirectML already meets the targets on this generated workload.

### Vega 10 spike, Linux (2026-12-08)
`EVITA_BACKEND=webgpu` = ONNX Runtime 1.31 WebGPU EP (Dawn on Vulkan/RADV), built with `cargo … --features webgpu` on `evita-ml`. The feature swaps the downloaded ONNX Runtime for pyke's SHA-pinned `x86_64-unknown-linux-gnu+webgpu` build, which also contains the CPU EP. Registration fails loudly if Dawn finds no adapter. The model-integration harness passes all 8 tests on it. ncnn was measured outside the Rust workspace: `bench/ncnn/ncnn_bench.cpp`, a standalone C++ bench against Arch's `extra/ncnn` 20261020 builds the same conv stack (same xorshift weights, ReLU fused into the conv) and compares against ncnn's own CPU fp32 run.

Ryzen 7 3700U + Radeon Vega 10 (RADV, Mesa 26.3.1, kernel 7.3), 2 GB UMA carve-out, on AC power. Raw output: `bench/results/2026-12-08-omarchy-vega10-inference.txt`. Memory is amdgpu VRAM + GTT in use from sysfs: a device total that includes the desktop, so only the change is meaningful.

| Input | Ch × layers | GFLOP | ORT CPU | ORT WebGPU fp32 | ncnn CPU | ncnn Vulkan fp32 | ncnn Vulkan fp16 |
|---|---|---|---|---|---|---|---|
| 512² | 32 × 8 | 29.9 | 318 ms | 149 ms | 514 ms | 167 ms | 113 ms |
| 1024² | 32 × 8 | 119.6 | 1230 ms | 592 ms | 1741 ms | 667 ms | 386 ms |
| 2048² | 32 × 8 | 478.4 | 6249 ms | **GPU hang** | — | not run | not run |
| 1024² | 64 × 12 | 780.3 | 10525 ms | **GPU hang** | — | not run | not run |

| Backend | Load | First run (1024²) | Max drift | GPU memory above baseline (1024²) | Released on drop |
|---|---|---|---|---|---|
| ORT WebGPU fp32 | 52–88 ms | 591 ms | 4.7e-9 vs ORT CPU | ~1.0 GiB | yes |
| ncnn Vulkan fp32 | 350–540 ms | 778 ms | 1.7e-8 vs ncnn CPU | ~1.0 GiB | no, held until the process ends |
| ncnn Vulkan fp16 | 146–346 ms | 469 ms | 8.2e-5 vs ncnn CPU | ~1.0 GiB | no |

Findings:
- **GPU hangs on long submissions.** ORT WebGPU at 2048² and at 1024² 64×12 hung the GPU. The kernel logged `ring gfx timeout` against the bench process and reset the gfx ring; the desktop recovered and the process got `VK_ERROR_DEVICE_LOST`. Runs up to 0.6 s were fine. Any GPU inference on the Vega 10 must therefore be tiled so that each run stays short. That applies to every backend and to the wgpu effect kernels too, since the iGPU also drives the display. ncnn wasn't run at the hanging sizes, so whether it splits submissions finely enough is unknown. The safe per-run budget wasn't bracketed further, to avoid more deliberate hangs; M3 tiling work should measure it.
- **Speed:** both GPU paths are about 2–3× the CPU at fp32. ncnn fp16 (Vega packed math) is about 1.5× faster than either fp32 path, at 8e-5 drift. That drift needs checking against real model tolerances before it's trusted.
- **Memory:** about 1 GiB above baseline at 1024² × 32 channels on either backend, against a ~1.5 GB budget. That's another reason for tiles of 1024² or smaller. ncnn keeps its Vulkan memory pool after the net is dropped, which goes against the load-one-model-at-a-time plan unless pools are managed explicitly.
- **Integration cost:** WebGPU reuses the ONNX models, the `ort` code path and the existing seam, so there's no conversion step and no new system dependency. ncnn needs every model converted with pnnx, a Rust FFI layer (our own bindings over ncnn's C API, or a third-party crate to vet), and `ncnn` as a runtime package dependency.
- **CPU fallback:** the ORT CPU EP is faster than ncnn's CPU path on this machine (1230 vs 1741 ms at 1024²), so CPU stays on ONNX Runtime. ORT CPU timings varied between sessions on this laptop (1230 and 1798 ms at 1024²; 3700U boost and thermals), so treat the CPU column as ±30%.

**Provisional Linux default: ONNX Runtime WebGPU EP, tiled** (pending real models in M3; not on by default in the build yet). ncnn Vulkan fp16 stays the fallback candidate if real models need the extra ~1.5× and pass a drift check; that would mean writing the pnnx conversion and FFI layer then. This reverses the Candidates table's "ncnn primary" for Linux: the measured gap is small, and the integration cost isn't.

**Decision (user, 2026-12-08): accepted.** Linux uses the ONNX Runtime WebGPU EP, tiled so each GPU run stays well under the gfx timeout. Still to do before it's the shipped default: enable the `webgpu` feature in Linux builds (CI and release), add the tiling, and treat a lost device as a per-photo fallback to CPU (M3).
