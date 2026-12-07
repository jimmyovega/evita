# ADR-0002: Inference backend

Status: proposed. Decided at the end of the M1 spikes.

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
