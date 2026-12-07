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
