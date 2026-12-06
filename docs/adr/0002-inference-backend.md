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
