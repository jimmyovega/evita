# ADR-0002: Inference backend

Status: proposed — decided at the end of M1 spikes

Candidates: `ort` (ONNX Runtime) with DirectML/CUDA on Windows; on AMD Linux MIGraphX/ROCm vs CPU vs ncnn-Vulkan.
Measure per model: load time, latency at target resolution, peak VRAM, numerical drift vs CPU reference.
Record results here and pick a default per platform behind the `InferenceBackend` trait.
