//! Per-model tolerances (#39), in one place for every machine and backend.
//! The metrics are each model's own (see docs/test-plan.md §Model tolerances):
//!
//! - face (YuNet): box IoU and keypoint distance in pixels.
//! - landmarks (MediaPipe): NME, mean point error over the inter-ocular distance.
//! - parsing (BiSeNet): share of pixels with the same label; skin-mask IoU.
//! - matte (MODNet): alpha IoU at 0.5 and mean |alpha difference|.
//! - pose (DWPose): mean keypoint error over the person's height.
//!
//! `orientation`: an EXIF-rotated copy vs the upright photo. `golden`: the
//! committed results in tests/golden. `gpu`: EVITA_BACKEND vs the CPU.
//! `fp16`: the local fp16 copy vs fp32 on the same backend.
#![allow(dead_code)]

/// Whether a model may run in fp16 (memory and speed on the Vega 10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fp16 {
    /// fp16 is within the model's `fp16` tolerance on CPU and DirectML
    /// (Windows, 2026-12-18; the Linux track checks WebGPU on the Vega 10).
    Ok,
    /// fp16 is outside it: keep this model in fp32.
    Fp32Only(&'static str),
}

pub mod face {
    pub const RECALL: f32 = 0.95;
    pub const MAX_EXTRA: usize = 1;
    pub const GPU_BOX_IOU: f32 = 0.95;
    pub const GPU_KEYPOINT_PX: f32 = 2.0;
    pub const GOLDEN_BOX_IOU: f32 = 0.99;
    pub const GOLDEN_KEYPOINT_PX: f32 = 0.5;
    pub const FP16_BOX_IOU: f32 = 0.95;
    pub const FP16_KEYPOINT_PX: f32 = 2.0;
    pub const FP16: super::Fp16 =
        super::Fp16::Fp32Only("on DirectML, fp16 keypoints move up to 8.3 px (0.2 MB model)");
}

pub mod landmarks {
    pub const ORIENTATION_NME: f32 = 0.01;
    pub const GOLDEN_NME: f32 = 0.005;
    /// A re-cropped mesh (#132) against the mesh from a straight crop: the
    /// final crop differs by up to the re-crop threshold (3°): about 0.01 on
    /// the portrait. One pass alone gives 0.04.
    pub const RECROP_NME: f32 = 0.02;
    pub const GPU_NME: f32 = 0.001;
    pub const PRESENCE: f32 = 0.01;
    pub const FP16_NME: f32 = 0.005;
    pub const FP16: super::Fp16 =
        super::Fp16::Fp32Only("on DirectML, fp16 NME reaches 0.012 (4 MB model)");
}

pub mod parsing {
    pub const ORIENTATION_SKIN_IOU: f32 = 0.97;
    pub const GPU_SAME_MEAN: f32 = 0.995;
    pub const GPU_SAME_WORST: f32 = 0.98;
    pub const FP16_SAME_MEAN: f32 = 0.99;
    pub const FP16_SAME_WORST: f32 = 0.97;
    pub const FP16: super::Fp16 = super::Fp16::Ok;
}

pub mod matte {
    pub const ORIENTATION_IOU: f32 = 0.97;
    pub const ORIENTATION_DIFF: f32 = 0.03;
    pub const GOLDEN_IOU: f32 = 0.98;
    pub const GOLDEN_DIFF: f32 = 0.03;
    pub const GPU_IOU: f32 = 0.99;
    pub const GPU_DIFF: f32 = 0.005;
    pub const FP16_IOU: f32 = 0.99;
    pub const FP16_DIFF: f32 = 0.01;
    pub const FP16: super::Fp16 = super::Fp16::Ok;
}

pub mod pose {
    pub const ORIENTATION: f32 = 0.01;
    pub const GOLDEN: f32 = 0.005;
    pub const GPU: f32 = 0.002;
    pub const FP16_ERROR: f32 = 0.005;
    pub const FP16: super::Fp16 = super::Fp16::Fp32Only(
        "on DirectML, fp16 changes the person split on 1 of 29 public photos",
    );
}

/// Check a measured fp16 result against the model's verdict: a model marked
/// `Ok` must stay within tolerance on every backend; an `Fp32Only` one is
/// reported only (a CPU-only run can't show what DirectML does).
pub fn fp16_verdict(verdict: Fp16, backend: &str, within: bool) {
    match verdict {
        Fp16::Ok => assert!(within, "fp16 on {backend} is outside the tolerance"),
        Fp16::Fp32Only(why) => {
            eprintln!("fp16 on {backend}: within tolerance = {within}; fp32-only ({why})");
        }
    }
}
