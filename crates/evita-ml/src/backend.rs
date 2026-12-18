//! The `InferenceBackend` seam (ADR-0002, issue #37).
//!
//! Everything above this module (vision, effects, app) talks only to these traits.
//! Backends receive a [`VerifiedModel`], i.e. bytes whose SHA-256 already matched
//! the manifest, and load from memory, never from a path (docs/security.md T3).
//!
//! Selection: `EVITA_BACKEND` = `cpu` (default) | `directml` | `webgpu` | `cuda` | `ncnn`.
//! Built: `cpu` everywhere (ONNX Runtime), `directml` on Windows, `webgpu` with the
//! `webgpu` cargo feature (ONNX Runtime WebGPU EP: Dawn on Vulkan on Linux). The
//! others report a clear "not built" error, so the same tests run against any
//! backend that exists on the machine.

use crate::{
    ort_backend::{Ort, OrtEp},
    store::VerifiedModel,
};
use std::fmt;
use thiserror::Error;

pub const BACKEND_ENV: &str = "EVITA_BACKEND";

#[derive(Debug, Error)]
pub enum InferError {
    #[error(
        "unknown inference backend `{0}` (set {BACKEND_ENV} to one of: cpu, directml, webgpu, cuda, ncnn)"
    )]
    UnknownBackend(String),
    #[error("inference backend `{0}` is not built into this binary yet; use {BACKEND_ENV}=cpu")]
    Unsupported(&'static str),
    #[error("{backend} could not load model `{model}`: {reason}")]
    Load {
        backend: &'static str,
        model: String,
        reason: String,
    },
    #[error("model `{model}` expects {expected} input(s), got {got}")]
    InputCount {
        model: String,
        expected: usize,
        got: usize,
    },
    #[error("model `{model}` input `{input}`: shape {got:?} does not match {expected:?}")]
    Shape {
        model: String,
        input: String,
        expected: Vec<Option<usize>>,
        got: Vec<usize>,
    },
    #[error("tensor shape {shape:?} needs {needed} values, got {got}")]
    TensorSize {
        shape: Vec<usize>,
        needed: usize,
        got: usize,
    },
    #[error("{backend} failed running model `{model}`: {reason}")]
    Run {
        backend: &'static str,
        model: String,
        reason: String,
    },
}

/// What kind of failure an [`InferError`] is, for the fallback policy in
/// `evita-vision` (docs/security.md T8): out of memory retries with smaller
/// tiles, a lost device falls back to the CPU, anything else fails the photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    OutOfMemory,
    DeviceLost,
    Other,
}

/// Native runtimes report these conditions only as text, so classify the
/// message. Covers ONNX Runtime CPU, DirectML (HRESULTs), CUDA and Dawn/WebGPU.
pub fn classify_failure(reason: &str) -> FailureKind {
    let r = reason.to_ascii_lowercase();
    const LOST: &[&str] = &[
        "887a0005", // DXGI_ERROR_DEVICE_REMOVED
        "887a0006", // DXGI_ERROR_DEVICE_HUNG
        "887a0007", // DXGI_ERROR_DEVICE_RESET
        "device_removed",
        "device removed",
        "device lost",
        "devicelost",
        "device_lost",
        "error_device_lost",
    ];
    const OOM: &[&str] = &[
        "8007000e", // E_OUTOFMEMORY
        "out of memory",
        "outofmemory",
        "out_of_memory",
        "failed to allocate",
        "bad_alloc",
        "cudaerrormemoryallocation",
    ];
    if LOST.iter().any(|s| r.contains(s)) {
        FailureKind::DeviceLost
    } else if OOM.iter().any(|s| r.contains(s)) {
        FailureKind::OutOfMemory
    } else {
        FailureKind::Other
    }
}

impl InferError {
    /// See [`FailureKind`]. Only load and run errors from a native runtime can be
    /// out-of-memory or device-lost; validation errors are always `Other`.
    pub fn kind(&self) -> FailureKind {
        match self {
            Self::Load { reason, .. } | Self::Run { reason, .. } => classify_failure(reason),
            _ => FailureKind::Other,
        }
    }
}

/// Which backend to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    DirectMl,
    /// ONNX Runtime WebGPU EP (Dawn); built with the `webgpu` feature.
    WebGpu,
    Cuda,
    Ncnn,
}

impl BackendKind {
    pub fn parse(s: &str) -> Result<Self, InferError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "cpu" => Ok(Self::Cpu),
            "directml" | "dml" => Ok(Self::DirectMl),
            "webgpu" => Ok(Self::WebGpu),
            "cuda" => Ok(Self::Cuda),
            "ncnn" | "vulkan" => Ok(Self::Ncnn),
            other => Err(InferError::UnknownBackend(other.into())),
        }
    }

    /// From `EVITA_BACKEND`, defaulting to CPU.
    pub fn from_env() -> Result<Self, InferError> {
        Self::parse(&std::env::var(BACKEND_ENV).unwrap_or_default())
    }

    /// This platform's default GPU backend (ADR-0002): DirectML on Windows,
    /// WebGPU on Linux when built with the `webgpu` feature, else CPU.
    pub fn platform_default() -> Self {
        if cfg!(windows) {
            Self::DirectMl
        } else if cfg!(feature = "webgpu") {
            Self::WebGpu
        } else {
            Self::Cpu
        }
    }

    /// What the app uses: `EVITA_BACKEND` when set (explicitly `true` in the
    /// result), else [`Self::platform_default`].
    pub fn preferred() -> Result<(Self, bool), InferError> {
        match std::env::var(BACKEND_ENV) {
            Ok(v) if !v.trim().is_empty() => Ok((Self::parse(&v)?, true)),
            _ => Ok((Self::platform_default(), false)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::DirectMl => "directml",
            Self::WebGpu => "webgpu",
            Self::Cuda => "cuda",
            Self::Ncnn => "ncnn",
        }
    }

    /// Construct the backend, or explain why it isn't available.
    pub fn create(self) -> Result<Box<dyn InferenceBackend>, InferError> {
        match self {
            Self::Cpu => Ok(Box::new(Ort(OrtEp::Cpu))),
            #[cfg(windows)]
            Self::DirectMl => Ok(Box::new(Ort(OrtEp::DirectMl))),
            #[cfg(feature = "webgpu")]
            Self::WebGpu => Ok(Box::new(Ort(OrtEp::WebGpu))),
            other => Err(InferError::Unsupported(other.name())),
        }
    }
}

/// Dense f32 tensor, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, InferError> {
        let needed = shape.iter().product();
        if needed != data.len() {
            return Err(InferError::TensorSize {
                shape,
                needed,
                got: data.len(),
            });
        }
        Ok(Self { shape, data })
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn data(&self) -> &[f32] {
        &self.data
    }
    pub fn into_data(self) -> Vec<f32> {
        self.data
    }
}

/// A model input or output as declared by the model. `None` = dynamic axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<Option<usize>>,
}

impl TensorSpec {
    pub fn accepts(&self, shape: &[usize]) -> bool {
        self.shape.len() == shape.len()
            && self
                .shape
                .iter()
                .zip(shape)
                .all(|(want, got)| want.is_none_or(|w| w == *got))
    }
}

pub trait InferenceBackend: fmt::Debug + Send + Sync {
    fn name(&self) -> &'static str;
    fn load(&self, model: &VerifiedModel) -> Result<Box<dyn Session>, InferError>;
}

/// A loaded model. Dropping it releases the model's memory.
pub trait Session: fmt::Debug + Send {
    fn model(&self) -> &str;
    fn inputs(&self) -> &[TensorSpec];
    fn outputs(&self) -> &[TensorSpec];
    /// Inputs in declaration order; shapes are checked against [`Session::inputs`]
    /// before any native code sees them.
    fn run(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>, InferError>;
}

/// Shared input validation for backends.
pub(crate) fn check_inputs(
    model: &str,
    specs: &[TensorSpec],
    inputs: &[Tensor],
) -> Result<(), InferError> {
    if specs.len() != inputs.len() {
        return Err(InferError::InputCount {
            model: model.into(),
            expected: specs.len(),
            got: inputs.len(),
        });
    }
    for (spec, t) in specs.iter().zip(inputs) {
        if !spec.accepts(t.shape()) {
            return Err(InferError::Shape {
                model: model.into(),
                input: spec.name.clone(),
                expected: spec.shape.clone(),
                got: t.shape().to_vec(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_backend_names() {
        assert_eq!(BackendKind::parse("").unwrap(), BackendKind::Cpu);
        assert_eq!(BackendKind::parse(" CPU ").unwrap(), BackendKind::Cpu);
        assert_eq!(BackendKind::parse("dml").unwrap(), BackendKind::DirectMl);
        assert_eq!(BackendKind::parse("WebGPU").unwrap(), BackendKind::WebGpu);
        assert!(matches!(
            BackendKind::parse("tpu"),
            Err(InferError::UnknownBackend(s)) if s == "tpu"
        ));
    }

    #[test]
    fn spec_matching_with_dynamic_axes() {
        let s = TensorSpec {
            name: "x".into(),
            shape: vec![None, Some(3), None, None],
        };
        assert!(s.accepts(&[1, 3, 8, 8]));
        assert!(!s.accepts(&[1, 4, 8, 8]));
        assert!(!s.accepts(&[3, 8, 8]));
    }

    #[test]
    fn classifies_native_failures() {
        use FailureKind::*;
        for (msg, want) in [
            (
                "DirectML: The GPU device instance has been suspended (0x887A0005)",
                DeviceLost,
            ),
            ("Dawn: Device lost (reason: Unknown)", DeviceLost),
            ("VK_ERROR_DEVICE_LOST", DeviceLost),
            (
                "Failed to allocate memory for requested buffer",
                OutOfMemory,
            ),
            ("HRESULT 0x8007000E", OutOfMemory),
            ("CUDA failure 2: out of memory", OutOfMemory),
            ("std::bad_alloc", OutOfMemory),
            ("Invalid input name: x", Other),
        ] {
            assert_eq!(classify_failure(msg), want, "{msg}");
        }
        let run = |reason: &str| InferError::Run {
            backend: "directml",
            model: "m".into(),
            reason: reason.into(),
        };
        assert_eq!(run("out of memory").kind(), OutOfMemory);
        assert_eq!(InferError::Unsupported("cuda").kind(), Other);
    }

    #[test]
    fn tensor_size_is_checked() {
        assert!(Tensor::new(vec![2, 2], vec![0.0; 4]).is_ok());
        assert!(matches!(
            Tensor::new(vec![2, 2], vec![0.0; 3]),
            Err(InferError::TensorSize {
                needed: 4,
                got: 3,
                ..
            })
        ));
    }
}

#[cfg(test)]
mod platform_default_tests {
    use super::BackendKind;

    #[test]
    fn windows_defaults_to_directml() {
        let d = BackendKind::platform_default();
        if cfg!(windows) {
            assert_eq!(d, BackendKind::DirectMl);
        } else if !cfg!(feature = "webgpu") {
            assert_eq!(d, BackendKind::Cpu);
        }
    }
}
