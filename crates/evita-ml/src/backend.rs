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
