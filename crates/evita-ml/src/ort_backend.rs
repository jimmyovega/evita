//! ONNX Runtime backends (ADR-0002): the CPU EP is the reference on both machines;
//! the DirectML EP (Windows only, D3D12) is the Windows GPU path; the WebGPU EP
//! (`webgpu` feature, Dawn on Vulkan on Linux / D3D12 on Windows) is the Linux
//! GPU candidate (ADR-0002 spike).
//!
//! The prebuilt ONNX Runtime library is fetched at build time by `ort-sys`, which
//! checks it against SHA-256 hashes shipped in the crate (docs/security.md T5).

use crate::{
    backend::{InferError, InferenceBackend, Session, Tensor, TensorSpec, check_inputs},
    store::VerifiedModel,
};
use ort::{
    environment::Environment,
    session::Session as OrtSession,
    value::{Outlet, Tensor as OrtTensor, ValueType},
};
use std::sync::OnceLock;

/// One ONNX Runtime environment per process, created on first use.
fn environment() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("evita")
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// Which ONNX Runtime execution provider a session uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrtEp {
    Cpu,
    /// Windows only. Registration fails (rather than silently falling back to
    /// CPU) if no D3D12 GPU is usable.
    #[cfg(windows)]
    DirectMl,
    /// `webgpu` feature only. Registration fails (rather than silently falling
    /// back to CPU) if Dawn finds no usable adapter.
    #[cfg(feature = "webgpu")]
    WebGpu,
}

#[derive(Debug, Clone, Copy)]
pub struct Ort(pub OrtEp);

impl InferenceBackend for Ort {
    fn name(&self) -> &'static str {
        match self.0 {
            OrtEp::Cpu => "cpu",
            #[cfg(windows)]
            OrtEp::DirectMl => "directml",
            #[cfg(feature = "webgpu")]
            OrtEp::WebGpu => "webgpu",
        }
    }

    fn load(&self, model: &VerifiedModel) -> Result<Box<dyn Session>, InferError> {
        let backend = self.name();
        let load_err = |reason: String| InferError::Load {
            backend,
            model: model.name().into(),
            reason,
        };
        let env = environment().map_err(load_err)?;
        let builder = OrtSession::builder(env).map_err(|e| load_err(e.to_string()))?;
        let mut builder = match self.0 {
            OrtEp::Cpu => builder,
            #[cfg(windows)]
            OrtEp::DirectMl => {
                use ort::ep::{
                    DirectML,
                    directml::{DeviceFilter, PerformancePreference},
                };
                // DirectML needs memory-pattern optimisation off and sequential
                // execution (ONNX Runtime DML EP requirements).
                let ep = DirectML::default()
                    .with_device_filter(DeviceFilter::Gpu)
                    .with_performance_preference(PerformancePreference::HighPerformance)
                    .build()
                    .error_on_failure();
                let e = |e: ort::Error<_>| load_err(e.to_string());
                builder
                    .with_memory_pattern(false)
                    .map_err(e)?
                    .with_parallel_execution(false)
                    .map_err(e)?
                    .with_execution_providers([ep])
                    .map_err(e)?
            }
            #[cfg(feature = "webgpu")]
            OrtEp::WebGpu => {
                use ort::ep::{WebGPU, webgpu::DawnBackendType};
                let dawn = if cfg!(windows) {
                    DawnBackendType::D3D12
                } else {
                    DawnBackendType::Vulkan
                };
                let ep = WebGPU::default()
                    .with_dawn_backend_type(dawn)
                    .build()
                    .error_on_failure();
                builder
                    .with_execution_providers([ep])
                    .map_err(|e| load_err(e.to_string()))?
            }
        };
        let session = builder
            .commit_from_memory(model.bytes())
            .map_err(|e| load_err(e.to_string()))?;
        let inputs = specs(session.inputs()).map_err(load_err)?;
        let outputs = specs(session.outputs()).map_err(load_err)?;
        Ok(Box::new(OrtSessionImpl {
            backend,
            model: model.name().into(),
            session,
            inputs,
            outputs,
        }))
    }
}

/// Only float32 tensors are supported at the seam for now; anything else is a
/// load-time error rather than a surprise at run time.
fn specs(outlets: &[Outlet]) -> Result<Vec<TensorSpec>, String> {
    outlets
        .iter()
        .map(|o| match o.dtype() {
            ValueType::Tensor { ty, shape, .. } => {
                if *ty != ort::value::TensorElementType::Float32 {
                    return Err(format!(
                        "`{}` is {ty:?}; only float32 is supported",
                        o.name()
                    ));
                }
                Ok(TensorSpec {
                    name: o.name().into(),
                    shape: shape.iter().map(|&d| usize::try_from(d).ok()).collect(),
                })
            }
            other => Err(format!("`{}` is not a tensor ({other:?})", o.name())),
        })
        .collect()
}

struct OrtSessionImpl {
    backend: &'static str,
    model: String,
    session: OrtSession,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
}

impl std::fmt::Debug for OrtSessionImpl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrtSession")
            .field("backend", &self.backend)
            .field("model", &self.model)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .finish_non_exhaustive()
    }
}

impl Session for OrtSessionImpl {
    fn model(&self) -> &str {
        &self.model
    }
    fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }
    fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }

    fn run(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>, InferError> {
        check_inputs(&self.model, &self.inputs, inputs)?;
        let run_err = |reason: String| InferError::Run {
            backend: self.backend,
            model: self.model.clone(),
            reason,
        };
        let mut feed = Vec::with_capacity(inputs.len());
        for (spec, t) in self.inputs.iter().zip(inputs) {
            let v = OrtTensor::from_array((t.shape().to_vec(), t.data().to_vec()))
                .map_err(|e| run_err(e.to_string()))?;
            feed.push((spec.name.clone(), v.into_dyn()));
        }
        let out = self.session.run(feed).map_err(|e| run_err(e.to_string()))?;
        let mut result = Vec::with_capacity(self.outputs.len());
        for spec in &self.outputs {
            let v = out
                .get(&spec.name)
                .ok_or_else(|| run_err(format!("missing output `{}`", spec.name)))?;
            let (shape, data) = v
                .try_extract_tensor::<f32>()
                .map_err(|e| run_err(e.to_string()))?;
            let shape = shape
                .iter()
                .map(|&d| usize::try_from(d).map_err(|_| run_err(format!("negative dim {d}"))))
                .collect::<Result<Vec<_>, _>>()?;
            result.push(Tensor::new(shape, data.to_vec())?);
        }
        Ok(result)
    }
}
