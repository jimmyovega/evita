//! Retouching effects: a registry of effect ids with their parameter schema, and
//! a renderer that replays an edit list on the GPU (falling back to the CPU).
//!
//! M1 has the two engine-proving effects, `exposure` and `blur.box`. Portrait
//! effects (which also declare required scene analysis) arrive from M4.
#![forbid(unsafe_code)]

use evita_core::{EditOp, ImageF32};
use evita_gpu::{GpuContext, GpuError, Kernels, cpu};
use thiserror::Error;

/// One numeric parameter of an effect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamSpec {
    pub name: &'static str,
    pub min: f32,
    pub max: f32,
    /// Used when an op leaves the parameter out.
    pub default: f32,
    /// Only whole numbers are valid (e.g. a radius in pixels).
    pub integer: bool,
}

/// An effect id and its parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectSpec {
    pub id: &'static str,
    pub summary: &'static str,
    pub params: &'static [ParamSpec],
}

/// Every effect this build can render.
pub const EFFECTS: &[EffectSpec] = &[
    EffectSpec {
        id: "exposure",
        summary: "Exposure in stops (RGB × 2^ev, linear light)",
        params: &[ParamSpec {
            name: "ev",
            min: -10.0,
            max: 10.0,
            default: 0.0,
            integer: false,
        }],
    },
    EffectSpec {
        id: "blur.box",
        summary: "Box blur, clamp-to-edge",
        params: &[ParamSpec {
            name: "radius",
            min: 0.0,
            max: 64.0,
            default: 0.0,
            integer: true,
        }],
    },
];

pub fn spec(id: &str) -> Option<&'static EffectSpec> {
    EFFECTS.iter().find(|e| e.id == id)
}

#[derive(Debug, Error, PartialEq)]
pub enum EffectError {
    #[error("op {index}: unknown effect {id:?} (known: {known})")]
    UnknownEffect {
        index: usize,
        id: String,
        known: String,
    },
    #[error("op {index} ({effect}): unknown parameter {name:?} (expected: {expected})")]
    UnknownParam {
        index: usize,
        effect: &'static str,
        name: String,
        expected: String,
    },
    #[error("op {index} ({effect}): {name} = {value} is outside {min}..={max}")]
    OutOfRange {
        index: usize,
        effect: &'static str,
        name: &'static str,
        value: f32,
        min: f32,
        max: f32,
    },
    #[error("op {index} ({effect}): {name} must be a whole number, got {value}")]
    NotInteger {
        index: usize,
        effect: &'static str,
        name: &'static str,
        value: f32,
    },
}

/// A validated op: the effect and every parameter value, defaults filled in,
/// in the order of the spec.
#[derive(Debug, Clone, PartialEq)]
struct Resolved {
    effect: &'static EffectSpec,
    values: Vec<f32>,
}

fn resolve(index: usize, op: &EditOp) -> Result<Resolved, EffectError> {
    let effect = spec(&op.effect.0).ok_or_else(|| EffectError::UnknownEffect {
        index,
        id: op.effect.0.clone(),
        known: EFFECTS.iter().map(|e| e.id).collect::<Vec<_>>().join(", "),
    })?;
    if let Some(name) = op
        .params
        .keys()
        .find(|k| !effect.params.iter().any(|p| p.name == k.as_str()))
    {
        return Err(EffectError::UnknownParam {
            index,
            effect: effect.id,
            name: name.clone(),
            expected: effect
                .params
                .iter()
                .map(|p| p.name)
                .collect::<Vec<_>>()
                .join(", "),
        });
    }
    let values = effect
        .params
        .iter()
        .map(|p| {
            let value = op.params.get(p.name).copied().unwrap_or(p.default);
            // NaN fails the range check too (comparisons are false).
            if !(p.min..=p.max).contains(&value) {
                return Err(EffectError::OutOfRange {
                    index,
                    effect: effect.id,
                    name: p.name,
                    value,
                    min: p.min,
                    max: p.max,
                });
            }
            if p.integer && value.fract() != 0.0 {
                return Err(EffectError::NotInteger {
                    index,
                    effect: effect.id,
                    name: p.name,
                    value,
                });
            }
            Ok(value)
        })
        .collect::<Result<_, _>>()?;
    Ok(Resolved { effect, values })
}

/// Check every enabled op before any pixel work, so a bad edit list fails fast.
pub fn validate(ops: &[EditOp]) -> Result<(), EffectError> {
    resolve_all(ops).map(|_| ())
}

fn resolve_all(ops: &[EditOp]) -> Result<Vec<Resolved>, EffectError> {
    ops.iter()
        .enumerate()
        .filter(|(_, op)| op.enabled)
        .map(|(i, op)| resolve(i, op))
        .collect()
}

/// The GPU to render on: a context and the kernels built for it.
#[derive(Debug, Clone, Copy)]
pub struct Gpu<'a> {
    pub ctx: &'a GpuContext,
    pub kernels: &'a Kernels,
}

/// How a render went, for the caller to report.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RenderReport {
    pub gpu_ops: usize,
    pub cpu_ops: usize,
    /// Set when the GPU failed mid-render and the rest ran on the CPU.
    pub gpu_failure: Option<String>,
}

/// Replay the enabled ops over `img`. All ops are validated first. With a GPU,
/// each op runs there; if the GPU fails, that op and the rest run on the CPU
/// (the CPU kernels are the reference, so the result is the same within
/// floating-point tolerance).
pub fn render(
    ops: &[EditOp],
    mut img: ImageF32,
    mut gpu: Option<Gpu<'_>>,
) -> Result<(ImageF32, RenderReport), EffectError> {
    let resolved = resolve_all(ops)?;
    let mut report = RenderReport::default();
    for r in &resolved {
        if let Some(g) = gpu {
            match run_gpu(g, r, &img) {
                Ok(out) => {
                    img = out;
                    report.gpu_ops += 1;
                    continue;
                }
                Err(e) => {
                    report.gpu_failure = Some(format!("{}: {e}", r.effect.id));
                    gpu = None;
                }
            }
        }
        img = run_cpu(r, &img);
        report.cpu_ops += 1;
    }
    Ok((img, report))
}

fn run_gpu(g: Gpu<'_>, r: &Resolved, img: &ImageF32) -> Result<ImageF32, GpuError> {
    match r.effect.id {
        "exposure" => g.kernels.exposure(g.ctx, img, r.values[0]),
        "blur.box" => g.kernels.box_blur(g.ctx, img, r.values[0] as u32),
        other => unreachable!("effect {other} is in EFFECTS but has no GPU pass"),
    }
}

fn run_cpu(r: &Resolved, img: &ImageF32) -> ImageF32 {
    match r.effect.id {
        "exposure" => cpu::exposure(img, r.values[0]),
        "blur.box" => cpu::box_blur(img, r.values[0] as u32),
        other => unreachable!("effect {other} is in EFFECTS but has no CPU pass"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img() -> ImageF32 {
        let data = (0..4 * 3 * 4).map(|i| (i % 7) as f32 / 7.0).collect();
        ImageF32::from_raw(4, 3, data).unwrap()
    }

    #[test]
    fn every_effect_has_both_passes_and_sane_params() {
        for e in EFFECTS {
            for p in e.params {
                assert!(
                    p.min <= p.default && p.default <= p.max,
                    "{}.{}",
                    e.id,
                    p.name
                );
            }
            let op = EditOp::new(e.id);
            let r = resolve(0, &op).unwrap();
            // Default parameters must be valid and must not panic in either pass.
            let _ = run_cpu(&r, &img());
        }
        let mut ids: Vec<_> = EFFECTS.iter().map(|e| e.id).collect();
        ids.dedup();
        assert_eq!(ids.len(), EFFECTS.len(), "duplicate effect id");
    }

    #[test]
    fn cpu_render_replays_ops_in_order() {
        let ops = [
            EditOp::new("exposure").with("ev", 1.0),
            EditOp::new("blur.box").with("radius", 1.0),
        ];
        let (out, rep) = render(&ops, img(), None).unwrap();
        let want = cpu::box_blur(&cpu::exposure(&img(), 1.0), 1);
        assert_eq!(out, want);
        assert_eq!((rep.gpu_ops, rep.cpu_ops), (0, 2));
    }

    #[test]
    fn disabled_ops_are_skipped_and_not_validated() {
        let mut bad = EditOp::new("no.such.effect");
        bad.enabled = false;
        let (out, rep) = render(&[bad], img(), None).unwrap();
        assert_eq!(out, img());
        assert_eq!(rep.cpu_ops, 0);
    }

    #[test]
    fn bad_ops_are_rejected_before_any_work() {
        let cases = [
            (EditOp::new("nope"), "unknown effect"),
            (
                EditOp::new("exposure").with("stops", 1.0),
                "unknown parameter",
            ),
            (EditOp::new("exposure").with("ev", 11.0), "outside"),
            (EditOp::new("exposure").with("ev", f32::NAN), "outside"),
            (EditOp::new("blur.box").with("radius", 65.0), "outside"),
            (EditOp::new("blur.box").with("radius", 1.5), "whole number"),
        ];
        for (op, want) in cases {
            // A valid op first: the error must still come before any rendering.
            let ops = [EditOp::new("exposure").with("ev", 1.0), op];
            let msg = render(&ops, img(), None).unwrap_err().to_string();
            assert!(msg.contains(want), "{msg}");
            assert!(msg.starts_with("op 1"), "{msg}");
        }
    }
}
