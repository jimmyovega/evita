//! Retouching effects: a registry of effect ids with their parameter schema, and
//! a renderer that replays an edit list on the GPU (falling back to the CPU).
//!
//! Effects: `exposure`, `blur.box` (M1) and `skin.smooth` (M2: frequency
//! separation with texture kept). Any op may carry a brush mask; `skin.smooth`
//! uses it inside its blurs (so nothing outside the mask bleeds in), the others
//! are blended with it. Portrait effects that need scene analysis arrive in M4.
//!
//! Pixel-sized parameters (`radius`, `size`) are in pixels of the full-size
//! image; [`RenderOptions::scale`] shrinks them for a preview proxy, so the
//! proxy shows what the export will look like.
#![forbid(unsafe_code)]

use evita_core::{EditOp, ImageF32, Mask, mask::Frame};
use evita_gpu::{GpuContext, GpuError, GpuImage, GpuMask, Kernels, SkinParams, cpu, tile};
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
    EffectSpec {
        id: "skin.smooth",
        summary: "Skin smoothing: removes blemishes and unevenness up to `size` px, keeps fine texture",
        params: &[
            ParamSpec {
                name: "amount",
                min: 0.0,
                max: 1.0,
                default: 0.6,
                integer: false,
            },
            ParamSpec {
                name: "size",
                min: 2.0,
                max: 200.0,
                default: 16.0,
                integer: false,
            },
            ParamSpec {
                name: "texture",
                min: 0.0,
                max: 1.0,
                default: 0.8,
                integer: false,
            },
        ],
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
    /// Set when the GPU failed and the render was redone on the CPU.
    pub gpu_failure: Option<String>,
}

/// Where and at what size a render happens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderOptions {
    /// Rendered pixels per full-size pixel (1 for export, < 1 for a proxy).
    pub scale: f32,
    /// Where the rendered image sits in the (scaled) whole image, for masks.
    /// `None`: the rendered image is the whole image.
    pub frame: Option<Frame>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            scale: 1.0,
            frame: None,
        }
    }
}

/// What a step does, with pixel sizes already scaled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Exposure { ev: f32 },
    BoxBlur { radius: u32 },
    Skin(SkinParams),
}

/// One validated, scaled op, ready to render.
#[derive(Debug, Clone, PartialEq)]
pub struct Step<'a> {
    pub kind: Kind,
    pub mask: Option<&'a Mask>,
}

impl Step<'_> {
    /// Pixels of context around a tile this step needs.
    pub fn halo(&self) -> u32 {
        match self.kind {
            Kind::Exposure { .. } => 0,
            Kind::BoxBlur { radius } => radius,
            Kind::Skin(sp) => sp.halo(),
        }
    }

    /// The effect's own output on its own (mask not applied).
    fn cpu_effect(&self, img: &ImageF32, mask: Option<&[f32]>) -> ImageF32 {
        match self.kind {
            Kind::Exposure { ev } => cpu::exposure(img, ev),
            Kind::BoxBlur { radius } => cpu::box_blur(img, radius),
            Kind::Skin(sp) => cpu::skin_smooth(img, mask, sp),
        }
    }

    /// Render on the CPU. `mask` is this step's raster for `img` (if masked).
    pub fn cpu(&self, img: &ImageF32, mask: Option<&[f32]>) -> ImageF32 {
        let fx = self.cpu_effect(img, mask);
        match (self.kind, mask) {
            (Kind::Skin(_), _) | (_, None) => fx,
            (_, Some(m)) => cpu::mask_blend(img, &fx, m),
        }
    }

    /// Record this step on the GPU. `mask` is its raster on the GPU (if masked).
    pub fn gpu(
        &self,
        g: Gpu<'_>,
        enc: &mut evita_gpu::wgpu::CommandEncoder,
        src: &GpuImage,
        mask: Option<&GpuMask>,
    ) -> GpuImage {
        let (ctx, k) = (g.ctx, g.kernels);
        let fx = match self.kind {
            Kind::Exposure { ev } => k.exposure_into(ctx, enc, src, ev),
            Kind::BoxBlur { radius } => k.box_blur_into(ctx, enc, src, radius),
            Kind::Skin(sp) => return k.skin_smooth_into(ctx, enc, src, mask, sp),
        };
        match mask {
            Some(m) => k.blend_into(ctx, enc, src, &fx, m),
            None => fx,
        }
    }
}

/// Sigmas for `skin.smooth` at full size: the coarse blur matches the feature
/// size; the fine band keeps detail below about an eighth of it (at least
/// 1.5 px: pores and grain).
fn skin_params(values: &[f32], scale: f32) -> SkinParams {
    let size = values[1];
    SkinParams {
        amount: values[0],
        texture: values[2],
        sigma_fine: (size / 8.0).max(1.5) * scale,
        sigma_coarse: size * scale,
    }
}

/// Validate the enabled ops and turn them into steps at `scale`.
pub fn steps(ops: &[EditOp], scale: f32) -> Result<Vec<Step<'_>>, EffectError> {
    assert!(scale > 0.0 && scale.is_finite(), "scale must be positive");
    ops.iter()
        .enumerate()
        .filter(|(_, op)| op.enabled)
        .map(|(i, op)| {
            let r = resolve(i, op)?;
            let v = &r.values;
            let kind = match r.effect.id {
                "exposure" => Kind::Exposure { ev: v[0] },
                "blur.box" => Kind::BoxBlur {
                    radius: (v[0] * scale).round() as u32,
                },
                "skin.smooth" => Kind::Skin(skin_params(v, scale)),
                other => unreachable!("effect {other} is in EFFECTS but has no step"),
            };
            Ok(Step {
                kind,
                mask: op.mask.as_ref(),
            })
        })
        .collect()
}

/// Replay the enabled ops over `img` at full size.
pub fn render(
    ops: &[EditOp],
    img: ImageF32,
    gpu: Option<Gpu<'_>>,
) -> Result<(ImageF32, RenderReport), EffectError> {
    render_with(ops, img, gpu, RenderOptions::default())
}

/// Replay the enabled ops over `img`. All ops are validated first. With a GPU,
/// the whole chain runs per tile on the GPU (one upload and readback per
/// tile); if the GPU fails, the render is redone on the CPU (the CPU kernels
/// are the reference, so the result is the same within float tolerance).
pub fn render_with(
    ops: &[EditOp],
    img: ImageF32,
    gpu: Option<Gpu<'_>>,
    opts: RenderOptions,
) -> Result<(ImageF32, RenderReport), EffectError> {
    let steps = steps(ops, opts.scale)?;
    let mut report = RenderReport::default();
    if steps.is_empty() {
        return Ok((img, report));
    }
    let frame = opts
        .frame
        .unwrap_or_else(|| Frame::whole(img.width(), img.height()));
    assert_eq!(
        (frame.w, frame.h),
        (img.width(), img.height()),
        "frame size"
    );
    let rasters: Vec<Option<Vec<f32>>> = steps
        .iter()
        .map(|s| s.mask.map(|m| m.rasterize_region(frame)))
        .collect();
    if let Some(g) = gpu {
        match render_gpu(g, &steps, &rasters, &img, None) {
            Ok(out) => {
                report.gpu_ops = steps.len();
                return Ok((out, report));
            }
            Err(e) => report.gpu_failure = Some(e.to_string()),
        }
    }
    let mut img = img;
    for (s, m) in steps.iter().zip(&rasters) {
        img = s.cpu(&img, m.as_deref());
        report.cpu_ops += 1;
    }
    Ok((img, report))
}

/// GPU render with a forced tile size, so tests can check tile seams.
#[doc(hidden)]
pub fn render_gpu_tiled(
    g: Gpu<'_>,
    ops: &[EditOp],
    img: &ImageF32,
    tile_size: u32,
) -> Result<ImageF32, Box<dyn std::error::Error>> {
    let steps = steps(ops, 1.0)?;
    let frame = Frame::whole(img.width(), img.height());
    let rasters: Vec<_> = steps
        .iter()
        .map(|s| s.mask.map(|m| m.rasterize_region(frame)))
        .collect();
    Ok(render_gpu(g, &steps, &rasters, img, Some(tile_size))?)
}

fn render_gpu(
    g: Gpu<'_>,
    steps: &[Step<'_>],
    rasters: &[Option<Vec<f32>>],
    img: &ImageF32,
    tile_size: Option<u32>,
) -> Result<ImageF32, GpuError> {
    let (w, h) = (img.width(), img.height());
    let halo: u32 = steps.iter().map(Step::halo).sum();
    let tile_size = tile_size.unwrap_or_else(|| g.ctx.max_tile(halo));
    let mut out = ImageF32::new(w, h).expect("non-zero size: same as input");
    for t in tile::tiles(w, h, tile_size, halo) {
        let r = t.input;
        let crop = |data: &[f32], ch: usize| {
            let mut v = Vec::with_capacity(r.area() as usize * ch);
            for y in r.y..r.y + r.h {
                let s = (y as usize * w as usize + r.x as usize) * ch;
                v.extend_from_slice(&data[s..s + r.w as usize * ch]);
            }
            v
        };
        let k = g.kernels;
        let mut cur = k.upload_raw(g.ctx, r.w, r.h, &crop(img.pixels(), 4));
        let mut enc = g.ctx.device.create_command_encoder(&Default::default());
        for (s, m) in steps.iter().zip(rasters) {
            let gm = m
                .as_ref()
                .map(|m| k.upload_mask(g.ctx, r.w, r.h, &crop(m, 1)));
            cur = s.gpu(g, &mut enc, &cur, gm.as_ref());
        }
        let core = tile::Rect {
            x: t.core.x - r.x,
            y: t.core.y - r.y,
            w: t.core.w,
            h: t.core.h,
        };
        let data = k.read_back(g.ctx, enc, &cur, core)?;
        let dst = out.pixels_mut();
        for row in 0..t.core.h {
            let d = (((t.core.y + row) * w + t.core.x) * 4) as usize;
            let n = (t.core.w * 4) as usize;
            dst[d..d + n].copy_from_slice(&data[(row * t.core.w * 4) as usize..][..n]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use evita_core::Stroke;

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
            let ops = [EditOp::new(e.id)];
            // Default parameters must be valid and must not panic.
            let s = steps(&ops, 1.0).unwrap();
            let _ = s[0].cpu(&img(), None);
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

    fn half_mask() -> Mask {
        // Covers the left part of a 4×3 image (long edge 4).
        Mask {
            strokes: vec![Stroke {
                erase: false,
                radius: 0.3,
                hardness: 1.0,
                opacity: 1.0,
                points: vec![[0.0, 0.0], [0.0, 0.75]],
            }],
        }
    }

    #[test]
    fn masked_exposure_changes_only_inside_the_mask() {
        let ops = [EditOp::new("exposure")
            .with("ev", 1.0)
            .with_mask(half_mask())];
        let (out, _) = render(&ops, img(), None).unwrap();
        let m = half_mask().rasterize(4, 3);
        assert!(m[0] == 1.0 && m[3] == 0.0);
        for (i, mv) in m.iter().enumerate() {
            let (x, y) = (i as u32 % 4, i as u32 / 4);
            let (a, b) = (img().get(x, y), out.get(x, y));
            let want = a[0] + (a[0] * 2.0 - a[0]) * mv;
            assert!((b[0] - want).abs() < 1e-6, "({x},{y})");
        }
        // An empty mask applies nowhere.
        let ops = [EditOp::new("exposure")
            .with("ev", 1.0)
            .with_mask(Mask::default())];
        assert_eq!(render(&ops, img(), None).unwrap().0, img());
    }

    #[test]
    fn scale_shrinks_pixel_sizes() {
        let ops = [
            EditOp::new("blur.box").with("radius", 10.0),
            EditOp::new("skin.smooth").with("size", 40.0),
        ];
        let full = steps(&ops, 1.0).unwrap();
        let quarter = steps(&ops, 0.25).unwrap();
        assert_eq!(full[0].kind, Kind::BoxBlur { radius: 10 });
        assert_eq!(quarter[0].kind, Kind::BoxBlur { radius: 3 });
        let (Kind::Skin(a), Kind::Skin(b)) = (full[1].kind, quarter[1].kind) else {
            panic!()
        };
        assert_eq!(a.sigma_coarse, 40.0);
        assert_eq!(b.sigma_coarse, 10.0);
        assert!(full[1].halo() > quarter[1].halo());
    }

    #[test]
    fn rendering_a_crop_with_its_frame_matches_the_whole() {
        // Pixel-local effects with a mask: the crop must equal the same window.
        let (w, h) = (40u32, 30u32);
        let data = (0..w * h * 4).map(|i| (i % 13) as f32 / 13.0).collect();
        let whole = ImageF32::from_raw(w, h, data).unwrap();
        let mask = Mask {
            strokes: vec![Stroke {
                erase: false,
                radius: 0.2,
                hardness: 0.3,
                opacity: 0.9,
                points: vec![[0.3, 0.2], [0.6, 0.5]],
            }],
        };
        let ops = [EditOp::new("exposure").with("ev", -0.5).with_mask(mask)];
        let (full, _) = render(&ops, whole.clone(), None).unwrap();
        let (x0, y0, cw, ch) = (7u32, 5u32, 20u32, 18u32);
        let mut crop = ImageF32::new(cw, ch).unwrap();
        for y in 0..ch {
            for x in 0..cw {
                crop.set(x, y, whole.get(x0 + x, y0 + y));
            }
        }
        let frame = Frame {
            full_w: w,
            full_h: h,
            x0,
            y0,
            w: cw,
            h: ch,
        };
        let opts = RenderOptions {
            scale: 1.0,
            frame: Some(frame),
        };
        let (part, _) = render_with(&ops, crop, None, opts).unwrap();
        for y in 0..ch {
            for x in 0..cw {
                assert_eq!(part.get(x, y), full.get(x0 + x, y0 + y), "({x},{y})");
            }
        }
    }

    #[test]
    fn skin_smooth_validates_its_params() {
        for (op, want) in [
            (EditOp::new("skin.smooth").with("amount", 1.5), "outside"),
            (EditOp::new("skin.smooth").with("size", 1.0), "outside"),
            (
                EditOp::new("skin.smooth").with("radius", 3.0),
                "unknown parameter",
            ),
        ] {
            let msg = validate(&[op]).unwrap_err().to_string();
            assert!(msg.contains(want), "{msg}");
        }
    }
}
