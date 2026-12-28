//! Retouching effects: a registry of effect ids with their parameter schema, and
//! a renderer that replays an edit list on the GPU (falling back to the CPU).
//!
//! Effects: `exposure`, `blur.box` (M1), `skin.smooth` (M2: frequency
//! separation with texture kept) and `skin.wrinkles` (#11: fades painted lines and
//! folds into the skin around the stroke). A photo's healed and cloned spots (#151,
//! [`heal`]) render first, on the CPU, before the ops. A photo's edits are an [`EditStack`]: the
//! whole-image ops render first, then each visible layer in order (#91). Every
//! op of a layer is limited by the layer's mask: `skin.smooth` uses it inside
//! its blurs (so nothing outside the mask bleeds in), `skin.wrinkles` to tell the
//! skin around a stroke from what is painted; the others are blended with it. Portrait effects that need scene analysis arrive in M4.
//!
//! Pixel-sized parameters (`radius`, `size`) are in pixels of the full-size
//! image; [`RenderOptions::scale`] shrinks them for a preview proxy, so the
//! proxy shows what the export will look like.
#![forbid(unsafe_code)]

pub mod heal;

use evita_core::{AiMasks, EditOp, EditStack, ImageF32, NoAiMasks, mask::Frame};
use evita_gpu::{
    GpuContext, GpuError, GpuImage, GpuMask, Kernels, LineParams, SkinParams, cpu, tile,
};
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

/// The wrinkle brush's effect (#11).
pub const WRINKLES: &str = "skin.wrinkles";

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
        id: WRINKLES,
        summary: "Wrinkles: fades lines and folds up to `width` px wide into the skin around the mask, keeps fine texture",
        params: &[
            ParamSpec {
                name: "amount",
                min: 0.0,
                max: 1.0,
                default: 0.6,
                integer: false,
            },
            ParamSpec {
                name: "width",
                min: 2.0,
                max: 100.0,
                default: 16.0,
                integer: false,
            },
        ],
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
            // Whole-image op only: 0 detected skin, 1 the whole photo (#139;
            // see `EditStack::for_render`).
            ParamSpec {
                name: "everywhere",
                min: 0.0,
                max: 1.0,
                default: 0.0,
                integer: true,
            },
        ],
    },
];

pub fn spec(id: &str) -> Option<&'static EffectSpec> {
    EFFECTS.iter().find(|e| e.id == id)
}

#[derive(Debug, Error, PartialEq)]
pub enum EffectError {
    #[error("layer {name:?}: {source}")]
    InLayer {
        name: String,
        source: Box<EffectError>,
    },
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

/// Check every enabled op (whole-image and in visible layers) before any
/// pixel work, so a bad edit list fails fast.
pub fn validate(edits: &EditStack) -> Result<(), EffectError> {
    steps(edits, 1.0).map(|_| ())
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
    Lines(LineParams),
}

/// One validated, scaled op, ready to render.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub kind: Kind,
    /// Index into the stack's layers when the op belongs to a layer (and is
    /// limited by its mask); `None` for whole-image ops.
    pub layer: Option<usize>,
}

impl Step {
    /// Pixels of context around a tile this step needs.
    pub fn halo(&self) -> u32 {
        match self.kind {
            Kind::Exposure { .. } => 0,
            Kind::BoxBlur { radius } => radius,
            Kind::Skin(sp) => sp.halo(),
            Kind::Lines(lp) => lp.halo(),
        }
    }

    /// The effect's own output on its own (mask not applied).
    fn cpu_effect(&self, img: &ImageF32, mask: Option<&[f32]>) -> ImageF32 {
        match self.kind {
            Kind::Exposure { ev } => cpu::exposure(img, ev),
            Kind::BoxBlur { radius } => cpu::box_blur(img, radius),
            Kind::Skin(sp) => cpu::skin_smooth(img, mask, sp),
            Kind::Lines(lp) => cpu::soften_lines(img, mask, lp),
        }
    }

    /// Render on the CPU. `mask` is this step's raster for `img` (if masked).
    pub fn cpu(&self, img: &ImageF32, mask: Option<&[f32]>) -> ImageF32 {
        if let (Kind::Lines(lp), Some(m)) = (self.kind, mask) {
            return lines_where_painted(img, m, lp, self.halo());
        }
        let fx = self.cpu_effect(img, mask);
        match (self.kind, mask) {
            (Kind::Skin(_) | Kind::Lines(_), _) | (_, None) => fx,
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
            Kind::Lines(lp) => return k.soften_lines_into(ctx, enc, src, mask, lp),
        };
        match mask {
            Some(m) => k.blend_into(ctx, enc, src, &fx, m),
            None => fx,
        }
    }
}

/// The part of a `w` px wide raster that is above 0.
fn painted(mask: &[f32], w: u32) -> Option<tile::Rect> {
    let (mut x0, mut x1, mut y0, mut y1) = (u32::MAX, 0, u32::MAX, 0);
    for (y, row) in mask.chunks_exact(w as usize).enumerate() {
        let Some(a) = row.iter().position(|v| *v > 0.0) else {
            continue;
        };
        let b = row.iter().rposition(|v| *v > 0.0).expect("found one");
        (x0, x1) = (x0.min(a as u32), x1.max(b as u32 + 1));
        (y0, y1) = (y0.min(y as u32), y as u32 + 1);
    }
    (x0 < x1).then(|| tile::Rect {
        x: x0,
        y: y0,
        w: x1 - x0,
        h: y1 - y0,
    })
}

/// `r` with at least `halo` px of context on every side, inside a `w × h`
/// image. It starts at a multiple of [`LineParams::MAX_SHRINK`], so wrinkle
/// softening works on the same cells in every tile.
fn grow(r: tile::Rect, halo: u32, w: u32, h: u32) -> tile::Rect {
    let start = |v: u32| v.saturating_sub(halo) / LineParams::MAX_SHRINK * LineParams::MAX_SHRINK;
    let (x, y) = (start(r.x), start(r.y));
    tile::Rect {
        x,
        y,
        w: (r.x + r.w).saturating_add(halo).min(w) - x,
        h: (r.y + r.h).saturating_add(halo).min(h) - y,
    }
}

/// Wrinkle softening on the CPU, worked out only around what is painted.
fn lines_where_painted(img: &ImageF32, mask: &[f32], lp: LineParams, halo: u32) -> ImageF32 {
    let (w, h) = (img.width(), img.height());
    let mut out = img.clone();
    let Some(area) = painted(mask, w) else {
        return out;
    };
    let r = grow(area, halo, w, h);
    let rows = |data: &[f32], ch: usize| -> Vec<f32> {
        (r.y..r.y + r.h)
            .flat_map(|y| {
                let s = (y as usize * w as usize + r.x as usize) * ch;
                data[s..s + r.w as usize * ch].iter().copied()
            })
            .collect()
    };
    let part = ImageF32::from_raw(r.w, r.h, rows(img.pixels(), 4)).expect("a part of an image");
    let fx = cpu::soften_lines(&part, Some(&rows(mask, 1)), lp);
    let n = r.w as usize * 4;
    for (y, row) in fx.pixels().chunks_exact(n).enumerate() {
        let d = ((r.y as usize + y) * w as usize + r.x as usize) * 4;
        out.pixels_mut()[d..d + n].copy_from_slice(row);
    }
    out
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

/// `skin.wrinkles` at `scale`. Detail below 1.5 px (pores, grain) is kept.
fn line_params(values: &[f32], scale: f32) -> LineParams {
    LineParams {
        amount: values[0],
        width: values[1] * scale,
        keep: 1.5 * scale,
    }
}

fn op_step(i: usize, op: &EditOp, scale: f32, layer: Option<usize>) -> Result<Step, EffectError> {
    let r = resolve(i, op)?;
    let v = &r.values;
    let kind = match r.effect.id {
        "exposure" => Kind::Exposure { ev: v[0] },
        "blur.box" => Kind::BoxBlur {
            radius: (v[0] * scale).round() as u32,
        },
        "skin.smooth" => Kind::Skin(skin_params(v, scale)),
        WRINKLES => Kind::Lines(line_params(v, scale)),
        other => unreachable!("effect {other} is in EFFECTS but has no step"),
    };
    Ok(Step { kind, layer })
}

/// Validate the enabled ops and turn them into steps at `scale`: whole-image
/// ops, then the ops of each visible layer in order. Pass the stack through
/// `EditStack::for_render` first (as every renderer does), or whole-image
/// skin smoothing is not limited to skin. Hidden layers are skipped
/// (and not validated, like disabled ops). Wrinkle ops at amount 0 make no
/// step, so they leave every pixel exactly as it is.
pub fn steps(edits: &EditStack, scale: f32) -> Result<Vec<Step>, EffectError> {
    assert!(scale > 0.0 && scale.is_finite(), "scale must be positive");
    let mut out = Vec::new();
    for (i, op) in edits.ops.iter().enumerate().filter(|(_, o)| o.enabled) {
        out.push(op_step(i, op, scale, None)?);
    }
    let idle = |s: &Step| matches!(s.kind, Kind::Lines(lp) if lp.amount == 0.0);
    for (li, l) in edits.layers.iter().enumerate().filter(|(_, l)| l.visible) {
        for (i, op) in l.ops.iter().enumerate().filter(|(_, o)| o.enabled) {
            out.push(
                op_step(i, op, scale, Some(li)).map_err(|e| EffectError::InLayer {
                    name: l.name.clone(),
                    source: Box::new(e),
                })?,
            );
        }
    }
    out.retain(|s| !idle(s));
    Ok(out)
}

/// The mask raster of every layer that has steps, for `frame` (indexed like
/// `edits.layers`; `None` for layers with nothing to render).
pub fn layer_rasters(
    edits: &EditStack,
    steps: &[Step],
    frame: Frame,
    ai: &dyn AiMasks,
) -> Vec<Option<Vec<f32>>> {
    edits
        .layers
        .iter()
        .enumerate()
        .map(|(li, l)| {
            steps
                .iter()
                .any(|s| s.layer == Some(li))
                .then(|| l.mask.rasterize_region(frame, ai))
        })
        .collect()
}

/// Replay the edits over `img` at full size (no AI masks).
pub fn render(
    edits: &EditStack,
    img: ImageF32,
    gpu: Option<Gpu<'_>>,
) -> Result<(ImageF32, RenderReport), EffectError> {
    render_with(edits, img, gpu, RenderOptions::default(), &NoAiMasks)
}

/// Replay the edits over `img`. Everything is validated first. With a GPU,
/// the whole chain runs per tile on the GPU (one upload and readback per
/// tile); if the GPU fails, the render is redone on the CPU (the CPU kernels
/// are the reference, so the result is the same within float tolerance).
/// `ai` provides the AI mask sources layers refer to.
pub fn render_with(
    edits: &EditStack,
    img: ImageF32,
    gpu: Option<Gpu<'_>>,
    opts: RenderOptions,
    ai: &dyn AiMasks,
) -> Result<(ImageF32, RenderReport), EffectError> {
    let edits = &*edits.for_render();
    let steps = steps(edits, opts.scale)?;
    let mut report = RenderReport::default();
    let frame = opts
        .frame
        .unwrap_or_else(|| Frame::whole(img.width(), img.height()));
    let mut img = img;
    heal::apply(&mut img, &edits.visible_spots(), frame);
    if steps.is_empty() {
        return Ok((img, report));
    }
    assert_eq!(
        (frame.w, frame.h),
        (img.width(), img.height()),
        "frame size"
    );
    let rasters = layer_rasters(edits, &steps, frame, ai);
    if let Some(g) = gpu {
        match render_gpu(g, &steps, &rasters, &img, None) {
            Ok(out) => {
                report.gpu_ops = steps.len();
                return Ok((out, report));
            }
            Err(e) => report.gpu_failure = Some(e.to_string()),
        }
    }
    for s in &steps {
        let m = s.layer.and_then(|l| rasters[l].as_deref());
        img = s.cpu(&img, m);
        report.cpu_ops += 1;
    }
    Ok((img, report))
}

/// GPU render with a forced tile size, so tests can check tile seams.
#[doc(hidden)]
pub fn render_gpu_tiled(
    g: Gpu<'_>,
    edits: &EditStack,
    img: &ImageF32,
    tile_size: u32,
) -> Result<ImageF32, Box<dyn std::error::Error>> {
    let edits = &*edits.for_render();
    let steps = steps(edits, 1.0)?;
    let frame = Frame::whole(img.width(), img.height());
    let rasters = layer_rasters(edits, &steps, frame, &NoAiMasks);
    Ok(render_gpu(g, &steps, &rasters, img, Some(tile_size))?)
}

fn render_gpu(
    g: Gpu<'_>,
    steps: &[Step],
    rasters: &[Option<Vec<f32>>],
    img: &ImageF32,
    tile_size: Option<u32>,
) -> Result<ImageF32, GpuError> {
    let (w, h) = (img.width(), img.height());
    let halo: u32 = steps.iter().map(Step::halo).sum();
    let tile_size = tile_size.unwrap_or_else(|| g.ctx.max_tile(halo));
    let mut out = img.clone();
    // When every step is limited by a mask, only the painted part changes.
    let mut area = Some(tile::Rect { x: 0, y: 0, w, h });
    if steps.iter().all(|s| s.layer.is_some()) {
        let parts = rasters.iter().flatten().filter_map(|m| painted(m, w));
        area = parts.reduce(|a, b| {
            let (x, y) = (a.x.min(b.x), a.y.min(b.y));
            tile::Rect {
                x,
                y,
                w: (a.x + a.w).max(b.x + b.w) - x,
                h: (a.y + a.h).max(b.y + b.h) - y,
            }
        });
    }
    let Some(area) = area else {
        return Ok(out);
    };
    for mut t in tile::tiles(area.w, area.h, tile_size, 0) {
        t.core.x += area.x;
        t.core.y += area.y;
        t.input = grow(t.core, halo, w, h);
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
        // Each layer's mask is uploaded once per tile, used by all its steps.
        let masks: Vec<Option<GpuMask>> = rasters
            .iter()
            .map(|m| {
                m.as_ref()
                    .map(|m| k.upload_mask(g.ctx, r.w, r.h, &crop(m, 1)))
            })
            .collect();
        let mut cur = k.upload_raw(g.ctx, r.w, r.h, &crop(img.pixels(), 4));
        let mut enc = g.ctx.device.create_command_encoder(&Default::default());
        for (i, s) in steps.iter().enumerate() {
            let gm = s.layer.and_then(|l| masks[l].as_ref());
            cur = s.gpu(g, &mut enc, &cur, gm);
            // Submit at each layer boundary, so the intermediates of one layer
            // can be freed before the next allocates (GPU memory with many
            // layers stays near that of one).
            if steps.get(i + 1).is_some_and(|n| n.layer != s.layer) {
                let done = std::mem::replace(
                    &mut enc,
                    g.ctx.device.create_command_encoder(&Default::default()),
                );
                g.ctx.queue.submit([done.finish()]);
            }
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
    use evita_core::{Layer, LayerId, Mask, MaskSpec, Stroke};

    fn img() -> ImageF32 {
        let data = (0..4 * 3 * 4).map(|i| (i % 7) as f32 / 7.0).collect();
        ImageF32::from_raw(4, 3, data).unwrap()
    }

    fn global(ops: &[EditOp]) -> EditStack {
        EditStack {
            ops: ops.to_vec(),
            layers: Vec::new(),
        }
    }

    fn layer(id: u32, mask: Mask, ops: &[EditOp]) -> Layer {
        let mut l = Layer::new(LayerId(id), format!("L{id}"));
        l.mask = MaskSpec::from_brush(mask);
        l.ops = ops.to_vec();
        l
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
            // Default parameters must be valid and must not panic.
            let s = steps(&global(&[EditOp::new(e.id)]), 1.0).unwrap();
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
        let (out, rep) = render(&global(&ops), img(), None).unwrap();
        let want = cpu::box_blur(&cpu::exposure(&img(), 1.0), 1);
        assert_eq!(out, want);
        assert_eq!((rep.gpu_ops, rep.cpu_ops), (0, 2));
    }

    #[test]
    fn disabled_ops_and_hidden_layers_are_skipped_and_not_validated() {
        let mut bad = EditOp::new("no.such.effect");
        bad.enabled = false;
        let (out, rep) = render(&global(&[bad]), img(), None).unwrap();
        assert_eq!(out, img());
        assert_eq!(rep.cpu_ops, 0);
        let mut hidden = layer(1, half_mask(), &[EditOp::new("no.such.effect")]);
        hidden.visible = false;
        let e = EditStack {
            ops: vec![],
            layers: vec![hidden],
        };
        assert_eq!(render(&e, img(), None).unwrap().0, img());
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
            let msg = render(&global(&ops), img(), None).unwrap_err().to_string();
            assert!(msg.contains(want), "{msg}");
            assert!(msg.starts_with("op 1"), "{msg}");
            // The same op in a layer names the layer.
            let e = EditStack {
                ops: vec![],
                layers: vec![layer(1, half_mask(), &ops)],
            };
            let msg = validate(&e).unwrap_err().to_string();
            assert!(msg.starts_with("layer \"L1\": op 1"), "{msg}");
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
    fn layer_exposure_changes_only_inside_its_mask() {
        let e = EditStack {
            ops: vec![],
            layers: vec![layer(
                1,
                half_mask(),
                &[EditOp::new("exposure").with("ev", 1.0)],
            )],
        };
        let (out, _) = render(&e, img(), None).unwrap();
        let m = half_mask().rasterize(4, 3);
        assert!(m[0] == 1.0 && m[3] == 0.0);
        for (i, mv) in m.iter().enumerate() {
            let (x, y) = (i as u32 % 4, i as u32 / 4);
            let (a, b) = (img().get(x, y), out.get(x, y));
            let want = a[0] + (a[0] * 2.0 - a[0]) * mv;
            assert!((b[0] - want).abs() < 1e-6, "({x},{y})");
        }
        // An empty mask applies nowhere.
        let e = EditStack {
            ops: vec![],
            layers: vec![layer(
                1,
                Mask::default(),
                &[EditOp::new("exposure").with("ev", 1.0)],
            )],
        };
        assert_eq!(render(&e, img(), None).unwrap().0, img());
    }

    fn dot(x: f32, y: f32) -> Mask {
        Mask {
            strokes: vec![Stroke {
                erase: false,
                radius: 0.15,
                hardness: 0.6,
                opacity: 1.0,
                points: vec![[x, y]],
            }],
        }
    }

    fn pattern(w: u32, h: u32) -> ImageF32 {
        let data = (0..w * h * 4)
            .map(|i| 0.1 + (i % 11) as f32 / 14.0)
            .collect();
        ImageF32::from_raw(w, h, data).unwrap()
    }

    /// Two layers with different exposures change only their own areas, and
    /// where they don't overlap each matches that layer on its own.
    #[test]
    fn two_layers_only_change_their_own_areas() {
        let (w, h) = (60u32, 40u32);
        let a = layer(1, dot(0.2, 0.3), &[EditOp::new("exposure").with("ev", 1.0)]);
        let b = layer(
            2,
            dot(0.75, 0.3),
            &[EditOp::new("exposure").with("ev", -1.0)],
        );
        let both = EditStack {
            ops: vec![],
            layers: vec![a.clone(), b.clone()],
        };
        let only = |l: &Layer| EditStack {
            ops: vec![],
            layers: vec![l.clone()],
        };
        let base = pattern(w, h);
        let (out, _) = render(&both, base.clone(), None).unwrap();
        let (out_a, _) = render(&only(&a), base.clone(), None).unwrap();
        let (out_b, _) = render(&only(&b), base.clone(), None).unwrap();
        let (ma, mb) = (a.mask.rasterize_region(Frame::whole(w, h), &NoAiMasks), {
            b.mask.rasterize_region(Frame::whole(w, h), &NoAiMasks)
        });
        let (mut in_a, mut in_b, mut outside) = (0, 0, 0);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let p = out.get(x, y);
                match (ma[i] > 0.0, mb[i] > 0.0) {
                    (false, false) => {
                        assert_eq!(p, base.get(x, y), "({x},{y}) outside both");
                        outside += 1;
                    }
                    (true, false) => {
                        assert_eq!(p, out_a.get(x, y), "({x},{y}) in A only");
                        assert!(p[0] > base.get(x, y)[0]);
                        in_a += 1;
                    }
                    (false, true) => {
                        assert_eq!(p, out_b.get(x, y), "({x},{y}) in B only");
                        assert!(p[0] < base.get(x, y)[0]);
                        in_b += 1;
                    }
                    (true, true) => panic!("the dots should not overlap"),
                }
            }
        }
        assert!(in_a > 50 && in_b > 50 && outside > 1000);
    }

    /// Deleting (or hiding) a layer gives exactly the pixels from before it was
    /// added.
    #[test]
    fn deleting_a_layer_restores_pixels_exactly() {
        let (w, h) = (48u32, 36u32);
        let base_edits = EditStack {
            ops: vec![EditOp::new("exposure").with("ev", 0.3)],
            layers: vec![layer(
                1,
                dot(0.3, 0.4),
                &[EditOp::new("skin.smooth").with("size", 6.0)],
            )],
        };
        let (before, _) = render(&base_edits, pattern(w, h), None).unwrap();
        let mut added = base_edits.clone();
        added.layers.push(layer(
            2,
            dot(0.5, 0.5),
            &[
                EditOp::new("exposure").with("ev", 2.0),
                EditOp::new("blur.box").with("radius", 2.0),
            ],
        ));
        let (with, _) = render(&added, pattern(w, h), None).unwrap();
        assert_ne!(with, before, "the layer changed something");
        let mut hidden = added.clone();
        hidden.layers[1].visible = false;
        assert_eq!(render(&hidden, pattern(w, h), None).unwrap().0, before);
        added.layers.remove(1);
        assert_eq!(render(&added, pattern(w, h), None).unwrap().0, before);
    }

    #[test]
    fn scale_shrinks_pixel_sizes() {
        let e = global(&[
            EditOp::new("blur.box").with("radius", 10.0),
            EditOp::new("skin.smooth").with("size", 40.0),
        ]);
        let full = steps(&e, 1.0).unwrap();
        let quarter = steps(&e, 0.25).unwrap();
        assert_eq!(full[0].kind, Kind::BoxBlur { radius: 10 });
        assert_eq!(quarter[0].kind, Kind::BoxBlur { radius: 3 });
        let (Kind::Skin(a), Kind::Skin(b)) = (full[1].kind, quarter[1].kind) else {
            panic!()
        };
        assert_eq!(a.sigma_coarse, 40.0);
        assert_eq!(b.sigma_coarse, 10.0);
        assert!(full[1].halo() > quarter[1].halo());
    }

    /// #151: spots render first, before the ops, in every render.
    #[test]
    fn spots_render_before_the_ops() {
        use evita_core::{Spot, SpotMode};
        let mut data = vec![0.5f32; 64 * 64 * 4];
        for (i, v) in data.iter_mut().enumerate() {
            if i % 4 == 3 {
                *v = 1.0;
            } else if (i / 4) % 64 < 8 {
                *v = 0.1; // a dark band on the left: the clone source
            }
        }
        let img = ImageF32::from_raw(64, 64, data).unwrap();
        let spot = Spot {
            at: [40.0 / 64.0, 32.0 / 64.0],
            radius: 6.0 / 64.0,
            offset: [-36.0 / 64.0, 0.0],
            mode: SpotMode::Clone,
        };
        let mut edits = global(&[EditOp::new("exposure").with("ev", 1.0)]);
        let mut blemishes = Layer::new(LayerId(1), "Blemishes");
        blemishes.spots = Some(vec![spot]);
        edits.layers = vec![blemishes.clone()];
        let (out, _) = render(&edits, img.clone(), None).unwrap();
        // Cloned from the band (0.1), then exposure doubles it.
        assert!((out.get(40, 32)[0] - 0.2).abs() < 1e-5);
        assert!((out.get(20, 32)[0] - 1.0).abs() < 1e-5, "elsewhere 0.5 x 2");
        // With no ops the spots still render.
        let mut only = EditStack {
            layers: vec![blemishes],
            ..Default::default()
        };
        let (out, _) = render(&only, img.clone(), None).unwrap();
        assert!((out.get(40, 32)[0] - 0.1).abs() < 1e-5);
        // Their layer switched off: the photo as it was.
        only.layers[0].visible = false;
        assert_eq!(render(&only, img.clone(), None).unwrap().0, img);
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
        let e = EditStack {
            ops: vec![],
            layers: vec![layer(1, mask, &[EditOp::new("exposure").with("ev", -0.5)])],
        };
        let (full, _) = render(&e, whole.clone(), None).unwrap();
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
        let (part, _) = render_with(&e, crop, None, opts, &NoAiMasks).unwrap();
        for y in 0..ch {
            for x in 0..cw {
                assert_eq!(part.get(x, y), full.get(x0 + x, y0 + y), "({x},{y})");
            }
        }
    }

    /// #139: whole-image skin smoothing changes detected skin only; outside
    /// the Skin mask pixels are identical. "Everywhere" renders as before, and
    /// with no analysis nothing changes.
    #[test]
    fn whole_image_smoothing_stays_on_detected_skin() {
        struct LeftHalfSkin;
        impl AiMasks for LeftHalfSkin {
            fn has(&self, s: evita_core::AiSource) -> bool {
                s == evita_core::AiSource::Skin
            }
            fn raster(&self, s: evita_core::AiSource, f: Frame) -> Option<Vec<f32>> {
                self.has(s).then(|| {
                    (0..f.len())
                        .map(|i| f32::from(u8::from((f.x0 + (i as u32 % f.w)) < f.full_w / 2)))
                        .collect()
                })
            }
        }
        let (w, h) = (32, 24);
        let data = (0..w * h * 4)
            .map(|i| ((i * 7919) % 101) as f32 / 101.0)
            .collect();
        let src = ImageF32::from_raw(w, h, data).unwrap();
        let smooth = EditOp::new("skin.smooth")
            .with("amount", 1.0)
            .with("size", 6.0);
        let (out, _) = render_with(
            &global(std::slice::from_ref(&smooth)),
            src.clone(),
            None,
            RenderOptions::default(),
            &LeftHalfSkin,
        )
        .unwrap();
        let px = |im: &ImageF32, x: u32, y: u32| {
            let i = ((y * w + x) * 4) as usize;
            im.pixels()[i..i + 4].to_vec()
        };
        for y in 0..h {
            for x in w / 2..w {
                assert_eq!(px(&out, x, y), px(&src, x, y), "({x}, {y}) is not skin");
            }
        }
        assert!((0..w / 2).any(|x| px(&out, x, h / 2) != px(&src, x, h / 2)));

        let everywhere = smooth.clone().with(evita_core::EVERYWHERE, 1.0);
        let (all, _) = render_with(
            &global(&[everywhere]),
            src.clone(),
            None,
            RenderOptions::default(),
            &LeftHalfSkin,
        )
        .unwrap();
        let p = skin_params(&[1.0, 6.0, 0.8], 1.0);
        assert_eq!(
            all,
            cpu::skin_smooth(&src, None, p),
            "everywhere: as before"
        );

        let (none, _) = render(&global(&[smooth]), src.clone(), None).unwrap();
        assert_eq!(none, src, "no analysis: nothing changes");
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
            let msg = validate(&global(&[op])).unwrap_err().to_string();
            assert!(msg.contains(want), "{msg}");
        }
    }

    /// #11: the wrinkle op changes only pixels under its mask, changes nothing
    /// at amount 0, and never touches what the mask's AI sources take out.
    #[test]
    fn wrinkles_stay_inside_the_painted_area() {
        use evita_core::{AiSource, Combine, MaskItem, MaskSource};
        struct RightSideHair;
        impl AiMasks for RightSideHair {
            fn has(&self, s: AiSource) -> bool {
                s == AiSource::Hair
            }
            fn raster(&self, s: AiSource, f: Frame) -> Option<Vec<f32>> {
                self.has(s).then(|| {
                    (0..f.len())
                        .map(|i| f32::from(u8::from(f.x0 + (i as u32 % f.w) >= 60)))
                        .collect()
                })
            }
        }
        // Skin with a dark line along the whole width.
        let (w, h) = (100u32, 60u32);
        let mut src = ImageF32::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let k = if (29..=31).contains(&y) { 0.7 } else { 1.0 };
                src.set(x, y, [0.6 * k, 0.45 * k, 0.35 * k, 1.0]);
            }
        }
        let paint = Mask {
            strokes: vec![Stroke {
                erase: false,
                radius: 0.08,
                hardness: 0.7,
                opacity: 1.0,
                points: vec![[0.3, 0.3], [0.8, 0.3]],
            }],
        };
        let edits = |amount: f32| {
            let op = EditOp::new(WRINKLES)
                .with("amount", amount)
                .with("width", 6.0);
            let mut l = layer(1, paint.clone(), &[op]);
            l.mask.sources.push(MaskItem::new(
                Combine::Subtract,
                MaskSource::Ai(AiSource::Hair),
            ));
            EditStack {
                layers: vec![l],
                ..Default::default()
            }
        };
        let go = |amount| {
            let o = RenderOptions::default();
            render_with(&edits(amount), src.clone(), None, o, &RightSideHair).unwrap()
        };
        let (out, _) = go(1.0);
        let painted = paint.rasterize(w, h);
        for y in 0..h {
            for x in 0..w {
                if painted[(y * w + x) as usize] == 0.0 || x >= 60 {
                    assert_eq!(out.get(x, y), src.get(x, y), "({x},{y}) is protected");
                }
            }
        }
        let (skin, line) = (src.get(45, 20)[0], src.get(45, 30)[0]);
        let healed = out.get(45, 30)[0];
        assert!(skin - healed < 0.3 * (skin - line), "{line} -> {healed}");
        let (none, rep) = go(0.0);
        assert_eq!(none, src, "strength 0 is exact");
        assert_eq!(rep.cpu_ops, 0);
    }

    /// `cargo test --release -p evita-effects wrinkle_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing"]
    fn wrinkle_cost() {
        let ctx = GpuContext::new().unwrap();
        let k = Kernels::new(&ctx);
        let g = Gpu {
            ctx: &ctx,
            kernels: &k,
        };
        for (w, h, scale) in [(2048u32, 1365u32, 0.34f32), (6000, 4000, 1.0)] {
            let img = pattern(w, h);
            for width in [16.0, 60.0, 100.0] {
                let op = EditOp::new(WRINKLES).with("width", width);
                let e = EditStack {
                    layers: vec![layer(1, dot(0.5, 0.3), &[op])],
                    ..Default::default()
                };
                let o = RenderOptions { scale, frame: None };
                let ms = |g: Option<Gpu<'_>>| {
                    let mut best = f64::MAX;
                    for _ in 0..3 {
                        let i = img.clone();
                        let t = std::time::Instant::now();
                        let r = render_with(&e, i, g, o, &NoAiMasks).unwrap().1;
                        assert_eq!(r.gpu_failure, None);
                        best = best.min(t.elapsed().as_secs_f64() * 1e3);
                    }
                    best
                };
                println!(
                    "wrinkles {w}x{h}, {width} px lines: GPU {:.0} ms, CPU {:.0} ms (upload and readback included)",
                    ms(Some(g)),
                    ms(None)
                );
            }
        }
    }
}
