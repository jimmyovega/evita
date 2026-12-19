// Evita compute kernels (M1). Images are linear-light RGBA f32, row-major.
// Each dispatch processes one tile: `src` holds the tile's input region (core plus
// halo, clamped to the image), `dst` receives only the core.

struct Params {
    in_w: u32,      // input region width (core + halo)
    in_h: u32,
    core_x: u32,    // core offset inside the input region
    core_y: u32,
    core_w: u32,
    core_h: u32,
    radius: u32,
    value: f32,
    value2: f32,
    flags: u32,     // bit 0: a mask is bound
    color: u32,     // overlay colour, sRGB rgba8 packed (r in the low byte)
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: Params;
// Extra inputs for the skin-smoothing passes and the display pass. Each entry
// point's pipeline layout only includes the bindings it uses.
@group(0) @binding(3) var<storage, read> mask: array<f32>;
@group(0) @binding(4) var<storage, read> gf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> gc: array<vec4<f32>>;
@group(0) @binding(6) var display: texture_storage_2d<rgba8unorm, write>;

// Multiply RGB by `value` (= 2^EV); alpha unchanged.
@compute @workgroup_size(8, 8)
fn exposure(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.core_w || id.y >= p.core_h) {
        return;
    }
    let s = src[(id.y + p.core_y) * p.in_w + id.x + p.core_x];
    dst[id.y * p.core_w + id.x] = vec4<f32>(s.rgb * p.value, s.a);
}

// Box blur of `radius`, all four channels, clamp-to-edge, as two 1D passes, so
// each pixel reads 2(2r+1) values instead of (2r+1)². The halo equals the radius
// except at image borders, where the input region is clamped, so clamping to the
// region here is the same as clamping to the image.
//
// Horizontal pass: blurs along x for every row of the input region, but only for
// the core's columns. Output is core_w × core_h (the host sets core_y = 0 and
// core_h = in_h).
@compute @workgroup_size(8, 8)
fn box_blur_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.core_w || id.y >= p.core_h) {
        return;
    }
    let r = i32(p.radius);
    let cx = i32(id.x + p.core_x);
    let max_x = i32(p.in_w) - 1;
    let row = (id.y + p.core_y) * p.in_w;
    var acc = vec4<f32>(0.0);
    for (var dx = -r; dx <= r; dx++) {
        acc += src[row + u32(clamp(cx + dx, 0, max_x))];
    }
    dst[id.y * p.core_w + id.x] = acc / f32(2 * r + 1);
}

// Vertical pass over the horizontal pass's output (in_w = core_w, so core_x = 0).
@compute @workgroup_size(8, 8)
fn box_blur_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.core_w || id.y >= p.core_h) {
        return;
    }
    let r = i32(p.radius);
    let cy = i32(id.y + p.core_y);
    let max_y = i32(p.in_h) - 1;
    let col = id.x + p.core_x;
    var acc = vec4<f32>(0.0);
    for (var dy = -r; dy <= r; dy++) {
        acc += src[u32(clamp(cy + dy, 0, max_y)) * p.in_w + col];
    }
    dst[id.y * p.core_w + id.x] = acc / f32(2 * r + 1);
}

// ---- skin smoothing (frequency separation, texture kept) -----------------
// These run over whole buffers (core == input region); tiling for export adds a
// halo on the host side. The mask, when bound, has one f32 per input pixel.

fn mask_at(i: u32) -> f32 {
    if ((p.flags & 1u) != 0u) {
        return clamp(mask[i], 0.0, 1.0);
    }
    return 1.0;
}

// Pack for normalised convolution: (rgb × w, w). Blurring this and dividing rgb
// by alpha averages only masked pixels, so hair or background outside the mask
// doesn't bleed into the skin.
@compute @workgroup_size(8, 8)
fn skin_pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.core_w || id.y >= p.core_h) {
        return;
    }
    let i = id.y * p.in_w + id.x;
    let w = mask_at(i);
    dst[i] = vec4<f32>(src[i].rgb * w, w);
}

// out = I - amount × w × (mid + (1 - texture) × fine), where
// mid = low_f - low_c (blemishes, unevenness) and fine = I - low_f (pores, grain).
// value = amount, value2 = texture.
@compute @workgroup_size(8, 8)
fn skin_combine(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.core_w || id.y >= p.core_h) {
        return;
    }
    let i = id.y * p.in_w + id.x;
    let s = src[i];
    let w = mask_at(i);
    let f = gf[i];
    let c = gc[i];
    let lf = f.rgb / max(f.a, 1e-4);
    let lc = c.rgb / max(c.a, 1e-4);
    let band = (lf - lc) + (1.0 - p.value2) * (s.rgb - lf);
    dst[i] = vec4<f32>(max(s.rgb - p.value * w * band, vec3<f32>(0.0)), s.a);
}

// ---- display -------------------------------------------------------------
// Linear light -> sRGB-encoded rgba8 texture for the canvas. Alpha forced to 1.
// With an overlay mask bound (flags bit 1), the mask is tinted on top in the
// overlay colour.

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8)
fn to_display(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.core_w || id.y >= p.core_h) {
        return;
    }
    let i = id.y * p.in_w + id.x;
    var c = srgb_encode(src[i].rgb);
    // Bit 1: tint the mask in `color` (value = overlay strength).
    if ((p.flags & 2u) != 0u) {
        let m = clamp(mask[i], 0.0, 1.0) * p.value;
        c = mix(c, unpack4x8unorm(p.color).rgb, m);
    }
    textureStore(display, vec2<i32>(id.xy), vec4<f32>(c, 1.0));
}

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// Tint a mask over a linear image the way `to_display` does (mixed in sRGB),
// writing linear again, so several masks can be stacked before the display
// pass (#138). Pixels outside the mask are copied unchanged.
@compute @workgroup_size(8, 8)
fn tint(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.core_w || id.y >= p.core_h) {
        return;
    }
    let i = id.y * p.in_w + id.x;
    let s = src[i];
    let m = clamp(mask[i], 0.0, 1.0) * p.value;
    if (m <= 0.0) {
        dst[i] = s;
        return;
    }
    let c = mix(srgb_encode(s.rgb), unpack4x8unorm(p.color).rgb, m);
    dst[i] = vec4<f32>(srgb_decode(c), s.a);
}

// ---- masked blend --------------------------------------------------------
// dst = mix(src, effect, mask): limits any effect to a brush mask. The effect's
// output is bound at `gf`.
@compute @workgroup_size(8, 8)
fn mask_blend(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.core_w || id.y >= p.core_h) {
        return;
    }
    let i = id.y * p.in_w + id.x;
    dst[i] = mix(src[i], gf[i], mask_at(i));
}
