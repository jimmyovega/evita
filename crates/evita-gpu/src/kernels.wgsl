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

// ---- line lightening (wrinkles) -------------------------------------------
// One pass, for lines up to about `radius` px wide. `gf` is the image with its
// finest detail blurred away, `gc` the same blurred enough that the points
// compared below overlap, `photo` the image before the first pass. For each of
// eight directions, a pixel is on a dark line along it when the skin `radius`
// px to both sides is lighter, here and at two points either way along the
// line. A spot or a pore is dark at one of the five points only, an edge or a
// slope on one side only, so neither counts. Each point counts from LINE_FROM
// of the skin tone on, in full from LINE_FULL on, and most of them must count.
// The line then fades towards the colour of the skin beside it. What is much
// darker than that in the photo (hair, lashes, nostrils) is no line: it fades
// out between DEEP_FROM and DEEP_FULL.
// value = amount.
// The constants and the rounding match cpu.rs.
@group(0) @binding(7) var<storage, read> photo: array<vec4<f32>>;
const LINE_FROM: f32 = 0.015;
const LINE_FULL: f32 = 0.06;
const POINTS_FROM: f32 = 0.5;
const POINTS_FULL: f32 = 0.9;
const DEEP_FROM: f32 = 0.6;
const DEEP_FULL: f32 = 0.85;
const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
const DIRECTIONS: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.92388, 0.38268),
    vec2<f32>(0.70711, 0.70711),
    vec2<f32>(0.38268, 0.92388),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(-0.38268, 0.92388),
    vec2<f32>(-0.70711, 0.70711),
    vec2<f32>(-0.92388, 0.38268),
);

fn soft_at(q: vec2<i32>) -> vec3<f32> {
    let c = clamp(q, vec2<i32>(0), vec2<i32>(i32(p.in_w) - 1, i32(p.in_h) - 1));
    return gc[u32(c.y) * p.in_w + u32(c.x)].rgb;
}

@compute @workgroup_size(8, 8)
fn lighten_lines(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.core_w || id.y >= p.core_h) {
        return;
    }
    let i = id.y * p.in_w + id.x;
    let at = vec2<i32>(id.xy);
    let r = f32(p.radius);
    let s = src[i];
    let here = dot(gc[i].rgb, LUMA);
    var directions = DIRECTIONS;
    // The skin beside the line, over the directions it could run in, weighted
    // by how clearly it does.
    var skin = vec3<f32>(0.0);
    var tone = 0.0;
    var weight = 0.0;
    var found = 0.0;
    for (var d = 0u; d < 8u; d++) {
        let dir = directions[d];
        let side = vec2<i32>(floor(vec2<f32>(-dir.y, dir.x) * r + 0.5));
        var line = 0.0;
        for (var k = -2; k <= 2; k++) {
            // Too few of the points left to reach POINTS_FROM.
            if (line + f32(3 - k) <= 5.0 * POINTS_FROM) {
                break;
            }
            let q = at + vec2<i32>(floor(dir * (f32(k) * 0.6 * r) + 0.5));
            let base = min(dot(soft_at(q + side), LUMA), dot(soft_at(q - side), LUMA));
            let rel = (base - dot(soft_at(q), LUMA)) / max(base, 1e-4);
            line += clamp((rel - LINE_FROM) / (LINE_FULL - LINE_FROM), 0.0, 1.0);
        }
        let g = smoothstep(POINTS_FROM, POINTS_FULL, line / 5.0);
        if (g == 0.0) {
            continue;
        }
        let a = soft_at(at + side);
        let b = soft_at(at - side);
        let base = min(dot(a, LUMA), dot(b, LUMA));
        let k = g * max(base - here, 0.0) / max(base, 1e-4);
        skin += k * (a + b);
        tone += k * base;
        weight += k;
        found = max(found, g);
    }
    var lift = vec3<f32>(0.0);
    if (weight > 0.0) {
        let base = tone / weight;
        let f = gf[i].rgb;
        if (dot(f, LUMA) < base) {
            let deep = (base - dot(photo[i].rgb, LUMA)) / max(base, 1e-4);
            let t = p.value * found * (1.0 - smoothstep(DEEP_FROM, DEEP_FULL, deep));
            let target_rgb = skin * (base / max(dot(skin, LUMA), 1e-6));
            lift = t * max(target_rgb - f, vec3<f32>(0.0));
        }
    }
    dst[i] = vec4<f32>(s.rgb + lift, s.a);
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
