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
}

@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: Params;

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
