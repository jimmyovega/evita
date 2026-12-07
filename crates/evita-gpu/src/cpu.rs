//! CPU reference implementations of the GPU kernels. Golden tests compare GPU
//! output against these; they are also the fallback when no GPU is available.

use evita_core::ImageF32;

/// Multiply RGB by 2^`ev`; alpha unchanged.
pub fn exposure(img: &ImageF32, ev: f32) -> ImageF32 {
    let k = ev.exp2();
    let mut out = img.clone();
    for [r, g, b, _] in out.pixels_mut().as_chunks_mut::<4>().0 {
        *r *= k;
        *g *= k;
        *b *= k;
    }
    out
}

/// Box blur, all channels, clamp-to-edge.
pub fn box_blur(img: &ImageF32, radius: u32) -> ImageF32 {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let r = i64::from(radius);
    let n = ((2 * r + 1) * (2 * r + 1)) as f32;
    let src = img.pixels();
    let mut out = img.clone();
    let dst = out.pixels_mut();
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0f32; 4];
            for dy in -r..=r {
                let sy = (y + dy).clamp(0, h - 1);
                for dx in -r..=r {
                    let sx = (x + dx).clamp(0, w - 1);
                    let i = ((sy * w + sx) * 4) as usize;
                    for c in 0..4 {
                        acc[c] += src[i + c];
                    }
                }
            }
            let o = ((y * w + x) * 4) as usize;
            for c in 0..4 {
                dst[o + c] = acc[c] / n;
            }
        }
    }
    out
}
