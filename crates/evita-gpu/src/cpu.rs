//! CPU implementations of the GPU kernels. Golden tests compare GPU output against
//! these, and they are the renderer when no hardware GPU is available, so they are
//! written to be fast as well as simple.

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
///
/// Separable running sums: a horizontal pass and then a vertical pass, each O(1)
/// per pixel whatever the radius, and split across threads by rows. The result
/// equals [`box_blur_reference`] up to float rounding (sums are kept in f64).
pub fn box_blur(img: &ImageF32, radius: u32) -> ImageF32 {
    if radius == 0 {
        return img.clone();
    }
    let (w, h) = (img.width() as usize, img.height() as usize);
    let r = radius as usize;
    let stride = w * 4;
    let n = (2 * r + 1) as f64;
    let rows_per_worker = h.div_ceil(workers(h));

    // Horizontal pass: each row blurred along x.
    let src = img.pixels();
    let mut tmp = vec![0f32; stride * h];
    std::thread::scope(|s| {
        for (chunk_i, chunk) in tmp.chunks_mut(rows_per_worker * stride).enumerate() {
            s.spawn(move || {
                for (i, out) in chunk.chunks_mut(stride).enumerate() {
                    let y = chunk_i * rows_per_worker + i;
                    blur_row(&src[y * stride..(y + 1) * stride], out, r, n);
                }
            });
        }
    });

    // Vertical pass: a running sum of whole rows, so memory is read row by row.
    let mut out = img.clone();
    let tmp = &tmp;
    let row = |y: isize| {
        let y = y.clamp(0, h as isize - 1) as usize;
        &tmp[y * stride..(y + 1) * stride]
    };
    std::thread::scope(|s| {
        for (chunk_i, chunk) in out
            .pixels_mut()
            .chunks_mut(rows_per_worker * stride)
            .enumerate()
        {
            s.spawn(move || {
                let y0 = (chunk_i * rows_per_worker) as isize;
                let ri = r as isize;
                let mut acc = vec![0f64; stride];
                for dy in -ri..=ri {
                    add_into(&mut acc, row(y0 + dy));
                }
                for (i, dst) in chunk.chunks_mut(stride).enumerate() {
                    let y = y0 + i as isize;
                    for (d, a) in dst.iter_mut().zip(&acc) {
                        *d = (a / n) as f32;
                    }
                    add_into(&mut acc, row(y + ri + 1));
                    sub_from(&mut acc, row(y - ri));
                }
            });
        }
    });
    out
}

/// One row (RGBA interleaved), clamp-to-edge, running sum along x.
fn blur_row(row: &[f32], out: &mut [f32], r: usize, n: f64) {
    let w = (row.len() / 4) as isize;
    let ri = r as isize;
    let px = |x: isize| {
        let i = x.clamp(0, w - 1) as usize * 4;
        &row[i..i + 4]
    };
    let mut acc = [0f64; 4];
    for dx in -ri..=ri {
        add_into(&mut acc, px(dx));
    }
    for (x, dst) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        for (d, a) in dst.iter_mut().zip(&acc) {
            *d = (a / n) as f32;
        }
        let x = x as isize;
        add_into(&mut acc, px(x + ri + 1));
        sub_from(&mut acc, px(x - ri));
    }
}

fn add_into(acc: &mut [f64], v: &[f32]) {
    for (a, x) in acc.iter_mut().zip(v) {
        *a += f64::from(*x);
    }
}

fn sub_from(acc: &mut [f64], v: &[f32]) {
    for (a, x) in acc.iter_mut().zip(v) {
        *a -= f64::from(*x);
    }
}

fn workers(rows: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, rows.max(1))
}

/// The direct O(rÂ²) box blur: every output pixel averages its (2r+1)Â² window.
/// Too slow for real images; kept as the test oracle for [`box_blur`] and the
/// GPU kernels.
pub fn box_blur_reference(img: &ImageF32, radius: u32) -> ImageF32 {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let r = i64::from(radius);
    let n = ((2 * r + 1) * (2 * r + 1)) as f64;
    let src = img.pixels();
    let mut out = img.clone();
    let dst = out.pixels_mut();
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0f64; 4];
            for dy in -r..=r {
                let sy = (y + dy).clamp(0, h - 1);
                for dx in -r..=r {
                    let sx = (x + dx).clamp(0, w - 1);
                    let i = ((sy * w + sx) * 4) as usize;
                    for (a, v) in acc.iter_mut().zip(&src[i..i + 4]) {
                        *a += f64::from(*v);
                    }
                }
            }
            let o = ((y * w + x) * 4) as usize;
            for (d, a) in dst[o..o + 4].iter_mut().zip(acc) {
                *d = (a / n) as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: u32, h: u32) -> ImageF32 {
        let mut s = 0x1234_5678u32;
        let data = (0..w * h * 4)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 24) as f32
            })
            .collect();
        ImageF32::from_raw(w, h, data).unwrap()
    }

    fn max_diff(a: &ImageF32, b: &ImageF32) -> f32 {
        a.pixels()
            .iter()
            .zip(b.pixels())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn running_sum_blur_matches_the_direct_window() {
        // Radii larger than the image exercise clamping on both sides at once.
        for (w, h) in [(1, 1), (1, 7), (9, 1), (23, 17), (64, 5)] {
            let img = pattern(w, h);
            for r in [0, 1, 2, 5, 40] {
                let d = max_diff(&box_blur(&img, r), &box_blur_reference(&img, r));
                assert!(d <= 1e-5, "{w}x{h} r {r}: {d}");
            }
        }
    }

    #[test]
    fn blur_cost_does_not_grow_with_radius() {
        // #59: r=64 on 24 MP took over 10 minutes with the direct window. A 1 MP
        // image at r=64 must now take about as long as at r=1.
        let img = pattern(1000, 1000);
        let time = |r| {
            let t = std::time::Instant::now();
            std::hint::black_box(box_blur(&img, r));
            t.elapsed()
        };
        let (small, large) = (time(1), time(64));
        assert!(
            large < small * 4 + std::time::Duration::from_millis(250),
            "r=1 {small:?}, r=64 {large:?}"
        );
    }
}
