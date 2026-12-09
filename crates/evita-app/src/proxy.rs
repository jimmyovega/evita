//! Preview proxy and thumbnails: area-averaged downscales of the decoded image.

use evita_core::{ImageF32, color::linear_to_srgb};

/// Downscale so the long edge is at most `max_long` (never upscales). Each
/// output pixel averages the input pixels it covers (exact box filter with
/// fractional edges), so fine texture averages out instead of aliasing.
pub fn downscale(img: &ImageF32, max_long: u32) -> ImageF32 {
    let (w, h) = (img.width(), img.height());
    let long = w.max(h);
    if long <= max_long {
        return img.clone();
    }
    let s = max_long as f64 / long as f64;
    let nw = ((w as f64 * s).round() as u32).max(1);
    let nh = ((h as f64 * s).round() as u32).max(1);
    let rows = resample_axis(img.pixels(), w as usize, h as usize, nw as usize, true);
    let out = resample_axis(&rows, nw as usize, h as usize, nh as usize, false);
    ImageF32::from_raw(nw, nh, out).expect("non-zero size")
}

/// Box-resample along x (`horizontal`) or y from `n_in` to `n_out` samples.
fn resample_axis(src: &[f32], w: usize, h: usize, n_out: usize, horizontal: bool) -> Vec<f32> {
    let n_in = if horizontal { w } else { h };
    let ratio = n_in as f64 / n_out as f64;
    // Taps: for each output sample, (input index, weight) pairs.
    let taps: Vec<Vec<(usize, f32)>> = (0..n_out)
        .map(|o| {
            let (a, b) = (o as f64 * ratio, (o + 1) as f64 * ratio);
            let mut t = Vec::new();
            let mut i = a.floor() as usize;
            while (i as f64) < b && i < n_in {
                let lo = a.max(i as f64);
                let hi = b.min(i as f64 + 1.0);
                t.push((i, ((hi - lo) / ratio) as f32));
                i += 1;
            }
            t
        })
        .collect();
    let (ow, oh) = if horizontal { (n_out, h) } else { (w, n_out) };
    let mut out = vec![0f32; ow * oh * 4];
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let rows_per = oh.div_ceil(workers).max(1);
    std::thread::scope(|sc| {
        for (ci, chunk) in out.chunks_mut(rows_per * ow * 4).enumerate() {
            let taps = &taps;
            sc.spawn(move || {
                for (ri, row) in chunk.chunks_mut(ow * 4).enumerate() {
                    let y = ci * rows_per + ri;
                    for (x, px) in row.chunks_mut(4).enumerate() {
                        let mut acc = [0f32; 4];
                        let tl = if horizontal { &taps[x] } else { &taps[y] };
                        for &(i, wt) in tl {
                            let si = if horizontal {
                                (y * w + i) * 4
                            } else {
                                (i * w + x) * 4
                            };
                            for c in 0..4 {
                                acc[c] += src[si + c] * wt;
                            }
                        }
                        px.copy_from_slice(&acc);
                    }
                }
            });
        }
    });
    out
}

/// sRGB-encoded thumbnail for egui.
pub fn thumbnail(img: &ImageF32, max_long: u32) -> egui::ColorImage {
    let t = downscale(img, max_long);
    let px: Vec<u8> = t
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| {
            let e = |v: f32| (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8;
            [e(p[0]), e(p[1]), e(p[2]), 255]
        })
        .collect();
    egui::ColorImage::from_rgba_unmultiplied([t.width() as usize, t.height() as usize], &px)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_images_are_not_upscaled() {
        let img = ImageF32::new(30, 20).unwrap();
        assert_eq!(downscale(&img, 100), img);
    }

    #[test]
    fn downscale_keeps_aspect_and_mean() {
        let (w, h) = (1001u32, 333u32);
        let data: Vec<f32> = (0..w * h * 4)
            .map(|i| ((u64::from(i) * 7919) % 1000) as f32 / 1000.0)
            .collect();
        let img = ImageF32::from_raw(w, h, data).unwrap();
        let d = downscale(&img, 250);
        assert_eq!((d.width(), d.height()), (250, 83));
        let mean = |i: &ImageF32| {
            i.pixels().iter().map(|&v| f64::from(v)).sum::<f64>() / i.pixels().len() as f64
        };
        assert!((mean(&img) - mean(&d)).abs() < 0.01);
    }

    #[test]
    fn flat_colour_stays_flat() {
        let img = ImageF32::from_raw(97, 61, [0.25f32, 0.5, 0.75, 1.0].repeat(97 * 61)).unwrap();
        let d = downscale(&img, 40);
        for p in d.pixels().as_chunks::<4>().0 {
            for (a, b) in p.iter().zip([0.25, 0.5, 0.75, 1.0]) {
                assert!((a - b).abs() < 1e-5, "{p:?}");
            }
        }
    }

    #[test]
    fn thumbnail_is_srgb_encoded() {
        let img =
            ImageF32::from_raw(2, 1, vec![0.214, 0.214, 0.214, 1.0, 1.0, 0.0, 0.0, 1.0]).unwrap();
        let t = thumbnail(&img, 64);
        assert_eq!(t.resolution(), [2, 1]);
        assert!((i32::from(t.pixels()[0].r()) - 128).abs() <= 1);
        assert_eq!(t.pixels()[1].r(), 255);
    }
}
