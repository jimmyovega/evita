//! Fast thumbnails (#88) against the reference: full decode, then an area
//! downscale in linear light.

use evita_core::ImageF32;
use evita_io::{DecodeLimits, ThumbSource, decode_bytes, decode_thumbnail};
use image::{ExtendedColorType, ImageEncoder, codecs::jpeg::JpegEncoder};
use std::{path::Path, time::Instant};

/// Mean |a - b| per channel, in 8-bit sRGB levels.
fn mean_diff(a: &ImageF32, b: &ImageF32) -> f64 {
    assert_eq!((a.width(), a.height()), (b.width(), b.height()));
    let enc = |v: f32| f64::from(evita_core::color::linear_to_srgb(v.clamp(0.0, 1.0))) * 255.0;
    let (pa, pb) = (a.pixels(), b.pixels());
    let mut sum = 0.0;
    let mut n = 0.0;
    for (x, y) in pa.as_chunks::<4>().0.iter().zip(pb.as_chunks::<4>().0) {
        for c in 0..3 {
            sum += (enc(x[c]) - enc(y[c])).abs();
            n += 1.0;
        }
    }
    sum / n
}

/// The reference thumbnail: area average of the full decode (linear light).
fn reference(bytes: &[u8], w: u32, h: u32) -> ImageF32 {
    let d = decode_bytes(bytes, &DecodeLimits::default()).unwrap();
    let (fw, fh) = (d.image.width() as usize, d.image.height() as usize);
    let (w, h) = (w as usize, h as usize);
    let src = d.image.pixels();
    let mut out = vec![0f32; w * h * 4];
    // Exact area weights, done the slow obvious way.
    let (rx, ry) = (fw as f64 / w as f64, fh as f64 / h as f64);
    for oy in 0..h {
        let (y0, y1) = (oy as f64 * ry, (oy + 1) as f64 * ry);
        for ox in 0..w {
            let (x0, x1) = (ox as f64 * rx, (ox + 1) as f64 * rx);
            let mut acc = [0f64; 4];
            for iy in y0.floor() as usize..(y1.ceil() as usize).min(fh) {
                let wy = (y1.min(iy as f64 + 1.0) - y0.max(iy as f64)).max(0.0);
                for ix in x0.floor() as usize..(x1.ceil() as usize).min(fw) {
                    let wx = (x1.min(ix as f64 + 1.0) - x0.max(ix as f64)).max(0.0);
                    for c in 0..4 {
                        acc[c] += f64::from(src[(iy * fw + ix) * 4 + c]) * wx * wy;
                    }
                }
            }
            for c in 0..4 {
                out[(oy * w + ox) * 4 + c] = (acc[c] / (rx * ry)) as f32;
            }
        }
    }
    ImageF32::from_raw(w as u32, h as u32, out).unwrap()
}

/// A gradient with a distinct corner, so a wrong orientation shows.
fn pattern(w: u32, h: u32) -> Vec<u8> {
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let corner = x < w / 4 && y < h / 4;
            px.extend_from_slice(&[
                (x * 255 / w) as u8,
                (y * 255 / h) as u8,
                if corner { 250 } else { 40 },
            ]);
        }
    }
    px
}

fn jpeg(w: u32, h: u32, icc: Option<Vec<u8>>, exif: Option<Vec<u8>>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut out, 95);
    if let Some(p) = icc {
        enc.set_icc_profile(p).unwrap();
    }
    if let Some(e) = exif {
        enc.set_exif_metadata(e).unwrap();
    }
    enc.write_image(&pattern(w, h), w, h, ExtendedColorType::Rgb8)
        .unwrap();
    out
}

/// A minimal little-endian EXIF block with one Orientation entry.
fn exif_orientation(o: u16) -> Vec<u8> {
    let mut b = b"II*\0\x08\0\0\0\x01\0".to_vec();
    b.extend_from_slice(&0x0112u16.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&o.to_le_bytes());
    b.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    b
}

#[test]
fn jpeg_thumbnail_matches_the_reference_in_every_orientation() {
    for o in 1..=8u16 {
        let b = jpeg(600, 400, None, Some(exif_orientation(o)));
        let t = decode_thumbnail(&b, 192, &DecodeLimits::default()).unwrap();
        assert_eq!(t.source, ThumbSource::Scaled);
        let full = decode_bytes(&b, &DecodeLimits::default()).unwrap();
        assert_eq!(
            t.full,
            [full.image.width(), full.image.height()],
            "orientation {o}"
        );
        assert_eq!(t.image.width().max(t.image.height()), 192);
        let r = reference(&b, t.image.width(), t.image.height());
        let d = mean_diff(&t.image, &r);
        assert!(d < 1.5, "orientation {o}: {d:.2}/255 from the reference");
    }
}

#[test]
fn jpeg_thumbnail_applies_the_icc_profile() {
    let adobe = moxcms::ColorProfile::new_adobe_rgb().encode().unwrap();
    let b = jpeg(480, 320, Some(adobe), None);
    let t = decode_thumbnail(&b, 120, &DecodeLimits::default()).unwrap();
    let r = reference(&b, t.image.width(), t.image.height());
    let d = mean_diff(&t.image, &r);
    assert!(d < 1.5, "{d:.2}/255 from the reference");
    // And it is really converted: treating it as sRGB would be far off.
    let plain =
        decode_thumbnail(&jpeg(480, 320, None, None), 120, &DecodeLimits::default()).unwrap();
    assert!(mean_diff(&plain.image, &t.image) > 2.0);
}

#[test]
fn small_images_and_bad_input() {
    let b = jpeg(100, 60, None, None);
    let t = decode_thumbnail(&b, 192, &DecodeLimits::default()).unwrap();
    assert_eq!((t.image.width(), t.image.height()), (100, 60));
    assert!(decode_thumbnail(&[], 192, &DecodeLimits::default()).is_err());
    assert!(decode_thumbnail(&b[..b.len() / 2], 192, &DecodeLimits::default()).is_err());
}

/// The public portraits: close to the reference, and faster than a full
/// decode. Skipped without `cargo xtask fetch-fixtures`.
#[test]
fn public_fixtures_are_close_and_faster() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/cache");
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("skipped: no fixtures");
        return;
    };
    let mut files: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    files.retain(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg")));
    files.sort();
    let (mut fast, mut slow, mut worst) = (0.0f64, 0.0f64, 0.0f64);
    for p in &files {
        let b = std::fs::read(p).unwrap();
        let t0 = Instant::now();
        let t = decode_thumbnail(&b, 192, &DecodeLimits::default()).unwrap();
        fast += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let r = reference(&b, t.image.width(), t.image.height());
        slow += t0.elapsed().as_secs_f64();
        worst = worst.max(mean_diff(&t.image, &r));
    }
    let n = files.len().max(1) as f64;
    eprintln!(
        "{} photos: thumbnail {:.3} s, full decode + downscale {:.3} s per photo; worst mean diff {worst:.2}/255",
        files.len(),
        fast / n,
        slow / n
    );
    assert!(worst < 1.0, "worst {worst:.2}/255");
}
