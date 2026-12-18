//! Fast thumbnails (#88): small, upright, colour-managed, without building
//! the full-size linear image.
//!
//! - JPEG: decoded to 8 bits and box-downscaled straight away; orientation and
//!   the ICC conversion run on the small image only.
//! - Camera RAW: the embedded preview JPEG (the camera's own rendering), so it
//!   can look a little different from the developed photo.
//! - Anything else, or a RAW without a usable preview: the full decode.

use crate::{
    DecodeError, DecodeLimits, Format, check_jpeg, check_size, decode_bytes, decode_jpeg_strict,
    malformed, probe, reader, to_linear, to_srgb16,
};
use evita_core::{
    ImageF32,
    color::{linear_to_srgb, srgb_to_linear},
};
use image::{DynamicImage, ImageDecoder, metadata::Orientation};

/// Where a thumbnail's pixels came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThumbSource {
    /// The image itself, downscaled while decoding.
    Scaled,
    /// A RAW file's embedded preview.
    RawPreview,
    /// A full decode (no faster path for this file).
    Full,
}

/// A thumbnail and the size of the upright full image.
#[derive(Debug, Clone)]
pub struct Thumbnail {
    /// Linear-light RGBA, upright, long edge at most the requested size.
    pub image: ImageF32,
    /// The full image's upright size (for RAW: the sensor's, roughly).
    pub full: [u32; 2],
    pub source: ThumbSource,
}

/// A thumbnail whose long edge is at most `max_long`.
pub fn decode_thumbnail(
    bytes: &[u8],
    max_long: u32,
    limits: &DecodeLimits,
) -> Result<Thumbnail, DecodeError> {
    if bytes.is_empty() {
        return Err(DecodeError::EmptyFile);
    }
    let p = probe(bytes)?;
    check_size(p.width, p.height, limits)?;
    match p.format {
        Format::Jpeg => jpeg(bytes, max_long, limits),
        Format::Raw => match crate::raw::preview(bytes) {
            Ok(Some((img, orientation))) => {
                let full = upright([p.width, p.height], orientation);
                small(img, orientation, max_long, None).map(|image| Thumbnail {
                    image,
                    full,
                    source: ThumbSource::RawPreview,
                })
            }
            _ => full(bytes, max_long, limits),
        },
        _ => full(bytes, max_long, limits),
    }
}

fn jpeg(bytes: &[u8], max_long: u32, limits: &DecodeLimits) -> Result<Thumbnail, DecodeError> {
    check_jpeg(bytes)?;
    let mut dec = reader(bytes, Format::Jpeg, limits)
        .into_decoder()
        .map_err(|e| malformed(Format::Jpeg, e))?;
    let icc = dec.icc_profile().ok().flatten();
    let orientation = dec.orientation().unwrap_or(Orientation::NoTransforms);
    let dims = dec.dimensions();
    let img = decode_jpeg_strict(bytes, dims, dec.color_type(), limits)?;
    let image = small(img, orientation, max_long, icc.as_deref())?;
    Ok(Thumbnail {
        image,
        full: upright([dims.0, dims.1], orientation),
        source: ThumbSource::Scaled,
    })
}

fn full(bytes: &[u8], max_long: u32, limits: &DecodeLimits) -> Result<Thumbnail, DecodeError> {
    let d = decode_bytes(bytes, limits)?;
    let (w, h) = (d.image.width(), d.image.height());
    let (nw, nh) = target(w, h, max_long);
    let px = resample(d.image.pixels(), w as usize, h as usize, 4, nw, nh, |v| v);
    let image = ImageF32::from_raw(nw as u32, nh as u32, px).map_err(|_| DecodeError::Empty)?;
    Ok(Thumbnail {
        image,
        full: [w, h],
        source: ThumbSource::Full,
    })
}

/// Downscale 8-bit pixels (source encoding), orient, then convert the small
/// image to linear sRGB with the profile.
fn small(
    img: DynamicImage,
    orientation: Orientation,
    max_long: u32,
    icc: Option<&[u8]>,
) -> Result<ImageF32, DecodeError> {
    let (w, h) = (img.width(), img.height());
    let (nw, nh) = target(w, h, max_long);
    let grey = matches!(img, DynamicImage::ImageLuma8(_));
    let mut small = if grey {
        let px = img.into_luma8().into_raw();
        let out = resample_u8(&px, w as usize, h as usize, 1, nw, nh);
        image::ImageBuffer::from_raw(nw as u32, nh as u32, out).map(DynamicImage::ImageLuma16)
    } else {
        let px = img.into_rgb8().into_raw();
        let out = resample_u8(&px, w as usize, h as usize, 3, nw, nh);
        image::ImageBuffer::from_raw(nw as u32, nh as u32, out).map(DynamicImage::ImageRgb16)
    }
    .ok_or(DecodeError::Empty)?;
    small.apply_orientation(orientation);
    let (sw, sh) = (small.width(), small.height());
    let (rgba16, _) = to_srgb16(small, icc);
    to_linear(sw, sh, &rgba16)
}

/// Area-average 8-bit samples in linear light (as the sRGB curve decodes
/// them) and re-encode to 16 bits. Averaging the encoded values instead
/// darkens fine contrast (hair against a bright backdrop: 4/255 off).
fn resample_u8(src: &[u8], w: usize, h: usize, ch: usize, nw: usize, nh: usize) -> Vec<u16> {
    let lut: [f32; 256] = std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0));
    resample(src, w, h, ch, nw, nh, |v| lut[usize::from(v)])
        .into_iter()
        .map(|v| (linear_to_srgb(v.clamp(0.0, 1.0)) * 65535.0).round() as u16)
        .collect()
}

fn upright([w, h]: [u32; 2], o: Orientation) -> [u32; 2] {
    use Orientation::*;
    match o {
        Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH => [h, w],
        _ => [w, h],
    }
}

fn target(w: u32, h: u32, max_long: u32) -> (usize, usize) {
    let long = w.max(h);
    if long <= max_long {
        return (w as usize, h as usize);
    }
    let s = f64::from(max_long) / f64::from(long);
    let nw = ((f64::from(w) * s).round() as usize).max(1);
    let nh = ((f64::from(h) * s).round() as usize).max(1);
    (nw, nh)
}

/// Separable box resample (exact area weights) of `ch`-channel interleaved
/// samples; the horizontal pass reads the source directly, so no full-size
/// float copy is made.
fn resample<T: Copy>(
    src: &[T],
    w: usize,
    h: usize,
    ch: usize,
    nw: usize,
    nh: usize,
    f: impl Fn(T) -> f32,
) -> Vec<f32> {
    let tx = taps(w, nw);
    let mut rows = vec![0f32; nw * h * ch];
    for y in 0..h {
        let s = &src[y * w * ch..(y + 1) * w * ch];
        let d = &mut rows[y * nw * ch..(y + 1) * nw * ch];
        for (o, t) in tx.iter().enumerate() {
            for &(i, wt) in t {
                for c in 0..ch {
                    d[o * ch + c] += f(s[i * ch + c]) * wt;
                }
            }
        }
    }
    let ty = taps(h, nh);
    let mut out = vec![0f32; nw * nh * ch];
    for (o, t) in ty.iter().enumerate() {
        let d = &mut out[o * nw * ch..(o + 1) * nw * ch];
        for &(i, wt) in t {
            let s = &rows[i * nw * ch..(i + 1) * nw * ch];
            for (a, &b) in d.iter_mut().zip(s) {
                *a += b * wt;
            }
        }
    }
    out
}

/// For each output sample, the input samples it covers and their weights.
fn taps(n_in: usize, n_out: usize) -> Vec<Vec<(usize, f32)>> {
    let ratio = n_in as f64 / n_out as f64;
    (0..n_out)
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
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_resample_keeps_flat_values_and_sizes() {
        let src = vec![200u8; 30 * 20 * 3];
        let out = resample_u8(&src, 30, 20, 3, 7, 5);
        assert_eq!(out.len(), 7 * 5 * 3);
        assert!(out.iter().all(|&v| v.abs_diff(200 * 257) <= 8), "{out:?}");
        assert_eq!(target(6000, 4000, 192), (192, 128));
        assert_eq!(target(100, 50, 192), (100, 50));
        assert_eq!(upright([6000, 4000], Orientation::Rotate90), [4000, 6000]);
    }
}
