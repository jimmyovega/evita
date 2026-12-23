//! Image decoding into Evita's linear-light buffers, and export back to sRGB files
//! (`encode`).
//!
//! Supported now: JPEG, PNG, TIFF and WebP, via pure-Rust decoders (`image` with
//! zune-jpeg, png, tiff and image-webp; animated WebP gives its first frame). Embedded ICC profiles are applied with the pure-Rust `moxcms`
//! colour engine. Camera RAW (incl. DNG) is developed by `rawler` (see `raw`).
//!
//! Working space: linear light with sRGB (Rec. 709) primaries. Colours from wider
//! profiles (Adobe RGB, Display P3, ProPhoto) that fall outside sRGB are clipped on
//! import for now; a wide-gamut working space is a later decision.
//!
//! Security (docs/security.md, T1/T8): every file's header is read first, and its
//! declared size is checked against [`DecodeLimits`] **before** any pixel memory is
//! allocated. The decoders also get their own allocation cap. Malformed input
//! returns an error, never a panic (fuzzed; see `fuzz/`).

use evita_core::{ImageF32, color::srgb_to_linear};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use std::{fmt, fs, io::Cursor, path::Path, sync::OnceLock};
use thiserror::Error;

pub mod encode;
pub mod exif;
mod look;
mod raw;
pub mod thumb;

pub use encode::{
    EncodeError, EncodeOptions, EncodeReport, ExifPolicy, OutFormat, encode, encode_file,
};
pub use thumb::{ThumbSource, Thumbnail, decode_thumbnail};

/// Size limits applied before decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLimits {
    /// Largest accepted width or height, in pixels.
    pub max_dimension: u32,
    /// Largest accepted width × height.
    pub max_pixels: u64,
    /// Cap on memory the decoder itself may allocate, in bytes.
    pub max_decoder_alloc: u64,
}

impl DecodeLimits {
    /// Bytes per pixel of the decoded output (RGBA f32).
    pub const OUTPUT_BYTES_PER_PIXEL: u64 = 16;

    /// Memory the decoded [`ImageF32`] would need for `pixels`.
    pub fn output_bytes(pixels: u64) -> u64 {
        pixels.saturating_mul(Self::OUTPUT_BYTES_PER_PIXEL)
    }
}

impl Default for DecodeLimits {
    /// Sized for 50 MP RAW-class photos with headroom on both target machines:
    /// 100 MP → 1.6 GB as RGBA f32.
    fn default() -> Self {
        Self {
            max_dimension: 65_535,
            max_pixels: 100_000_000,
            max_decoder_alloc: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// Container formats Evita can decode today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Jpeg,
    Png,
    Tiff,
    WebP,
    /// Camera RAW or DNG, developed by rawler.
    Raw,
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Format::Jpeg => "JPEG",
            Format::Png => "PNG",
            Format::Tiff => "TIFF",
            Format::WebP => "WebP",
            Format::Raw => "camera RAW",
        })
    }
}

#[derive(Debug, Error)]
pub enum DecodeError {
    #[error(
        "not a supported image format (JPEG, PNG, TIFF, WebP or camera RAW; HEIC isn't supported yet)"
    )]
    Unsupported,
    #[error(
        "image is too large: {width}x{height} ({pixels} px); the limit is \
         {max_dimension} px per side and {max_pixels} px in total"
    )]
    TooLarge {
        width: u32,
        height: u32,
        pixels: u64,
        max_dimension: u32,
        max_pixels: u64,
    },
    #[error("image has zero width or height")]
    Empty,
    #[error("the file is empty (0 bytes)")]
    EmptyFile,
    #[error("{0}")]
    UnsupportedVariant(&'static str),
    #[error("malformed {format} file: {reason}")]
    Malformed { format: Format, reason: String },
    #[error("reading {path}")]
    Io {
        path: String,
        source: std::io::Error,
    },
}

/// Header facts, read without decoding pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Probe {
    pub format: Format,
    pub width: u32,
    pub height: u32,
}

/// A decoded image plus the metadata Evita preserves on export.
#[derive(Debug, Clone)]
pub struct Decoded {
    /// Linear-light RGBA, already rotated upright per EXIF orientation.
    pub image: ImageF32,
    pub format: Format,
    /// Embedded ICC profile bytes, kept for export.
    pub icc: Option<Vec<u8>>,
    /// What was done with the embedded profile.
    pub color: ColorHandling,
    /// Raw EXIF block, kept for export.
    pub exif: Option<Vec<u8>>,
    /// EXIF orientation that was applied (1 = none).
    pub orientation: u8,
}

fn format_of(bytes: &[u8]) -> Result<Format, DecodeError> {
    match image::guess_format(bytes) {
        Ok(ImageFormat::Jpeg) => Ok(Format::Jpeg),
        Ok(ImageFormat::Png) => Ok(Format::Png),
        Ok(ImageFormat::WebP) => Ok(Format::WebP),
        // Most RAW formats (NEF, CR2, ARW, DNG, PEF) are TIFF containers.
        Ok(ImageFormat::Tiff) if raw::is_raw(bytes) => Ok(Format::Raw),
        Ok(ImageFormat::Tiff) => Ok(Format::Tiff),
        // Others (CR3, RAF, ORF, RW2) have their own signatures.
        _ if raw::is_raw(bytes) => Ok(Format::Raw),
        _ => Err(DecodeError::Unsupported),
    }
}

fn image_format(f: Format) -> ImageFormat {
    match f {
        Format::Jpeg => ImageFormat::Jpeg,
        Format::Png => ImageFormat::Png,
        Format::WebP => ImageFormat::WebP,
        // RAW never reaches the `image` decoders; TIFF is the closest container.
        Format::Tiff | Format::Raw => ImageFormat::Tiff,
    }
}

fn malformed(format: Format, e: impl fmt::Display) -> DecodeError {
    DecodeError::Malformed {
        format,
        reason: e.to_string(),
    }
}

fn decoder_limits(l: &DecodeLimits) -> Limits {
    let mut lim = Limits::default();
    lim.max_image_width = Some(l.max_dimension);
    lim.max_image_height = Some(l.max_dimension);
    lim.max_alloc = Some(l.max_decoder_alloc);
    lim
}

fn reader<'a>(
    bytes: &'a [u8],
    format: Format,
    limits: &DecodeLimits,
) -> ImageReader<Cursor<&'a [u8]>> {
    let mut r = ImageReader::with_format(Cursor::new(bytes), image_format(format));
    r.limits(decoder_limits(limits));
    r
}

/// Check declared dimensions against the limits.
pub fn check_size(width: u32, height: u32, limits: &DecodeLimits) -> Result<(), DecodeError> {
    if width == 0 || height == 0 {
        return Err(DecodeError::Empty);
    }
    let pixels = u64::from(width) * u64::from(height);
    if width > limits.max_dimension || height > limits.max_dimension || pixels > limits.max_pixels {
        return Err(DecodeError::TooLarge {
            width,
            height,
            pixels,
            max_dimension: limits.max_dimension,
            max_pixels: limits.max_pixels,
        });
    }
    Ok(())
}

/// Read the format and declared size from the header only.
pub fn probe(bytes: &[u8]) -> Result<Probe, DecodeError> {
    let format = format_of(bytes)?;
    if format == Format::Raw {
        let (width, height) = raw::dimensions(bytes)?;
        return Ok(Probe {
            format,
            width,
            height,
        });
    }
    // Header-only read; the dimension limits are lifted here so a huge declared
    // size is reported as TooLarge by `check_size`, not as a decoder error.
    let mut r = ImageReader::with_format(Cursor::new(bytes), image_format(format));
    r.no_limits();
    let (width, height) = r.into_dimensions().map_err(|e| malformed(format, e))?;
    Ok(Probe {
        format,
        width,
        height,
    })
}

/// Decode an in-memory image, enforcing `limits` before any pixel allocation.
pub fn decode_bytes(bytes: &[u8], limits: &DecodeLimits) -> Result<Decoded, DecodeError> {
    if bytes.is_empty() {
        return Err(DecodeError::EmptyFile);
    }
    let Probe {
        format,
        width,
        height,
    } = probe(bytes)?;
    check_size(width, height, limits)?;
    if format == Format::Raw {
        return raw::decode(bytes, limits);
    }
    if format == Format::Jpeg {
        check_jpeg(bytes)?;
    }

    let mut dec = reader(bytes, format, limits)
        .into_decoder()
        .map_err(|e| malformed(format, e))?;
    let icc = dec.icc_profile().ok().flatten();
    let exif = dec.exif_metadata().ok().flatten();
    let orientation = dec
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = if format == Format::Jpeg {
        decode_jpeg_strict(bytes, dec.dimensions(), dec.color_type(), limits)?
    } else {
        DynamicImage::from_decoder(dec).map_err(|e| malformed(format, e))?
    };
    img.apply_orientation(orientation);
    let (w, h) = (img.width(), img.height());
    let (rgba16, color) = to_srgb16(img, icc.as_deref());
    let image = to_linear(w, h, &rgba16)?;

    Ok(Decoded {
        image,
        color,
        format,
        icc,
        exif,
        orientation: orientation_code(orientation),
    })
}

/// JPEG checks the decoder doesn't make (#57, #62).
///
/// - Truncation: the JPEG decoder fills missing scan data with grey instead of
///   failing, so a half-downloaded file would export "successfully". Every
///   complete JPEG has an end-of-image marker (FF D9) after its first scan; inside
///   entropy-coded data FF is always stuffed (FF 00) or a restart marker, so an
///   FF D9 there is the real end. Data after it (e.g. MPF previews) is fine.
/// - CMYK / YCCK (4 components) is refused: converting it correctly needs the
///   embedded print profile, and a naive conversion shifts colours.
fn check_jpeg(bytes: &[u8]) -> Result<(), DecodeError> {
    let truncated = || {
        malformed(
            Format::Jpeg,
            "the file is truncated (no end-of-image marker)",
        )
    };
    // Walk the marker segments from SOI to the first scan (SOS).
    let mut i = 2;
    let sos = loop {
        // Markers may be preceded by any number of FF fill bytes.
        while bytes.get(i) == Some(&0xFF) && bytes.get(i + 1) == Some(&0xFF) {
            i += 1;
        }
        let (Some(&0xFF), Some(&m)) = (bytes.get(i), bytes.get(i + 1)) else {
            return Err(truncated());
        };
        match m {
            0xDA => break i,
            // Standalone markers have no length field.
            0x01 | 0xD0..=0xD7 => i += 2,
            _ => {
                let (Some(&hi), Some(&lo)) = (bytes.get(i + 2), bytes.get(i + 3)) else {
                    return Err(truncated());
                };
                let len = usize::from(u16::from_be_bytes([hi, lo]));
                // SOF0..SOF15 except DHT (C4), JPG (C8) and DAC (CC): byte 9 is
                // the component count.
                let is_sof = matches!(m, 0xC0..=0xCF) && !matches!(m, 0xC4 | 0xC8 | 0xCC);
                if is_sof && bytes.get(i + 9) == Some(&4) {
                    return Err(DecodeError::UnsupportedVariant(
                        "CMYK JPEG isn't supported; save it as RGB first",
                    ));
                }
                i += 2 + len;
            }
        }
    };
    if bytes[sos..].windows(2).any(|w| w == [0xFF, 0xD9]) {
        Ok(())
    } else {
        Err(truncated())
    }
}

/// Decode JPEG pixels with zune-jpeg in strict mode (#72).
///
/// `image` runs zune-jpeg leniently: corrupt entropy-coded data (a stray marker,
/// a bad Huffman code) ends the scan early and the rest of the picture is filled
/// with grey, with no error. A photo that's half grey must never export
/// "successfully", so the pixels are decoded here with strict mode on. `image`'s
/// decoder is still used for the header, ICC, EXIF and orientation.
fn decode_jpeg_strict(
    bytes: &[u8],
    (w, h): (u32, u32),
    color: image::ColorType,
    limits: &DecodeLimits,
) -> Result<DynamicImage, DecodeError> {
    use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    let out = match color {
        image::ColorType::L8 => ColorSpace::Luma,
        _ => ColorSpace::RGB,
    };
    let max = limits.max_dimension as usize;
    let opts = DecoderOptions::default()
        .set_strict_mode(true)
        .set_max_width(max)
        .set_max_height(max)
        .jpeg_set_out_colorspace(out);
    let mut d = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
    let px = d
        .decode()
        .map_err(|e| malformed(Format::Jpeg, format!("corrupt image data ({e:?})")))?;
    let img = match out {
        ColorSpace::Luma => image::GrayImage::from_raw(w, h, px).map(DynamicImage::ImageLuma8),
        _ => image::RgbImage::from_raw(w, h, px).map(DynamicImage::ImageRgb8),
    };
    img.ok_or_else(|| malformed(Format::Jpeg, "decoded size doesn't match the header"))
}

/// Decode a file from disk.
pub fn decode_file(path: &Path, limits: &DecodeLimits) -> Result<Decoded, DecodeError> {
    let bytes = fs::read(path).map_err(|source| DecodeError::Io {
        path: path.display().to_string(),
        source,
    })?;
    decode_bytes(&bytes, limits)
}

pub(crate) fn orientation_code(o: image::metadata::Orientation) -> u8 {
    use image::metadata::Orientation::*;
    match o {
        NoTransforms => 1,
        FlipHorizontal => 2,
        Rotate180 => 3,
        FlipVertical => 4,
        Rotate90FlipH => 5,
        Rotate90 => 6,
        Rotate270FlipH => 7,
        Rotate270 => 8,
    }
}

/// sRGB-encoded 16-bit value → linear light, for every possible value.
fn srgb16_lut() -> &'static [f32] {
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0..=u16::MAX)
            .map(|v| srgb_to_linear(f32::from(v) / 65535.0))
            .collect()
    })
}

/// How the embedded colour profile was handled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColorHandling {
    /// No profile embedded; pixels are sRGB by convention.
    AssumedSrgb,
    /// The embedded RGB or grey profile was converted to sRGB.
    Converted,
    /// The embedded profile is sRGB (same primaries and tone curve), so the
    /// pixels were used as-is, with no conversion error.
    SrgbTagged,
    /// A profile was embedded but couldn't be used; pixels are treated as sRGB.
    ProfileIgnored { reason: String },
    /// Camera RAW developed with the camera's colour matrix into sRGB primaries.
    RawDeveloped,
}

/// True for matrix/TRC profiles whose primaries and tone curves match sRGB
/// (e.g. the sRGB profiles cameras, Photoshop and Evita's own exports embed).
/// LUT-based profiles never qualify: converting them is the safe choice.
fn is_srgb_equivalent(p: &moxcms::ColorProfile) -> bool {
    use moxcms::ToneReprCurve;
    let srgb = moxcms::ColorProfile::new_srgb();
    if p.lut_a_to_b_perceptual.is_some()
        || p.lut_a_to_b_colorimetric.is_some()
        || p.lut_a_to_b_saturation.is_some()
    {
        return false;
    }
    let close = |a: moxcms::Xyzd, b: moxcms::Xyzd| {
        (a.x - b.x).abs() < 2e-3 && (a.y - b.y).abs() < 2e-3 && (a.z - b.z).abs() < 2e-3
    };
    let colorants = close(p.red_colorant, srgb.red_colorant)
        && close(p.green_colorant, srgb.green_colorant)
        && close(p.blue_colorant, srgb.blue_colorant);
    let trc_ok = |t: &Option<ToneReprCurve>| match t {
        Some(ToneReprCurve::Lut(v)) if v.len() >= 2 => (0..=32).all(|i| {
            let x = i as f32 / 32.0;
            let pos = x * (v.len() - 1) as f32;
            let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
            let f = pos - lo as f32;
            let got = (f32::from(v[lo]) * (1.0 - f) + f32::from(v[hi]) * f) / 65535.0;
            (got - evita_core::color::srgb_to_linear(x)).abs() < 2e-3
        }),
        Some(ToneReprCurve::Parametric(a)) => match &srgb.red_trc {
            Some(ToneReprCurve::Parametric(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
            }
            _ => false,
        },
        _ => false,
    };
    colorants && trc_ok(&p.red_trc) && trc_ok(&p.green_trc) && trc_ok(&p.blue_trc)
}

/// Pixels as sRGB-encoded RGBA u16, converting from the embedded profile if any.
/// Holds at most one extra 16-bit copy of the image at a time.
fn to_srgb16(img: DynamicImage, icc: Option<&[u8]>) -> (Vec<u16>, ColorHandling) {
    use moxcms::{ColorProfile, DataColorSpace, Layout, TransformOptions};
    let Some(bytes) = icc else {
        return (img.into_rgba16().into_raw(), ColorHandling::AssumedSrgb);
    };
    let ignored = |reason: String| ColorHandling::ProfileIgnored { reason };
    let src = match ColorProfile::new_from_slice(bytes) {
        Ok(p) => p,
        Err(e) => {
            let why = format!("unreadable ICC profile: {e}");
            return (img.into_rgba16().into_raw(), ignored(why));
        }
    };
    if src.color_space == DataColorSpace::Rgb && is_srgb_equivalent(&src) {
        return (img.into_rgba16().into_raw(), ColorHandling::SrgbTagged);
    }
    let (layout, pixels) = match src.color_space {
        DataColorSpace::Rgb => (Layout::Rgba, img.into_rgba16().into_raw()),
        DataColorSpace::Gray => (Layout::GrayAlpha, img.into_luma_alpha16().into_raw()),
        other => {
            let why = format!("{other:?} profiles aren't supported yet; treated as sRGB");
            return (img.into_rgba16().into_raw(), ignored(why));
        }
    };
    // Fallback when conversion fails: the same pixels, widened to RGBA if grey.
    let as_rgba = |px: Vec<u16>| -> Vec<u16> {
        if layout == Layout::Rgba {
            px
        } else {
            px.as_chunks::<2>()
                .0
                .iter()
                .flat_map(|&[g, a]| [g, g, g, a])
                .collect()
        }
    };
    // Grey converts as Gray → Rgb (moxcms needs matching alpha lanes); alpha is
    // carried across separately.
    let (src_layout, dst_layout) = if layout == Layout::Rgba {
        (Layout::Rgba, Layout::Rgba)
    } else {
        (Layout::Gray, Layout::Rgb)
    };
    let transform = match src.create_transform_16bit(
        src_layout,
        &ColorProfile::new_srgb(),
        dst_layout,
        TransformOptions::default(),
    ) {
        Ok(t) => t,
        Err(e) => {
            let why = format!("can't convert from this profile: {e}");
            return (as_rgba(pixels), ignored(why));
        }
    };
    if layout == Layout::Rgba {
        let mut out = vec![0u16; pixels.len()];
        return match transform.transform(&pixels, &mut out) {
            Ok(()) => (out, ColorHandling::Converted),
            Err(e) => (pixels, ignored(format!("profile conversion failed: {e}"))),
        };
    }
    let grey: Vec<u16> = pixels.iter().step_by(2).copied().collect();
    let mut rgb = vec![0u16; grey.len() * 3];
    if let Err(e) = transform.transform(&grey, &mut rgb) {
        return (
            as_rgba(pixels),
            ignored(format!("profile conversion failed: {e}")),
        );
    }
    let out = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .zip(pixels.iter().skip(1).step_by(2))
        .flat_map(|(&[r, g, b], &a)| [r, g, b, a])
        .collect();
    (out, ColorHandling::Converted)
}

/// sRGB-encoded RGBA u16 → linear-light RGBA f32.
fn to_linear(w: u32, h: u32, src: &[u16]) -> Result<ImageF32, DecodeError> {
    let lut = srgb16_lut();
    let mut data = Vec::with_capacity(src.len());
    for px in src.as_chunks::<4>().0 {
        data.extend_from_slice(&[
            lut[usize::from(px[0])],
            lut[usize::from(px[1])],
            lut[usize::from(px[2])],
            f32::from(px[3]) / 65535.0,
        ]);
    }
    ImageF32::from_raw(w, h, data).map_err(|_| DecodeError::Empty)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_check_boundaries() {
        let l = DecodeLimits {
            max_dimension: 100,
            max_pixels: 5_000,
            max_decoder_alloc: 1 << 20,
        };
        assert!(check_size(100, 50, &l).is_ok());
        assert!(matches!(
            check_size(101, 1, &l),
            Err(DecodeError::TooLarge { .. })
        ));
        assert!(matches!(
            check_size(100, 51, &l),
            Err(DecodeError::TooLarge { .. })
        ));
        assert!(matches!(check_size(0, 10, &l), Err(DecodeError::Empty)));
    }

    #[test]
    fn default_limits_fit_a_50mp_raw_class_image() {
        let l = DecodeLimits::default();
        assert!(check_size(8688, 5792, &l).is_ok());
        assert!(DecodeLimits::output_bytes(l.max_pixels) <= 1_600_000_000);
    }

    #[test]
    fn unknown_bytes_are_unsupported() {
        assert!(matches!(
            decode_bytes(b"GIF89a....", &DecodeLimits::default()),
            Err(DecodeError::Unsupported)
        ));
        assert!(matches!(
            decode_bytes(&[], &DecodeLimits::default()),
            Err(DecodeError::EmptyFile)
        ));
    }

    #[test]
    fn lossless_webp_round_trips_exactly() {
        // #62: WebP input. 8-bit sRGB in, so decode must give back the same codes.
        let (w, h) = (13u32, 7u32);
        let rgba: Vec<u8> = (0..w * h * 4)
            .map(|i| {
                if i % 4 == 3 {
                    255
                } else {
                    (i * 37 % 251) as u8
                }
            })
            .collect();
        let mut bytes = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut bytes)
            .encode(&rgba, w, h, image::ExtendedColorType::Rgba8)
            .unwrap();
        assert_eq!(probe(&bytes).unwrap().format, Format::WebP);
        let d = decode_bytes(&bytes, &DecodeLimits::default()).unwrap();
        assert_eq!((d.image.width(), d.image.height()), (w, h));
        for (i, px) in d.image.pixels().as_chunks::<4>().0.iter().enumerate() {
            for c in 0..3 {
                let back = (evita_core::color::linear_to_srgb(px[c]) * 255.0).round() as u8;
                assert_eq!(back, rgba[i * 4 + c], "pixel {i} channel {c}");
            }
        }
    }

    #[test]
    fn truncated_webp_is_an_error_not_a_panic() {
        let mut bytes = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut bytes)
            .encode(&[9u8; 64 * 64 * 3], 64, 64, image::ExtendedColorType::Rgb8)
            .unwrap();
        for cut in [12, 20, 30, bytes.len() / 2, bytes.len() - 1] {
            assert!(
                decode_bytes(&bytes[..cut], &DecodeLimits::default()).is_err(),
                "cut {cut}"
            );
        }
    }

    /// Minimal JPEG marker skeleton: SOI, SOFn with `comps` components, SOS,
    /// some scan bytes (with a stuffed FF 00), then optionally EOI.
    fn skeleton(comps: u8, eoi: bool) -> Vec<u8> {
        let mut b = vec![0xFF, 0xD8];
        // APP1 whose payload contains FF D9 (as an embedded thumbnail would).
        b.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x06, 0xFF, 0xD9, 0x00, 0x00]);
        let sof_len = 8 + 3 * u16::from(comps);
        b.extend_from_slice(&[0xFF, 0xC0]);
        b.extend_from_slice(&sof_len.to_be_bytes());
        b.extend_from_slice(&[8, 0, 16, 0, 16, comps]);
        for c in 0..comps {
            b.extend_from_slice(&[c + 1, 0x11, 0]);
        }
        b.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0, 0, 63, 0]);
        b.extend_from_slice(&[0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD0, 0x56]);
        if eoi {
            b.extend_from_slice(&[0xFF, 0xD9]);
        }
        b
    }

    #[test]
    fn jpeg_end_marker_and_components_are_checked() {
        assert!(check_jpeg(&skeleton(3, true)).is_ok());
        assert!(check_jpeg(&skeleton(1, true)).is_ok());
        // An FF D9 inside APP1 (thumbnail) must not count as the end.
        let e = check_jpeg(&skeleton(3, false)).unwrap_err().to_string();
        assert!(e.contains("truncated"), "{e}");
        let e = check_jpeg(&skeleton(4, true)).unwrap_err().to_string();
        assert!(e.contains("CMYK"), "{e}");
        // Cut anywhere before the end: always an error, never a panic.
        let full = skeleton(3, true);
        for cut in 2..full.len() {
            assert!(check_jpeg(&full[..cut]).is_err(), "cut {cut}");
        }
    }

    /// #72: corrupt scan data with the end marker intact used to decode as grey.
    #[test]
    fn jpeg_with_corrupt_scan_data_is_rejected() {
        let (w, h) = (256u32, 256u32);
        let px: Vec<u8> = (0..w * h * 3)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let mut jpg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 90)
            .encode(&px, w, h, image::ExtendedColorType::Rgb8)
            .unwrap();
        let limits = DecodeLimits::default();
        assert!(
            decode_bytes(&jpg, &limits).is_ok(),
            "clean JPEG must decode"
        );
        // A stray marker a third of the way into the scan, end marker kept.
        let at = jpg.len() / 3;
        jpg[at] = 0xFF;
        jpg[at + 1] = 0x9F;
        assert!(check_jpeg(&jpg).is_ok(), "end marker still present");
        let e = decode_bytes(&jpg, &limits).unwrap_err().to_string();
        assert!(e.contains("corrupt"), "{e}");
    }
}
