//! Camera RAW via `rawler` (pure Rust; LGPL-2.1, the one licence exception in
//! deny.toml, user decision 2026-12-06).
//!
//! Safety (docs/security.md T1): rawler still has `todo!()`/`assert!` paths and
//! panics on absurd sizes, so every call is wrapped in `catch_unwind` and a panic
//! becomes `DecodeError::Malformed`. Dimensions come from a "dummy" decode (no
//! pixel data read) and are checked against `DecodeLimits` before the real decode.

use crate::{DecodeError, DecodeLimits, Decoded, Format, check_size, orientation_code};
use evita_core::ImageF32;
use image::{DynamicImage, Rgb32FImage, metadata::Orientation};
use rawler::{
    decoders::RawDecodeParams,
    imgop::develop::{Intermediate, ProcessingStep, RawDevelop},
    rawsource::RawSource,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

fn malformed(reason: impl Into<String>) -> DecodeError {
    DecodeError::Malformed {
        format: Format::Raw,
        reason: reason.into(),
    }
}

/// Run a rawler call, turning both its errors and its panics into `DecodeError`.
fn guarded<T>(f: impl FnOnce() -> rawler::Result<T>) -> Result<T, DecodeError> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(malformed(e.to_string())),
        Err(panic) => {
            let msg = panic
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown".into());
            Err(malformed(format!("RAW decoder panicked: {msg}")))
        }
    }
}

/// True if rawler recognises the bytes as a camera RAW (incl. DNG).
pub(crate) fn is_raw(bytes: &[u8]) -> bool {
    guarded(|| rawler::get_decoder(&RawSource::new_from_slice(bytes)).map(|_| ())).is_ok()
}

/// Full sensor dimensions, without decoding pixel data.
pub(crate) fn dimensions(bytes: &[u8]) -> Result<(u32, u32), DecodeError> {
    let img = guarded(|| rawler::decode_dummy(&RawSource::new_from_slice(bytes)))?;
    let w = u32::try_from(img.width).map_err(|_| malformed("width out of range"))?;
    let h = u32::try_from(img.height).map_err(|_| malformed("height out of range"))?;
    Ok((w, h))
}

/// Decode and develop a RAW file to linear-light RGBA (sRGB primaries).
pub(crate) fn decode(bytes: &[u8], limits: &DecodeLimits) -> Result<Decoded, DecodeError> {
    let (w, h) = dimensions(bytes)?;
    check_size(w, h, limits)?;

    let (inter, exif_orientation) = guarded(|| {
        let src = RawSource::new_from_slice(bytes);
        let decoder = rawler::get_decoder(&src)?;
        let params = RawDecodeParams::default();
        let raw = decoder.raw_image(&src, &params, false)?;
        let orientation = decoder
            .raw_metadata(&src, &params)
            .ok()
            .and_then(|m| m.exif.orientation);
        // Default develop steps minus the final sRGB gamma: we want linear light.
        let develop = RawDevelop {
            steps: vec![
                ProcessingStep::Rescale,
                ProcessingStep::Demosaic,
                ProcessingStep::CropActiveArea,
                ProcessingStep::WhiteBalance,
                ProcessingStep::Calibrate,
                ProcessingStep::CropDefault,
            ],
        };
        Ok((develop.develop_intermediate(&raw)?, orientation))
    })?;

    let dim = inter.dim();
    let (w, h) = (dim.w as u32, dim.h as u32);
    let rgb: Vec<f32> = match inter {
        Intermediate::Monochrome(p) => p.data.iter().flat_map(|&v| [v, v, v]).collect(),
        Intermediate::ThreeColor(p) => p.flatten(),
        Intermediate::FourColor(p) => p.data.iter().flat_map(|c| [c[0], c[1], c[2]]).collect(),
    };
    let rgb: Vec<f32> = rgb.into_iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let buf = Rgb32FImage::from_raw(w, h, rgb).ok_or_else(|| malformed("bad developed size"))?;
    let mut img = DynamicImage::ImageRgb32F(buf);
    let orientation = exif_orientation
        .and_then(|o| u8::try_from(o).ok())
        .and_then(Orientation::from_exif)
        .unwrap_or(Orientation::NoTransforms);
    img.apply_orientation(orientation);
    let (w, h) = (img.width(), img.height());
    let image =
        ImageF32::from_raw(w, h, img.into_rgba32f().into_raw()).map_err(|_| DecodeError::Empty)?;

    Ok(Decoded {
        image,
        format: Format::Raw,
        // Developed straight into linear sRGB primaries by rawler's colour matrix.
        color: crate::ColorHandling::RawDeveloped,
        icc: None,
        exif: None,
        orientation: orientation_code(orientation),
    })
}
