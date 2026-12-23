//! Export: linear-light RGBA f32 â†’ sRGB-encoded JPEG / PNG / TIFF, with an
//! embedded sRGB ICC profile in JPEG and PNG (TIFF is untagged sRGB for now).
//!
//! Files are written to a temporary `<name>.<pid>-<n>.part` beside the target and
//! then moved into place, so a crash never leaves a half-written image at the
//! destination. Without `overwrite` the move refuses to replace a file that
//! appeared in the meantime, e.g. from another Evita process (#58).

use crate::exif::{self, GpsStrip};
use evita_core::{ImageF32, color::linear_to_srgb, replace::rename_over};
use image::{
    ExtendedColorType, ImageEncoder,
    codecs::{jpeg::JpegEncoder, png::PngEncoder, tiff::TiffEncoder},
};
use std::{
    fs,
    io::{self, Cursor},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutFormat {
    /// 8-bit, quality 1â€“100. No alpha.
    Jpeg { quality: u8 },
    /// 8-bit PNG.
    Png8,
    /// 16-bit PNG.
    Png16,
    /// 16-bit TIFF.
    Tiff16,
}

impl OutFormat {
    /// From a CLI name: `jpg`/`jpeg`, `png` (16-bit), `png8`, `tif`/`tiff`.
    pub fn parse(name: &str, quality: u8) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "jpg" | "jpeg" => Self::Jpeg { quality },
            "png" | "png16" => Self::Png16,
            "png8" => Self::Png8,
            "tif" | "tiff" | "tiff16" => Self::Tiff16,
            _ => return None,
        })
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Jpeg { .. } => "jpg",
            Self::Png8 | Self::Png16 => "png",
            Self::Tiff16 => "tif",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExifPolicy {
    /// Keep camera EXIF but wipe GPS location (default, docs/security.md T7).
    #[default]
    KeepWithoutLocation,
    /// Keep everything, including GPS.
    KeepAll,
    /// Write no EXIF.
    Drop,
}

#[derive(Debug, Clone, Default)]
pub struct EncodeOptions {
    pub exif: ExifPolicy,
    /// Source EXIF (from [`crate::Decoded::exif`]); orientation is reset to 1
    /// because decoded pixels are already upright.
    pub source_exif: Option<Vec<u8>>,
}

#[derive(Debug, Error)]
pub enum EncodeError {
    #[error("encoding {format:?}: {reason}")]
    Encode { format: OutFormat, reason: String },
    #[error("JPEG quality must be 1â€“100, got {0}")]
    Quality(u8),
    #[error("writing {path}")]
    Io { path: PathBuf, source: io::Error },
    #[error("{0} already exists; pass --overwrite to replace it")]
    Exists(PathBuf),
}

/// What happened to metadata, for the caller to report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeReport {
    pub exif_written: bool,
    pub gps_removed: bool,
}

/// Encode to bytes.
pub fn encode(
    img: &ImageF32,
    format: OutFormat,
    opts: &EncodeOptions,
) -> Result<(Vec<u8>, EncodeReport), EncodeError> {
    if let OutFormat::Jpeg { quality } = format
        && !(1..=100).contains(&quality)
    {
        return Err(EncodeError::Quality(quality));
    }
    let (w, h) = (img.width(), img.height());
    let has_alpha = img.pixels().as_chunks::<4>().0.iter().any(|p| p[3] < 1.0);
    let alpha = has_alpha && !matches!(format, OutFormat::Jpeg { .. });
    let ch = if alpha { 4 } else { 3 };
    let encode_err = |e: image::ImageError| EncodeError::Encode {
        format,
        reason: e.to_string(),
    };

    let (exif, report) = prepare_exif(opts);
    let icc = moxcms::ColorProfile::new_srgb().encode().ok();
    let mut out = Cursor::new(Vec::new());

    match format {
        OutFormat::Jpeg { .. } | OutFormat::Png8 => {
            let px: Vec<u8> = quantize(img, ch, 255.0).map(|v| v as u8).collect();
            let color = if alpha {
                ExtendedColorType::Rgba8
            } else {
                ExtendedColorType::Rgb8
            };
            if let OutFormat::Jpeg { quality } = format {
                let mut enc = JpegEncoder::new_with_quality(&mut out, quality);
                attach(&mut enc, icc, exif.clone());
                enc.write_image(&px, w, h, color).map_err(encode_err)?;
            } else {
                let mut enc = PngEncoder::new(&mut out);
                attach(&mut enc, icc, exif.clone());
                enc.write_image(&px, w, h, color).map_err(encode_err)?;
            }
        }
        OutFormat::Png16 | OutFormat::Tiff16 => {
            let px: Vec<u16> = quantize(img, ch, 65535.0).map(|v| v as u16).collect();
            let color = if alpha {
                ExtendedColorType::Rgba16
            } else {
                ExtendedColorType::Rgb16
            };
            if format == OutFormat::Png16 {
                // image takes 16-bit samples native-endian and converts for the file.
                let bytes: Vec<u8> = px.iter().flat_map(|v| v.to_ne_bytes()).collect();
                let mut enc = PngEncoder::new(&mut out);
                attach(&mut enc, icc, exif.clone());
                enc.write_image(&bytes, w, h, color).map_err(encode_err)?;
            } else {
                let bytes: Vec<u8> = px.iter().flat_map(|v| v.to_ne_bytes()).collect();
                let mut enc = TiffEncoder::new(&mut out);
                // image 0.25's TIFF encoder rejects both ICC and EXIF through the
                // trait; the file is untagged, which readers treat as sRGB.
                attach(&mut enc, icc, None);
                enc.write_image(&bytes, w, h, color).map_err(encode_err)?;
                return Ok((
                    out.into_inner(),
                    EncodeReport {
                        exif_written: false,
                        gps_removed: report.gps_removed,
                    },
                ));
            }
        }
    }
    Ok((out.into_inner(), report))
}

/// Encode and write atomically. Refuses to replace an existing file unless
/// `overwrite`.
pub fn encode_file(
    img: &ImageF32,
    path: &Path,
    format: OutFormat,
    opts: &EncodeOptions,
    overwrite: bool,
) -> Result<EncodeReport, EncodeError> {
    if !overwrite && path.exists() {
        return Err(EncodeError::Exists(path.to_owned()));
    }
    let (bytes, report) = encode(img, format, opts)?;
    let io_err = |source| EncodeError::Io {
        path: path.to_owned(),
        source,
    };
    let tmp = temp_path(path);
    fs::write(&tmp, &bytes).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        io_err(e)
    })?;
    let committed = if overwrite {
        rename_over(&tmp, path)
    } else {
        commit_new(&tmp, path)
    };
    committed.map_err(|e| {
        let _ = fs::remove_file(&tmp);
        if e.kind() == io::ErrorKind::AlreadyExists {
            EncodeError::Exists(path.to_owned())
        } else {
            io_err(e)
        }
    })?;
    Ok(report)
}

/// A temporary name beside `path`, unique per process and per call, so two
/// writers never share one.
fn temp_path(path: &Path) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}-{n}.part", std::process::id()));
    PathBuf::from(tmp)
}

/// Move `tmp` to `path` only if `path` doesn't exist yet, atomically.
///
/// A hard link fails with `AlreadyExists` if the target exists, with no window
/// between the check and the write. File systems without hard links (FAT, exFAT,
/// some network shares) fall back to reserving the name with `create_new` and
/// renaming over that reservation.
pub(crate) fn commit_new(tmp: &Path, path: &Path) -> io::Result<()> {
    match fs::hard_link(tmp, path) {
        Ok(()) => {
            let _ = fs::remove_file(tmp);
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(e),
        Err(_) => {
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)?;
            rename_over(tmp, path)
        }
    }
}

fn attach(enc: &mut impl ImageEncoder, icc: Option<Vec<u8>>, exif: Option<Vec<u8>>) {
    // Metadata is best-effort: an encoder that can't take it still writes pixels.
    if let Some(icc) = icc {
        let _ = enc.set_icc_profile(icc);
    }
    if let Some(exif) = exif {
        let _ = enc.set_exif_metadata(exif);
    }
}

fn prepare_exif(opts: &EncodeOptions) -> (Option<Vec<u8>>, EncodeReport) {
    let none = EncodeReport {
        exif_written: false,
        gps_removed: false,
    };
    let Some(src) = &opts.source_exif else {
        return (None, none);
    };
    let mut b = src.clone();
    match opts.exif {
        ExifPolicy::Drop => (None, none),
        ExifPolicy::KeepAll => {
            exif::reset_orientation(&mut b);
            (
                Some(b),
                EncodeReport {
                    exif_written: true,
                    gps_removed: false,
                },
            )
        }
        ExifPolicy::KeepWithoutLocation => match exif::strip_gps(&mut b) {
            // Can't prove the location is gone: write no EXIF at all.
            GpsStrip::Malformed => (
                None,
                EncodeReport {
                    exif_written: false,
                    gps_removed: true,
                },
            ),
            r => {
                exif::reset_orientation(&mut b);
                (
                    Some(b),
                    EncodeReport {
                        exif_written: true,
                        gps_removed: r == GpsStrip::Stripped,
                    },
                )
            }
        },
    }
}

/// Linear RGBA f32 â†’ interleaved samples scaled to `0..=max`: RGB through the
/// sRGB curve, alpha stored as-is (it's coverage, not colour). Clamped to [0, 1].
fn quantize(img: &ImageF32, ch: usize, max: f32) -> impl Iterator<Item = f32> + '_ {
    img.pixels().as_chunks::<4>().0.iter().flat_map(move |p| {
        let q = |v: f32| (v.clamp(0.0, 1.0) * max).round();
        let px = [
            q(linear_to_srgb(p[0].clamp(0.0, 1.0))),
            q(linear_to_srgb(p[1].clamp(0.0, 1.0))),
            q(linear_to_srgb(p[2].clamp(0.0, 1.0))),
            q(p[3]),
        ];
        px.into_iter().take(ch)
    })
}
