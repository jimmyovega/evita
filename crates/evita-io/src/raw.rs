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

/// Bytes per element for TIFF field types 1..=13 (0 and unknown: 1, as rawler).
fn tiff_type_size(typ: u16) -> u64 {
    match typ {
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 => 8,
        _ => 1,
    }
}

/// Fuzz finding (#73): rawler allocates `count` elements for a TIFF entry before
/// checking the file is that long, so a 17-byte file can ask for 16–32 GB. On
/// Linux overcommit hides it; on Windows the allocation fails and aborts the
/// process. Walk the IFDs rawler walks when probing (the main chain and the
/// well-known sub-IFDs) and refuse any entry that claims more bytes than the
/// file holds. Non-TIFF containers (CR3, RAF headers, ...) pass through.
fn tiff_entries_fit(bytes: &[u8]) -> bool {
    // Apple QuickTake 100/150 (1994): rawler sizes its buffer from the header
    // before any check (5.5 GB from an 838-byte file, #73). No use to Evita.
    if bytes.starts_with(b"qktk") || bytes.starts_with(b"qktn") {
        return false;
    }
    let le = match bytes.get(..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        _ => return true,
    };
    let u16_at = |o: u64| -> Option<u16> {
        let o = usize::try_from(o).ok()?;
        let b = bytes.get(o..o.checked_add(2)?)?;
        Some(if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let u32_at = |o: u64| -> Option<u32> {
        let o = usize::try_from(o).ok()?;
        let b: [u8; 4] = bytes.get(o..o.checked_add(4)?)?.try_into().ok()?;
        Some(if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    let len = bytes.len() as u64;
    // SubIFDs, Exif, GPS, ICC: rawler's `wellknown_sub_ifd_tags`.
    const SUB_TAGS: [u16; 4] = [0x014A, 0x8769, 0x8825, 0x8773];
    let Some(first) = u32_at(4) else { return true };
    let mut todo = vec![u64::from(first)];
    let mut seen = std::collections::HashSet::new();
    while let Some(ifd) = todo.pop() {
        // Offsets outside the file just make rawler fail cleanly; a cap on the
        // number of IFDs stops loops and fan-out bombs.
        if ifd == 0 || !seen.insert(ifd) || seen.len() > 256 {
            continue;
        }
        let Some(n) = u16_at(ifd) else { continue };
        for i in 0..u64::from(n.min(4096)) {
            let e = ifd + 2 + 12 * i;
            let (Some(tag), Some(typ), Some(count)) = (u16_at(e), u16_at(e + 2), u32_at(e + 4))
            else {
                break;
            };
            let size = u64::from(count) * tiff_type_size(typ);
            if size > len {
                return false;
            }
            if SUB_TAGS.contains(&tag) {
                if size <= 4 {
                    if let Some(o) = u32_at(e + 8) {
                        todo.push(u64::from(o));
                    }
                } else if let Some(at) = u32_at(e + 8) {
                    // A list of sub-IFD offsets (LONG).
                    for k in 0..u64::from(count.min(64)) {
                        if let Some(o) = u32_at(u64::from(at) + 4 * k) {
                            todo.push(u64::from(o));
                        }
                    }
                }
            }
        }
        if let Some(next) = u32_at(ifd + 2 + 12 * u64::from(n)) {
            todo.push(u64::from(next));
        }
    }
    true
}

/// Fuzz finding (#75): rawler's BMFF (CR3) parser runs on every probed file. Its
/// nested container loops (moov, trak, …, CRAW) don't check for progress, so a
/// box of size 0 (or smaller than its header) loops forever while a Vec grows;
/// a 43-byte file filled 13 GB of RAM. Walk the boxes the way rawler does and
/// refuse any box rawler would parse whose size is smaller than its header.
fn bmff_boxes_advance(bytes: &[u8]) -> bool {
    const CR3DESC: [u8; 16] = [
        0x85, 0xc0, 0xb6, 0x87, 0x82, 0x0f, 0x11, 0xe0, 0x81, 0x11, 0xf4, 0xce, 0x46, 0x2b, 0x6a,
        0x48,
    ];
    let len = bytes.len() as u64;
    let be32 = |o: u64| -> Option<u32> {
        let o = usize::try_from(o).ok()?;
        Some(u32::from_be_bytes(
            bytes.get(o..o.checked_add(4)?)?.try_into().ok()?,
        ))
    };
    let be64 = |o: u64| -> Option<u64> {
        let o = usize::try_from(o).ok()?;
        Some(u64::from_be_bytes(
            bytes.get(o..o.checked_add(8)?)?.try_into().ok()?,
        ))
    };
    // (start of children, end) ranges still to walk; the top level is the file.
    let mut todo = vec![(0u64, len)];
    let mut boxes = 0u32;
    while let Some((mut pos, end)) = todo.pop() {
        while pos < end {
            // A header rawler can't read is an error there, not a loop.
            let (Some(size32), Some(typ)) = (be32(pos), be32(pos + 4)) else {
                break;
            };
            let mut header = 8u64;
            let size = if size32 == 1 {
                header = 16;
                match be64(pos + 8) {
                    Some(s) => s,
                    None => break,
                }
            } else {
                u64::from(size32)
            };
            let typ = typ.to_be_bytes();
            let mut uuid = None;
            if &typ == b"uuid" {
                let o = usize::try_from(pos + header).unwrap_or(usize::MAX);
                match bytes.get(o..o.saturating_add(16)) {
                    Some(u) => uuid = Some(u),
                    None => break,
                }
                header += 16;
            }
            if size < header {
                return false;
            }
            boxes += 1;
            if boxes > 100_000 {
                return false;
            }
            // Containers rawler descends into, and the fields before their children.
            let skip = match &typ {
                b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" => Some(0),
                b"stsd" | b"CDI1" => Some(4),
                b"CCTP" => Some(12),
                b"CRAW" => Some(82),
                b"uuid" if uuid == Some(&CR3DESC[..]) => Some(0),
                _ => None,
            };
            let box_end = pos.saturating_add(size);
            if let Some(skip) = skip {
                todo.push((pos + header + skip, box_end.min(end)));
            }
            pos = box_end;
        }
    }
    true
}

/// True if rawler recognises the bytes as a camera RAW (incl. DNG).
pub(crate) fn is_raw(bytes: &[u8]) -> bool {
    if !tiff_entries_fit(bytes) || !bmff_boxes_advance(bytes) {
        return false;
    }
    guarded(|| rawler::get_decoder(&RawSource::new_from_slice(bytes)).map(|_| ())).is_ok()
}

/// Full sensor dimensions, without decoding pixel data.
pub(crate) fn dimensions(bytes: &[u8]) -> Result<(u32, u32), DecodeError> {
    if !tiff_entries_fit(bytes) {
        return Err(malformed("a TIFF entry is larger than the file"));
    }
    if !bmff_boxes_advance(bytes) {
        return Err(malformed("a CR3 box is smaller than its header"));
    }
    let img = guarded(|| rawler::decode_dummy(&RawSource::new_from_slice(bytes)))?;
    let w = u32::try_from(img.width).map_err(|_| malformed("width out of range"))?;
    let h = u32::try_from(img.height).map_err(|_| malformed("height out of range"))?;
    Ok((w, h))
}

/// The embedded preview (a JPEG the camera rendered) and the EXIF
/// orientation to apply to it; `None` if the file has none.
pub(crate) fn preview(bytes: &[u8]) -> Result<Option<(DynamicImage, Orientation)>, DecodeError> {
    guarded(|| {
        let src = RawSource::new_from_slice(bytes);
        let decoder = rawler::get_decoder(&src)?;
        let params = RawDecodeParams::default();
        let Some(img) = decoder.preview_image(&src, &params)? else {
            return Ok(None);
        };
        let o = decoder
            .raw_metadata(&src, &params)
            .ok()
            .and_then(|m| m.exif.orientation)
            .and_then(|o| u8::try_from(o).ok())
            .and_then(Orientation::from_exif)
            .unwrap_or(Orientation::NoTransforms);
        Ok(Some((img, o)))
    })
}

/// Decode and develop a RAW file to linear-light RGBA (sRGB primaries).
/// The default look (tone curve, light sharpening; see `look`) is part of it.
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
    let mut image =
        ImageF32::from_raw(w, h, img.into_rgba32f().into_raw()).map_err(|_| DecodeError::Empty)?;
    crate::look::apply(&mut image);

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

#[cfg(test)]
mod tests {
    use super::*;

    /// One IFD, one entry of `typ` × `count`, little-endian.
    fn tiff(typ: u16, count: u32) -> Vec<u8> {
        let mut b = b"II*\0\x08\0\0\0\x01\0\x00\x01".to_vec();
        b.extend_from_slice(&typ.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&[0x10, 0, 0, 0, 0, 0, 0, 0]);
        b
    }

    /// Fuzz finding (#73): entries claiming gigabytes never reach rawler.
    #[test]
    fn tiff_entries_larger_than_the_file_are_refused() {
        assert!(tiff_entries_fit(&tiff(3, 1)));
        for (typ, count) in [(4, u32::MAX), (12, u32::MAX), (1, 1 << 20), (99, 1 << 30)] {
            let b = tiff(typ, count);
            assert!(!tiff_entries_fit(&b), "type {typ} count {count}");
            assert!(!is_raw(&b));
            assert!(dimensions(&b).is_err());
        }
        // The campaign's input (fuzz/regressions/decode/oom-337c…): 16 GB entry.
        let oom = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fuzz/regressions/decode/oom-337c39cb91f448241de4061ff4aafa9a5c791afa"
        ))
        .unwrap();
        assert!(!tiff_entries_fit(&oom));
        assert!(!is_raw(b"qktk\0\0\0\0") && !is_raw(b"qktn\0\0\0\0"));
        // Not TIFF at all, or cut short: left to the decoders.
        assert!(tiff_entries_fit(b"\xFF\xD8\xFF"));
        assert!(tiff_entries_fit(b"II*\0"));
        // #75: a BMFF box of size 0 inside moov looped forever in rawler.
        let hang = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fuzz/regressions/decode/timeout-cbbcc84ca7479fbf5dec65a39e105c79d482a844"
        ))
        .unwrap();
        assert!(!bmff_boxes_advance(&hang));
        assert!(!is_raw(&hang));
        let mut moov = b"\0\0\0\x18moov".to_vec();
        moov.extend_from_slice(b"\0\0\0\x10ftyp\0\0\0\0\0\0\0\0");
        assert!(bmff_boxes_advance(&moov));
        moov[8..12].copy_from_slice(&0u32.to_be_bytes());
        assert!(!bmff_boxes_advance(&moov));
        // Other formats read as one huge top-level box and pass.
        assert!(bmff_boxes_advance(&tiff(3, 1)));
        assert!(bmff_boxes_advance(b"\xFF\xD8\xFF\xE0\0\x10JFIF"));
        // IFD loops terminate.
        let mut looped = tiff(3, 1);
        looped[22..26].copy_from_slice(&8u32.to_le_bytes());
        assert!(tiff_entries_fit(&looped));
    }
}
