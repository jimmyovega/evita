//! Decode tests (#32). Test images are generated in memory; nothing here is a photo.

use evita_core::color::srgb_to_linear;
use evita_io::{ColorHandling, DecodeError, DecodeLimits, Format, decode_bytes, probe};
use image::{
    ExtendedColorType, ImageEncoder,
    codecs::{jpeg::JpegEncoder, png::PngEncoder, tiff::TiffEncoder},
};
use std::{fs, io::Cursor, path::PathBuf};

fn png_rgba8(w: u32, h: u32, px: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    PngEncoder::new(&mut out)
        .write_image(px, w, h, ExtendedColorType::Rgba8)
        .unwrap();
    out
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

#[test]
fn png_8bit_decodes_to_linear_light() {
    let bytes = png_rgba8(2, 1, &[128, 0, 255, 255, 10, 20, 30, 128]);
    let d = decode_bytes(&bytes, &DecodeLimits::default()).unwrap();
    assert_eq!(d.format, Format::Png);
    assert_eq!((d.image.width(), d.image.height()), (2, 1));
    let p = d.image.get(0, 0);
    assert!(close(p[0], srgb_to_linear(128.0 / 255.0)), "{p:?}");
    assert!(close(p[1], 0.0) && close(p[2], 1.0) && close(p[3], 1.0));
    let q = d.image.get(1, 0);
    assert!(close(q[3], 128.0 / 255.0), "alpha stays unencoded: {q:?}");
    assert_eq!(d.orientation, 1);
    assert_eq!(d.color, ColorHandling::AssumedSrgb);
}

#[test]
fn png_16bit_keeps_full_range() {
    let px: Vec<u8> = [65535u16, 0, 32768]
        .iter()
        .flat_map(|v| v.to_ne_bytes()) // encoder takes native-endian u16
        .collect();
    let mut out = Vec::new();
    PngEncoder::new(&mut out)
        .write_image(&px, 1, 1, ExtendedColorType::Rgb16)
        .unwrap();
    let p = decode_bytes(&out, &DecodeLimits::default())
        .unwrap()
        .image
        .get(0, 0);
    assert!(close(p[0], 1.0) && close(p[1], 0.0));
    assert!(close(p[2], srgb_to_linear(32768.0 / 65535.0)));
}

#[test]
fn jpeg_and_tiff_decode() {
    let rgb = vec![200u8; 8 * 8 * 3];
    let mut jpg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpg, 90)
        .write_image(&rgb, 8, 8, ExtendedColorType::Rgb8)
        .unwrap();
    let d = decode_bytes(&jpg, &DecodeLimits::default()).unwrap();
    assert_eq!((d.format, d.image.width()), (Format::Jpeg, 8));

    let mut tif = Cursor::new(Vec::new());
    TiffEncoder::new(&mut tif)
        .write_image(&rgb, 8, 8, ExtendedColorType::Rgb8)
        .unwrap();
    let d = decode_bytes(tif.get_ref(), &DecodeLimits::default()).unwrap();
    assert_eq!((d.format, d.image.height()), (Format::Tiff, 8));
}

/// JPEG with an EXIF APP1 segment setting orientation 6 (rotate 90° clockwise).
fn jpeg_with_orientation(w: u32, h: u32, orientation: u16) -> Vec<u8> {
    let mut jpg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpg, 95)
        .write_image(
            &vec![128u8; (w * h * 3) as usize],
            w,
            h,
            ExtendedColorType::Rgb8,
        )
        .unwrap();
    let mut app1 = vec![0xFF, 0xE1, 0x00, 0x22];
    app1.extend_from_slice(b"Exif\0\0MM\0\x2A\0\0\0\x08\0\x01");
    app1.extend_from_slice(&[0x01, 0x12, 0x00, 0x03, 0, 0, 0, 1]);
    app1.extend_from_slice(&orientation.to_be_bytes());
    app1.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    let mut out = jpg[..2].to_vec();
    out.extend_from_slice(&app1);
    out.extend_from_slice(&jpg[2..]);
    out
}

#[test]
fn exif_orientation_is_applied_and_exif_kept() {
    let bytes = jpeg_with_orientation(16, 8, 6);
    let d = decode_bytes(&bytes, &DecodeLimits::default()).unwrap();
    assert_eq!(d.orientation, 6);
    assert_eq!(
        (d.image.width(), d.image.height()),
        (8, 16),
        "rotated upright"
    );
    assert!(d.exif.is_some());
}

// ---- Decode limits: crafted headers must be refused before allocation ----

fn crafted_png(w: u32, h: u32) -> Vec<u8> {
    let mut ihdr = b"IHDR".to_vec();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    out.extend_from_slice(&13u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc32fast::hash(&ihdr).to_be_bytes());
    for chunk in [&b"IDAT"[..], &b"IEND"[..]] {
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(chunk);
        out.extend_from_slice(&crc32fast::hash(chunk).to_be_bytes());
    }
    out
}

fn crafted_tiff(w: u32, h: u32) -> Vec<u8> {
    let entries: [(u16, u16, u32); 8] = [
        (256, 4, w),   // ImageWidth, LONG
        (257, 4, h),   // ImageLength
        (258, 3, 8),   // BitsPerSample
        (259, 3, 1),   // Compression: none
        (262, 3, 1),   // Photometric: BlackIsZero
        (273, 4, 200), // StripOffsets
        (277, 3, 1),   // SamplesPerPixel
        (279, 4, 1),   // StripByteCounts
    ];
    let mut out = b"II\x2A\0\x08\0\0\0".to_vec();
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ty, val) in entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    out.extend_from_slice(&[0; 4]);
    out.resize(256, 0);
    out
}

fn crafted_jpeg(w: u16, h: u16) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08];
    out.extend_from_slice(&h.to_be_bytes());
    out.extend_from_slice(&w.to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn assert_too_large(bytes: &[u8], what: &str) {
    match decode_bytes(bytes, &DecodeLimits::default()) {
        Err(DecodeError::TooLarge { .. }) => {}
        other => panic!("{what}: expected TooLarge, got {other:?}"),
    }
}

#[test]
fn png_declaring_100k_by_100k_is_refused() {
    let bytes = crafted_png(100_000, 100_000);
    assert_eq!(probe(&bytes).unwrap().width, 100_000);
    assert_too_large(&bytes, "png");
}

#[test]
fn tiff_declaring_100k_by_100k_is_refused() {
    assert_too_large(&crafted_tiff(100_000, 100_000), "tiff");
}

#[test]
fn jpeg_declaring_65k_by_65k_is_refused() {
    // JPEG's maximum; 4.2 billion pixels.
    match decode_bytes(&crafted_jpeg(65_000, 65_000), &DecodeLimits::default()) {
        Err(DecodeError::TooLarge { .. }) | Err(DecodeError::Malformed { .. }) => {}
        other => panic!("expected refusal, got {other:?}"),
    }
}

#[test]
fn custom_limits_refuse_ordinary_images() {
    let tight = DecodeLimits {
        max_pixels: 10,
        ..DecodeLimits::default()
    };
    let bytes = png_rgba8(4, 4, &[0; 64]);
    assert!(matches!(
        decode_bytes(&bytes, &tight),
        Err(DecodeError::TooLarge { pixels: 16, .. })
    ));
}

#[test]
fn truncated_files_error_without_panicking() {
    let full = png_rgba8(64, 64, &vec![7u8; 64 * 64 * 4]);
    // Cutting inside the header or pixel data must fail. (A file missing only the
    // final IEND checksum still decodes; that's tolerated, not a crash.)
    for cut in [8, 20, 33, full.len() / 2] {
        assert!(
            decode_bytes(&full[..cut], &DecodeLimits::default()).is_err(),
            "cut at {cut}"
        );
    }
}

/// Every downloaded fixture decodes with the default limits. Skipped when the
/// fixtures haven't been fetched (CI doesn't download them).
#[test]
fn fixtures_decode_when_present() {
    let cache = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/cache");
    let Ok(dir) = fs::read_dir(&cache) else {
        eprintln!("skipped: no fixture cache");
        return;
    };
    let mut n = 0;
    for e in dir.flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "jpg") {
            let d = evita_io::decode_file(&p, &DecodeLimits::default())
                .unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            assert!(d.image.width() > 0);
            n += 1;
        }
    }
    eprintln!("decoded {n} fixtures");
}

// ---- ICC colour management ----

fn png_with_icc(ty: ExtendedColorType, w: u32, h: u32, px: &[u8], icc: Vec<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = PngEncoder::new(&mut out);
    enc.set_icc_profile(icc).unwrap();
    enc.write_image(px, w, h, ty).unwrap();
    out
}

fn decode(bytes: &[u8]) -> evita_io::Decoded {
    decode_bytes(bytes, &DecodeLimits::default()).unwrap()
}

#[test]
fn display_p3_profile_is_converted_to_srgb() {
    let p3 = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let px = [200u8, 100, 50, 255];
    let d = decode(&png_with_icc(ExtendedColorType::Rgba8, 1, 1, &px, p3));
    assert_eq!(d.color, ColorHandling::Converted);
    assert!(d.icc.is_some(), "profile kept for export");
    let got = d.image.get(0, 0);
    let naive = srgb_to_linear(200.0 / 255.0);
    // P3 red is more saturated than sRGB red, so the same code value means more red.
    assert!(got[0] > naive + 0.02, "got {got:?}, naive red {naive}");
    assert!(close(got[3], 1.0), "alpha untouched: {got:?}");
}

#[test]
fn srgb_profile_is_used_as_is() {
    let srgb = moxcms::ColorProfile::new_srgb().encode().unwrap();
    let px = [200u8, 100, 50, 255];
    let d = decode(&png_with_icc(ExtendedColorType::Rgba8, 1, 1, &px, srgb));
    // Recognised as sRGB: no conversion, so no 16-bit transform error.
    assert_eq!(d.color, ColorHandling::SrgbTagged);
    let got = d.image.get(0, 0);
    for (c, v) in [200u8, 100, 50].iter().enumerate() {
        let want = srgb_to_linear(f32::from(*v) / 255.0);
        assert!(
            (got[c] - want).abs() < 0.005,
            "channel {c}: {got:?} vs {want}"
        );
    }
}

#[test]
fn grey_profile_is_converted() {
    let grey = moxcms::ColorProfile::new_gray_with_gamma(2.2)
        .encode()
        .unwrap();
    let d = decode(&png_with_icc(ExtendedColorType::L8, 2, 1, &[60, 190], grey));
    assert_eq!(d.color, ColorHandling::Converted);
    let p = d.image.get(1, 0);
    assert!(
        close(p[0], p[1]) && close(p[1], p[2]),
        "stays neutral: {p:?}"
    );
    assert!(d.image.get(0, 0)[0] < p[0], "order preserved");
}

#[test]
fn garbage_profile_is_ignored_not_fatal() {
    let px = [10u8, 20, 30, 255];
    let d = decode(&png_with_icc(
        ExtendedColorType::Rgba8,
        1,
        1,
        &px,
        b"definitely not an ICC profile".to_vec(),
    ));
    assert!(
        matches!(d.color, ColorHandling::ProfileIgnored { .. }),
        "{:?}",
        d.color
    );
    assert!(close(d.image.get(0, 0)[2], srgb_to_linear(30.0 / 255.0)));
}

#[test]
fn truncated_files_are_errors_not_grey_images() {
    // #57: a half-downloaded file must fail, in every container we decode.
    let (w, h) = (48u32, 32u32);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg, 90)
        .write_image(&rgb, w, h, ExtendedColorType::Rgb8)
        .unwrap();
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&rgb, w, h, ExtendedColorType::Rgb8)
        .unwrap();
    let mut tiff = Cursor::new(Vec::new());
    TiffEncoder::new(&mut tiff)
        .write_image(&rgb, w, h, ExtendedColorType::Rgb8)
        .unwrap();
    let tiff = tiff.into_inner();
    for (name, full) in [("jpeg", &jpeg), ("png", &png), ("tiff", &tiff)] {
        assert!(
            decode_bytes(full, &DecodeLimits::default()).is_ok(),
            "{name}"
        );
        for frac in [0.3, 0.5, 0.8, 0.95] {
            let cut = (full.len() as f64 * frac) as usize;
            assert!(
                decode_bytes(&full[..cut], &DecodeLimits::default()).is_err(),
                "{name} cut at {frac}"
            );
        }
    }
}

#[test]
fn empty_file_says_so() {
    let e = decode_bytes(&[], &DecodeLimits::default()).unwrap_err();
    assert!(matches!(e, DecodeError::EmptyFile));
    assert!(e.to_string().contains("empty"));
}
