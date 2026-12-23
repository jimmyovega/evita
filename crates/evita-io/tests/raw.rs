//! Camera RAW tests. A synthetic linear DNG is generated in memory with rawler's own
//! writer; real camera files are only read locally from tests/fixtures/private/
//! (never committed), and only aggregate results are printed.

use evita_io::{ColorHandling, DecodeError, DecodeLimits, Format, decode_bytes, probe};
use rawler::{
    dng::{DNG_VERSION_V1_4, DngCompression, writer::DngWriter},
    formats::tiff::{Rational, SRational},
    imgop::xyz::Illuminant,
};
use std::{fs, io::Cursor, path::PathBuf};

/// XYZ(D65) → linear sRGB, so the "camera" space equals sRGB.
const XYZ_TO_SRGB: [f32; 9] = [
    3.2406, -1.5372, -0.4986, -0.9689, 1.8758, 0.0415, 0.0557, -0.2040, 1.0570,
];

/// Linear RGB DNG: left half neutral grey at `grey`, right half saturated red.
fn synthetic_dng(w: usize, h: usize, grey: u16) -> Vec<u8> {
    let mut px = Vec::with_capacity(w * h * 3);
    for _y in 0..h {
        for x in 0..w {
            px.extend_from_slice(&if x < w / 2 {
                [grey, grey, grey]
            } else {
                [50_000, 5_000, 5_000]
            });
        }
    }
    let mut buf = Cursor::new(Vec::new());
    let mut dng = DngWriter::new(&mut buf, DNG_VERSION_V1_4).unwrap();
    let m: Vec<SRational> = XYZ_TO_SRGB
        .iter()
        .map(|v| SRational::new((v * 10_000.0) as i32, 10_000))
        .collect();
    dng.color_matrix(1, Illuminant::D65, m);
    dng.as_shot_neutral([Rational { n: 1, d: 1 }; 3]);
    let mut sub = dng.subframe(0);
    sub.rgb_image_u16(&px, w, h, DngCompression::Uncompressed, 1)
        .unwrap();
    sub.finalize().unwrap();
    dng.close().unwrap();
    buf.into_inner()
}

#[test]
fn synthetic_dng_is_detected_and_developed_to_linear_light() {
    let bytes = synthetic_dng(16, 8, 32_768);
    let p = probe(&bytes).unwrap();
    assert_eq!((p.format, p.width, p.height), (Format::Raw, 16, 8));

    let d = decode_bytes(&bytes, &DecodeLimits::default()).unwrap();
    assert_eq!(d.format, Format::Raw);
    assert_eq!(d.color, ColorHandling::RawDeveloped);
    assert_eq!((d.image.width(), d.image.height()), (16, 8));

    let grey = d.image.get(2, 4);
    let spread = grey[0].max(grey[1]).max(grey[2]) - grey[0].min(grey[1]).min(grey[2]);
    assert!(spread < 0.02, "neutral stays neutral: {grey:?}");
    assert!(
        grey[1] > 0.2 && grey[1] < 0.8,
        "mid grey stays mid: {grey:?}"
    );
    assert_eq!(grey[3], 1.0);
    assert!(
        grey[1] > 0.6,
        "the default look brightens midtones (#113): {grey:?}"
    );

    let red = d.image.get(12, 4);
    assert!(red[0] > 2.0 * red[1], "red stays red: {red:?}");
}

#[test]
fn raw_respects_decode_limits() {
    let bytes = synthetic_dng(16, 8, 1000);
    let tight = DecodeLimits {
        max_pixels: 100,
        ..DecodeLimits::default()
    };
    assert!(matches!(
        decode_bytes(&bytes, &tight),
        Err(DecodeError::TooLarge { pixels: 128, .. })
    ));
}

#[test]
fn truncated_raw_errors_without_panicking() {
    let full = synthetic_dng(32, 32, 20_000);
    for cut in [16, 64, 200, full.len() / 2, full.len() - 10] {
        // Any outcome but a panic is fine; most cuts fail detection or decoding.
        let _ = decode_bytes(&full[..cut], &DecodeLimits::default());
    }
}

#[test]
fn plain_tiff_is_not_mistaken_for_raw() {
    use image::{ExtendedColorType, ImageEncoder, codecs::tiff::TiffEncoder};
    let mut tif = Cursor::new(Vec::new());
    TiffEncoder::new(&mut tif)
        .write_image(&[9u8; 4 * 4 * 3], 4, 4, ExtendedColorType::Rgb8)
        .unwrap();
    assert_eq!(probe(tif.get_ref()).unwrap().format, Format::Tiff);
}

/// Decodes the user's own RAW files from tests/fixtures/private/ when present.
/// Local only (the folder is git-ignored); prints counts, never file names.
#[test]
fn private_raw_files_decode_when_present() {
    const RAW_EXT: &[&str] = &[
        "dng", "cr2", "cr3", "nef", "arw", "raf", "orf", "rw2", "pef", "srw",
    ];
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/private");
    let mut files = Vec::new();
    let mut stack = vec![dir];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| RAW_EXT.contains(&x.to_ascii_lowercase().as_str()))
            {
                files.push(p);
            }
        }
    }
    if files.is_empty() {
        eprintln!("skipped: no private RAW files");
        return;
    }
    let (mut ok, mut failed) = (0, Vec::new());
    for p in &files {
        match evita_io::decode_file(p, &DecodeLimits::default()) {
            Ok(_) => ok += 1,
            Err(e) => failed.push(e.to_string()),
        }
    }
    eprintln!("private RAW: {ok} decoded, {} failed", failed.len());
    for f in &failed {
        eprintln!("  {f}");
    }
    assert!(
        failed.is_empty(),
        "{} private RAW file(s) failed",
        failed.len()
    );
}
