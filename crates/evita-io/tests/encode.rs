//! Export round trips and metadata handling. Synthetic images only.

use evita_core::ImageF32;
use evita_io::{
    DecodeLimits, EncodeError, EncodeOptions, ExifPolicy, Format, OutFormat, decode_bytes, encode,
    encode_file,
};

/// Smooth gradient in linear light, with an alpha ramp in the bottom half.
fn gradient(w: u32, h: u32, alpha: bool) -> ImageF32 {
    let mut img = ImageF32::new(w, h).unwrap();
    for y in 0..h {
        for x in 0..w {
            let a = if alpha && y >= h / 2 {
                x as f32 / (w - 1) as f32
            } else {
                1.0
            };
            img.set(
                x,
                y,
                [
                    x as f32 / (w - 1) as f32,
                    y as f32 / (h - 1) as f32,
                    0.25,
                    a,
                ],
            );
        }
    }
    img
}

/// Max difference in sRGB-encoded space (what the file can represent).
fn max_srgb_diff(a: &ImageF32, b: &ImageF32) -> f32 {
    use evita_core::color::linear_to_srgb;
    a.pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels().as_chunks::<4>().0.iter())
        .flat_map(|(p, q)| {
            (0..3)
                .map(move |c| (linear_to_srgb(p[c]) - linear_to_srgb(q[c])).abs())
                .chain([(p[3] - q[3]).abs()])
        })
        .fold(0.0, f32::max)
}

fn round_trip(img: &ImageF32, f: OutFormat) -> ImageF32 {
    let (bytes, _) = encode(img, f, &EncodeOptions::default()).unwrap();
    decode_bytes(&bytes, &DecodeLimits::default())
        .unwrap()
        .image
}

#[test]
fn sixteen_bit_formats_are_near_lossless() {
    let img = gradient(64, 32, true);
    for f in [OutFormat::Png16, OutFormat::Tiff16] {
        let d = max_srgb_diff(&img, &round_trip(&img, f));
        assert!(d <= 1.0 / 65535.0 + 1e-6, "{f:?}: {d}");
    }
}

#[test]
fn png8_is_within_one_code_value() {
    let img = gradient(64, 32, true);
    let d = max_srgb_diff(&img, &round_trip(&img, OutFormat::Png8));
    assert!(d <= 0.5 / 255.0 + 1e-4, "{d}");
}

#[test]
fn jpeg_is_close_and_drops_alpha() {
    let img = gradient(64, 32, true);
    let back = round_trip(&img, OutFormat::Jpeg { quality: 95 });
    assert!(back.pixels().as_chunks::<4>().0.iter().all(|p| p[3] == 1.0));
    let opaque = gradient(64, 32, false);
    let d = max_srgb_diff(
        &opaque,
        &round_trip(&opaque, OutFormat::Jpeg { quality: 95 }),
    );
    assert!(d < 0.03, "{d}");
}

#[test]
fn out_of_range_values_are_clamped_not_wrapped() {
    let mut img = ImageF32::new(2, 1).unwrap();
    img.set(0, 0, [-0.5, 2.0, f32::INFINITY, 1.0]);
    img.set(1, 0, [f32::NAN, 0.5, 1.5, 1.0]);
    let back = round_trip(&img, OutFormat::Png16);
    let p = back.get(0, 0);
    assert_eq!((p[0], p[1], p[2]), (0.0, 1.0, 1.0));
}

#[test]
fn embeds_srgb_profile() {
    // TIFF: image 0.25 refuses an ICC profile through the encoder trait, so TIFF
    // exports are untagged (readers treat untagged TIFF as sRGB). Revisit on upgrade.
    let img = gradient(8, 8, false);
    for f in [
        OutFormat::Jpeg { quality: 90 },
        OutFormat::Png8,
        OutFormat::Png16,
    ] {
        let (bytes, _) = encode(&img, f, &EncodeOptions::default()).unwrap();
        let d = decode_bytes(&bytes, &DecodeLimits::default()).unwrap();
        assert!(d.icc.is_some(), "{f:?} has no ICC profile");
    }
}

#[test]
fn bad_quality_is_rejected() {
    let img = gradient(4, 4, false);
    for q in [0, 101] {
        assert!(matches!(
            encode(
                &img,
                OutFormat::Jpeg { quality: q },
                &EncodeOptions::default()
            ),
            Err(EncodeError::Quality(_))
        ));
    }
}

/// EXIF with Orientation=6 and a GPS latitude (same layout as the unit-test sample).
fn exif_with_gps() -> Vec<u8> {
    let mut b = Vec::new();
    let le16 = |b: &mut Vec<u8>, v: u16| b.extend_from_slice(&v.to_le_bytes());
    let le32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    b.extend_from_slice(b"II");
    le16(&mut b, 42);
    le32(&mut b, 8);
    le16(&mut b, 2);
    for (tag, ty, count, val) in [(0x0112u16, 3u16, 1u32, 6u32), (0x8825, 4, 1, 38)] {
        le16(&mut b, tag);
        le16(&mut b, ty);
        le32(&mut b, count);
        le32(&mut b, val);
    }
    le32(&mut b, 0);
    le16(&mut b, 1);
    le16(&mut b, 2); // GPSLatitude
    le16(&mut b, 5);
    le32(&mut b, 3);
    le32(&mut b, 56);
    le32(&mut b, 0);
    for v in [52u32, 1, 31, 1, 4512, 100] {
        le32(&mut b, v);
    }
    b
}

#[test]
fn exif_policy_strips_location_by_default() {
    let img = gradient(16, 16, false);
    let lat = 4512u32.to_le_bytes();
    let opts = |exif| EncodeOptions {
        exif,
        source_exif: Some(exif_with_gps()),
    };
    let has_lat = |b: &[u8]| b.windows(4).any(|w| w == lat);

    let (b, r) = encode(
        &img,
        OutFormat::Jpeg { quality: 90 },
        &opts(ExifPolicy::default()),
    )
    .unwrap();
    assert!(r.exif_written && r.gps_removed);
    assert!(!has_lat(&b), "GPS survived the default policy");
    // Orientation reset: the decoder must not rotate the (already upright) pixels.
    let d = decode_bytes(&b, &DecodeLimits::default()).unwrap();
    assert_eq!(
        (d.orientation, d.image.width(), d.image.height()),
        (1, 16, 16)
    );

    let (b, r) = encode(&img, OutFormat::Png8, &opts(ExifPolicy::KeepAll)).unwrap();
    assert!(r.exif_written && !r.gps_removed && has_lat(&b));

    let (b, r) = encode(&img, OutFormat::Png8, &opts(ExifPolicy::Drop)).unwrap();
    assert!(!r.exif_written && !has_lat(&b));
}

#[test]
fn malformed_exif_is_dropped_rather_than_risking_location() {
    let img = gradient(8, 8, false);
    let mut bad = exif_with_gps();
    bad.truncate(60); // GPS data cut off
    let o = EncodeOptions {
        exif: ExifPolicy::KeepWithoutLocation,
        source_exif: Some(bad),
    };
    let (_, r) = encode(&img, OutFormat::Jpeg { quality: 90 }, &o).unwrap();
    assert!(!r.exif_written);
}

#[test]
fn encode_file_is_atomic_and_refuses_to_overwrite() {
    let dir = std::env::temp_dir().join(format!("evita-encode-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("out.png");
    let img = gradient(8, 8, false);
    encode_file(
        &img,
        &path,
        OutFormat::Png16,
        &EncodeOptions::default(),
        false,
    )
    .unwrap();
    let leftovers = |dir: &std::path::Path| {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".part"))
            .count()
    };
    assert_eq!(leftovers(&dir), 0);
    let d = evita_io::decode_file(&path, &DecodeLimits::default()).unwrap();
    assert_eq!(d.format, Format::Png);
    assert!(matches!(
        encode_file(
            &img,
            &path,
            OutFormat::Png16,
            &EncodeOptions::default(),
            false
        ),
        Err(EncodeError::Exists(_))
    ));
    encode_file(
        &img,
        &path,
        OutFormat::Png8,
        &EncodeOptions::default(),
        true,
    )
    .unwrap();
    assert_eq!(leftovers(&dir), 0);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn concurrent_writers_never_replace_each_other() {
    // #58: two `evita apply` runs into one folder both passed the "exists" check
    // and the second rename silently replaced the first file. Without
    // `overwrite`, exactly one writer may win; the rest get `Exists`.
    let dir = std::env::temp_dir().join(format!("evita-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for round in 0..20 {
        let path = dir.join(format!("out{round}.png"));
        let start = std::sync::Barrier::new(8);
        let wins: usize = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|i| {
                    let (path, start) = (&path, &start);
                    s.spawn(move || {
                        // Different content per writer, to tell them apart.
                        let img = gradient(8 + i, 8, false);
                        start.wait();
                        match encode_file(
                            &img,
                            path,
                            OutFormat::Png8,
                            &EncodeOptions::default(),
                            false,
                        ) {
                            Ok(_) => 1,
                            Err(EncodeError::Exists(_)) => 0,
                            Err(e) => panic!("{e}"),
                        }
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        assert_eq!(wins, 1, "round {round}");
    }
    let parts = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".part"))
        .count();
    assert_eq!(parts, 0);
    std::fs::remove_dir_all(&dir).ok();
}

/// Holding the destination open without delete sharing, as a virus scanner or
/// indexer does for a moment, makes Windows refuse to replace it.
#[cfg(windows)]
mod held_open {
    use super::*;
    use std::{
        fs, io,
        os::windows::fs::OpenOptionsExt,
        path::{Path, PathBuf},
        time::{Duration, Instant},
    };

    const FILE_SHARE_READ: u32 = 1;

    fn hold(path: &Path) -> fs::File {
        fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(path)
            .unwrap()
    }

    fn existing(name: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("evita-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("out.png");
        fs::write(&path, b"old").unwrap();
        (dir, path)
    }

    fn overwrite(path: &Path) -> Result<(), EncodeError> {
        let opts = EncodeOptions::default();
        encode_file(&gradient(8, 8, false), path, OutFormat::Png8, &opts, true).map(|_| ())
    }

    fn files(dir: &Path) -> usize {
        fs::read_dir(dir).unwrap().count()
    }

    #[test]
    fn overwrite_waits_for_a_brief_hold() {
        let (dir, path) = existing("brief-hold");
        let held = hold(&path);
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            drop(held);
        });
        let result = overwrite(&path);
        release.join().unwrap();
        result.unwrap();
        evita_io::decode_file(&path, &DecodeLimits::default()).unwrap();
        assert_eq!(files(&dir), 1, "no .part file left");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn overwrite_of_a_locked_file_fails_soon_and_cleanly() {
        let (dir, path) = existing("locked");
        let held = hold(&path);
        let start = Instant::now();
        let e = overwrite(&path).unwrap_err();
        // The wait is about half a second; the rest is slack for a busy machine.
        assert!(start.elapsed() < Duration::from_secs(5));
        let EncodeError::Io { source, .. } = e else {
            panic!("{e}");
        };
        assert_eq!(source.kind(), io::ErrorKind::PermissionDenied, "{source}");
        drop(held);
        assert_eq!(fs::read(&path).unwrap(), b"old", "the old file is intact");
        assert_eq!(files(&dir), 1, "no .part file left");
        fs::remove_dir_all(&dir).ok();
    }
}
