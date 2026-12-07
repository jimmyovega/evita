//! Replays every minimised fuzz crash in fuzz/regressions/<target>/ (#33).
//! Each must succeed or return an error; a panic fails the test.

use evita_io::{DecodeLimits, decode_bytes, probe};
use moxcms::{ColorProfile, Layout, TransformOptions};
use std::{fs, path::PathBuf};

fn inputs(target: &str) -> Vec<Vec<u8>> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fuzz/regressions")
        .join(target);
    fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().is_some_and(|f| f != ".gitkeep"))
        .map(|p| fs::read(p).unwrap())
        .collect()
}

#[test]
fn decode_regressions_do_not_panic() {
    for bytes in inputs("decode") {
        let _ = probe(&bytes);
        let _ = decode_bytes(&bytes, &DecodeLimits::default());
    }
}

#[test]
fn icc_regressions_do_not_panic() {
    for bytes in inputs("icc") {
        if let Ok(p) = ColorProfile::new_from_slice(&bytes) {
            let _ = p.create_transform_16bit(
                Layout::Rgba,
                &ColorProfile::new_srgb(),
                Layout::Rgba,
                TransformOptions::default(),
            );
        }
    }
}

/// Same invariants as fuzz/fuzz_targets/exif.rs.
fn exif_invariants(data: &[u8]) {
    use evita_io::exif::{GpsStrip, reset_orientation, strip_gps};
    let mut b = data.to_vec();
    match strip_gps(&mut b) {
        GpsStrip::Malformed | GpsStrip::NoGps => assert_eq!(b, data, "unstripped chunk modified"),
        GpsStrip::Stripped => {
            let once = b.clone();
            assert_eq!(strip_gps(&mut b), GpsStrip::Stripped);
            assert_eq!(b, once);
        }
    }
    let _ = reset_orientation(&mut b);
}

#[test]
fn exif_seeds_regressions_and_mutations_hold_invariants() {
    let seeds = fuzz_files("seeds/exif");
    assert_eq!(seeds.len(), 3);
    for s in &seeds {
        let mut b = s.clone();
        assert_eq!(
            evita_io::exif::strip_gps(&mut b),
            evita_io::exif::GpsStrip::Stripped
        );
    }
    for r in seeds.iter().chain(&inputs("exif")) {
        exif_invariants(r);
    }
    // Deterministic mutations on stable; the nightly fuzzer goes much further.
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for s in &seeds {
        for _ in 0..5_000 {
            let mut m = s.clone();
            for _ in 0..1 + next() % 3 {
                let i = (next() as usize) % m.len();
                m[i] = match next() % 4 {
                    0 => 0,
                    1 => 0xff,
                    _ => next() as u8,
                };
            }
            exif_invariants(&m);
        }
    }
}

fn fuzz_files(sub: &str) -> Vec<Vec<u8>> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fuzz")
        .join(sub);
    fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().is_some_and(|f| f != ".gitkeep"))
        .map(|p| fs::read(p).unwrap())
        .collect()
}
