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
