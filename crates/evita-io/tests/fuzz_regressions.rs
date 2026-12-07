//! Replays every minimised fuzz crash in fuzz/regressions/decode/ (#33).
//! Each must decode or return an error; a panic fails the test.

use evita_io::{DecodeLimits, decode_bytes, probe};
use std::{fs, path::PathBuf};

#[test]
fn fuzz_regressions_do_not_panic() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/regressions/decode");
    let mut n = 0;
    for e in fs::read_dir(&dir)
        .expect("fuzz/regressions/decode exists")
        .flatten()
    {
        let p = e.path();
        if p.file_name().is_some_and(|f| f == ".gitkeep") {
            continue;
        }
        let bytes = fs::read(&p).unwrap();
        let _ = probe(&bytes);
        let _ = decode_bytes(&bytes, &DecodeLimits::default());
        n += 1;
    }
    eprintln!("replayed {n} fuzz regression inputs");
}
