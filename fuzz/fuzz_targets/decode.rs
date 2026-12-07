//! Any byte string must decode or return an error, never panic, hang or blow memory.
//! Tight limits keep each iteration small; the limit check itself is under test too.
#![no_main]

use evita_io::{DecodeLimits, decode_bytes, probe};
use libfuzzer_sys::fuzz_target;

const LIMITS: DecodeLimits = DecodeLimits {
    max_dimension: 4096,
    max_pixels: 4_000_000,
    max_decoder_alloc: 256 * 1024 * 1024,
};

fuzz_target!(|data: &[u8]| {
    let _ = probe(data);
    let _ = decode_bytes(data, &LIMITS);
});
