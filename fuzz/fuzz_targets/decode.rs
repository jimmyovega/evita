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

/// rawler panics on some malformed RAWs; `evita_io::raw` catches those with
/// `catch_unwind` and returns an error. libFuzzer's panic hook aborts on *every*
/// panic, caught or not, so the campaign would stop at the first one. Let panics
/// raised inside rawler unwind to that handler; any other panic still aborts.
fn init() {
    let fuzzer_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let in_rawler = info
            .location()
            .is_some_and(|l| l.file().contains("/rawler-"));
        if !in_rawler {
            fuzzer_hook(info);
        }
    }));
}

fuzz_target!(init: init(), |data: &[u8]| {
    let _ = probe(data);
    let _ = decode_bytes(data, &LIMITS);
});
