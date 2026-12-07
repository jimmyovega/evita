//! Untrusted EXIF chunks (docs/security.md T1/T7, #33): GPS stripping and the
//! orientation reset must never panic, must never half-modify a chunk they
//! reject, and a stripped chunk must stay stripped.
#![no_main]

use evita_io::exif::{GpsStrip, reset_orientation, strip_gps};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = data.to_vec();
    match strip_gps(&mut b) {
        GpsStrip::Malformed => assert_eq!(b, data, "rejected chunk was modified"),
        GpsStrip::NoGps => assert_eq!(b, data, "chunk without GPS was modified"),
        GpsStrip::Stripped => {
            let once = b.clone();
            assert_eq!(strip_gps(&mut b), GpsStrip::Stripped);
            assert_eq!(b, once, "second strip changed bytes");
        }
    }
    let _ = reset_orientation(&mut b);
});
