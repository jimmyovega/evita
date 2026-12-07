//! Untrusted project and preset files (docs/security.md T2, #34) must parse or
//! fail cleanly. Anything that parses must re-serialise and parse back equal.
#![no_main]

use evita_core::{Preset, Project};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(p) = Project::from_json(data) {
        let again = Project::from_json(p.to_json().as_bytes()).expect("own output parses");
        assert_eq!(again, p);
        for i in 0..p.images.len().min(8) {
            // Path confinement on arbitrary strings must not panic.
            let _ = p.resolve_source(i, std::path::Path::new("proj"), &[]);
        }
    }
    if let Ok(p) = Preset::from_json(data) {
        let again = Preset::from_json(p.to_json().as_bytes()).expect("own output parses");
        assert_eq!(again, p);
    }
});
