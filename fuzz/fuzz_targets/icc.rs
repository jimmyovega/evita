//! Untrusted ICC profile bytes must parse or fail cleanly, and any profile that
//! parses must convert pixels to sRGB without panicking.
#![no_main]

use libfuzzer_sys::fuzz_target;
use moxcms::{ColorProfile, DataColorSpace, Layout, TransformOptions};

fuzz_target!(|data: &[u8]| {
    let Ok(p) = ColorProfile::new_from_slice(data) else {
        return;
    };
    let (layout, px): (Layout, Vec<u16>) = match p.color_space {
        DataColorSpace::Rgb => (Layout::Rgba, vec![0, 16384, 65535, 65535, 30000, 1, 2, 3]),
        DataColorSpace::Gray => (Layout::Gray, vec![0, 30000, 65535]),
        _ => return,
    };
    let dst = if layout == Layout::Rgba {
        Layout::Rgba
    } else {
        Layout::Rgb
    };
    if let Ok(t) = p.create_transform_16bit(
        layout,
        &ColorProfile::new_srgb(),
        dst,
        TransformOptions::default(),
    ) {
        let n = if layout == Layout::Rgba {
            px.len()
        } else {
            px.len() * 3
        };
        let mut out = vec![0u16; n];
        let _ = t.transform(&px, &mut out);
    }
});
