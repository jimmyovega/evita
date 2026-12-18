//! Helpers shared by the real-model tests.
#![allow(dead_code)]

pub mod tolerance;

use evita_ml::{BackendKind, testmodel::TestStore};
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ExtendedColorType, ImageEncoder, metadata::Orientation};

/// Stored pixels for EXIF orientation `code`: the inverse of what the decoder applies.
pub fn stored_for(upright: &DynamicImage, code: u8) -> DynamicImage {
    let inverse = match code {
        6 => 8,
        8 => 6,
        c => c,
    };
    let mut img = upright.clone();
    img.apply_orientation(Orientation::from_exif(inverse).unwrap());
    img
}

pub fn jpeg_with_orientation(img: &DynamicImage, orientation: u8) -> Vec<u8> {
    let rgb = img.to_rgb8();
    let mut jpg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpg, 95)
        .write_image(&rgb, rgb.width(), rgb.height(), ExtendedColorType::Rgb8)
        .unwrap();
    let mut app1 = vec![0xFF, 0xE1, 0x00, 0x22];
    app1.extend_from_slice(b"Exif\0\0MM\0\x2A\0\0\0\x08\0\x01");
    app1.extend_from_slice(&[0x01, 0x12, 0x00, 0x03, 0, 0, 0, 1]);
    app1.extend_from_slice(&u16::from(orientation).to_be_bytes());
    app1.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    let mut out = jpg[..2].to_vec();
    out.extend_from_slice(&app1);
    out.extend_from_slice(&jpg[2..]);
    out
}

/// CPU, plus EVITA_BACKEND when it names a GPU backend.
pub fn kinds() -> Vec<BackendKind> {
    let mut k = vec![BackendKind::Cpu];
    if let Ok(g) = BackendKind::from_env()
        && g != BackendKind::Cpu
    {
        k.push(g);
    }
    k
}

/// A model store with `half`'s local fp16 copy
/// (`models/cache/<half>.fp16.onnx`, made by models/convert/fp16.py) in place
/// of the fp32 model, plus the pinned fp32 `others` (#39). `None` when a file
/// is missing.
pub fn store_with_fp16(half: &str, others: &[&str]) -> Option<TestStore> {
    let cache = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cache");
    let Ok(h) = std::fs::read(cache.join(format!("{half}.fp16.onnx"))) else {
        eprintln!("skipped: no {half}.fp16.onnx; see models/convert/fp16.py");
        return None;
    };
    let mut files = vec![(half.to_owned(), h)];
    for o in others {
        files.push((
            (*o).to_owned(),
            std::fs::read(cache.join(format!("{o}.onnx"))).ok()?,
        ));
    }
    let refs: Vec<(&str, &[u8])> = files
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    Some(TestStore::new("fp16", &refs))
}
