//! Helpers shared by the real-model tests.
#![allow(dead_code)]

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
