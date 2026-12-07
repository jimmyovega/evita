//! Writes small synthetic JPEG, PNG and TIFF files as a fuzzing seed corpus.
//! Usage: cargo run -p evita-io --example fuzz_seeds -- <out-dir>

use image::{
    ExtendedColorType, ImageEncoder,
    codecs::{jpeg::JpegEncoder, png::PngEncoder, tiff::TiffEncoder},
};
use std::{fs, io::Cursor, path::PathBuf};

fn main() -> std::io::Result<()> {
    let out = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: fuzz_seeds <out-dir>"),
    );
    fs::create_dir_all(&out)?;
    let gradient: Vec<u8> = (0..16 * 16 * 3).map(|i| (i * 7 % 256) as u8).collect();
    let rgba: Vec<u8> = (0..8 * 8 * 4).map(|i| (i * 13 % 256) as u8).collect();

    let mut jpg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpg, 75)
        .write_image(&gradient, 16, 16, ExtendedColorType::Rgb8)
        .unwrap();
    fs::write(out.join("seed-jpeg"), &jpg)?;

    for (name, ty, data, w) in [
        ("seed-png-rgb8", ExtendedColorType::Rgb8, &gradient, 16),
        ("seed-png-rgba8", ExtendedColorType::Rgba8, &rgba, 8),
    ] {
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(data, w, w, ty)
            .unwrap();
        fs::write(out.join(name), &png)?;
    }

    let mut tif = Cursor::new(Vec::new());
    TiffEncoder::new(&mut tif)
        .write_image(&gradient, 16, 16, ExtendedColorType::Rgb8)
        .unwrap();
    fs::write(out.join("seed-tiff"), tif.get_ref())?;
    println!("wrote 4 seeds to {}", out.display());
    Ok(())
}
