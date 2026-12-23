//! How a developed RAW compares with the camera's own JPEG preview inside the
//! same file (#113): `cargo run --release -p evita-io --example raw_look -- DIR`.
//! Prints aggregates over the folder only, never file names.

use evita_io::{DecodeLimits, decode_bytes};
use image::{ImageBuffer, Rgb, imageops};
use rawler::{decoders::RawDecodeParams, rawsource::RawSource};
use std::{path::PathBuf, sync::Mutex};

type Img = ImageBuffer<Rgb<f32>, Vec<f32>>;
/// Files compared, spread over the folder.
const FILES: usize = 12;
/// Long edge both are shrunk to: about what the editor shows when fitted.
const LONG: u32 = 1400;
const NAMES: [&str; 8] = [
    "mean brightness, RAW",
    "mean brightness, JPEG",
    "overall contrast, RAW / JPEG",
    "medium-scale contrast, RAW / JPEG",
    "fine detail, RAW / JPEG",
    "colourfulness, RAW / JPEG",
    "highlights (99th percentile), RAW",
    "highlights (99th percentile), JPEG",
];

fn encode(v: f32) -> f32 {
    evita_core::color::linear_to_srgb(v.clamp(0.0, 1.0))
}

/// Area-averaged shrink to `LONG`.
fn shrink(i: Img) -> Img {
    let s = LONG as f32 / i.width().max(i.height()) as f32;
    if s >= 1.0 {
        return i;
    }
    let to = |v: u32| (v as f32 * s).round() as u32;
    imageops::resize(
        &i,
        to(i.width()),
        to(i.height()),
        imageops::FilterType::Triangle,
    )
}

/// Mean, contrast, medium-scale contrast, fine detail, colourfulness, p99.
fn stats(i: &Img) -> [f64; 6] {
    let luma = ImageBuffer::from_fn(i.width(), i.height(), |x, y| {
        let p = i.get_pixel(x, y).0;
        image::Luma([0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]])
    });
    let blur = |s: f32| imageops::blur(&luma, s);
    let n = luma.len() as f64;
    let rms = |a: &[f32], b: &[f32]| {
        let sum: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
        (sum / n).sqrt()
    };
    let mean = luma.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
    let sd = (luma
        .iter()
        .map(|v| (f64::from(*v) - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    let chroma = i
        .pixels()
        .map(|p| {
            f64::from(
                p.0.iter().copied().fold(0.0, f32::max) - p.0.iter().copied().fold(1.0, f32::min),
            )
        })
        .sum::<f64>()
        / n;
    let mut v: Vec<f32> = luma.iter().copied().collect();
    let k = v.len() * 99 / 100;
    let p99 = *v.select_nth_unstable_by(k, f32::total_cmp).1;
    [
        mean,
        sd,
        rms(&blur(3.0), &blur(8.0)),
        rms(&luma, &blur(0.8)),
        chroma,
        f64::from(p99),
    ]
}

fn compare(bytes: &[u8]) -> Option<([f64; 8], f64)> {
    let t = std::time::Instant::now();
    let d = decode_bytes(bytes, &DecodeLimits::default()).ok()?;
    let secs = t.elapsed().as_secs_f64();
    let rgb = d
        .image
        .pixels()
        .chunks(4)
        .flat_map(|p| [encode(p[0]), encode(p[1]), encode(p[2])]);
    let raw = Img::from_raw(d.image.width(), d.image.height(), rgb.collect())?;
    let src = RawSource::new_from_slice(bytes);
    let dec = rawler::get_decoder(&src).ok()?;
    let params = RawDecodeParams::default();
    let full = dec.full_image(&src, &params).ok().flatten();
    let jpeg = full.or_else(|| dec.preview_image(&src, &params).ok().flatten())?;
    let (r, j) = (stats(&shrink(raw)), stats(&shrink(jpeg.into_rgb32f())));
    let q = |i: usize| r[i] / j[i].max(1e-9);
    Some(([r[0], j[0], q(1), q(2), q(3), q(4), r[5], j[5]], secs))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

fn main() {
    let dir = std::env::args().nth(1).expect("usage: raw_look DIR");
    let (mut files, mut dirs) = (Vec::new(), vec![PathBuf::from(dir)]);
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                dirs.push(p);
            } else {
                let ext = p.extension().map(|x| x.to_ascii_lowercase());
                if ext.is_some_and(|x| {
                    ["arw", "cr2", "cr3", "nef", "dng", "rw2"]
                        .iter()
                        .any(|k| x == *k)
                }) {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    let step = files.len().div_ceil(FILES).max(1);
    let work = Mutex::new(files.into_iter().step_by(step));
    let rows = Mutex::new(Vec::new());
    // Two at a time: a developed 24 MP photo takes several hundred MB.
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                loop {
                    let Some(p) = work.lock().unwrap().next() else {
                        break;
                    };
                    if let Some(r) = std::fs::read(p).ok().and_then(|b| compare(&b)) {
                        rows.lock().unwrap().push(r);
                    }
                }
            });
        }
    });
    let rows = rows.into_inner().unwrap();
    println!("{} RAW files, medians at {LONG} px:", rows.len());
    for (i, n) in NAMES.iter().enumerate() {
        println!(
            "  {n}: {:.2}",
            median(rows.iter().map(|r| r.0[i]).collect())
        );
    }
    println!(
        "  decode: {:.2} s (two at a time)",
        median(rows.iter().map(|r| r.1).collect())
    );
}
