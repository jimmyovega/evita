//! Automated versions of the M1 exploratory checks (docs/test-plan.md, "Added
//! after M1"): export headers, exposure extremes, unsupported formats, and GPU vs
//! CPU vs software-adapter parity. Inputs are synthetic; nothing here is a photo.

use evita_core::{ImageF32, color::linear_to_srgb};
use evita_io::{ColorHandling, DecodeLimits, EncodeOptions, OutFormat, decode_file, encode};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("evita-gate-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn evita(cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_evita"));
    cmd.arg("apply").args(args).current_dir(cwd);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn ok(out: &Output) {
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        text(&out.stdout),
        text(&out.stderr)
    );
}

/// A varied 16-bit PNG: gradients in every channel plus a block of true black.
fn pattern_png(path: &Path, w: u32, h: u32) {
    let mut img = ImageF32::new(w, h).unwrap();
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let px = if x < 4 && y < 4 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                [fx, fy * fy, (fx * 7.0 + fy * 3.0).fract(), 1.0]
            };
            img.set(x, y, px);
        }
    }
    let (b, _) = encode(&img, OutFormat::Png16, &EncodeOptions::default()).unwrap();
    fs::write(path, b).unwrap();
}

fn load(path: &Path) -> ImageF32 {
    decode_file(path, &DecodeLimits::default()).unwrap().image
}

/// Largest per-channel difference, in the display (sRGB-encoded) domain.
fn max_display_diff(a: &ImageF32, b: &ImageF32) -> f32 {
    assert_eq!((a.width(), a.height()), (b.width(), b.height()));
    a.pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels().as_chunks::<4>().0)
        .flat_map(|(p, q)| (0..3).map(move |c| (linear_to_srgb(p[c]) - linear_to_srgb(q[c])).abs()))
        .fold(0.0, f32::max)
}

// ---- export headers -------------------------------------------------------

fn png_chunks(b: &[u8]) -> Vec<[u8; 4]> {
    assert_eq!(&b[..8], b"\x89PNG\r\n\x1a\n", "not a PNG");
    let mut at = 8;
    let mut names = Vec::new();
    while at + 8 <= b.len() {
        let len = u32::from_be_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        names.push(b[at + 4..at + 8].try_into().unwrap());
        at += 12 + len;
    }
    names
}

/// TIFF tag values of type SHORT, read straight from the IFD.
fn tiff_shorts(b: &[u8], tag: u16) -> Vec<u16> {
    let le = match &b[..4] {
        b"II*\0" => true,
        b"MM\0*" => false,
        other => panic!("not a TIFF: {other:?}"),
    };
    let u16_at = |i: usize| {
        let v = [b[i], b[i + 1]];
        if le {
            u16::from_le_bytes(v)
        } else {
            u16::from_be_bytes(v)
        }
    };
    let u32_at = |i: usize| {
        let v = [b[i], b[i + 1], b[i + 2], b[i + 3]];
        if le {
            u32::from_le_bytes(v)
        } else {
            u32::from_be_bytes(v)
        }
    };
    let ifd = u32_at(4) as usize;
    for e in 0..usize::from(u16_at(ifd)) {
        let at = ifd + 2 + e * 12;
        if u16_at(at) != tag {
            continue;
        }
        assert_eq!(u16_at(at + 2), 3, "tag {tag} is not SHORT");
        let n = u32_at(at + 4) as usize;
        let base = if n * 2 <= 4 {
            at + 8
        } else {
            u32_at(at + 8) as usize
        };
        return (0..n).map(|i| u16_at(base + i * 2)).collect();
    }
    panic!("TIFF tag {tag} missing")
}

#[test]
fn export_formats_have_expected_headers() {
    let d = temp("headers");
    pattern_png(&d.join("in.png"), 24, 16);
    for (format, dir) in [("png", "p16"), ("png8", "p8"), ("tiff", "t"), ("jpg", "j")] {
        ok(&evita(
            &d,
            &["in.png", "-o", dir, "--format", format, "--cpu"],
            &[],
        ));
    }

    // 16-bit PNG: IHDR bit depth 16, colour type 2 (RGB), sRGB iCCP before IDAT.
    let p16 = fs::read(d.join("p16/in.png")).unwrap();
    assert_eq!((p16[24], p16[25]), (16, 2), "PNG depth / colour type");
    let chunks = png_chunks(&p16);
    let iccp = chunks
        .iter()
        .position(|c| c == b"iCCP")
        .expect("no iCCP chunk");
    let idat = chunks.iter().position(|c| c == b"IDAT").expect("no IDAT");
    assert!(iccp < idat, "iCCP must precede IDAT");
    let back = decode_file(&d.join("p16/in.png"), &DecodeLimits::default()).unwrap();
    assert_eq!(
        back.color,
        ColorHandling::SrgbTagged,
        "embedded profile is sRGB"
    );

    // 8-bit PNG.
    let p8 = fs::read(d.join("p8/in.png")).unwrap();
    assert_eq!((p8[24], p8[25]), (8, 2), "png8 depth / colour type");
    assert!(png_chunks(&p8).contains(b"iCCP"));

    // 16-bit TIFF: 3 samples of 16 bits, RGB photometric. (Untagged: known gap.)
    let t = fs::read(d.join("t/in.tif")).unwrap();
    assert_eq!(tiff_shorts(&t, 258), [16, 16, 16], "BitsPerSample");
    assert_eq!(tiff_shorts(&t, 277), [3], "SamplesPerPixel");
    assert_eq!(tiff_shorts(&t, 262), [2], "PhotometricInterpretation RGB");

    // JPEG: 8-bit baseline with an embedded ICC profile.
    let j = fs::read(d.join("j/in.jpg")).unwrap();
    assert_eq!(&j[..2], [0xFF, 0xD8], "JPEG SOI");
    assert!(j.windows(12).any(|w| w == b"ICC_PROFILE\0"), "no ICC APP2");
}

// ---- exposure extremes ----------------------------------------------------

#[test]
fn exposure_extremes_match_the_analytic_result() {
    let d = temp("exposure");
    pattern_png(&d.join("in.png"), 32, 24);
    let input = load(&d.join("in.png")); // exactly what the CLI reads
    for (ev, dir) in [(10.0f32, "plus"), (-10.0, "minus")] {
        let arg = format!("--exposure={ev}");
        ok(&evita(
            &d,
            &["in.png", "-o", dir, &arg, "--format", "png", "--cpu"],
            &[],
        ));
        let got = load(&d.join(dir).join("in.png"));
        let mut want = input.clone();
        let gain = ev.exp2();
        for p in want.pixels_mut().as_chunks_mut::<4>().0 {
            for v in &mut p[..3] {
                *v = (*v * gain).clamp(0.0, 1.0);
            }
        }
        // 16-bit output: allow two 16-bit steps in the display domain.
        let diff = max_display_diff(&got, &want);
        assert!(
            diff <= 2.0 / 65535.0,
            "ev {ev}: {:.1}/65535 off",
            diff * 65535.0
        );
        // True black stays black; no wrap-around in the brightest pixels.
        assert_eq!(got.get(1, 1)[..3], [0.0, 0.0, 0.0], "ev {ev}: black moved");
    }
    let plus = load(&d.join("plus/in.png"));
    let white = plus
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[..3].iter().all(|&v| v >= 0.999))
        .count();
    assert!(
        white * 10 > (32 * 24) * 8,
        "+10 EV should clip most pixels to white"
    );
}

// ---- unsupported formats --------------------------------------------------

#[test]
fn webp_is_decoded() {
    // #62: WebP is supported since M2. The smallest lossless WebP (1x1).
    let d = temp("webp");
    let mut webp = Vec::new();
    webp.extend_from_slice(b"RIFF");
    webp.extend_from_slice(&26u32.to_le_bytes());
    webp.extend_from_slice(b"WEBPVP8L");
    webp.extend_from_slice(&14u32.to_le_bytes());
    webp.extend_from_slice(&[
        0x2F, 0, 0, 0, 0x10, 0x07, 0x10, 0x11, 0x11, 0x88, 0x88, 0xFE, 0x07, 0,
    ]);
    fs::write(d.join("tiny.webp"), &webp).unwrap();
    let out = evita(&d, &["tiny.webp", "-o", "out", "--cpu"], &[]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert!(d.join("out/tiny.jpg").is_file());
}

#[test]
fn unsupported_format_is_refused_with_a_clear_message() {
    let d = temp("gif");
    fs::write(d.join("anim.gif"), b"GIF89a     ;").unwrap();
    let out = evita(&d, &["anim.gif", "-o", "out", "--cpu"], &[]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    let err = text(&out.stderr);
    assert!(err.contains("not a supported image format"), "{err}");
    assert!(
        err.contains("JPEG, PNG, TIFF, WebP or camera RAW"),
        "names what is supported: {err}"
    );
    let written = fs::read_dir(d.join("out")).map(|r| r.count()).unwrap_or(0);
    assert_eq!(written, 0, "nothing may be written");
}

// ---- render-path parity ---------------------------------------------------

#[test]
fn gpu_cpu_and_software_outputs_agree() {
    let d = temp("parity");
    pattern_png(&d.join("in.png"), 61, 37);
    fs::write(
        d.join("p.json"),
        r#"{"version": 1, "name": "parity", "ops": [
            {"effect": "exposure", "params": {"ev": 0.7}},
            {"effect": "blur.box", "params": {"radius": 3}}]}"#,
    )
    .unwrap();
    let common = ["in.png", "--preset", "p.json", "--format", "png"];
    let run = |dir: &str, extra: &[&str], env: &[(&str, &str)]| {
        let mut args = common.to_vec();
        args.extend_from_slice(&["-o", dir]);
        args.extend_from_slice(extra);
        let out = evita(&d, &args, env);
        ok(&out);
        eprintln!("{dir}: {}", text(&out.stdout).trim());
        load(&d.join(dir).join("in.png"))
    };
    let default = run("default", &[], &[]);
    let cpu = run("cpu", &["--cpu"], &[]);
    let software = run("software", &[], &[("EVITA_GPU_SOFTWARE", "1")]);
    for (name, img) in [("default", &default), ("software", &software)] {
        let diff = max_display_diff(img, &cpu);
        assert!(
            diff <= 1.0 / 255.0,
            "{name} vs cpu: {:.2}/255",
            diff * 255.0
        );
    }
}
