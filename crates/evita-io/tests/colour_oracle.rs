//! Wide-gamut decode vs an independent colour oracle (added after M1).
//!
//! The M1 session checked real Adobe RGB and Display P3 photos against LittleCMS
//! by hand. These tests do the same on synthetic images, in CI. The reference is
//! computed here from each space's published primaries, white point and tone
//! curve, with no CMS library, so it can't share a bug with the decoder.
//!
//! Both spaces and sRGB use the D65 white, so no chromatic adaptation is needed:
//! the ICC D50 round trip cancels out.

use evita_core::color::linear_to_srgb;
use evita_io::{ColorHandling, DecodeLimits, decode_bytes};
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

type Mat = [[f64; 3]; 3];

const D65: (f64, f64) = (0.3127, 0.3290);
const SRGB: [(f64, f64); 3] = [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)];
const P3: [(f64, f64); 3] = [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)];
const ADOBE: [(f64, f64); 3] = [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)];
/// Adobe RGB (1998) gamma, 563/256 as stored in its ICC curve.
const ADOBE_GAMMA: f64 = 563.0 / 256.0;

/// One /255 step in the encoded (display) domain.
const STEP: f64 = 1.0 / 255.0;

fn xyz(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

fn mul(m: &Mat, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

fn inverse(m: &Mat) -> Mat {
    let c = |r: usize, k: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    let det: f64 = (0..3).map(|k| m[0][k] * c(0, k)).sum();
    let mut inv = [[0.0; 3]; 3];
    for (r, row) in inv.iter_mut().enumerate() {
        for (k, v) in row.iter_mut().enumerate() {
            *v = c(k, r) / det; // adjugate is the transposed cofactor matrix
        }
    }
    inv
}

/// Linear RGB → XYZ for the given primaries and white (the standard derivation).
fn rgb_to_xyz(primaries: [(f64, f64); 3]) -> Mat {
    let cols = primaries.map(|(x, y)| xyz(x, y));
    let p: Mat = [0, 1, 2].map(|r| [cols[0][r], cols[1][r], cols[2][r]]);
    let s = mul(&inverse(&p), xyz(D65.0, D65.1));
    [0, 1, 2].map(|r| [0, 1, 2].map(|k| p[r][k] * s[k]))
}

fn srgb_decode(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_encode(l: f64) -> f64 {
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// Every combination of these 16-bit code values: neutrals, primaries,
/// secondaries, skin-like mixes, and the most saturated (out-of-sRGB) colours.
fn grid() -> Vec<[u16; 3]> {
    const LEVELS: [u16; 7] = [0, 2048, 9000, 20000, 32768, 50000, 65535];
    let mut px = Vec::new();
    for r in LEVELS {
        for g in LEVELS {
            for b in LEVELS {
                px.push([r, g, b]);
            }
        }
    }
    px
}

fn png16_with_icc(px: &[[u16; 3]], icc: Vec<u8>) -> Vec<u8> {
    let bytes: Vec<u8> = px.iter().flatten().flat_map(|v| v.to_ne_bytes()).collect();
    let mut out = Vec::new();
    let mut enc = PngEncoder::new(&mut out);
    enc.set_icc_profile(icc).unwrap();
    enc.write_image(&bytes, px.len() as u32, 1, ExtendedColorType::Rgb16)
        .unwrap();
    out
}

struct Report {
    max: f64,
    bias: [f64; 3],
    out_of_gamut: usize,
}

/// Decode the grid as `profile` and compare every pixel, in the display
/// domain, with the oracle's relative-colorimetric result (clipped to sRGB).
fn check(
    profile: moxcms::ColorProfile,
    primaries: [(f64, f64); 3],
    tone: fn(f64) -> f64,
) -> Report {
    let px = grid();
    let d = decode_bytes(
        &png16_with_icc(&px, profile.encode().unwrap()),
        &DecodeLimits::default(),
    )
    .unwrap();
    assert_eq!(d.color, ColorHandling::Converted);

    let to_srgb = {
        let a = rgb_to_xyz(primaries);
        let b = inverse(&rgb_to_xyz(SRGB));
        [0, 1, 2].map(|r| [0, 1, 2].map(|k| (0..3).map(|i| b[r][i] * a[i][k]).sum::<f64>()))
    };
    let mut rep = Report {
        max: 0.0,
        bias: [0.0; 3],
        out_of_gamut: 0,
    };
    for (i, code) in px.iter().enumerate() {
        let lin = code.map(|c| tone(f64::from(c) / 65535.0));
        let want_lin = mul(&to_srgb, lin);
        if want_lin.iter().any(|v| !(-1e-9..=1.0 + 1e-9).contains(v)) {
            rep.out_of_gamut += 1;
        }
        let want = want_lin.map(|v| srgb_encode(v.clamp(0.0, 1.0)));
        let got = d.image.get(i as u32, 0);
        for c in 0..3 {
            let g = f64::from(linear_to_srgb(got[c]));
            let diff = g - want[c];
            rep.max = rep.max.max(diff.abs());
            rep.bias[c] += diff / px.len() as f64;
            assert!(
                diff.abs() <= 0.5 * STEP,
                "code {code:?}: channel {c} got {g:.5}, oracle {:.5} (diff {:.2}/255)",
                want[c],
                diff / STEP
            );
        }
        assert!((got[3] - 1.0).abs() < 1e-6, "alpha untouched");
    }
    for (c, b) in rep.bias.iter().enumerate() {
        assert!(
            b.abs() <= 0.25 * STEP,
            "channel {c} is biased by {:.2}/255 on average (a colour cast)",
            b / STEP
        );
    }
    rep
}

#[test]
fn adobe_rgb_matches_the_oracle() {
    let rep = check(moxcms::ColorProfile::new_adobe_rgb(), ADOBE, |v| {
        v.powf(ADOBE_GAMMA)
    });
    eprintln!(
        "adobe rgb: max {:.2}/255, {} of {} colours outside sRGB",
        rep.max / STEP,
        rep.out_of_gamut,
        grid().len()
    );
    assert!(rep.out_of_gamut > 0, "grid must exercise gamut clipping");
}

#[test]
fn display_p3_matches_the_oracle() {
    let rep = check(moxcms::ColorProfile::new_display_p3(), P3, srgb_decode);
    eprintln!(
        "display p3: max {:.2}/255, {} of {} colours outside sRGB",
        rep.max / STEP,
        rep.out_of_gamut,
        grid().len()
    );
    assert!(rep.out_of_gamut > 0, "grid must exercise gamut clipping");
}

#[test]
fn oracle_self_check() {
    // The derived sRGB matrix must reproduce the published IEC 61966-2-1 one,
    // or the oracle itself is wrong.
    let m = rgb_to_xyz(SRGB);
    let published = [
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ];
    for r in 0..3 {
        for k in 0..3 {
            assert!((m[r][k] - published[r][k]).abs() < 2e-4, "{m:?}");
        }
    }
    // Identity round trip, and the white point maps to white.
    let w = mul(&inverse(&m), mul(&m, [1.0, 1.0, 1.0]));
    assert!(w.iter().all(|v| (v - 1.0).abs() < 1e-12));
    assert!((srgb_encode(srgb_decode(0.5)) - 0.5).abs() < 1e-12);
}
