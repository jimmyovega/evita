//! `evita apply` end to end, on synthetic images written by the encoder.

use evita_core::ImageF32;
use evita_io::{DecodeLimits, EncodeOptions, OutFormat, decode_file, encode};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("evita-apply-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A flat mid-grey 16-bit PNG (linear 0.2), so exposure is easy to check.
fn grey_png(path: &Path) {
    let mut img = ImageF32::new(24, 16).unwrap();
    for y in 0..16 {
        for x in 0..24 {
            img.set(x, y, [0.2, 0.2, 0.2, 1.0]);
        }
    }
    let (b, _) = encode(&img, OutFormat::Png16, &EncodeOptions::default()).unwrap();
    fs::write(path, b).unwrap();
}

fn evita(cwd: &Path, args: &[&str]) -> Output {
    // --cpu keeps the result independent of the machine's GPU; the GPU path is
    // covered by evita-effects' tests.
    Command::new(env!("CARGO_BIN_EXE_evita"))
        .arg("apply")
        .args(args)
        .current_dir(cwd)
        .output()
        .unwrap()
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

#[test]
fn exposure_is_applied_and_written() {
    let d = temp("exposure");
    grey_png(&d.join("a.png"));
    let out = evita(
        &d,
        &[
            "a.png",
            "-o",
            "out",
            "--exposure",
            "1",
            "--format",
            "png",
            "--cpu",
        ],
    );
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stdout).contains("(cpu,"), "{}", text(&out.stdout));
    let back = decode_file(&d.join("out/a.png"), &DecodeLimits::default()).unwrap();
    let p = back.image.get(3, 3);
    assert!((p[0] - 0.4).abs() < 1e-3, "{p:?}");
}

#[test]
fn preset_file_and_negative_exposure() {
    let d = temp("edits");
    grey_png(&d.join("a.png"));
    fs::write(
        d.join("e.json"),
        r#"{"version":1,"name":"t","ops":[{"effect":"blur.box","params":{"radius":2}},{"effect":"exposure","params":{"ev":1}}]}"#,
    )
    .unwrap();
    let out = evita(
        &d,
        &[
            "a.png",
            "-o",
            "out",
            "--preset",
            "e.json",
            "--exposure",
            "-1",
            "--cpu",
            "--format",
            "tiff",
        ],
    );
    assert!(out.status.success(), "{}", text(&out.stderr));
    let back = decode_file(&d.join("out/a.tif"), &DecodeLimits::default()).unwrap();
    assert!((back.image.get(0, 0)[0] - 0.2).abs() < 1e-3);
}

#[test]
fn bad_presets_fail_before_writing_anything() {
    let d = temp("bad");
    grey_png(&d.join("a.png"));
    for (json, want) in [
        (
            r#"{"version":1,"ops":[{"effect":"skin.nope"}]}"#,
            "unknown effect",
        ),
        (
            r#"{"version":1,"ops":[{"effect":"exposure","params":{"ev":99}}]}"#,
            "outside",
        ),
        (r#"{"version":7,"ops":[]}"#, "Update Evita"),
        (r#"{"ops":[]}"#, "unsupported version"),
        ("not json", "not a valid preset"),
    ] {
        fs::write(d.join("e.json"), json).unwrap();
        // `--edits` is the old name; it must keep working.
        let out = evita(&d, &["a.png", "-o", "out", "--edits", "e.json", "--cpu"]);
        assert!(!out.status.success());
        assert!(text(&out.stderr).contains(want), "{}", text(&out.stderr));
        assert!(!d.join("out").exists(), "wrote output for {json}");
    }
}

#[test]
fn refuses_to_overwrite_unless_asked() {
    let d = temp("overwrite");
    grey_png(&d.join("a.png"));
    let args = ["a.png", "-o", "out", "--cpu"];
    assert!(evita(&d, &args).status.success());
    let again = evita(&d, &args);
    assert!(!again.status.success());
    assert!(
        text(&again.stderr).contains("--overwrite"),
        "{}",
        text(&again.stderr)
    );
    assert!(
        evita(&d, &[&args[..], &["--overwrite"]].concat())
            .status
            .success()
    );
}

#[test]
fn refuses_to_write_over_its_input() {
    let d = temp("self");
    grey_png(&d.join("a.png"));
    let before = fs::read(d.join("a.png")).unwrap();
    let out = evita(
        &d,
        &[
            "a.png",
            "-o",
            ".",
            "--format",
            "png",
            "--overwrite",
            "--cpu",
        ],
    );
    assert!(!out.status.success());
    assert!(
        text(&out.stderr).contains("its own input"),
        "{}",
        text(&out.stderr)
    );
    assert_eq!(fs::read(d.join("a.png")).unwrap(), before);
}

#[test]
fn one_bad_input_does_not_stop_the_rest() {
    let d = temp("partial");
    grey_png(&d.join("good.png"));
    fs::write(d.join("bad.jpg"), b"not an image").unwrap();
    let out = evita(&d, &["bad.jpg", "good.png", "-o", "out", "--cpu"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(
        text(&out.stderr).contains("1 of 2 files failed"),
        "{}",
        text(&out.stderr)
    );
    assert!(d.join("out/good.jpg").is_file());
    assert!(!d.join("out/bad.jpg").exists());
}
