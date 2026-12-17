//! Runs the real `evita` binary. Regression tests for M0 exploratory issues #1 and #4.

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

const MANIFEST: &str = "[[model]]\nname = \"a\"\ntask = \"t\"\nmilestone = \"M3\"\nsource = \"s\"\nlicense = \"MIT\"\nredistribute = true\nhosting = \"upstream\"\nstatus = \"planned\"\n";

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("evita-cli-it-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn run(exe: &Path, cwd: &Path, args: &[&str]) -> Output {
    // Linux: a binary we just copied can still be open for writing in a child
    // that another test thread forked meanwhile; exec then fails with
    // "Text file busy" (ETXTBSY) until that child execs. Retry briefly.
    let mut tries = 0;
    loop {
        match Command::new(exe).args(args).current_dir(cwd).output() {
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && tries < 50 => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            r => return r.unwrap(),
        }
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// #1: an unpacked release works when run from any folder.
#[test]
fn finds_manifest_next_to_the_executable() {
    let pkg = temp("pkg");
    let exe = pkg.join(Path::new(env!("CARGO_BIN_EXE_evita")).file_name().unwrap());
    fs::copy(env!("CARGO_BIN_EXE_evita"), &exe).unwrap();
    fs::create_dir_all(pkg.join("models")).unwrap();
    fs::write(pkg.join("models/manifest.toml"), MANIFEST).unwrap();

    let elsewhere = temp("elsewhere");
    let out = run(&exe, &elsewhere, &["models"]);
    assert!(out.status.success(), "stderr: {}", text(&out.stderr));
    assert!(text(&out.stdout).contains("planned"));
}

/// #1: with no manifest anywhere, the error lists the places it looked.
#[test]
fn missing_manifest_lists_places_tried() {
    let cwd = temp("nomanifest");
    let out = run(Path::new(env!("CARGO_BIN_EXE_evita")), &cwd, &["models"]);
    assert!(!out.status.success());
    let err = text(&out.stderr);
    assert!(err.contains("no model manifest found"), "{err}");
    assert!(err.contains("--manifest"), "{err}");
}

/// #4: a missing or corrupt manifest prints its cause once.
#[test]
fn errors_print_their_cause_once() {
    let dir = temp("errors");
    let exe = Path::new(env!("CARGO_BIN_EXE_evita"));

    let missing = dir.join("missing.toml");
    let out = run(
        exe,
        &dir,
        &["models", "--manifest", missing.to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(1));
    let err = text(&out.stderr);
    assert!(err.contains("reading"), "{err}");
    assert_eq!(err.matches("os error").count(), 1, "{err}");

    let corrupt = dir.join("corrupt.toml");
    fs::write(&corrupt, "[[model]]\nname = \"x\"\ntask = \n").unwrap();
    let out = run(
        exe,
        &dir,
        &["models", "--manifest", corrupt.to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(1));
    let err = text(&out.stderr);
    assert_eq!(err.matches("TOML parse error").count(), 1, "{err}");
}

/// #4: an empty manifest says so instead of printing nothing.
#[test]
fn empty_manifest_says_no_models() {
    let dir = temp("empty");
    let empty = dir.join("empty.toml");
    fs::write(&empty, "").unwrap();
    let out = run(
        Path::new(env!("CARGO_BIN_EXE_evita")),
        &dir,
        &["models", "--manifest", empty.to_str().unwrap()],
    );
    assert!(out.status.success());
    assert!(
        text(&out.stdout).contains("no models in"),
        "{}",
        text(&out.stdout)
    );
}
