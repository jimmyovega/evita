//! Model integrity (issue #36, docs/security.md T3): only bytes matching the
//! manifest's SHA-256 pin ever reach a backend.

use evita_ml::{Manifest, ModelError, ModelStore};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const MODEL: &[u8] = b"\x08\x07fake-onnx-model-bytes-for-integrity-tests";

fn setup(tag: &str) -> (ModelStore, PathBuf) {
    let dir = std::env::temp_dir().join(format!("evita-ml-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let sha = format!("{:x}", Sha256::digest(MODEL));
    let manifest = Manifest::parse(&format!(
        r#"
[[model]]
name = "tiny"
task = "test"
milestone = "M1"
source = "test"
license = "MIT"
redistribute = true
hosting = "upstream"
status = "ready"
url = "https://example.invalid/tiny.onnx"
sha256 = "{sha}"

[[model]]
name = "later"
task = "test"
milestone = "M3"
source = "test"
license = "MIT"
redistribute = true
hosting = "upstream"
status = "planned"
"#
    ))
    .unwrap();
    (ModelStore::new(manifest, &dir), dir)
}

fn expect_err(store: &ModelStore, name: &str) -> ModelError {
    store.load(name).expect_err("must be refused")
}

#[test]
fn intact_model_loads_with_the_hashed_bytes() {
    let (store, dir) = setup("ok");
    fs::write(dir.join("tiny.onnx"), MODEL).unwrap();
    let m = store.load("tiny").unwrap();
    assert_eq!(m.name(), "tiny");
    assert_eq!(m.bytes(), MODEL);
    assert_eq!(m.sha256(), format!("{:x}", Sha256::digest(MODEL)));
    fs::remove_dir_all(dir).ok();
}

#[test]
fn one_flipped_byte_is_refused() {
    let (store, dir) = setup("flip");
    for i in [0, MODEL.len() / 2, MODEL.len() - 1] {
        let mut bad = MODEL.to_vec();
        bad[i] ^= 0x01;
        fs::write(dir.join("tiny.onnx"), &bad).unwrap();
        let e = expect_err(&store, "tiny");
        assert!(matches!(e, ModelError::Mismatch { .. }), "byte {i}: {e}");
        let msg = e.to_string();
        assert!(msg.contains("`tiny`"), "names the model: {msg}");
        assert!(
            msg.contains("cargo xtask fetch-models"),
            "names the fix: {msg}"
        );
    }
    fs::remove_dir_all(dir).ok();
}

#[test]
fn truncated_and_empty_models_are_refused() {
    let (store, dir) = setup("trunc");
    for n in [0, 1, MODEL.len() - 1] {
        fs::write(dir.join("tiny.onnx"), &MODEL[..n]).unwrap();
        let e = expect_err(&store, "tiny");
        assert!(matches!(e, ModelError::Mismatch { .. }), "len {n}: {e}");
        assert!(e.to_string().contains("cargo xtask fetch-models"));
    }
    // Appended bytes (e.g. a payload glued onto a valid model) fail too.
    fs::write(dir.join("tiny.onnx"), [MODEL, b"extra"].concat()).unwrap();
    assert!(matches!(
        expect_err(&store, "tiny"),
        ModelError::Mismatch { .. }
    ));
    fs::remove_dir_all(dir).ok();
}

#[test]
fn missing_model_names_the_fix() {
    let (store, dir) = setup("missing");
    let e = expect_err(&store, "tiny");
    assert!(matches!(e, ModelError::Missing { .. }), "{e}");
    let msg = e.to_string();
    assert!(
        msg.contains("`tiny`") && msg.contains("cargo xtask fetch-models"),
        "{msg}"
    );
    fs::remove_dir_all(dir).ok();
}

#[test]
fn unknown_and_planned_models_are_refused() {
    let (store, dir) = setup("names");
    assert!(matches!(expect_err(&store, "nope"), ModelError::Unknown(_)));
    assert!(matches!(
        expect_err(&store, "later"),
        ModelError::NotReady(_)
    ));
    // Even if a file sits in the cache under that name, a planned model has no pin.
    fs::write(dir.join("later.onnx"), MODEL).unwrap();
    assert!(matches!(
        expect_err(&store, "later"),
        ModelError::NotReady(_)
    ));
    fs::remove_dir_all(dir).ok();
}
