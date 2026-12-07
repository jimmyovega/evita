//! Tiny ONNX models generated in code, for the model-integration harness (#37).
//!
//! No Python, no download, no weights in git: the protobuf is hand-encoded
//! (field numbers from onnx.proto3). The graph is `y = x * scale + bias` on a
//! float32 NCHW tensor with dynamic batch/height/width, which is enough to check
//! the backend seam: loading from verified bytes, input/output specs, shapes,
//! values and error paths.

use crate::{Manifest, ModelStore};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU32, Ordering},
};

/// What to generate.
#[derive(Debug, Clone, Copy)]
pub struct AffineModel {
    pub channels: i64,
    pub scale: f32,
    pub bias: f32,
    /// ai.onnx opset; set absurdly high to produce a model the runtime must refuse.
    pub opset: i64,
}

impl Default for AffineModel {
    fn default() -> Self {
        Self {
            channels: 3,
            scale: 2.0,
            bias: 0.5,
            opset: 13,
        }
    }
}

pub const INPUT: &str = "x";
pub const OUTPUT: &str = "y";

impl AffineModel {
    /// Serialized ModelProto bytes.
    pub fn to_onnx(&self) -> Vec<u8> {
        let tensor = |name: &str, v: f32| {
            let mut t = Vec::new();
            int(&mut t, 2, 1); // data_type = FLOAT
            bytes(&mut t, 9, &v.to_le_bytes()); // raw_data (scalar, no dims)
            bytes(&mut t, 8, name.as_bytes());
            t
        };
        let node = |inputs: [&str; 2], output: &str, op: &str| {
            let mut n = Vec::new();
            for i in inputs {
                bytes(&mut n, 1, i.as_bytes());
            }
            bytes(&mut n, 2, output.as_bytes());
            bytes(&mut n, 3, output.as_bytes()); // node name
            bytes(&mut n, 4, op.as_bytes());
            n
        };
        let value_info = |name: &str| {
            let mut shape = Vec::new();
            for d in [
                Dim::Param("n"),
                Dim::Value(self.channels),
                Dim::Param("h"),
                Dim::Param("w"),
            ] {
                let mut dim = Vec::new();
                match d {
                    Dim::Value(v) => int(&mut dim, 1, v as u64),
                    Dim::Param(p) => bytes(&mut dim, 2, p.as_bytes()),
                }
                bytes(&mut shape, 1, &dim);
            }
            let mut tt = Vec::new();
            int(&mut tt, 1, 1); // elem_type = FLOAT
            bytes(&mut tt, 2, &shape);
            let mut ty = Vec::new();
            bytes(&mut ty, 1, &tt); // tensor_type
            let mut vi = Vec::new();
            bytes(&mut vi, 1, name.as_bytes());
            bytes(&mut vi, 2, &ty);
            vi
        };

        let mut graph = Vec::new();
        bytes(&mut graph, 1, &node([INPUT, "scale"], "scaled", "Mul"));
        bytes(&mut graph, 1, &node(["scaled", "bias"], OUTPUT, "Add"));
        bytes(&mut graph, 2, b"evita_affine_test");
        bytes(&mut graph, 5, &tensor("scale", self.scale));
        bytes(&mut graph, 5, &tensor("bias", self.bias));
        bytes(&mut graph, 11, &value_info(INPUT));
        bytes(&mut graph, 12, &value_info(OUTPUT));

        let mut opset = Vec::new();
        bytes(&mut opset, 1, b""); // default domain (ai.onnx)
        int(&mut opset, 2, self.opset as u64);

        let mut model = Vec::new();
        int(&mut model, 1, 8); // ir_version 8
        bytes(&mut model, 2, b"evita-testmodel"); // producer_name
        bytes(&mut model, 7, &graph);
        bytes(&mut model, 8, &opset);
        model
    }

    /// Reference output, computed in Rust.
    pub fn expected(&self, x: &[f32]) -> Vec<f32> {
        x.iter().map(|v| v * self.scale + self.bias).collect()
    }
}

/// A throwaway model cache in the temp dir with a manifest pinning each model's
/// SHA-256, so tests go through the same [`ModelStore::load`] verification path
/// as the app. Removed on drop.
#[derive(Debug)]
pub struct TestStore {
    pub store: ModelStore,
    dir: PathBuf,
}

impl TestStore {
    /// `models`: (name, bytes) pairs, written as `<name>.onnx` and pinned.
    pub fn new(tag: &str, models: &[(&str, &[u8])]) -> Self {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "evita-ml-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test model cache");
        let mut toml = String::new();
        for (name, bytes) in models {
            fs::write(dir.join(format!("{name}.onnx")), bytes).expect("write test model");
            let sha = format!("{:x}", Sha256::digest(bytes));
            toml.push_str(&format!(
                "[[model]]\nname = \"{name}\"\ntask = \"test\"\nmilestone = \"M1\"\nsource = \"generated\"\n\
                 license = \"MIT\"\nstatus = \"ready\"\nurl = \"https://example.invalid/{name}.onnx\"\nsha256 = \"{sha}\"\n\n"
            ));
        }
        let manifest = Manifest::parse(&toml).expect("test manifest");
        Self {
            store: ModelStore::new(manifest, &dir),
            dir,
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TestStore {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Largest absolute difference, or `None` if the lengths differ.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> Option<f32> {
    (a.len() == b.len()).then(|| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    })
}

enum Dim {
    Value(i64),
    Param(&'static str),
}

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Wire type 0 (varint) field.
fn int(out: &mut Vec<u8>, field: u32, v: u64) {
    varint(out, u64::from(field) << 3);
    varint(out, v);
}

/// Wire type 2 (length-delimited) field.
fn bytes(out: &mut Vec<u8>, field: u32, b: &[u8]) {
    varint(out, (u64::from(field) << 3) | 2);
    varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_encoding() {
        let mut v = Vec::new();
        varint(&mut v, 300);
        assert_eq!(v, [0xAC, 0x02]);
    }

    #[test]
    fn generation_is_deterministic() {
        let m = AffineModel::default();
        assert_eq!(m.to_onnx(), m.to_onnx());
        assert_ne!(m.to_onnx(), AffineModel { bias: 1.0, ..m }.to_onnx());
    }
}
