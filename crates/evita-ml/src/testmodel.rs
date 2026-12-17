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

/// A stack of 3×3 convolutions with ReLU, roughly the shape of a small image
/// network's trunk, for backend benchmarks (ADR-0002 spikes). Weights are
/// deterministic pseudo-random values scaled by 1/√fan_in so activations stay in
/// a sane range at any depth. Input/output: float32 `[N, 3, H, W]`.
#[derive(Debug, Clone, Copy)]
pub struct ConvStack {
    /// Hidden channel count.
    pub channels: i64,
    /// Total conv layers (≥ 2: 3→C, C→C × (layers−2), C→3).
    pub layers: usize,
}

impl ConvStack {
    pub fn to_onnx(&self) -> Vec<u8> {
        assert!(self.layers >= 2, "need at least two layers");
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let mut graph = Vec::new();
        let mut prev = INPUT.to_string();
        for l in 0..self.layers {
            let cin = if l == 0 { 3 } else { self.channels };
            let cout = if l + 1 == self.layers {
                3
            } else {
                self.channels
            };
            let scale = 1.0 / ((cin * 9) as f32).sqrt();
            let w: Vec<f32> = (0..cout * cin * 9).map(|_| next() * scale).collect();
            let b: Vec<f32> = (0..cout).map(|_| next() * 0.01).collect();
            let (wn, bn) = (format!("w{l}"), format!("b{l}"));
            bytes(&mut graph, 5, &f32_tensor(&wn, &[cout, cin, 3, 3], &w));
            bytes(&mut graph, 5, &f32_tensor(&bn, &[cout], &b));

            let conv_out = if l + 1 == self.layers {
                OUTPUT.to_string()
            } else {
                format!("c{l}")
            };
            let mut n = Vec::new();
            for i in [prev.as_str(), &wn, &bn] {
                bytes(&mut n, 1, i.as_bytes());
            }
            bytes(&mut n, 2, conv_out.as_bytes());
            bytes(&mut n, 3, conv_out.as_bytes());
            bytes(&mut n, 4, b"Conv");
            bytes(&mut n, 5, &ints_attr("kernel_shape", &[3, 3]));
            bytes(&mut n, 5, &ints_attr("pads", &[1, 1, 1, 1]));
            bytes(&mut graph, 1, &n);
            prev = conv_out;

            if l + 1 < self.layers {
                let relu_out = format!("r{l}");
                let mut r = Vec::new();
                bytes(&mut r, 1, prev.as_bytes());
                bytes(&mut r, 2, relu_out.as_bytes());
                bytes(&mut r, 3, relu_out.as_bytes());
                bytes(&mut r, 4, b"Relu");
                bytes(&mut graph, 1, &r);
                prev = relu_out;
            }
        }
        bytes(&mut graph, 2, b"evita_convstack_bench");
        bytes(&mut graph, 11, &nchw_value_info(INPUT, 3));
        bytes(&mut graph, 12, &nchw_value_info(OUTPUT, 3));
        model_proto(&graph, 13)
    }
}

fn f32_tensor(name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        int(&mut t, 1, d as u64);
    }
    int(&mut t, 2, 1); // FLOAT
    bytes(&mut t, 8, name.as_bytes());
    let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes(&mut t, 9, &raw);
    t
}

/// AttributeProto of type INTS (7).
fn ints_attr(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = Vec::new();
    bytes(&mut a, 1, name.as_bytes());
    for &v in vals {
        int(&mut a, 8, v as u64);
    }
    int(&mut a, 20, 7);
    a
}

/// ValueInfoProto for float32 `[n, channels, h, w]` with dynamic n/h/w.
fn nchw_value_info(name: &str, channels: i64) -> Vec<u8> {
    let mut shape = Vec::new();
    for d in [
        Dim::Param("n"),
        Dim::Value(channels),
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
    int(&mut tt, 1, 1);
    bytes(&mut tt, 2, &shape);
    let mut ty = Vec::new();
    bytes(&mut ty, 1, &tt);
    let mut vi = Vec::new();
    bytes(&mut vi, 1, name.as_bytes());
    bytes(&mut vi, 2, &ty);
    vi
}

fn model_proto(graph: &[u8], opset_version: i64) -> Vec<u8> {
    let mut opset = Vec::new();
    bytes(&mut opset, 1, b"");
    int(&mut opset, 2, opset_version as u64);
    let mut model = Vec::new();
    int(&mut model, 1, 8);
    bytes(&mut model, 2, b"evita-testmodel");
    bytes(&mut model, 7, graph);
    bytes(&mut model, 8, &opset);
    model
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
                 license = \"MIT\"\nredistribute = true\nhosting = \"upstream\"\nstatus = \"ready\"\nurl = \"https://example.invalid/{name}.onnx\"\nsha256 = \"{sha}\"\n\n"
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
