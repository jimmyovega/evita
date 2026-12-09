//! Model-integration harness (issue #37, docs/test-plan.md §Model integration).
//!
//! Runs on whatever `EVITA_BACKEND` selects (CPU by default, as in CI), so the same
//! tests can be pointed at a GPU backend locally once one is built:
//!   EVITA_BACKEND=directml cargo test -p evita-ml --test model_integration
//! Models are generated in code (`evita_ml::testmodel`) and go through the same
//! SHA-256 verification as real ones.

use evita_ml::{
    BackendKind, InferError, InferenceBackend, ModelError, Tensor,
    testmodel::{AffineModel, INPUT, OUTPUT, TestStore, max_abs_diff},
};

/// fp32 on CPU is exact for x*2+0.5; GPU backends get a little room (fp16 paths).
const TOL: f32 = 1e-3;

fn backend() -> Box<dyn InferenceBackend> {
    let kind = BackendKind::from_env().expect("EVITA_BACKEND");
    kind.create().expect("selected backend must be available")
}

fn ramp(shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    let data = (0..n).map(|i| (i as f32 / n as f32) * 2.0 - 1.0).collect();
    Tensor::new(shape.to_vec(), data).unwrap()
}

#[test]
fn affine_model_contract_and_values() {
    let model = AffineModel::default();
    let ts = TestStore::new("affine", &[("affine", &model.to_onnx())]);
    let verified = ts.store.load("affine").unwrap();
    let mut s = backend().load(&verified).unwrap();

    assert_eq!(s.model(), "affine");
    let (i, o) = (&s.inputs()[0], &s.outputs()[0]);
    assert_eq!((i.name.as_str(), o.name.as_str()), (INPUT, OUTPUT));
    assert_eq!(
        i.shape,
        [None, Some(3), None, None],
        "dynamic N/H/W, fixed C"
    );

    // Dynamic axes: different batch sizes and odd image sizes all work.
    for shape in [[1, 3, 8, 8], [2, 3, 5, 7], [1, 3, 1, 1]] {
        let x = ramp(&shape);
        let out = s.run(std::slice::from_ref(&x)).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].shape(), shape);
        let diff = max_abs_diff(out[0].data(), &model.expected(x.data())).unwrap();
        assert!(diff <= TOL, "{shape:?}: max diff {diff}");
    }
}

#[test]
fn repeated_runs_are_identical() {
    let ts = TestStore::new(
        "determinism",
        &[("affine", &AffineModel::default().to_onnx())],
    );
    let mut s = backend().load(&ts.store.load("affine").unwrap()).unwrap();
    let x = ramp(&[1, 3, 16, 16]);
    let a = s.run(std::slice::from_ref(&x)).unwrap();
    let b = s.run(std::slice::from_ref(&x)).unwrap();
    assert_eq!(a, b);
}

#[test]
fn wrong_input_shape_is_refused_before_inference() {
    let ts = TestStore::new("shape", &[("affine", &AffineModel::default().to_onnx())]);
    let mut s = backend().load(&ts.store.load("affine").unwrap()).unwrap();
    for bad in [vec![1, 4, 8, 8], vec![3, 8, 8]] {
        let e = s.run(&[ramp(&bad)]).unwrap_err();
        assert!(matches!(e, InferError::Shape { .. }), "{bad:?}: {e}");
        assert!(e.to_string().contains("`affine`"), "{e}");
    }
    assert!(matches!(
        s.run(&[]).unwrap_err(),
        InferError::InputCount {
            expected: 1,
            got: 0,
            ..
        }
    ));
}

#[test]
fn unsupported_model_version_is_a_clear_load_error() {
    // Opset far beyond what any ONNX Runtime supports: the native loader must
    // refuse it with an error, not crash, and the error names the model.
    let future = AffineModel {
        opset: 9999,
        ..AffineModel::default()
    };
    let ts = TestStore::new("version", &[("future", &future.to_onnx())]);
    let e = backend()
        .load(&ts.store.load("future").unwrap())
        .unwrap_err();
    assert!(matches!(e, InferError::Load { .. }), "{e}");
    assert!(e.to_string().contains("`future`"), "{e}");
}

#[test]
fn garbage_with_a_valid_pin_is_refused_by_the_loader() {
    // The pin only proves the bytes are the published ones; a broken export must
    // still fail cleanly in the backend.
    let ts = TestStore::new("garbage", &[("junk", b"definitely not protobuf \xff\xfe")]);
    let e = backend().load(&ts.store.load("junk").unwrap()).unwrap_err();
    assert!(matches!(e, InferError::Load { .. }), "{e}");
}

#[test]
fn missing_and_wrong_pin_never_reach_the_backend() {
    let ts = TestStore::new("pins", &[("affine", &AffineModel::default().to_onnx())]);
    let path = ts.dir().join("affine.onnx");

    // Wrong pin: file swapped for a different (valid!) model after pinning.
    std::fs::write(
        &path,
        AffineModel {
            bias: 9.0,
            ..AffineModel::default()
        }
        .to_onnx(),
    )
    .unwrap();
    let e = ts.store.load("affine").unwrap_err();
    assert!(matches!(e, ModelError::Mismatch { .. }), "{e}");
    assert!(e.to_string().contains("cargo xtask fetch-models"));

    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        ts.store.load("affine").unwrap_err(),
        ModelError::Missing { .. }
    ));
}

#[test]
fn unknown_and_unbuilt_backends_are_clear_errors() {
    let e = BackendKind::parse("tpu").unwrap_err();
    assert!(
        e.to_string().contains("cpu, directml, webgpu, cuda, ncnn"),
        "{e}"
    );
    let mut unbuilt = vec![BackendKind::Cuda, BackendKind::Ncnn];
    if !cfg!(windows) {
        unbuilt.push(BackendKind::DirectMl); // DirectML is Windows-only
    }
    if !cfg!(feature = "webgpu") {
        unbuilt.push(BackendKind::WebGpu);
    }
    for kind in unbuilt {
        let e = kind.create().unwrap_err();
        assert!(matches!(e, InferError::Unsupported(_)), "{e}");
        assert!(e.to_string().contains("EVITA_BACKEND=cpu"), "{e}");
    }
}

#[test]
fn load_unload_cycles() {
    // Models load one at a time and are released on drop. Memory-return checks
    // (test-plan §Lifecycle) come with real models; this catches leaks of handles
    // or crashes on repeated create/destroy.
    let model = AffineModel::default();
    let ts = TestStore::new("cycles", &[("affine", &model.to_onnx())]);
    let b = backend();
    let x = ramp(&[1, 3, 4, 4]);
    for _ in 0..50 {
        let mut s = b.load(&ts.store.load("affine").unwrap()).unwrap();
        let out = s.run(std::slice::from_ref(&x)).unwrap();
        assert!(max_abs_diff(out[0].data(), &model.expected(x.data())).unwrap() <= TOL);
    }
}
