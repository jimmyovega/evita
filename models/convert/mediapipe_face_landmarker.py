"""Converts MediaPipe Face Landmarker (478 landmarks + iris) from TFLite to ONNX (#102).

Each computer converts its own copy (ADR-0004 addendum: no model is hosted by
Evita). `evita-models` (release zips) and `cargo xtask fetch-models` (source)
do this automatically when Python 3.9-3.12 is installed. By hand:

    python -m venv .venv-convert
    .venv-convert/Scripts/pip install -r models/convert/mediapipe_face_landmarker.requirements.txt
    .venv-convert/Scripts/python -I models/convert/mediapipe_face_landmarker.py \
        <face_landmarker.task> models/cache/mediapipe_face_landmarker.onnx

The output is byte-reproducible: tf2onnx names folded constants in a random
order, so they are renamed by first use and stored in that order, and the
manifest's sha256 pins the result.

Source: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
(Apache-2.0). The .task bundle is a zip; we convert only
face_landmarks_detector.tflite. Its weights are stored as fp16 and are
dequantised to fp32 in the ONNX graph. The ONNX input is NCHW `input`
[1, 3, 256, 256], RGB in 0..1.

The script checks the bundle's sha256, converts, then runs TFLite and ONNX
Runtime on the same random inputs and fails if they disagree.
"""

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
TASK_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
TFLITE_NAME = "face_landmarks_detector.tflite"
TFLITE_SHA256 = "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5"
OUT_NAME = "mediapipe_face_landmarker.onnx"
TFLITE_INPUT = "input_12"
OPSET = 17
# Largest allowed |tflite - onnx| per output, in that output's units
# (landmarks are in input pixels, scores are logits).
TOLERANCE = 1e-2


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_nchw_input(path: Path) -> None:
    """Evita feeds every model NCHW. tf2onnx can't flip a TFLite input, so add
    a new NCHW input `input` and a Transpose into the original NHWC input."""
    import onnx
    from onnx import helper

    m = onnx.load(str(path))
    g = m.graph
    (old,) = g.input
    if old.name != TFLITE_INPUT:
        raise SystemExit(f"unexpected input {old.name}")
    dims = [d.dim_value or 1 for d in old.type.tensor_type.shape.dim]  # N, H, W, C
    n, h, w, c = dims
    new = helper.make_tensor_value_info("input", old.type.tensor_type.elem_type, [n, c, h, w])
    node = helper.make_node("Transpose", ["input"], [TFLITE_INPUT], perm=[0, 2, 3, 1], name="to_nhwc")
    g.input.remove(old)
    g.input.append(new)
    g.node.insert(0, node)
    onnx.save(m, str(path))


def canonicalize(path: Path) -> None:
    """Make the file byte-reproducible: tf2onnx numbers its folded constants
    (`const_fold_opt__N`) in a run-dependent order. Rename every initializer
    by its first use in the (deterministic) node order and store them in that
    order. The graph computes exactly the same thing."""
    import onnx

    m = onnx.load(str(path))
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    order: list[str] = []
    for node in g.node:
        for name in node.input:
            if name in inits and name not in order:
                order.append(name)
    order += sorted(n for n in inits if n not in order)
    rename = {old: f"w{i:04d}" for i, old in enumerate(order)}
    for node in g.node:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]
    for t in g.initializer:
        t.name = rename[t.name]
    kept = sorted(g.initializer, key=lambda t: t.name)
    del g.initializer[:]
    g.initializer.extend(kept)
    # Symbolic dims are numbered from a run-dependent counter (`unk__2004`).
    k = 0
    for v in list(g.input) + list(g.output) + list(g.value_info):
        for d in v.type.tensor_type.shape.dim:
            if d.dim_param:
                d.dim_param = f"dim{k}"
                k += 1
    # tf2onnx records the converting computer's folder path here.
    g.doc_string = ""
    m.doc_string = ""
    onnx.save(m, str(path))


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    task, out_file = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir = out_file.parent / (out_file.name + ".work")
    out_dir.mkdir(parents=True, exist_ok=True)
    if sha256(task) != TASK_SHA256:
        raise SystemExit(f"{task.name}: sha256 mismatch; download {TASK_URL}")
    with zipfile.ZipFile(task) as z:
        z.extract(TFLITE_NAME, out_dir)
    tflite = out_dir / TFLITE_NAME
    if sha256(tflite) != TFLITE_SHA256:
        raise SystemExit(f"{TFLITE_NAME}: sha256 mismatch inside the bundle")

    onnx_path = out_dir / OUT_NAME
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tf2onnx.convert",
            "--tflite",
            str(tflite),
            "--output",
            str(onnx_path),
            "--opset",
            str(OPSET),
        ],
        check=True,
    )

    import numpy as np
    import onnx
    import onnxruntime as ort
    import tensorflow as tf

    to_nchw_input(onnx_path)
    canonicalize(onnx_path)
    onnx.checker.check_model(str(onnx_path))
    interp = tf.lite.Interpreter(model_path=str(tflite))
    interp.allocate_tensors()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    (inp,) = interp.get_input_details()
    print(f"input  {inp['name']} {list(inp['shape'])} {inp['dtype'].__name__}")
    for o in sess.get_outputs():
        print(f"output {o.name} {o.shape}")
    worst = 0.0
    for _ in range(3):
        x = rng.random(inp["shape"], dtype=np.float32)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        want = {d["name"]: interp.get_tensor(d["index"]) for d in interp.get_output_details()}
        (onnx_in,) = sess.get_inputs()
        x_nchw = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        got = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {onnx_in.name: x_nchw})))
        for name, w in want.items():
            g = got.get(name)
            if g is None:
                raise SystemExit(f"ONNX model lacks output {name}; has {list(got)}")
            diff = float(np.max(np.abs(w.reshape(g.shape) - g)))
            worst = max(worst, diff)
    print(f"tflite vs onnx: worst abs diff {worst:.2e} (tolerance {TOLERANCE})")
    if worst > TOLERANCE:
        raise SystemExit("conversion drifted")
    del interp, sess
    print(f"{OUT_NAME} sha256 {sha256(onnx_path)} size {onnx_path.stat().st_size}")
    onnx_path.replace(out_file)
    shutil.rmtree(out_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
