"""Converts the BiSeNet face-parsing checkpoint (19 CelebAMask-HQ classes) to ONNX (#103).

The weights are trained on CelebAMask-HQ (non-commercial research and
education), so Evita never publishes them or the converted file
(ADR-0004, `hosting = "convert"`). Each machine converts its own copy.
`evita-models` (release zips) and `cargo xtask fetch-models` (source) do all
of this automatically when Python 3.9-3.12 is installed. By hand:

    # download the manifest's `url` for this model to
    # models/cache/upstream/bisenet_face_parsing.src, then:
    python -m venv .venv-convert
    .venv-convert/Scripts/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    .venv-convert/Scripts/pip install onnx==1.16.2 onnxruntime==1.20.1 numpy
    .venv-convert/Scripts/python -I models/convert/bisenet_face_parsing.py \
        models/cache/upstream/bisenet_face_parsing.src models/cache/bisenet_face_parsing.onnx

Then `cargo xtask verify-models` checks the result against the pinned sha256.
On Linux use `.venv-convert/bin/...`.

The checkpoint is a pickle. It is loaded with `torch.load(weights_only=True)`,
which only accepts tensors and plain containers, so a tampered file can't run
code (docs/security.md T3); its sha256 is checked first anyway.

Model: input `input` [1, 3, 512, 512], RGB in 0..1 normalised with the
ImageNet mean/std; output `logits` [1, 19, 512, 512] (the main head only).
"""

import hashlib
import sys
from pathlib import Path

CHECKPOINT_SHA256 = "468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567"
SIDE = 512
CLASSES = 19
OPSET = 17
TOLERANCE = 1e-3


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if sha256(src) != CHECKPOINT_SHA256:
        raise SystemExit(f"{src}: sha256 mismatch (expected {CHECKPOINT_SHA256})")

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent / "bisenet"))
    from model import BiSeNet  # noqa: E402  (vendored, MIT)

    class MainHead(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)[0]

    torch.manual_seed(0)
    net = BiSeNet(n_classes=CLASSES)
    state = torch.load(src, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)  # every key must match
    net.eval()
    model = MainHead(net).eval()

    x = torch.rand(1, 3, SIDE, SIDE)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    with torch.no_grad():
        torch.onnx.export(
            model,
            x,
            str(tmp),
            input_names=["input"],
            output_names=["logits"],
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    m = onnx.load(str(tmp))
    onnx.checker.check_model(m)
    # Drop the producer version so the bytes only depend on the graph.
    m.producer_version = ""
    onnx.save(m, str(tmp))

    sess = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    worst = 0.0
    rng = np.random.default_rng(0)
    for _ in range(2):
        xi = rng.random((1, 3, SIDE, SIDE), dtype=np.float32)
        with torch.no_grad():
            want = model(torch.from_numpy(xi)).numpy()
        (got,) = sess.run(None, {"input": xi})
        worst = max(worst, float(np.max(np.abs(want - got))))
    print(f"torch vs onnx: worst abs diff {worst:.2e} (tolerance {TOLERANCE})")
    if worst > TOLERANCE:
        tmp.unlink()
        raise SystemExit("conversion drifted")
    tmp.replace(dst)
    print(f"{dst.name} sha256 {sha256(dst)} size {dst.stat().st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
