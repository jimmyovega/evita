"""Converts BiRefNet_lite-matting (person/subject alpha matte) to ONNX (#104).

The code and weights are MIT, but the weights were trained on matting sets
whose terms are research or non-commercial only (P3M-10k, AM-2k, AIM-500,
Distinctions-646, ...). ADR-0004 decides `redistribute` from the training data
too, so Evita never publishes them or the converted file (`hosting =
"convert"`). Each machine converts its own copy:

    cargo xtask fetch-models          # downloads and checks the weights
    python -m venv .venv-convert
    .venv-convert/Scripts/pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
    .venv-convert/Scripts/pip install onnx==1.16.2 onnxruntime==1.20.1 numpy timm==1.0.12 \
        transformers==4.46.3 safetensors==0.4.5 einops==0.8.0 deform_conv2d_onnx_exporter==1.2.0
    .venv-convert/Scripts/python -I models/convert/birefnet_lite_matting.py \
        models/cache/upstream/birefnet_lite_matting.src models/cache/birefnet_lite_matting.onnx

Then `cargo xtask verify-models` checks the result against the pinned sha256.
On Linux use `.venv-convert/bin/...`.

The weights are a safetensors file (tensors only, no pickled code); its sha256
is checked before loading. The model code is vendored in `birefnet/` (MIT).
Deformable convolutions have no ONNX Runtime kernel, so
`deform_conv2d_onnx_exporter` (MIT) rewrites them into standard ops, as the
authors' own ONNX exports do.

Model: input `input` [1, 3, 1024, 1024], RGB in 0..1 normalised with the
ImageNet mean/std; output `alpha` [1, 1, 1024, 1024] in 0..1 (the last,
full-resolution decoder output after a sigmoid).
"""

import hashlib
import sys
from pathlib import Path

WEIGHTS_SHA256 = "ce8bcfc045e336322c0424a5863dcfb7e9ce8fed0a5fd4d1b2b20adf12d97243"
SIDE = int(__import__("os").environ.get("EVITA_MATTE_SIDE", "1024"))
OPSET = 17
TOLERANCE = 2e-3


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def static_deform_conv_shapes(exporter):
    """The exporter needs static sizes for each deform_conv2d, but in this
    graph they are lost after the decoder's size-dependent resizes. Record the
    real sizes while torch traces the model (every call, in order), then hand
    them to the exporter's symbolic, which runs once per call in the same
    order. The caller checks that every recorded call was used exactly once.
    """
    import birefnet.birefnet as bm  # noqa: E402  (vendored)

    state = {"queue": [], "recorded": 0}
    traced = bm.deform_conv2d

    def recording(input, offset, weight, *args, **kwargs):
        state["queue"].append(
            (tuple(input.shape), tuple(weight.shape), tuple(offset.shape))
        )
        state["recorded"] += 1
        return traced(input, offset, weight, *args, **kwargs)

    bm.deform_conv2d = recording

    original = exporter.create_dcn_params
    plain_dim = exporter.get_tensor_dim_size

    def create_dcn_params(input, weight, offset, *rest):
        if not state["queue"]:
            raise SystemExit("more deform_conv2d symbolics than traced calls")
        in_s, w_s, off_s = state["queue"].pop(0)
        known = {id(input): in_s, id(weight): w_s, id(offset): off_s}

        def dim(tensor, d):
            v = plain_dim(tensor, d)
            if v is None:
                return known[id(tensor)][d]
            if id(tensor) in known and v != known[id(tensor)][d]:
                raise SystemExit("traced and recorded deform_conv2d sizes differ")
            return v

        exporter.get_tensor_dim_size = dim
        try:
            return original(input, weight, offset, *rest)
        finally:
            exporter.get_tensor_dim_size = plain_dim

    exporter.create_dcn_params = create_dcn_params
    return state


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if sha256(src) != WEIGHTS_SHA256:
        raise SystemExit(f"{src}: sha256 mismatch (expected {WEIGHTS_SHA256})")

    import deform_conv2d_onnx_exporter
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from birefnet.BiRefNet_config import BiRefNetConfig  # noqa: E402  (vendored, MIT)
    from birefnet.birefnet import BiRefNet  # noqa: E402

    class Alpha(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)[-1].sigmoid()

    torch.manual_seed(0)
    # bb_pretrained=False: no ImageNet backbone download; the weights replace all.
    net = BiRefNet(config=BiRefNetConfig(bb_pretrained=False))
    net.load_state_dict(load_file(str(src)), strict=True)  # every key must match
    model = Alpha(net.float().eval()).eval()

    shapes = static_deform_conv_shapes(deform_conv2d_onnx_exporter)
    deform_conv2d_onnx_exporter.register_deform_conv2d_onnx_op(use_gathernd=__import__("os").environ.get("EVITA_GATHERND", "1") == "1")
    x = torch.rand(1, 3, SIDE, SIDE)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    with torch.no_grad():
        torch.onnx.export(
            model,
            x,
            str(tmp),
            input_names=["input"],
            output_names=["alpha"],
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    if shapes["recorded"] == 0 or shapes["queue"]:
        raise SystemExit(f"deform_conv2d shapes: {shapes['recorded']} traced, {len(shapes['queue'])} unused")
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
