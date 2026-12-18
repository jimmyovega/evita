"""Makes an fp16 copy of a pinned fp32 model, to measure fp16 against fp32 (#39).

The copy stays on this machine (models/cache/<name>.fp16.onnx, git-ignored):
it is never published, whatever the model's licence. Weights and activations
become fp16; inputs and outputs stay fp32 (keep_io_types), so Evita feeds it
exactly as the fp32 model. Ops that are unsafe in fp16 for ORT are left in
fp32 by onnxconverter-common's default block list.

    python -m venv .venv-fp16
    .venv-fp16/Scripts/pip install onnx==1.17.0 onnxconverter-common==1.14.0 "numpy<2"
    .venv-fp16/Scripts/python -I models/convert/fp16.py models/cache/modnet_photographic.onnx

Then the model's `fp16_matches_fp32` test (crates/evita-vision/tests) compares
the copy with the fp32 model on the public fixtures, on the CPU and on
EVITA_BACKEND. On Linux use `.venv-fp16/bin/...`.
"""

import sys
from pathlib import Path

import onnx
from onnxconverter_common import float16


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: fp16.py models/cache/<name>.onnx")
    src = Path(sys.argv[1])
    dst = src.with_suffix(".fp16.onnx")
    model = onnx.load(src)
    half = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(half, dst)
    print(f"{dst}: {src.stat().st_size >> 20} MB -> {dst.stat().st_size >> 20} MB")


if __name__ == "__main__":
    main()
