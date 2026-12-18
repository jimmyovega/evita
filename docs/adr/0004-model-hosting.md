# ADR-0004: Model hosting on a public repo

Status: accepted 2026-12-17 (user decision, M3 planning).

## Context
Models were to be published as GitHub Release assets (tag `models-v1`) on what was a private repo. The repo became public on 2026-12-17, so every Release asset is now public: uploading a model is **redistributing** it.

Evita is for personal, non-commercial use, so non-commercial licences are fine to *use*. Several M3 models can't be redistributed, though:

| Model | Terms that matter |
|---|---|
| SCRFD (InsightFace) | Code MIT, but all InsightFace pretrained weights are non-commercial research only, and converted copies carry the same limit; trained on WIDER FACE |
| BiSeNet face parsing | Code MIT; weights trained on CelebAMask-HQ (non-commercial research and education) |
| SCHP (LIP) | LIP data research-only |
| BiRefNet lite matting | Code and weights MIT; trained on P3M-10k, AM-2k, AIM-500, Distinctions-646 and others (research or non-commercial terms) |
| DWPose | Code Apache-2.0; the authors state no licence for the weights (mirrors tag them apache-2.0) |
| MediaPipe Face Landmarker | Apache-2.0 according to the model card; Google hasn't stated that this covers every file in the `.task` bundle |

## Decision
Every model in `models/manifest.toml` declares two things, and `evita-ml` refuses a manifest that breaks the rules below:

- **`redistribute`**: whether we may publish these weights or a conversion of them. It is decided from the weights' licence *and* the training data's terms. If unclear, it is `false`.
- **`hosting`**, one of:
  - `release`: our own conversion (for example TFLite or PyTorch → ONNX), published under the `models-v1` Release. Requires `redistribute = true`, and the URL must point at that Release.
  - `upstream`: downloaded from the original publisher's URL and pinned by SHA-256. We never re-publish it. This is the default whenever upstream already publishes a usable ONNX file, even for permissive licences, because it means less for us to host.
  - `convert`: the upstream file is downloaded (`url`, pinned by `upstream_sha256`) and converted to ONNX on the user's machine; `sha256` pins the converted result. This is for restricted weights that upstream doesn't publish as ONNX.

Further rules:
- Only `release` entries may point at our Release, and only over https.
- `fetch-models` sends no credentials to any host (the Release is public, and a GitHub token must never reach a third-party host).
- An unknown or misspelt manifest field is an error, not ignored.
- The test `repo_manifest_never_rehosts_restricted_weights` checks the repo manifest on every CI run.

Choices that follow:
- **MODNet (Apache-2.0) is the M3 matte** (#104), from the authors' own ONNX (`upstream`). BiRefNet lite matting moves to M7 as `convert`: no upstream ONNX, research-only training data, and too heavy for our GPUs.
- **YuNet (MIT) is the primary face detector**; SCRFD becomes optional (`face-detect-optional`, upstream).
- BiSeNet and SCHP use `convert`. Each brings its converter with its own feature PR (#103 for BiSeNet, #108 for SCHP), so the conversion is reproducible on both machines.
- MediaPipe Face Landmarker: our conversion is published with Apache LICENSE + NOTICE and a link to the model card (#102).
- DWPose stays `redistribute = false` until the authors' weights licence is confirmed.

## Consequences
- **Upstream URLs can rot.** The SHA-256 pin makes a changed or missing file fail loudly, and the fix is a new pinned URL. Release-hosted models don't have this risk.
- `convert` models need a one-time conversion toolchain on each machine (Python + the upstream framework). This is a development dependency only; the app itself still loads verified ONNX bytes (T3).
- Upstream checkpoints are often Python pickles. Converters check the pinned `upstream_sha256` before loading and load with `torch.load(weights_only=True)`, which refuses anything but tensors and plain containers, so a swapped file can't run code on the machine. Conversions must be byte-reproducible (pinned framework versions, no timestamps), so `sha256` pins the result on both machines.
- CI never converts: `cargo xtask fetch-models --skip-convert` leaves `convert` models out, and their tests skip without them. Their checks run locally, on each machine.
- CI runs `fetch-models`: `upstream` downloads hit third-party hosts from public CI. That's acceptable, since only public files are fetched and no credentials are sent.
- Changing a model's `redistribute` from `false` to `true` needs a recorded reason in the manifest comment and the PR.

## Addendum 2026-12-18: installing on each computer (user decision)
Release zips ship no models. Each computer installs its own, once, with the `evita-models` program shipped in every release zip (also Help > Install AI models… in the editor, which only launches it). It does what `cargo xtask fetch-models` does (both use the `evita-models` crate): downloads each `ready` model, runs the `convert` conversions, and checks every SHA-256 pin.

- Models go to **one shared per-user folder** that every release reads: `%LOCALAPPDATA%\Evita\models` on Windows, `$XDG_DATA_HOME/evita/models` (`~/.local/share/evita/models`) on Linux, or `EVITA_MODELS_DIR`. Each file sits under `<name>/<first 16 hex of its sha256>/`, so releases that pin different versions of a model share the folder without overwriting each other. A `models/cache` folder next to the manifest (a source checkout, or a copied one) is checked first.
- `convert` models need Python 3.9–3.12 on the machine. For each one, `evita-models` creates a temporary environment, installs `models/convert/<name>.requirements.txt` (framework packages pinned exactly; checked by a test), runs `models/convert/<name>.py <source> <output>`, checks the result against `sha256`, and removes the environment and the downloaded source.
- **Evita publishes no models.** The MediaPipe Face Landmarker, our only `release` model, moved to `convert` (built from Google's `.task` bundle), and the `models-v1` Release was removed. Its converter now renames tf2onnx's run-dependent constant and dimension names and clears the doc string (which held the converting computer's folder path), so the output is byte-identical run to run and pinnable. The published file had carried such a path. Trade-offs accepted: about 0.5 GB of TensorFlow packages during installation, and CI, which never converts, no longer runs the landmark tests.
- The editor and CLI stay offline (T7): `cargo xtask check-offline` fails if either depends on `evita-models` or on any network crate.
