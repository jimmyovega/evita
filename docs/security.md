# Security and privacy: threat model

Evita is a personal-use, offline desktop app. It has no accounts, no server and no network features at run time. That shapes what we defend against: **untrusted files and untrusted code we depend on**, not remote attackers. Tests for each risk are listed in `docs/test-plan.md` (§Security and §Model integration).

## Assets
- The user's photos, especially `tests/fixtures/private/`, which must never leave the machine (see CLAUDE.md ground rules).
- The user's machine: no code execution, crash or hang from opening a file.
- Edit work: projects and autosaves must not be corrupted.

## Trust boundaries and threats
| # | Boundary | Threat | Mitigation | Test |
|---|---|---|---|---|
| T1 | Image files (JPEG, PNG, TIFF, RAW, EXIF, ICC) | Malformed input crashes the decoder or causes memory-unsafe behaviour in C code; "decompression bombs" exhaust RAM | Pure-Rust decoders only (image/zune-jpeg/png/tiff; `rawler` for camera RAW; `moxcms` for ICC). Check declared dimensions against a pixel and memory limit **before** decoding (RAW: from a no-pixel "dummy" decode). Decode failures are errors, never panics; rawler still has panicking paths, so every rawler call runs under `catch_unwind` | `cargo-fuzz` targets `decode` (JPEG/PNG/TIFF + embedded metadata) and `icc` (profile parsing and conversion, pure-Rust `moxcms`); a limit test with a crafted huge-header file; every fuzz crash becomes a regression test |
| T2 | Project files, presets, analysis cache | Malformed file crashes the parser; paths in a project escape their folder (`../`) or point at system files; a stale cache is trusted | Strict serde schemas with version field; paths resolved and confined to the project/import roots; cache keyed by image hash + model sha256 | Fuzz the parsers; path-traversal unit tests; cache-invalidation test |
| T3 | Model files (`models/manifest.toml`, Release assets) | A tampered or truncated model is parsed by native code (ONNX Runtime, ncnn) | sha256 pinned in the manifest; `ModelStore::load` reads the file once, hashes those bytes and hands the **same bytes** to the backend (no check-then-open race; backends load from memory, never a path); manifest `file` names are confined to the cache dir; download to `.part` then rename | `crates/evita-ml/tests/integrity.rs`: flipped-byte, truncated, empty, appended, missing, planned and unknown models are refused with an error naming the model and `cargo xtask fetch-models`; manifest rejects unpinned ready models, malformed checksums and path-escaping file names |
| T4 | Native dependencies (ONNX Runtime, ncnn, lcms2, GPU drivers) | Memory-unsafety in C/C++ reached through FFI | FFI confined to the crates listed in `FFI_CRATES` (`xtask/src/unsafe_policy.rs`; today `evita-ml` and `evita-io`), which keep the workspace `deny` and allow unsafe per module; `#![forbid(unsafe_code)]` in every other crate; clippy `undocumented_unsafe_blocks` requires a `// SAFETY:` comment | `cargo xtask check-unsafe` in CI; Miri runs on every crate `cargo xtask unsafe-crates` reports |
| T5 | Rust dependency supply chain | Known-vulnerable or yanked crates, incompatible licences | `Cargo.lock` committed; `cargo deny` (advisories from the RustSec database, the same one `cargo audit` uses; licences; bans; sources), configured in `deny.toml`. Permissive licences only, with one recorded exception: `rawler` (LGPL-2.1, camera RAW; user decision 2026-12-06). **Native binaries:** `ort` is pinned to an exact version; its build script downloads the prebuilt ONNX Runtime (and, on Windows, `DirectML.dll`) and checks each archive against a SHA-256 hash shipped inside `ort-sys`, so a lockfile change is the only way that binary changes | `security` workflow on every PR, on main, and weekly |
| T6 | Build/release pipeline | A compromised action or artifact | Actions pinned to major versions from trusted publishers; release built only from tags by CI; no secrets beyond `GITHUB_TOKEN` | Periodic review at milestone retros |
| T7 | Privacy | Photos or personal data leaving the machine through logs, crash or issue bundles, telemetry, or EXIF on export | No network calls in the app; logs record file hashes, not paths or pixels; the "report issue" bundle shows its contents before saving and excludes private-folder photos; optional "strip location (GPS)" on export | A test that the app binary makes no network connections (no HTTP client linked outside xtask; `ureq` appears only as a build dependency of `ort-sys`, check with `cargo tree -p evita-app -e normal -i ureq`); bundle-content test; EXIF strip test |
| T8 | Resource exhaustion | A huge image or batch exhausts VRAM/RAM and takes down the desktop session | Tiling; one model loaded at a time; GPU out-of-memory falls back to smaller tiles or CPU | Model-integration out-of-memory tests; soak test |

## Out of scope
Network attackers (there's no listening service), multi-user access control, DRM, and protecting model weights from the user.

## Review
Revisit this table at every milestone retro, and whenever a new input format, model or native dependency is added.
