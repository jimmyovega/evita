# Fuzzing

Fuzz targets for Evita's untrusted-input parsers (`docs/security.md`, T1). Needs Linux
(Omarchy) or WSL, plus nightly Rust and `cargo install cargo-fuzz`.

One command runs a whole campaign: it seeds the corpora, runs all four targets in
parallel, minimises anything found into `regressions/`, and prints a summary table.
CI runs it weekly (`security.yml`, 5 min per target). Locally:

```bash
rustup toolchain install nightly --profile minimal && cargo install cargo-fuzz --locked   # once
cargo xtask fuzz                      # 10 min per target
cargo xtask fuzz --secs 3600 --targets decode,exif
```

Or one target at a time:

```bash
cargo run -p evita-io --example fuzz_seeds -- fuzz/corpus/decode   # synthetic seeds
cargo +nightly fuzz run decode fuzz/corpus/decode -- -max_total_time=600 -rss_limit_mb=2048
cargo +nightly fuzz run icc -- -max_total_time=600      # ICC profile parsing + conversion
cargo +nightly fuzz run exif fuzz/corpus/exif fuzz/seeds/exif -- -max_total_time=600   # EXIF GPS strip + orientation
cargo +nightly fuzz run project fuzz/corpus/project fuzz/seeds/project -- -max_total_time=600   # project + preset files
```

`seeds/project/` and `seeds/exif/` hold small hand-written project/preset files and EXIF chunks (committed). `corpus/`, `artifacts/` and `target/` are git-ignored. Seeds are synthetic images
made by the example, never photos.

`decode` also reaches the RAW path (rawler) for TIFF-like and unknown inputs. In the
app, rawler panics are caught and become errors. The fuzzer still reports them as
crashes (libfuzzer-sys aborts on panic), which is what we want: keep the input as a
regression test and report it upstream to dnglab/rawler.

## When the fuzzer finds a crash
1. Minimise it: `cargo +nightly fuzz tmin decode fuzz/artifacts/decode/crash-<hash>`.
2. Copy the minimised file to `fuzz/regressions/<target>/` **without a file extension**
   (the pre-commit hook rejects photo extensions; these are synthetic byte strings).
3. Fix the bug. `cargo test -p evita-io` replays every file in `regressions/` and
   requires a clean error or success, never a panic.
