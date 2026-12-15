# CI policy: opt-in by label

Decided 2026-12-15, after the repo used up its GitHub Actions budget halfway through December.

## Why

The repo is private on a free plan: $12 of Actions a month (about 2,000 Linux minutes). Linux costs $0.006 a minute and Windows $0.01.

From 1 to 15 December 2026 we spent $13.01, and jobs stopped starting on 14 December:

| Workflow | Runner | Minutes | Cost | Share |
|---|---|---|---|---|
| `windows.yml` | Windows | 732 | $7.32 | 56% |
| `ci.yml` | Linux | 604 | $3.62 | 28% |
| `release.yml` | Windows | 94 | $0.94 | 7% |
| `security.yml` | Linux | 130 | $0.78 | 6% |
| `release.yml` | Linux | 56 | $0.34 | 3% |

- **7 December cost $5.43, 42% of the month.** That day about a dozen M1 PRs went through. The Windows job hit its 40-minute limit again and again, and every push started a cold build.
- **Each PR also ran Linux CI twice:** once on the PR, and again when it merged to `main`.
- **A Windows test run takes 25–40 minutes and costs $0.25–0.40.** That's as much as about 8 Linux runs.

## The rule

CI on a PR runs only when the PR has the label for it:

| Label | Runs | Typical cost |
|---|---|---|
| `linux-ci` | `ci.yml`: fmt, clippy, all tests on lavapipe, unsafe/offline checks, Windows type-check | ~5 min, $0.03 |
| `windows-ci` | `windows.yml`: all tests on Windows with WARP | 25–40 min, $0.25–0.40 |

These run without a label:
- **Photo guard**, on every PR push and on `main`. It's the privacy backstop: it fails if any photo file is tracked. Never make it opt-in.
- **cargo-deny** (`security.yml`), on PRs that touch `Cargo.toml`, `Cargo.lock` or `deny.toml`.
- **Weekly safety net**, on `main`: Linux CI on Sunday, Windows CI on Sunday, and cargo-deny plus the fuzz campaign on Monday. These catch anything an unlabelled PR let through.
- **Releases**, on `v*` tags (`release.yml`).
- **By hand:** `gh workflow run ci.yml` or `gh workflow run windows.yml --ref <branch>`.

Adding a label to an open PR starts that run straight away. Adding any other label doesn't start or cancel anything.

The UI missions (`gate-ui`) have their own switch, the repository variable `GATE_UI_CI` (`both`, `linux`, `windows` or `none`). It's `none` now. They run on the real GPUs through `cargo xtask gate-ui` at every gate.

## Deciding per PR

Every PR description has two lines saying why, for example:

```
Linux CI: needed (changes evita-effects)
Windows CI: skipped (no Windows-specific code, deps unchanged)
```

**`linux-ci`: add it to any PR that changes Rust code, `Cargo.toml`/`Cargo.lock`, build scripts or workflows.** Skip it only for:
- docs, charters, ADRs, `CLAUDE.md`, issue templates;
- comment-only or `rustfmt`-only changes you've checked locally with `cargo fmt --all --check`.

**`windows-ci`: add it when the PR touches any of these:**
- Windows-specific code: `cfg(windows)`, DirectML/ONNX Runtime setup, D3D12 or choosing the GPU backend.
- File-system and path handling: non-ASCII paths, junctions and symlinks, path confinement, file locking, temp files.
- Dependency bumps for GPU, UI, inference or decoding (wgpu, egui/eframe, ort, image, rawler, zune-*), toolchain or MSRV changes.
- Packaging and release: `release.yml`, `windows.yml`, app-local DLLs.
- The last PR before a milestone gate or an explore tag.

Skip `windows-ci` for docs, Linux-track work (Vulkan, Hyprland, PKGBUILD), logic in CPU crates that Linux CI covers, test-only changes and small xtask changes. `ci.yml` already type-checks the Windows target, on Linux minutes.

**When unsure, add the label.** A missed Windows bug costs more than $0.40.

Before you merge:
- The labelled runs pass.
- The PR's CI lines are filled in.
- If you're on the Windows laptop and Windows CI was skipped, `cargo test --workspace` passes locally.

## Budget per month (target)

| What | Cost |
|---|---|
| Linux CI on labelled PRs (~60 runs) | ~$2 |
| Weekly Linux + Windows on `main` | ~$1.5 |
| cargo-deny + weekly fuzz | ~$1 |
| Releases (explore tags) | ~$1 |
| Windows CI on labelled PRs (~15 runs) | ~$5 |
| **Total** | **~$10.5 of $12** |

If a month gets close to $12, check the usage report on GitHub (Settings → Billing and licensing → Usage) before adding more `windows-ci` labels.
