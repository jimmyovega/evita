# CI policy: opt-in by label

Decided 2026-12-15, after the repo used up its GitHub Actions budget halfway through December. The repo was made public on 2026-12-17, so Actions minutes on GitHub-hosted runners are now free. The opt-in rule stays (user decision): every PR still gets a judgement call.

## Why it stays now that minutes are free

- **Time.** A Windows run takes 13–20 minutes. Running it on every push slows every PR and queues behind other runs, since the account gets a limited number of jobs at once.
- **Judgement.** Deciding what a change can break, and saying so in the PR, is worth doing anyway. The labels make that decision visible.
- **If the repo goes private again,** the budget below applies again at once.

## Public repo: what changes

- **Pull requests from forks can run workflows.** GitHub asks the owner to approve runs from first-time contributors. Keep that setting (Settings → Actions → General → "Require approval for first-time contributors" or stricter) and read a fork's workflow changes before approving.
- **Never add a self-hosted runner.** On a public repo, a fork PR could run code on that machine.
- **Never put secrets in workflows that run on `pull_request`.** Fork PRs don't get secrets, but a workflow change that echoes them would leak them on the next `main` run.
- **Logs, artifacts and Releases are public.** The photo rules in `CLAUDE.md` already keep photos out; also keep machine-specific paths and private-folder names out of CI output.

## History: the December 2026 budget

While private, the repo was on a free plan: $12 of Actions a month (about 2,000 Linux minutes). Linux cost $0.006 a minute and Windows $0.01.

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

| Label | Runs | Typical time |
|---|---|---|
| `linux-ci` | `ci.yml`: fmt, clippy, all tests on lavapipe, unsafe/offline checks, Windows type-check | 4–17 min (warm/cold cache) |
| `windows-ci` | `windows.yml`: all tests on Windows with WARP | 13–20 min warm, ~35 min cold |

These run without a label:
- **Photo guard**, on every PR push and on `main`. It's the privacy backstop: it fails if any photo file is tracked. Never make it opt-in.
- **cargo-deny** (`security.yml`), on PRs that touch `Cargo.toml`, `Cargo.lock` or `deny.toml`.
- **Safety net on `main`:** Linux and Windows CI on Sunday and Wednesday, and cargo-deny plus the fuzz campaign on Monday. These catch anything an unlabelled PR let through.
  - The twice-weekly runs also keep the build cache warm. Only `main` saves build caches, and every PR restores from them. GitHub deletes caches unused for 7 days, so a weekly run could just miss.
  - Tag builds only restore, never save, so they don't push `main`'s cache out of the 10 GB limit.
- **Releases**, on `v*` tags (`release.yml`).
- **By hand:** `gh workflow run ci.yml` or `gh workflow run windows.yml --ref <branch>`.

Adding a label to an open PR starts that run straight away. Adding any other label doesn't start or cancel anything.

The UI missions (`gate-ui`) have their own switch, the repository variable `GATE_UI_CI` (`both`, `linux`, `windows` or `none`). It's `none` since 2026-12-15; turning them back on is the user's call. They run on the real GPUs through `cargo xtask gate-ui` at every gate.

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

**When unsure, add the label.** A missed Windows bug costs far more than a run.

**Decide for every PR, every time.** Never add both labels by habit, and never skip both by habit. Each push to a labelled PR costs a run, so:
- push finished work, not every work-in-progress commit;
- for a stack of PRs, label only the top one;
- batch small fixes into one PR.

## Run cost (2026-12-15 changes)

- **Windows:** builds without debug info, like Linux since #80. It runs tests only (`--lib --bins --tests`), because Linux's Windows clippy step already type-checks the examples.
- **Linux:** links with mold.
- **Both:** start from `main`'s warm cache instead of building cold. December's cold Windows build took 34 min.

Before you merge:
- The labelled runs pass.
- The PR's CI lines are filled in.
- If you're on the Windows laptop and Windows CI was skipped, `cargo test --workspace` passes locally.

## Budget (only if the repo goes private again)

On a private free-plan repo the target was about $11 of the $12 a month: Linux CI on ~60 labelled PRs ~$2, `main` twice a week ~$2, cargo-deny and fuzz ~$1, explore releases ~$1, Windows CI on ~15 labelled PRs ~$5. The faster runs above should bring that nearer $8. Check the usage report (Settings → Billing and licensing → Usage) before adding more `windows-ci` labels.
