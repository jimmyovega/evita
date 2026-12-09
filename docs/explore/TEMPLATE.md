# Exploratory charter — M<n>: <title>

Build: `v0.<n>.0-explore` · Machines: Windows laptop (RTX 3050 Ti) / Omarchy (AMD) · Time box: 60–90 min per machine

## What's new in this build
- …

## Known gaps (don't file)
- …

## Missions
0. **Smoke run (both machines, ~5 min):** `git pull`, then `cargo xtask gate-smoke`. Paste the table into Session notes, and file any failure or bad output. Never paste the "local only" list of file names. The checks it automates (colour handling, export headers, GPU vs CPU) don't need repeating by hand; spend the session on what only eyes can judge.
1. Explore <feature> with <resources> to discover <risk>.
2. …

## Heuristics to apply
- Extreme slider values; rapid toggle/undo/redo; repeat 20×
- Huge (50 MP RAW) and tiny images; odd aspect ratios; CMYK/16-bit/odd ICC
- Multiple faces, profile/occluded faces, glasses, beards, makeup, tattoos, Fitzpatrick I–VI
- Switch photos mid-analysis; close during export; low disk space
- GPU unavailable / driver fallback; laptop on battery (iGPU)
- Display scaling 1.25×/1.5×/2×; Hyprland tiling/resize; multi-monitor
- Compare side-by-side with Evoto on the same photo: quality, speed, artifacts

## Session notes
| Time | Observation | Severity | Issue # |
|---|---|---|---|

## Debrief
- Biggest risks found:
- New automated tests to add:
- Performance numbers observed:
- Sign-off: ☐
