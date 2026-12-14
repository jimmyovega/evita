//! `cargo xtask gate-ui` (#84): run the scripted exploratory missions against
//! the real editor (release build, this machine's GPU) and print an aggregate
//! table to paste into the milestone charter.
//!
//! Options:
//! - `--software`: use a software GPU adapter (WARP/lavapipe) like CI.
//! - `--photos <folder>`: run the big-folder mission on your own folder (e.g.
//!   `tests/fixtures/private`). The table shows only counts and timings; no
//!   file names, paths or pixels leave the run.
//! - `--big <n>`: number of synthetic photos for the big-folder mission (60).

use anyhow::{Context, Result, bail};
use std::{fs, path::Path, process::Command};

pub fn run(root: &Path, args: &[String]) -> Result<()> {
    let mut software = false;
    let mut photos = None;
    let mut big = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--software" => software = true,
            "--photos" => photos = Some(it.next().context("--photos needs a folder")?.clone()),
            "--big" => big = Some(it.next().context("--big needs a number")?.clone()),
            other => bail!("unknown option {other}; use --software, --photos <folder>, --big <n>"),
        }
    }
    let target = root.join("target");
    fs::create_dir_all(&target)?;
    let report = target.join("gate-ui-report.tsv");
    let _ = fs::remove_file(&report);

    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(root)
        .args(["test", "-p", "evita-app", "--release", "gate_ui", "--"])
        .args(["--test-threads=1"])
        .env("EVITA_GATE_UI_REPORT", &report)
        .env(
            "EVITA_GATE_GPU",
            if software { "software" } else { "hardware" },
        );
    if let Some(p) = &photos {
        let p = fs::canonicalize(p).with_context(|| format!("--photos folder {p}"))?;
        cmd.env("EVITA_GATE_UI_PHOTOS", p);
    }
    if let Some(n) = &big {
        cmd.env("EVITA_GATE_UI_BIG", n);
    }
    eprintln!("gate-ui: building and running the missions (release) …");
    let ok = cmd.status().context("running cargo test")?.success();

    let text = fs::read_to_string(&report).unwrap_or_default();
    let rows: Vec<Vec<&str>> = text
        .lines()
        .map(|l| l.split('\t').collect())
        .filter(|r: &Vec<&str>| r.len() >= 3)
        .collect();
    let gpu = rows.iter().find_map(|r| r.get(3)).copied().unwrap_or("-");
    println!();
    println!(
        "gate-ui on {} · GPU {gpu} · {}",
        std::env::consts::OS,
        if photos.is_some() {
            "big folder: your photos (aggregates only)"
        } else {
            "synthetic photos"
        }
    );
    println!();
    println!("| Mission | Result | Details |");
    println!("|---|---|---|");
    for r in &rows {
        println!("| {} | {} | {} |", r[0], r[1], r[2].replace('|', "/"));
    }
    let failed = rows.iter().filter(|r| r[1] != "pass").count();
    if !ok || failed > 0 || rows.is_empty() {
        bail!(
            "gate-ui: {failed} mission(s) failed{}",
            if rows.is_empty() {
                " (no report; see the test output above)"
            } else {
                ""
            }
        );
    }
    println!();
    println!("gate-ui: {} missions passed", rows.len());
    Ok(())
}
