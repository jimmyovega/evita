//! `cargo xtask gate-ui` (#84): run the scripted exploratory missions against
//! the real editor (release build, this machine's GPU) and print an aggregate
//! table to paste into the milestone charter.
//!
//! Options:
//! - `--software`: use a software GPU adapter (WARP/lavapipe) like CI.
//! - `--photos <folder>`: run the big-folder mission on your own folder (e.g.
//!   `tests/fixtures/private`). The table shows only counts and timings; no
//!   file names, paths or pixels leave the run. If `tests/fixtures/private`
//!   is missing or empty, the public portraits in `tests/fixtures/cache` are
//!   used instead and the header says so.
//! - `--big <n>`: number of synthetic photos for the big-folder mission (60).

use anyhow::{Context, Result, bail};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const PRIVATE: &str = "tests/fixtures/private";
const CACHE: &str = "tests/fixtures/cache";
const OWN: &str = "big folder: your photos (aggregates only)";
const FALLBACK: &str = "big folder: public fixtures (no private photos on this machine)";

fn has_files(dir: &Path) -> bool {
    !crate::photos::files(dir).is_empty()
}

/// Resolves `--photos`. The documented gate command names the private folder,
/// which a machine may not have (it is git-ignored and never synced): then the
/// public portraits from `cargo xtask fetch-fixtures` stand in, and the report
/// header says so. Any other missing folder is an error (likely a typo).
/// Photos in subfolders count: the editor opens one folder level, so they are
/// gathered into a flat folder of links under `target/` first.
fn photo_folder(root: &Path, arg: &str) -> Result<(PathBuf, &'static str)> {
    let given = Path::new(arg);
    let found = crate::photos::files(given);
    if !found.is_empty() {
        let flat = found.iter().all(|p| p.parent() == Some(given));
        if flat {
            return Ok((fs::canonicalize(given)?, OWN));
        }
        let dir = root.join("target/gate-ui-photos");
        crate::photos::flatten(&found, &dir).context("gathering the photos from subfolders")?;
        return Ok((fs::canonicalize(&dir)?, OWN));
    }
    if given.ends_with(PRIVATE) {
        let cache = root.join(CACHE);
        if has_files(&cache) {
            return Ok((fs::canonicalize(&cache)?, FALLBACK));
        }
        bail!(
            "no photos in {PRIVATE} or {CACHE}; run `cargo xtask fetch-fixtures` \
             or put your own photos in {PRIVATE}"
        );
    }
    bail!("--photos folder {arg} has no files (or doesn't exist)")
}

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
        .env("EVITA_GATE_UI", "run")
        .env(
            "EVITA_GATE_GPU",
            if software { "software" } else { "hardware" },
        );
    let mut source = "synthetic photos";
    if let Some(p) = &photos {
        let (dir, label) = photo_folder(root, p)?;
        if label == FALLBACK {
            eprintln!(
                "gate-ui: {PRIVATE} is missing or empty on this machine; \
                 using the public fixtures in {CACHE} instead"
            );
        }
        source = label;
        cmd.env("EVITA_GATE_UI_PHOTOS", dir);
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
        source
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

#[cfg(test)]
mod tests {
    use super::*;

    fn root(name: &str) -> PathBuf {
        let r =
            std::env::temp_dir().join(format!("evita-xtask-gateui-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&r);
        fs::create_dir_all(r.join(CACHE)).unwrap();
        r
    }

    /// Omarchy, 2026-12-14: `gate-ui --photos tests/fixtures/private` failed
    /// with "No such file or directory" on a machine without private photos.
    #[test]
    fn missing_private_folder_falls_back_to_public_fixtures() {
        let r = root("fallback");
        fs::write(r.join(CACHE).join("a.jpg"), b"x").unwrap();
        let arg = r.join(PRIVATE);
        let (dir, label) = photo_folder(&r, arg.to_str().unwrap()).unwrap();
        assert_eq!(dir, fs::canonicalize(r.join(CACHE)).unwrap());
        assert_eq!(label, FALLBACK);

        fs::create_dir_all(&arg).unwrap(); // present but empty: still falls back
        assert_eq!(photo_folder(&r, arg.to_str().unwrap()).unwrap().1, FALLBACK);

        fs::write(arg.join("b.jpg"), b"x").unwrap();
        let (dir, label) = photo_folder(&r, arg.to_str().unwrap()).unwrap();
        assert_eq!(dir, fs::canonicalize(&arg).unwrap());
        assert_eq!(label, OWN);
        let _ = fs::remove_dir_all(&r);
    }

    /// Omarchy, 2026-12-21: private photos one folder down were ignored and
    /// the public fixtures were measured instead.
    #[test]
    fn private_photos_in_subfolders_are_used() {
        let r = root("nested");
        fs::write(r.join(CACHE).join("a.jpg"), b"x").unwrap();
        let arg = r.join(PRIVATE);
        fs::create_dir_all(arg.join("shoot")).unwrap();
        fs::write(arg.join("shoot/b.jpg"), b"x").unwrap();
        let (dir, label) = photo_folder(&r, arg.to_str().unwrap()).unwrap();
        assert_eq!(label, OWN);
        assert_eq!(
            dir,
            fs::canonicalize(r.join("target/gate-ui-photos")).unwrap()
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        let _ = fs::remove_dir_all(&r);
    }

    #[test]
    fn no_photos_anywhere_says_what_to_do() {
        let r = root("none");
        let arg = r.join(PRIVATE);
        let e = photo_folder(&r, arg.to_str().unwrap())
            .unwrap_err()
            .to_string();
        assert!(e.contains("fetch-fixtures"), "{e}");
        let _ = fs::remove_dir_all(&r);
    }

    #[test]
    fn other_missing_folder_is_an_error_not_a_fallback() {
        let r = root("typo");
        fs::write(r.join(CACHE).join("a.jpg"), b"x").unwrap();
        let arg = r.join("tests/fixtures/privte");
        assert!(photo_folder(&r, arg.to_str().unwrap()).is_err());
        let _ = fs::remove_dir_all(&r);
    }
}
