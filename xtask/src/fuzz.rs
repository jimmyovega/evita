//! `cargo xtask fuzz [--secs N] [--targets decode,exif,...]`: one fuzz campaign
//! over every cargo-fuzz target (#33, docs/security.md T1).
//!
//! 1. Checks that nightly Rust and cargo-fuzz are installed.
//! 2. Seeds the corpora: synthetic images from `evita-io`'s `fuzz_seeds` example
//!    for `decode`; the committed `fuzz/seeds/<target>/` for the others. Never photos.
//! 3. Builds every target once, then runs them in parallel (one libFuzzer process
//!    each) for `--secs` seconds (default 600), with a 2 GB RSS limit and a 30 s
//!    per-input timeout.
//! 4. Minimises each new crash with `cargo fuzz tmin` (OOMs and timeouts are kept
//!    as found) and copies it
//!    to `fuzz/regressions/<target>/` (no file extension), where
//!    `cargo test -p evita-io` replays it. Commit it with the fix.
//! 5. Prints a Markdown summary (also written to `target/fuzz-campaign/summary.md`)
//!    and exits non-zero if any target found something or failed to run.
//!
//! Runs locally on Linux and weekly in CI (`.github/workflows/security.yml`).

use anyhow::{Context, Result, bail};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Instant,
};

pub const TARGETS: &[&str] = &["decode", "exif", "icc", "project"];

struct Opts {
    secs: u64,
    targets: Vec<String>,
}

fn parse(args: &[String]) -> Result<Opts> {
    let mut o = Opts {
        secs: 600,
        targets: TARGETS.iter().map(|s| s.to_string()).collect(),
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--secs" => {
                o.secs = it
                    .next()
                    .context("--secs needs a number")?
                    .parse()
                    .context("--secs needs a whole number of seconds")?
            }
            "--targets" => {
                o.targets = it
                    .next()
                    .context("--targets needs a comma-separated list")?
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if let Some(bad) = o.targets.iter().find(|t| !TARGETS.contains(&t.as_str())) {
                    bail!("unknown fuzz target `{bad}`; known: {}", TARGETS.join(", "));
                }
            }
            other => bail!(
                "unknown option `{other}`; usage: cargo xtask fuzz [--secs N] [--targets a,b]"
            ),
        }
    }
    Ok(o)
}

/// `cargo +nightly …` from the repo root. The rustup proxy picks nightly even
/// though `rust-toolchain.toml` pins stable; drop the variables a stable parent
/// cargo sets so they don't leak into the nightly build.
fn nightly(root: &Path) -> Command {
    let mut c = Command::new("cargo");
    c.arg("+nightly")
        .current_dir(root)
        .env_remove("RUSTUP_TOOLCHAIN")
        .env_remove("RUSTC")
        .env_remove("CARGO");
    c
}

fn files(dir: &Path) -> BTreeSet<PathBuf> {
    fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .collect()
        })
        .unwrap_or_default()
}

/// A finding libFuzzer saved: `crash-…`, `oom-…`, `timeout-…`, `leak-…`.
fn is_finding(p: &Path) -> bool {
    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        ["crash-", "oom-", "timeout-", "leak-"]
            .iter()
            .any(|k| n.starts_with(k))
    })
}

#[derive(Default)]
struct Stats {
    execs: Option<u64>,
    peak_rss_mb: Option<u64>,
    cov: Option<u64>,
    corpus: Option<u64>,
}

/// Reads libFuzzer's `-print_final_stats=1` lines and its last status line
/// (`#N  DONE  cov: X ft: Y corp: Z/…`).
fn stats(log: &str) -> Stats {
    let num = |s: &str| {
        s.trim()
            .split(['/', ' '])
            .next()
            .and_then(|n| n.parse().ok())
    };
    let mut s = Stats::default();
    for line in log.lines() {
        if let Some(v) = line.strip_prefix("stat::number_of_executed_units:") {
            s.execs = num(v);
        } else if let Some(v) = line.strip_prefix("stat::peak_rss_mb:") {
            s.peak_rss_mb = num(v);
        } else if line.starts_with('#') && line.contains(" cov: ") {
            let field = |k: &str| line.split(k).nth(1).and_then(num);
            s.cov = field(" cov: ").or(s.cov);
            s.corpus = field(" corp: ").or(s.corpus);
        }
    }
    s
}

pub fn run(root: &Path, args: &[String]) -> Result<()> {
    let o = parse(args)?;
    let have_fuzz = nightly(root)
        .args(["fuzz", "--version"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !have_fuzz {
        bail!(
            "needs nightly Rust and cargo-fuzz: `rustup toolchain install nightly --profile minimal` and `cargo install cargo-fuzz --locked`"
        );
    }

    let fuzz = root.join("fuzz");
    let work = root.join("target/fuzz-campaign");
    fs::create_dir_all(&work)?;

    // Seeds. The decode corpus gets synthetic images; generating is idempotent.
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let ok = Command::new(&cargo)
        .args([
            "run",
            "-q",
            "-p",
            "evita-io",
            "--example",
            "fuzz_seeds",
            "--",
        ])
        .arg(fuzz.join("corpus/decode"))
        .current_dir(root)
        .status()?
        .success();
    if !ok {
        bail!("generating decode seeds failed");
    }

    eprintln!("fuzz: building {} target(s) on nightly", o.targets.len());
    let ok = nightly(root).args(["fuzz", "build"]).status()?.success();
    if !ok {
        bail!("`cargo +nightly fuzz build` failed");
    }

    struct Job {
        target: String,
        child: Child,
        log: PathBuf,
        before: BTreeSet<PathBuf>,
    }
    let started = Instant::now();
    let mut jobs = Vec::new();
    for t in &o.targets {
        let corpus = fuzz.join("corpus").join(t);
        fs::create_dir_all(&corpus)?;
        let artifacts = fuzz.join("artifacts").join(t);
        fs::create_dir_all(&artifacts)?;
        let log = work.join(format!("{t}.log"));
        let mut cmd = nightly(root);
        cmd.args(["fuzz", "run", t]).arg(&corpus);
        let seeds = fuzz.join("seeds").join(t);
        if seeds.is_dir() {
            cmd.arg(&seeds);
        }
        cmd.arg("--")
            .arg(format!("-max_total_time={}", o.secs))
            .args(["-rss_limit_mb=2048", "-timeout=30", "-print_final_stats=1"])
            .stdout(fs::File::create(&log)?)
            .stderr(fs::File::options().append(true).open(&log)?);
        eprintln!("fuzz: {t} for {} s → {}", o.secs, log.display());
        jobs.push(Job {
            target: t.clone(),
            child: cmd
                .spawn()
                .with_context(|| format!("starting fuzz target {t}"))?,
            log,
            before: files(&artifacts),
        });
    }

    let mut rows = Vec::new();
    let mut bad = 0;
    for mut j in jobs {
        let status = j.child.wait()?;
        let log = fs::read_to_string(&j.log).unwrap_or_default();
        let s = stats(&log);
        let artifacts = fuzz.join("artifacts").join(&j.target);
        let new: Vec<PathBuf> = files(&artifacts)
            .difference(&j.before)
            .filter(|p| is_finding(p))
            .cloned()
            .collect();
        let mut result = if new.is_empty() && status.success() {
            "clean".to_string()
        } else if new.is_empty() {
            bad += 1;
            format!(
                "failed to run (exit {:?}), see {}",
                status.code(),
                j.log.display()
            )
        } else {
            bad += 1;
            String::new()
        };
        for f in &new {
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            let kept = minimise(root, &j.target, f, &artifacts)?;
            let dest = fuzz.join("regressions").join(&j.target).join(&name);
            fs::create_dir_all(dest.parent().unwrap())?;
            fs::copy(&kept, &dest)?;
            result.push_str(&format!(
                "**{}** → `fuzz/regressions/{}/{}` ({} bytes) ",
                name.split('-').next().unwrap_or("finding"),
                j.target,
                name,
                fs::metadata(&dest)?.len()
            ));
        }
        let secs = o.secs.max(1);
        rows.push(format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            j.target,
            o.secs,
            s.execs.map_or("-".into(), |e| e.to_string()),
            s.execs.map_or("-".into(), |e| (e / secs).to_string()),
            s.cov.map_or("-".into(), |c| c.to_string()),
            s.corpus.map_or("-".into(), |c| c.to_string()),
            s.peak_rss_mb.map_or("-".into(), |m| m.to_string()),
            result.trim()
        ));
    }

    let mut md = format!(
        "fuzz campaign: {} target(s), {} s each, {:.0} s wall\n\n| Target | Seconds | Execs | Exec/s | Coverage | Corpus | Peak RSS MB | Result |\n|---|---|---|---|---|---|---|---|\n",
        o.targets.len(),
        o.secs,
        started.elapsed().as_secs_f64()
    );
    for r in &rows {
        md.push_str(r);
        md.push('\n');
    }
    fs::write(work.join("summary.md"), &md)?;
    println!("{md}");
    if bad > 0 {
        bail!(
            "{bad} target(s) found a crash/OOM/timeout or failed to run; regression inputs were copied to fuzz/regressions/ (replayed by `cargo test -p evita-io`)"
        );
    }
    Ok(())
}

/// Minimises a crash with `cargo fuzz tmin`; returns the smallest input found
/// (the original if minimising fails).
///
/// OOMs, timeouts and leaks are kept as found: tmin accepts *any* crash while
/// shrinking, so it can turn an OOM into an unrelated panic and lose the bug
/// (seen in the first Omarchy campaign, 2026-12-08).
fn minimise(root: &Path, target: &str, input: &Path, artifacts: &Path) -> Result<PathBuf> {
    let is_crash = input
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("crash-"));
    if !is_crash {
        return Ok(input.to_path_buf());
    }
    let before = files(artifacts);
    let _ = nightly(root)
        .args(["fuzz", "tmin", target])
        .arg(input)
        .args(["--", "-rss_limit_mb=2048", "-timeout=30"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let min = files(artifacts)
        .difference(&before)
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("minimized-from-"))
        })
        .min_by_key(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(u64::MAX))
        .cloned();
    Ok(min.unwrap_or_else(|| input.to_path_buf()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_options() {
        let o = parse(&[]).unwrap();
        assert_eq!(o.secs, 600);
        assert_eq!(o.targets.len(), TARGETS.len());
        let o = parse(&[
            "--secs".into(),
            "5".into(),
            "--targets".into(),
            "exif, icc".into(),
        ])
        .unwrap();
        assert_eq!(o.secs, 5);
        assert_eq!(o.targets, ["exif", "icc"]);
        assert!(parse(&["--targets".into(), "jpeg".into()]).is_err());
        assert!(parse(&["--secs".into(), "ten".into()]).is_err());
        assert!(parse(&["--fast".into()]).is_err());
    }

    #[test]
    fn reads_libfuzzer_stats() {
        let log = "INFO: seed\n#1024\tpulse  cov: 10 ft: 12 corp: 3/40b exec/s: 0\n#90000\tDONE   cov: 812 ft: 2210 corp: 341/52Kb lim: 4096 exec/s: 1500 rss: 120Mb\nstat::number_of_executed_units: 90000\nstat::peak_rss_mb: 131\n";
        let s = stats(log);
        assert_eq!(s.execs, Some(90000));
        assert_eq!(s.peak_rss_mb, Some(131));
        assert_eq!(s.cov, Some(812));
        assert_eq!(s.corpus, Some(341));
    }

    #[test]
    fn findings_are_recognised_by_prefix() {
        assert!(is_finding(Path::new("crash-abc")));
        assert!(is_finding(Path::new("oom-abc")));
        assert!(is_finding(Path::new("timeout-abc")));
        assert!(!is_finding(Path::new("minimized-from-abc")));
        assert!(!is_finding(Path::new("seed-jpeg")));
    }
}
