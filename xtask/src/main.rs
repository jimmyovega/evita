//! `cargo xtask <command>`
//!   fetch-models   download every `ready` model into models/cache/ and verify SHA-256
//!                  (`--skip-convert`: don't fetch upstream files for local conversion)
//!   verify-models  re-hash cached models against the manifest
//!   fetch-fixtures download test portraits into tests/fixtures/cache/; pins SHA-256 in fixtures.lock
//!   check-unsafe   enforce the unsafe-code policy (forbid outside FFI crates)
//!   unsafe-crates  list crates that contain unsafe code (CI runs Miri on them)
//!   gate-smoke     run the real-photo gate checks locally and print a summary table ([--keep])
//!   gate-ui        drive the editor through the scripted missions and print a summary table ([--software] [--photos DIR] [--big N])
//!   gate-hyprland  drive the editor's window through Hyprland tile/float/fullscreen/resize/scale checks ([--screenshots] [--keep])
//!   check-offline  fail if the app or CLI depends on an HTTP/TLS/socket crate (#41)
//!   fuzz           run every cargo-fuzz target in parallel, keep minimised crashes ([--secs N] [--targets a,b])
#![forbid(unsafe_code)]

use anyhow::{Context, Result, bail};
use evita_ml::{Hosting, Manifest, manifest::sha256_file};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

mod fixtures;
mod fuzz;
mod gate_hyprland;
mod gate_smoke;
mod gate_ui;
mod offline;
mod unsafe_policy;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn main() -> Result<()> {
    let cmd = std::env::args().nth(1).unwrap_or_default();
    match cmd.as_str() {
        "fetch-fixtures" => return fixtures::fetch(&root().join("tests/fixtures")),
        "check-unsafe" => return unsafe_policy::check(&root()),
        "check-offline" => return offline::check(&root()),
        "gate-smoke" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return gate_smoke::run(&root(), &rest);
        }
        "gate-ui" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return gate_ui::run(&root(), &rest);
        }
        "gate-hyprland" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return gate_hyprland::run(&root(), &rest);
        }
        "fuzz" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            return fuzz::run(&root(), &rest);
        }
        "unsafe-crates" => {
            for c in unsafe_policy::unsafe_crates(&unsafe_policy::members(&root())?)? {
                println!("{c}");
            }
            return Ok(());
        }
        _ => {}
    }
    let manifest = Manifest::load(&root().join("models/manifest.toml"))?;
    let cache = root().join("models/cache");
    match cmd.as_str() {
        "fetch-models" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            let skip_convert = match rest.as_slice() {
                [] => false,
                [f] if f == "--skip-convert" => true,
                _ => bail!("usage: cargo xtask fetch-models [--skip-convert]"),
            };
            fetch(&manifest, &cache, skip_convert)
        }
        "verify-models" => verify(&manifest, &cache),
        _ => {
            eprintln!(
                "usage: cargo xtask <fetch-models|verify-models|fetch-fixtures|check-unsafe|check-offline|unsafe-crates|gate-smoke|gate-ui|gate-hyprland|fuzz>"
            );
            std::process::exit(2);
        }
    }
}

/// Download `url` to `dest`, verifying `want` before the file appears at `dest`.
/// No credentials are sent: our Release is public, and upstream hosts must
/// never see a GitHub token (ADR-0004).
fn download(name: &str, url: &str, want: &str, dest: &Path) -> Result<()> {
    println!("fetch   {name} <- {url}");
    let resp = ureq::get(url)
        .set("Accept", "application/octet-stream")
        .call()
        .with_context(|| format!("downloading {name}"))?;
    // Stream into `<file>.part`, verify, then rename: a partial or tampered
    // download never sits at the path the app loads from (issue #36).
    let tmp = dest.with_extension("part");
    let copied = fs::File::create(&tmp)
        .and_then(|mut f| io::copy(&mut resp.into_reader(), &mut f).map(drop));
    if let Err(err) = copied {
        fs::remove_file(&tmp).ok();
        return Err(err).with_context(|| format!("downloading {name}"));
    }
    let got = sha256_file(&tmp)?;
    if got != want {
        fs::remove_file(&tmp).ok();
        bail!("{name}: sha256 mismatch (got {got}, want {want})");
    }
    fs::rename(&tmp, dest)?;
    Ok(())
}

/// `skip_convert`: leave `convert` models alone (CI can't convert them).
fn fetch(m: &Manifest, cache: &Path, skip_convert: bool) -> Result<()> {
    fs::create_dir_all(cache)?;
    let (mut n, mut to_convert) = (0, Vec::new());
    for e in m.ready() {
        let dest = cache.join(e.file_name());
        let want = e.sha256.as_deref().unwrap_or_default();
        if dest.exists() && sha256_file(&dest)? == want {
            println!("ok      {}", e.name);
            continue;
        }
        let url = e.url.as_deref().unwrap_or_default();
        if e.hosting == Hosting::Convert {
            if skip_convert {
                println!("skip    {} (local conversion only)", e.name);
                continue;
            }
            // Restricted weights: fetch the upstream file, convert on this machine.
            let src_dir = cache.join("upstream");
            fs::create_dir_all(&src_dir)?;
            let src = src_dir.join(format!("{}.src", e.name));
            let src_want = e.upstream_sha256.as_deref().unwrap_or_default();
            if !(src.exists() && sha256_file(&src)? == src_want) {
                download(&e.name, url, src_want, &src)?;
            }
            to_convert.push(e.name.as_str());
            continue;
        }
        download(&e.name, url, want, &dest)?;
        n += 1;
    }
    let planned = m.models.len() - m.ready().count();
    println!("{n} downloaded; {planned} model(s) still planned (not yet published)");
    if !to_convert.is_empty() {
        println!(
            "{} model(s) need a local conversion from their upstream file (ADR-0004); \
             run each converter, then `cargo xtask verify-models`:",
            to_convert.len()
        );
        for name in to_convert {
            println!("  {name}: see models/convert/{name}.py (instructions at the top)");
        }
    }
    Ok(())
}

fn verify(m: &Manifest, cache: &Path) -> Result<()> {
    let mut bad = 0;
    for e in m.ready() {
        let p = cache.join(e.file_name());
        let status = match sha256_file(&p) {
            Ok(h) if Some(h.as_str()) == e.sha256.as_deref() => "ok",
            Ok(_) => {
                bad += 1;
                "MISMATCH"
            }
            Err(_) => {
                bad += 1;
                "missing"
            }
        };
        println!("{status:<9} {}", e.name);
    }
    if bad > 0 {
        bail!("{bad} model(s) failed verification");
    }
    Ok(())
}
