//! `cargo xtask <command>`
//!   fetch-models   download every `ready` model into models/cache/ and verify SHA-256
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
use evita_ml::{Manifest, manifest::sha256_file};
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
        "fetch-models" => fetch(&manifest, &cache),
        "verify-models" => verify(&manifest, &cache),
        _ => {
            eprintln!(
                "usage: cargo xtask <fetch-models|verify-models|fetch-fixtures|check-unsafe|check-offline|unsafe-crates|gate-smoke|gate-ui|gate-hyprland|fuzz>"
            );
            std::process::exit(2);
        }
    }
}

fn fetch(m: &Manifest, cache: &Path) -> Result<()> {
    fs::create_dir_all(cache)?;
    let mut n = 0;
    for e in m.ready() {
        let dest = cache.join(e.file_name());
        let want = e.sha256.as_deref().unwrap_or_default();
        if dest.exists() && sha256_file(&dest)? == want {
            println!("ok      {}", e.name);
            continue;
        }
        let url = e.url.as_deref().unwrap_or_default();
        println!("fetch   {} <- {url}", e.name);
        // Private release assets need a token; GITHUB_TOKEN or `gh auth token`.
        let mut req = ureq::get(url).set("Accept", "application/octet-stream");
        if let Ok(tok) = std::env::var("GITHUB_TOKEN") {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
        let resp = req
            .call()
            .with_context(|| format!("downloading {}", e.name))?;
        // Stream into `<file>.part`, verify, then rename: a partial or tampered
        // download never sits at the path the app loads from (issue #36).
        let tmp = dest.with_extension("part");
        let copied = fs::File::create(&tmp)
            .and_then(|mut f| io::copy(&mut resp.into_reader(), &mut f).map(drop));
        if let Err(err) = copied {
            fs::remove_file(&tmp).ok();
            return Err(err).with_context(|| format!("downloading {}", e.name));
        }
        let got = sha256_file(&tmp)?;
        if got != want {
            fs::remove_file(&tmp).ok();
            bail!("{}: sha256 mismatch (got {got}, want {want})", e.name);
        }
        fs::rename(&tmp, &dest)?;
        n += 1;
    }
    let planned = m.models.len() - m.ready().count();
    println!("{n} downloaded; {planned} model(s) still planned (not yet published)");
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
