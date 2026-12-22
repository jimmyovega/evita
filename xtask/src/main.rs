//! `cargo xtask <command>`
//!   fetch-models   download every `ready` model into models/cache/, convert the local-only
//!                  ones (needs Python 3.9–3.12) and verify SHA-256; the same code as the
//!                  shipped `evita-models` (`--skip-convert`: leave local-only models out)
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

use anyhow::{Result, bail};
use evita_ml::Manifest;
use std::{io, path::PathBuf};

mod fixtures;
mod fuzz;
mod gate_hyprland;
mod gate_smoke;
mod gate_ui;
mod offline;
mod photos;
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
            let report = evita_models::install(
                &manifest,
                &evita_models::Target::Flat(cache),
                &root().join("models/convert"),
                evita_models::Options {
                    convert: !skip_convert,
                    keep_venv: true,
                },
                &mut io::stdout(),
            )?;
            if report.failed() > 0 {
                bail!("{} model(s) failed", report.failed());
            }
            Ok(())
        }
        "verify-models" => {
            let bad = evita_models::verify(
                &manifest,
                &evita_models::Target::Flat(cache),
                &mut io::stdout(),
            )?;
            if !bad.is_empty() {
                bail!("{} model(s) failed verification", bad.len());
            }
            Ok(())
        }
        _ => {
            eprintln!(
                "usage: cargo xtask <fetch-models|verify-models|fetch-fixtures|check-unsafe|check-offline|unsafe-crates|gate-smoke|gate-ui|gate-hyprland|fuzz>"
            );
            std::process::exit(2);
        }
    }
}
