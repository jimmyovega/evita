//! `evita-models`: install Evita's AI models once, into the shared per-user
//! folder that every Evita release reads. Run it from the release folder (or
//! Help > Install AI models… in the editor).
//!
//!   evita-models               download, convert and verify every model
//!   evita-models --verify      only re-check the installed models
//!   options: --no-convert (skip models that need a local conversion),
//!            --keep-env (keep the conversion's Python environment),
//!            --dir DIR (install there instead of the shared folder),
//!            --no-pause (don't wait for Enter at the end)
#![forbid(unsafe_code)]

use anyhow::{Context, Result, bail};
use evita_ml::Manifest;
use evita_models::{Options, Target};
use std::{
    io::{self, BufRead, IsTerminal, Write},
    path::PathBuf,
    process::ExitCode,
};

struct Args {
    verify: bool,
    opts: Options,
    dir: Option<PathBuf>,
    pause: bool,
}

fn parse() -> Result<Args> {
    let mut a = Args {
        verify: false,
        opts: Options::default(),
        dir: None,
        pause: io::stdin().is_terminal(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--verify" => a.verify = true,
            "--no-convert" => a.opts.convert = false,
            "--keep-env" => a.opts.keep_venv = true,
            "--no-pause" => a.pause = false,
            "--dir" => a.dir = Some(it.next().context("--dir needs a folder")?.into()),
            "-h" | "--help" => {
                println!(
                    "evita-models [--verify] [--no-convert] [--keep-env] [--dir DIR] [--no-pause]\n\
                     Installs Evita's AI models into the folder every Evita release reads."
                );
                std::process::exit(0);
            }
            other => bail!("unknown option {other} (see --help)"),
        }
    }
    Ok(a)
}

fn run(a: &Args) -> Result<bool> {
    let manifest_path = evita_models::find_manifest().context(
        "models/manifest.toml not found next to evita-models; run it from the Evita folder",
    )?;
    let models = manifest_path.parent().context("manifest has no folder")?;
    let manifest = Manifest::load(&manifest_path)?;
    let dir = match &a.dir {
        Some(d) => d.clone(),
        None => evita_ml::shared_models_dir()
            .context("no per-user data folder (LOCALAPPDATA / HOME not set); use --dir")?,
    };
    let target = Target::Shared(dir);
    let mut out = io::stdout();
    writeln!(out, "Evita models -> {}", target.dir().display())?;
    if a.verify {
        let bad = evita_models::verify(&manifest, &target, &mut out)?;
        return Ok(bad.is_empty());
    }
    writeln!(
        out,
        "Downloads about 170 MB once; every Evita release on this computer uses them.\n"
    )?;
    let report = evita_models::install(
        &manifest,
        &target,
        &models.join("convert"),
        a.opts,
        &mut out,
    )?;
    writeln!(
        out,
        "\n{} of {} models installed{}.",
        report.installed(),
        report.models.len(),
        if report.failed() > 0 {
            format!(
                ", {} failed (see above); run evita-models again to retry",
                report.failed()
            )
        } else {
            String::new()
        }
    )?;
    if report.failed() == 0 {
        writeln!(
            out,
            "Done. Open (or reopen) a photo in Evita to analyse it."
        )?;
    }
    Ok(report.failed() == 0)
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("evita-models: {e:#}");
            return ExitCode::from(2);
        }
    };
    let ok = match run(&args) {
        Ok(ok) => ok,
        Err(e) => {
            eprintln!("evita-models: {e:#}");
            false
        }
    };
    if args.pause {
        print!("\nPress Enter to close.");
        let _ = io::stdout().flush();
        let _ = io::stdin().lock().lines().next();
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
