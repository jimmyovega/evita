//! `evita` — headless command line. `apply`, `analyze` and `bench` land in M1–M3.

use anyhow::Result;
use clap::{Parser, Subcommand};
use evita_ml::{Manifest, ModelStatus};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "evita",
    version,
    about = "Evita portrait retouching (headless)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Print build and platform information.
    Info,
    /// List models in the manifest and their status.
    Models {
        #[arg(long, default_value = "models/manifest.toml")]
        manifest: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Info => {
            println!("evita {}", env!("CARGO_PKG_VERSION"));
            println!(
                "target: {}-{}",
                std::env::consts::ARCH,
                std::env::consts::OS
            );
        }
        Command::Models { manifest } => {
            let m = Manifest::load(&manifest)?;
            for e in &m.models {
                let s = match e.status {
                    ModelStatus::Planned => "planned",
                    ModelStatus::Ready => "ready",
                };
                println!(
                    "{:<28} {:<24} {:<4} {:<8} {}",
                    e.name, e.task, e.milestone, s, e.license
                );
            }
        }
    }
    Ok(())
}
