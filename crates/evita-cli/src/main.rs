//! `evita` — headless command line. `analyze` and `bench` land in M3.
#![forbid(unsafe_code)]

mod analyze;
mod apply;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use evita_ml::{Manifest, ModelStatus};
use std::path::{Path, PathBuf};

/// Where the model manifest lives relative to the repo root or the unpacked release.
const MANIFEST_REL: &str = "models/manifest.toml";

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
        /// Manifest file. Default: models/manifest.toml in the current folder,
        /// then next to the evita executable.
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
    /// Apply edits to images and export them.
    ///
    /// Example: evita apply photos/*.jpg -o out --exposure 0.5 --format png
    Apply(apply::ApplyArgs),
    /// Run scene analysis (faces, landmarks, parsing, matte, pose) and print
    /// timings as tab-separated lines, without file names.
    ///
    /// Example: evita analyze photos/*.jpg --backend directml
    Analyze(analyze::AnalyzeArgs),
}

/// Picks the manifest: an explicit path wins; otherwise the first existing
/// default among the current folder and the executable's folder.
fn resolve_manifest(
    explicit: Option<PathBuf>,
    cwd: &Path,
    exe_dir: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p);
    }
    let candidates: Vec<PathBuf> = std::iter::once(cwd)
        .chain(exe_dir)
        .map(|d| d.join(MANIFEST_REL))
        .collect();
    if let Some(found) = candidates.iter().find(|p| p.is_file()) {
        return Ok(found.clone());
    }
    let tried = candidates
        .iter()
        .map(|p| format!("  {}", p.display()))
        .collect::<Vec<_>>()
        .join("\n");
    bail!("no model manifest found; looked in:\n{tried}\nPass --manifest <file> to choose one.")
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
            // Informational only: a missing GPU is reported, not an error.
            match evita_gpu::GpuContext::new() {
                Ok(ctx) => {
                    let i = ctx.adapter_info();
                    println!("gpu: {} ({:?}, {:?})", i.name, i.backend, i.device_type);
                }
                Err(e) => println!("gpu: none ({e})"),
            }
        }
        Command::Apply(args) => {
            let exe_dir = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(Path::to_path_buf));
            let manifest = resolve_manifest(None, &std::env::current_dir()?, exe_dir.as_deref());
            apply::run(args, manifest)?;
        }
        Command::Analyze(args) => {
            let exe_dir = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(Path::to_path_buf));
            let path = resolve_manifest(
                args.manifest.clone(),
                &std::env::current_dir()?,
                exe_dir.as_deref(),
            )?;
            analyze::run(args, path)?;
        }
        Command::Models { manifest } => {
            let exe_dir = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(Path::to_path_buf));
            let path = resolve_manifest(manifest, &std::env::current_dir()?, exe_dir.as_deref())?;
            let m = Manifest::load(&path)?;
            if m.models.is_empty() {
                println!("no models in {}", path.display());
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("evita-cli-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn put_manifest(dir: &Path) -> PathBuf {
        let p = dir.join(MANIFEST_REL);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, "").unwrap();
        p
    }

    #[test]
    fn explicit_path_wins() {
        let d = temp("explicit");
        put_manifest(&d);
        let p = resolve_manifest(Some("x.toml".into()), &d, Some(&d)).unwrap();
        assert_eq!(p, PathBuf::from("x.toml"));
    }

    #[test]
    fn prefers_current_folder_then_exe_folder() {
        let (cwd, exe) = (temp("cwd"), temp("exe"));
        let in_exe = put_manifest(&exe);
        assert_eq!(resolve_manifest(None, &cwd, Some(&exe)).unwrap(), in_exe);
        let in_cwd = put_manifest(&cwd);
        assert_eq!(resolve_manifest(None, &cwd, Some(&exe)).unwrap(), in_cwd);
    }

    #[test]
    fn missing_everywhere_names_every_place_tried() {
        let (cwd, exe) = (temp("none-cwd"), temp("none-exe"));
        let msg = resolve_manifest(None, &cwd, Some(&exe))
            .unwrap_err()
            .to_string();
        assert!(msg.contains(&cwd.display().to_string()), "{msg}");
        assert!(msg.contains(&exe.display().to_string()), "{msg}");
    }
}
