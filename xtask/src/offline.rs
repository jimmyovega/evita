//! `cargo xtask check-offline` (#41, docs/security.md T7): the app and CLI must
//! have no network stack. Fails if any normal (non-dev, non-build) dependency
//! of the shipped binaries, on any target, is an HTTP, TLS or socket client.

use anyhow::{Context, Result, bail};
use std::{collections::BTreeSet, path::Path, process::Command};

/// Shipped binaries whose dependency trees are checked. `evita-models` ships
/// too but is the one program meant to download (the model installer); it is
/// listed in [`NETWORK`] so the app and CLI can never depend on it.
const SHIPPED: &[&str] = &["evita-app", "evita-cli"];

/// Crates that exist to talk to the network.
const NETWORK: &[&str] = &[
    "evita-models",
    "reqwest",
    "hyper",
    "hyper-util",
    "h2",
    "h3",
    "ureq",
    "curl",
    "curl-sys",
    "isahc",
    "attohttpc",
    "surf",
    "rustls",
    "native-tls",
    "openssl",
    "openssl-sys",
    "tokio-rustls",
    "tokio-native-tls",
    "quinn",
    "websocket",
    "tungstenite",
    "tokio-tungstenite",
    "trust-dns-resolver",
    "hickory-resolver",
];
// Not listed: `mio` and `socket2`. They are socket primitives, not clients,
// and arrive only through rawler's `tokio = { features = ["full"] }`. Nothing
// in Evita opens a socket; docs/security.md T7 records this.

pub fn check(root: &Path) -> Result<()> {
    let mut found = BTreeSet::new();
    let mut total = 0;
    for bin in SHIPPED {
        let out = Command::new(env!("CARGO"))
            .current_dir(root)
            .args([
                "tree", "-p", bin, "-e", "normal", "--target", "all", "--prefix", "none",
            ])
            .args(["--format", "{p}", "--locked"])
            .output()
            .context("running cargo tree")?;
        if !out.status.success() {
            bail!(
                "cargo tree -p {bin} failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let name = line.split_whitespace().next().unwrap_or_default();
            total += 1;
            if is_network(name) {
                found.insert(format!("{bin} -> {}", line.trim()));
            }
        }
    }
    if found.is_empty() {
        println!("check-offline: {total} dependency lines across {SHIPPED:?}, no network crates");
        return Ok(());
    }
    for f in &found {
        eprintln!("network crate: {f}");
    }
    bail!(
        "the app must stay offline (#41); remove these dependencies or explain the exception in docs/security.md"
    )
}

fn is_network(name: &str) -> bool {
    NETWORK.contains(&name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_network_crates_are_flagged() {
        assert!(is_network("reqwest"));
        assert!(is_network("rustls"));
        assert!(!is_network("wgpu"));
        assert!(!is_network("hyperfine-like"));
    }
}
