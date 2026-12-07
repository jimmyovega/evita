//! Unsafe-code policy (docs/security.md, T4; issue #35).
//!
//! - Every crate except the FFI crates must have `#![forbid(unsafe_code)]` at its root.
//! - FFI crates keep the workspace-wide `deny` and opt in per module with
//!   `#[allow(unsafe_code)]`; clippy's `undocumented_unsafe_blocks` requires a
//!   `// SAFETY:` comment on every block.
//! - `unsafe-crates` lists the crates that actually contain unsafe code, so CI runs
//!   Miri on exactly those.

use anyhow::{Result, bail};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Crates allowed to contain `unsafe` because they wrap C/C++ libraries
/// (ONNX Runtime / ncnn in evita-ml; colour management and RAW codecs in evita-io).
pub const FFI_CRATES: &[&str] = &["evita-ml", "evita-io"];

/// The attribute every non-FFI crate root must carry.
const FORBID: &str = concat!("#![forbid(", "unsafe", "_code)]");

#[derive(Debug, PartialEq)]
pub struct CrateInfo {
    pub name: String,
    pub dir: PathBuf,
}

/// Workspace members: `crates/*` plus `xtask`.
pub fn members(root: &Path) -> Result<Vec<CrateInfo>> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(root.join("crates"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("Cargo.toml").exists())
        .collect();
    dirs.push(root.join("xtask"));
    dirs.sort();
    Ok(dirs
        .into_iter()
        .map(|dir| CrateInfo {
            name: dir.file_name().unwrap().to_string_lossy().into_owned(),
            dir,
        })
        .collect())
}

fn crate_roots(dir: &Path) -> Vec<PathBuf> {
    ["src/lib.rs", "src/main.rs"]
        .iter()
        .map(|r| dir.join(r))
        .filter(|p| p.exists())
        .collect()
}

/// Policy violations, one message per problem. Empty means the policy holds.
pub fn violations(crates: &[CrateInfo]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for c in crates {
        if FFI_CRATES.contains(&c.name.as_str()) {
            continue;
        }
        let roots = crate_roots(&c.dir);
        if roots.is_empty() {
            out.push(format!("{}: no src/lib.rs or src/main.rs", c.name));
        }
        for r in roots {
            let text = fs::read_to_string(&r)?;
            if !text.lines().any(|l| l.trim() == FORBID) {
                out.push(format!("{}: {} is missing `{FORBID}`", c.name, r.display()));
            }
        }
    }
    Ok(out)
}

/// True if the source contains an unsafe block, fn, impl, trait or extern block
/// outside line comments.
pub fn contains_unsafe(src: &str) -> bool {
    let kw = concat!("uns", "afe");
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .any(|code| {
            code.match_indices(kw).any(|(i, _)| {
                let before_ok = code[..i]
                    .chars()
                    .last()
                    .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
                let rest = code[i + kw.len()..].trim_start();
                before_ok
                    && code[i + kw.len()..].starts_with(|c: char| c.is_whitespace() || c == '{')
                    && ["{", "fn", "impl", "trait", "extern"]
                        .iter()
                        .any(|k| rest.starts_with(k))
            })
        })
}

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            rs_files(&p, out)?;
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
    Ok(())
}

/// Crates whose `src/` contains unsafe code.
pub fn unsafe_crates(crates: &[CrateInfo]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for c in crates {
        let mut files = Vec::new();
        rs_files(&c.dir.join("src"), &mut files)?;
        for f in files {
            if contains_unsafe(&fs::read_to_string(&f)?) {
                out.push(c.name.clone());
                break;
            }
        }
    }
    Ok(out)
}

pub fn check(root: &Path) -> Result<()> {
    let v = violations(&members(root)?)?;
    if !v.is_empty() {
        for m in &v {
            eprintln!("FAIL    {m}");
        }
        bail!(
            "unsafe-code policy: {} problem(s). Add `{FORBID}` to the crate root, or, \
             for a crate that wraps C/C++, add it to FFI_CRATES in xtask/src/unsafe_policy.rs \
             and docs/security.md.",
            v.len()
        );
    }
    println!(
        "unsafe-code policy ok (FFI crates: {})",
        FFI_CRATES.join(", ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("evita-unsafe-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn krate(root: &Path, name: &str, lib: &str) -> CrateInfo {
        let dir = root.join("crates").join(name);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("Cargo.toml"), "").unwrap();
        fs::write(dir.join("src/lib.rs"), lib).unwrap();
        CrateInfo {
            name: name.into(),
            dir,
        }
    }

    #[test]
    fn missing_forbid_is_reported_but_ffi_crates_are_exempt() {
        let r = tmp("policy");
        let good = krate(
            &r,
            "evita-core",
            &format!("//! doc\n{FORBID}\npub fn f() {{}}\n"),
        );
        let bad = krate(&r, "evita-effects", "pub fn f() {}\n");
        let ffi = krate(&r, "evita-ml", "pub fn f() {}\n");
        let v = violations(&[good, bad, ffi]).unwrap();
        assert_eq!(v.len(), 1, "{v:?}");
        assert!(v[0].starts_with("evita-effects:"));
    }

    #[test]
    fn detects_unsafe_code_but_not_comments_or_identifiers() {
        let kw = concat!("uns", "afe");
        assert!(contains_unsafe(&format!("fn f() {{ {kw} {{ g() }} }}")));
        assert!(contains_unsafe(&format!("pub {kw} fn g() {{}}")));
        assert!(contains_unsafe(&format!("{kw} impl Send for X {{}}")));
        assert!(contains_unsafe(&format!("{kw} extern \"C\" {{ fn h(); }}")));
        assert!(!contains_unsafe(&format!("// {kw} {{ in a comment }}")));
        assert!(!contains_unsafe(&format!("let not_{kw} = 1;")));
        assert!(!contains_unsafe(&format!("#![forbid({kw}_code)]")));
    }

    #[test]
    fn the_real_workspace_follows_the_policy() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let v = violations(&members(&root).unwrap()).unwrap();
        assert!(v.is_empty(), "{v:?}");
    }
}
