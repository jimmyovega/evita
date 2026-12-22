//! Photo folders for the gates. People keep their photos in subfolders (by
//! shoot, by camera), so `tests/fixtures/private` is walked recursively.
//!
//! Omarchy, 2026-12-21: the private photos sat one folder down, and both
//! gate-smoke and gate-ui looked only at the top level. They silently measured
//! the public fixtures instead.

use std::{
    fs,
    path::{Path, PathBuf},
};

/// Every non-hidden file under `dir`, subfolders included, sorted. Hidden
/// files and folders (`.DS_Store`, `.thumbnails/`) are skipped. A missing
/// folder has no files.
pub fn files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk(dir, &mut out);
    out.sort();
    out
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with('.'))
        {
            continue;
        }
        if p.is_dir() {
            walk(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

/// A flat folder holding `photos` as `p0000.<ext>`, … (links where the OS
/// allows, else copies), for tools that open one folder level, like the
/// editor. Names carry no trace of the originals. Replaces `dir`.
pub fn flatten(photos: &[PathBuf], dir: &Path) -> std::io::Result<()> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir)?;
    for (i, p) in photos.iter().enumerate() {
        let ext = p
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy()))
            .unwrap_or_default();
        let to = dir.join(format!("p{i:04}{ext}"));
        let from = fs::canonicalize(p)?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(&from, &to)?;
        #[cfg(not(unix))]
        if fs::hard_link(&from, &to).is_err() {
            fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let r =
            std::env::temp_dir().join(format!("evita-xtask-photos-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&r);
        fs::create_dir_all(&r).unwrap();
        r
    }

    #[test]
    fn photos_in_subfolders_are_found_and_hidden_ones_are_not() {
        let r = tmp("walk");
        fs::create_dir_all(r.join("shoot/raw")).unwrap();
        fs::create_dir_all(r.join(".thumbnails")).unwrap();
        fs::write(r.join("top.jpg"), b"x").unwrap();
        fs::write(r.join("shoot/a.jpg"), b"x").unwrap();
        fs::write(r.join("shoot/raw/b.ARW"), b"x").unwrap();
        fs::write(r.join(".DS_Store"), b"x").unwrap();
        fs::write(r.join(".thumbnails/c.png"), b"x").unwrap();
        let found: Vec<_> = files(&r)
            .iter()
            .map(|p| p.strip_prefix(&r).unwrap().to_path_buf())
            .collect();
        assert_eq!(
            found,
            [
                PathBuf::from("shoot/a.jpg"),
                PathBuf::from("shoot/raw/b.ARW"),
                PathBuf::from("top.jpg")
            ]
        );
        assert!(files(&r.join("missing")).is_empty());
        let _ = fs::remove_dir_all(&r);
    }

    #[test]
    fn flatten_keeps_extensions_and_drops_names() {
        let r = tmp("flat");
        fs::create_dir_all(r.join("in/sub")).unwrap();
        fs::write(r.join("in/sub/holiday.NEF"), b"raw").unwrap();
        fs::write(r.join("in/me.jpg"), b"jpg").unwrap();
        let out = r.join("out");
        flatten(&files(&r.join("in")), &out).unwrap();
        let mut names: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, ["p0000.jpg", "p0001.NEF"]);
        assert_eq!(fs::read(out.join("p0001.NEF")).unwrap(), b"raw");
        let _ = fs::remove_dir_all(&r);
    }
}
