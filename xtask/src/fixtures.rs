//! Test-portrait fixtures: `tests/fixtures/fixtures.toml` lists sources and licenses;
//! `fixtures.lock` pins each file's SHA-256 (written on first download, verified after).
//!
//! Every fixture is checked on each run. Missing files are downloaded, new pins are
//! saved, and any file that doesn't match its pin is moved aside to `<id>.bad`;
//! failures are reported together at the end.

use anyhow::{Context, Result, bail};
use evita_ml::manifest::sha256_file;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

#[derive(Debug, Deserialize)]
struct Fixture {
    id: String,
    url: String,
}

#[derive(Debug, Deserialize)]
struct FixtureFile {
    fixture: Vec<Fixture>,
}

const UA: &str = "evita-fixtures/0.1 (personal test-set download)";

type Download<'a> = dyn FnMut(&str) -> Result<Box<dyn Read>> + 'a;

pub fn fetch(dir: &Path) -> Result<()> {
    sync(dir, &mut |url| {
        let r = get_with_retry(url)?;
        thread::sleep(Duration::from_secs(1)); // be polite to Wikimedia
        Ok(Box::new(r.into_reader()) as Box<dyn Read>)
    })
}

#[derive(Debug, Default, PartialEq)]
struct Report {
    downloaded: u32,
    pinned: u32,
    failures: Vec<String>,
}

fn sync(dir: &Path, download: &mut Download) -> Result<()> {
    let r = sync_report(dir, download)?;
    if !r.failures.is_empty() {
        for f in &r.failures {
            eprintln!("FAIL    {f}");
        }
        bail!(
            "{} fixture(s) failed. Mismatching files were moved to cache/<id>.bad; \
             re-run to download them again. If a source image really changed, delete its \
             line in fixtures.lock to re-pin it.",
            r.failures.len()
        );
    }
    Ok(())
}

fn sync_report(dir: &Path, download: &mut Download) -> Result<Report> {
    let list: FixtureFile = toml::from_str(
        &fs::read_to_string(dir.join("fixtures.toml")).context("reading fixtures.toml")?,
    )
    .context("parsing fixtures.toml")?;
    let lock_path = dir.join("fixtures.lock");
    let mut lock = read_lock(&lock_path)?;
    let cache = dir.join("cache");
    fs::create_dir_all(&cache)?;

    let mut rep = Report::default();
    for f in &list.fixture {
        let dest = cache.join(format!("{}.jpg", f.id));
        let fresh = !dest.exists();
        if fresh {
            println!("fetch   {}", f.id);
            if let Err(e) = download_to(download, &f.url, &dest) {
                rep.failures
                    .push(format!("{}: download failed: {e:#}", f.id));
                continue;
            }
            rep.downloaded += 1;
        }
        let h = sha256_file(&dest).with_context(|| format!("hashing {}", dest.display()))?;
        match lock.get(&f.id) {
            Some(want) if *want == h => {}
            Some(want) => {
                let bad = dest.with_extension("bad");
                fs::rename(&dest, &bad)?;
                let what = if fresh {
                    "downloaded file"
                } else {
                    "cached file"
                };
                rep.failures
                    .push(format!("{}: {what} sha256 {h} != pinned {want}", f.id));
            }
            None => {
                lock.insert(f.id.clone(), h);
                rep.pinned += 1;
            }
        }
    }
    write_lock(&lock_path, &lock)?;
    println!(
        "{} downloaded, {} newly pinned, {} failed, {} total",
        rep.downloaded,
        rep.pinned,
        rep.failures.len(),
        list.fixture.len()
    );
    Ok(rep)
}

/// Streams into `<dest>.part` and renames on success, so a partial file never
/// looks like a cached fixture.
fn download_to(download: &mut Download, url: &str, dest: &Path) -> Result<()> {
    let tmp: PathBuf = dest.with_extension("part");
    let res = (|| -> Result<()> {
        let mut r = download(url)?;
        io::copy(&mut r, &mut fs::File::create(&tmp)?)?;
        Ok(())
    })();
    match res {
        Ok(()) => Ok(fs::rename(&tmp, dest)?),
        Err(e) => {
            fs::remove_file(&tmp).ok();
            Err(e)
        }
    }
}

fn get_with_retry(url: &str) -> Result<ureq::Response> {
    for attempt in 0..5u64 {
        match ureq::get(url).set("User-Agent", UA).call() {
            Ok(r) => return Ok(r),
            Err(ureq::Error::Status(429, _)) => {
                thread::sleep(Duration::from_secs(10 + 10 * attempt))
            }
            Err(e) => return Err(e.into()),
        }
    }
    bail!("rate-limited too many times: {url}")
}

fn read_lock(p: &Path) -> Result<BTreeMap<String, String>> {
    let mut m = BTreeMap::new();
    if let Ok(text) = fs::read_to_string(p) {
        for line in text
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        {
            let (h, id) = line.split_once("  ").context("bad fixtures.lock line")?;
            m.insert(id.trim().to_owned(), h.trim().to_owned());
        }
    }
    Ok(m)
}

fn write_lock(p: &Path, m: &BTreeMap<String, String>) -> Result<()> {
    let mut s = String::from("# sha256  fixture-id (generated by `cargo xtask fetch-fixtures`)\n");
    for (id, h) in m {
        s.push_str(&format!("{h}  {id}\n"));
    }
    fs::write(p, s)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Regression tests for M0 exploratory issue #2. No network: downloads are faked.
    use super::*;
    use std::collections::HashMap;

    fn sha(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(bytes))
    }

    /// Fixture dir with ids a, b, c whose "remote" content is `<id>-bytes`.
    fn setup(name: &str) -> (PathBuf, HashMap<String, Vec<u8>>) {
        let dir = std::env::temp_dir().join(format!("evita-fx-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("cache")).unwrap();
        let mut toml = String::new();
        let mut remote = HashMap::new();
        for id in ["a", "b", "c"] {
            toml.push_str(&format!(
                "[[fixture]]\nid = \"{id}\"\nurl = \"mem://{id}\"\n"
            ));
            remote.insert(format!("mem://{id}"), format!("{id}-bytes").into_bytes());
        }
        fs::write(dir.join("fixtures.toml"), toml).unwrap();
        (dir, remote)
    }

    fn fake(remote: &HashMap<String, Vec<u8>>) -> impl FnMut(&str) -> Result<Box<dyn Read>> + '_ {
        move |url| match remote.get(url) {
            Some(b) => Ok(Box::new(io::Cursor::new(b.clone())) as Box<dyn Read>),
            None => bail!("404 {url}"),
        }
    }

    #[test]
    fn corrupted_file_does_not_stop_later_downloads() {
        let (dir, remote) = setup("corrupt");
        // Pins for a and c only; b is new and should be pinned this run.
        fs::write(
            dir.join("fixtures.lock"),
            format!("{}  a\n{}  c\n", sha(b"a-bytes"), sha(b"c-bytes")),
        )
        .unwrap();
        fs::write(dir.join("cache/a.jpg"), b"a-bytes-CORRUPTED").unwrap();
        // c is missing and comes after the corrupted a.

        let rep = sync_report(&dir, &mut fake(&remote)).unwrap();

        assert_eq!(rep.downloaded, 2, "b and c downloaded");
        assert_eq!(rep.pinned, 1, "b newly pinned");
        assert_eq!(rep.failures.len(), 1);
        assert!(rep.failures[0].starts_with("a:"));
        assert!(dir.join("cache/c.jpg").exists());
        assert!(!dir.join("cache/a.jpg").exists(), "bad file moved aside");
        assert!(dir.join("cache/a.bad").exists());
        let lock = fs::read_to_string(dir.join("fixtures.lock")).unwrap();
        assert!(lock.contains(&format!("{}  b", sha(b"b-bytes"))), "{lock}");

        // Next run re-downloads a and passes.
        let rep = sync_report(&dir, &mut fake(&remote)).unwrap();
        assert!(rep.failures.is_empty(), "{:?}", rep.failures);
        assert_eq!(rep.downloaded, 1);
    }

    #[test]
    fn downloaded_file_that_misses_its_pin_is_not_kept() {
        let (dir, remote) = setup("badpin");
        fs::write(
            dir.join("fixtures.lock"),
            format!("{}  b\n", sha(b"something else")),
        )
        .unwrap();
        let rep = sync_report(&dir, &mut fake(&remote)).unwrap();
        assert_eq!(rep.failures.len(), 1);
        assert!(rep.failures[0].contains("downloaded file"));
        assert!(!dir.join("cache/b.jpg").exists());
        assert!(
            sync(&dir, &mut fake(&remote)).is_err(),
            "still fails until re-pinned"
        );
    }

    #[test]
    fn failed_download_leaves_no_partial_file() {
        let (dir, mut remote) = setup("404");
        remote.remove("mem://b");
        let rep = sync_report(&dir, &mut fake(&remote)).unwrap();
        assert_eq!(rep.failures.len(), 1);
        assert!(!dir.join("cache/b.part").exists());
        assert!(!dir.join("cache/b.jpg").exists());
        assert!(
            dir.join("cache/c.jpg").exists(),
            "later fixtures still fetched"
        );
    }
}
