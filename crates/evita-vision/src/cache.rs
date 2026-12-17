//! Analysis cache: run each model once per photo, keep the result (#100, #40).
//!
//! **Trust (docs/security.md T2).** Cache files live on disk where anything can
//! change them, so a file is a hint, never an authority:
//! - The key is the photo's content hash + the model's sha256 + the task + the
//!   preprocessing version. The file name is a digest of the key, and the file
//!   repeats that digest, so a renamed or swapped file is a miss.
//! - Sizes are capped before anything is allocated, and a trailing SHA-256 over
//!   the whole file catches truncation and bit rot.
//! - Metadata is strict JSON (`deny_unknown_fields` on every result type).
//! - Anything wrong → the file is deleted and the photo is analysed again.
//!   Corruption can cost time, never a wrong mask.
//!
//! Writes go to a temporary file that is renamed into place, so a crash or a
//! cancelled run never leaves a partial entry under the real name.
//!
//! File layout (little-endian): `EVAC` · u32 format · 32-byte key digest ·
//! u32 meta length · meta JSON · u16 plane count · per plane (u32 w, u32 h,
//! w·h bytes) · 32-byte SHA-256 of everything before it.

use crate::mask::{MAX_MASK_SIDE, MaskPlane};
use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
use thiserror::Error;

const MAGIC: &[u8; 4] = b"EVAC";
/// Bump when the file layout changes; old files are then discarded.
pub const FORMAT_VERSION: u32 = 1;
pub const MAX_META_BYTES: usize = 4 << 20;
pub const MAX_PLANES: usize = 64;
/// A whole cache file, checked before it is read.
pub const MAX_FILE_BYTES: u64 = 256 << 20;
const EXT: &str = "evac";

/// SHA-256 of a photo's source file bytes, lowercase hex. Ties results to the
/// photo's content, not its path, so a moved file keeps its analysis and an
/// edited file gets a new one.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ImageId(String);

impl ImageId {
    pub fn of_bytes(bytes: &[u8]) -> Self {
        Self(format!("{:x}", Sha256::digest(bytes)))
    }
    /// Accepts exactly 64 hex digits.
    pub fn parse(s: &str) -> Option<Self> {
        (s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| Self(s.to_ascii_lowercase()))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Everything a cached result depends on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheKey {
    pub image: ImageId,
    /// e.g. `face-detect`; one model can serve several tasks.
    pub task: String,
    pub model_sha256: String,
    /// Bump when pre- or post-processing changes the output for the same model.
    pub preproc_version: u32,
}

impl CacheKey {
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"evita-analysis-key\0");
        for part in [
            self.image.as_str().as_bytes(),
            self.task.as_bytes(),
            self.model_sha256.to_ascii_lowercase().as_bytes(),
        ] {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part);
        }
        h.update(self.preproc_version.to_le_bytes());
        h.finalize().into()
    }

    fn file_name(&self) -> String {
        let hex: String = self.digest().iter().map(|b| format!("{b:02x}")).collect();
        format!("{hex}.{EXT}")
    }
}

/// A cached or freshly computed result: typed metadata plus mask planes.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry<T> {
    pub meta: T,
    pub planes: Vec<MaskPlane>,
}

/// Why a cache file was thrown away (for tests and debug logs; never contains a path).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Discard {
    #[error("file larger than {MAX_FILE_BYTES} bytes")]
    TooLarge,
    #[error("checksum mismatch (truncated or corrupt)")]
    Checksum,
    #[error("not an Evita analysis cache file")]
    Magic,
    #[error("cache format {0}, expected {FORMAT_VERSION}")]
    Format(u32),
    #[error("entry belongs to a different key")]
    Key,
    #[error("malformed: {0}")]
    Malformed(String),
}

#[derive(Debug)]
pub enum Lookup<T> {
    Hit(Entry<T>),
    Miss,
    /// The file existed but was unusable; it has been removed.
    Discarded(Discard),
}

#[derive(Debug, Error)]
pub enum CacheError {
    #[error("analysis cache I/O: {0}")]
    Io(#[from] io::Error),
    #[error("analysis result too large to cache: {0}")]
    TooLarge(&'static str),
    #[error("serialising analysis result: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone)]
pub struct AnalysisCache {
    dir: PathBuf,
}

impl AnalysisCache {
    /// Uses (and creates) `dir`. The app passes a per-user cache directory.
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self, CacheError> {
        let dir = dir.into();
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, key: &CacheKey) -> PathBuf {
        self.dir.join(key.file_name())
    }

    pub fn get<T: DeserializeOwned>(&self, key: &CacheKey) -> Lookup<T> {
        let path = self.path(key);
        let bytes = match fs::metadata(&path) {
            Err(_) => return Lookup::Miss,
            Ok(m) if m.len() > MAX_FILE_BYTES => Err(Discard::TooLarge),
            Ok(_) => match fs::read(&path) {
                Ok(b) => Ok(b),
                Err(_) => return Lookup::Miss,
            },
        };
        match bytes.and_then(|b| decode(&b, key)) {
            Ok(e) => Lookup::Hit(e),
            Err(why) => {
                log::warn!(
                    "analysis cache: discarded an entry for task {}: {why}",
                    key.task
                );
                let _ = fs::remove_file(&path);
                Lookup::Discarded(why)
            }
        }
    }

    pub fn put<T: Serialize>(&self, key: &CacheKey, entry: &Entry<T>) -> Result<(), CacheError> {
        let bytes = encode(key, entry)?;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = self.path(key);
        let tmp = path.with_extension(format!(
            "{EXT}.part-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let res = fs::write(&tmp, &bytes).and_then(|()| fs::rename(&tmp, &path));
        if res.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        Ok(res?)
    }

    pub fn remove(&self, key: &CacheKey) {
        let _ = fs::remove_file(self.path(key));
    }
}

fn encode<T: Serialize>(key: &CacheKey, e: &Entry<T>) -> Result<Vec<u8>, CacheError> {
    let meta = serde_json::to_vec(&e.meta)?;
    if meta.len() > MAX_META_BYTES {
        return Err(CacheError::TooLarge("metadata"));
    }
    if e.planes.len() > MAX_PLANES {
        return Err(CacheError::TooLarge("mask count"));
    }
    let mut out = Vec::with_capacity(
        64 + meta.len() + e.planes.iter().map(|p| 8 + p.data().len()).sum::<usize>(),
    );
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&key.digest());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(&meta);
    out.extend_from_slice(&(e.planes.len() as u16).to_le_bytes());
    for p in &e.planes {
        out.extend_from_slice(&p.width().to_le_bytes());
        out.extend_from_slice(&p.height().to_le_bytes());
        out.extend_from_slice(p.data());
    }
    if out.len() as u64 + 32 > MAX_FILE_BYTES {
        return Err(CacheError::TooLarge("file"));
    }
    let sum = Sha256::digest(&out);
    out.extend_from_slice(&sum);
    Ok(out)
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Discard> {
        if self.0.len() < n {
            return Err(Discard::Malformed("unexpected end of file".into()));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u16(&mut self) -> Result<u16, Discard> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("2 bytes"),
        ))
    }
    fn u32(&mut self) -> Result<u32, Discard> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }
}

fn decode<T: DeserializeOwned>(bytes: &[u8], key: &CacheKey) -> Result<Entry<T>, Discard> {
    if bytes.len() < 32 {
        return Err(Discard::Checksum);
    }
    let (body, sum) = bytes.split_at(bytes.len() - 32);
    if Sha256::digest(body).as_slice() != sum {
        return Err(Discard::Checksum);
    }
    let mut r = Reader(body);
    if r.take(4)? != MAGIC {
        return Err(Discard::Magic);
    }
    let format = r.u32()?;
    if format != FORMAT_VERSION {
        return Err(Discard::Format(format));
    }
    if r.take(32)? != key.digest() {
        return Err(Discard::Key);
    }
    let meta_len = r.u32()? as usize;
    if meta_len > MAX_META_BYTES {
        return Err(Discard::Malformed("metadata too large".into()));
    }
    let meta = serde_json::from_slice(r.take(meta_len)?)
        .map_err(|e| Discard::Malformed(format!("metadata: {e}")))?;
    let n = usize::from(r.u16()?);
    if n > MAX_PLANES {
        return Err(Discard::Malformed("too many masks".into()));
    }
    let mut planes = Vec::with_capacity(n);
    for _ in 0..n {
        let (w, h) = (r.u32()?, r.u32()?);
        if w == 0 || h == 0 || w > MAX_MASK_SIDE || h > MAX_MASK_SIDE {
            return Err(Discard::Malformed(format!("mask size {w}x{h}")));
        }
        let data = r.take(w as usize * h as usize)?.to_vec();
        planes.push(MaskPlane::new(w, h, data).map_err(|e| Discard::Malformed(e.to_string()))?);
    }
    if !r.0.is_empty() {
        return Err(Discard::Malformed("trailing bytes".into()));
    }
    Ok(Entry { meta, planes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Meta {
        faces: u32,
        score: f32,
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "evita-vision-cache-{tag}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&p);
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn key() -> CacheKey {
        CacheKey {
            image: ImageId::of_bytes(b"photo"),
            task: "face-detect".into(),
            model_sha256: "ab".repeat(32),
            preproc_version: 1,
        }
    }

    fn entry() -> Entry<Meta> {
        Entry {
            meta: Meta {
                faces: 2,
                score: 0.75,
            },
            planes: vec![
                MaskPlane::new(3, 2, vec![0, 64, 128, 192, 255, 7]).unwrap(),
                MaskPlane::new(1, 1, vec![9]).unwrap(),
            ],
        }
    }

    fn hit(c: &AnalysisCache, k: &CacheKey) -> Option<Entry<Meta>> {
        match c.get(k) {
            Lookup::Hit(e) => Some(e),
            _ => None,
        }
    }

    #[test]
    fn image_id_parse() {
        let id = ImageId::of_bytes(b"x");
        assert_eq!(ImageId::parse(id.as_str()), Some(id.clone()));
        assert_eq!(ImageId::parse(&id.as_str().to_uppercase()), Some(id));
        assert_eq!(ImageId::parse("abc"), None);
        assert_eq!(ImageId::parse(&"g".repeat(64)), None);
    }

    #[test]
    fn hit_is_identical() {
        let d = TempDir::new("hit");
        let c = AnalysisCache::open(&d.0).unwrap();
        assert!(matches!(c.get::<Meta>(&key()), Lookup::Miss));
        c.put(&key(), &entry()).unwrap();
        assert_eq!(hit(&c, &key()), Some(entry()));
        // No temporary files left behind.
        assert_eq!(fs::read_dir(&d.0).unwrap().count(), 1);
    }

    #[test]
    fn any_key_change_misses() {
        let d = TempDir::new("keys");
        let c = AnalysisCache::open(&d.0).unwrap();
        c.put(&key(), &entry()).unwrap();
        let variants = [
            CacheKey {
                image: ImageId::of_bytes(b"photo, edited"),
                ..key()
            },
            CacheKey {
                model_sha256: "cd".repeat(32),
                ..key()
            },
            CacheKey {
                preproc_version: 2,
                ..key()
            },
            CacheKey {
                task: "face-parse".into(),
                ..key()
            },
        ];
        for k in variants {
            assert!(matches!(c.get::<Meta>(&k), Lookup::Miss), "{k:?}");
        }
        assert!(hit(&c, &key()).is_some());
    }

    #[test]
    fn swapped_file_is_discarded() {
        let d = TempDir::new("swap");
        let c = AnalysisCache::open(&d.0).unwrap();
        let other = CacheKey {
            preproc_version: 9,
            ..key()
        };
        c.put(&other, &entry()).unwrap();
        // Copy another key's (valid) file under this key's name.
        fs::copy(c.path(&other), c.path(&key())).unwrap();
        assert!(matches!(
            c.get::<Meta>(&key()),
            Lookup::Discarded(Discard::Key)
        ));
        assert!(!c.path(&key()).exists(), "discarded file removed");
    }

    /// Every truncation and every single-byte flip is discarded, never trusted.
    #[test]
    fn corruption_is_discarded() {
        let d = TempDir::new("corrupt");
        let c = AnalysisCache::open(&d.0).unwrap();
        c.put(&key(), &entry()).unwrap();
        let good = fs::read(c.path(&key())).unwrap();
        for len in 0..good.len() {
            fs::write(c.path(&key()), &good[..len]).unwrap();
            assert!(
                matches!(c.get::<Meta>(&key()), Lookup::Discarded(_)),
                "truncated to {len}"
            );
        }
        for i in 0..good.len() {
            let mut b = good.clone();
            b[i] ^= 0x40;
            fs::write(c.path(&key()), &b).unwrap();
            assert!(
                matches!(c.get::<Meta>(&key()), Lookup::Discarded(_)),
                "flip at {i}"
            );
        }
    }

    /// A file with a valid checksum but hostile contents (forged by anything that
    /// can write the cache dir) is still refused without large allocations.
    #[test]
    fn forged_files_are_refused() {
        let d = TempDir::new("forged");
        let c = AnalysisCache::open(&d.0).unwrap();
        let k = key();
        let forge = |body: Vec<u8>| {
            let mut b = body;
            let sum = Sha256::digest(&b);
            b.extend_from_slice(&sum);
            fs::write(c.path(&k), b).unwrap();
        };
        let head = |format: u32| {
            let mut b = MAGIC.to_vec();
            b.extend_from_slice(&format.to_le_bytes());
            b.extend_from_slice(&k.digest());
            b
        };
        forge(head(FORMAT_VERSION + 1));
        assert!(matches!(
            c.get::<Meta>(&k),
            Lookup::Discarded(Discard::Format(_))
        ));

        let mut b = head(FORMAT_VERSION);
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        forge(b);
        assert!(matches!(
            c.get::<Meta>(&k),
            Lookup::Discarded(Discard::Malformed(_))
        ));

        // Unknown field in the metadata.
        let meta = br#"{"faces":1,"score":0.5,"extra":1}"#;
        let mut b = head(FORMAT_VERSION);
        b.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        b.extend_from_slice(meta);
        b.extend_from_slice(&0u16.to_le_bytes());
        forge(b);
        assert!(matches!(
            c.get::<Meta>(&k),
            Lookup::Discarded(Discard::Malformed(_))
        ));

        // Huge declared mask.
        let meta = br#"{"faces":1,"score":0.5}"#;
        let mut b = head(FORMAT_VERSION);
        b.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        b.extend_from_slice(meta);
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        forge(b);
        assert!(matches!(
            c.get::<Meta>(&k),
            Lookup::Discarded(Discard::Malformed(_))
        ));
    }

    #[test]
    fn refuses_oversized_entries() {
        let d = TempDir::new("big");
        let c = AnalysisCache::open(&d.0).unwrap();
        let many = Entry {
            meta: entry().meta,
            planes: vec![MaskPlane::new(1, 1, vec![0]).unwrap(); MAX_PLANES + 1],
        };
        assert!(matches!(c.put(&key(), &many), Err(CacheError::TooLarge(_))));
        assert!(!c.path(&key()).exists());
    }
}
