//! Photos in the session and the background loader that decodes them.
//!
//! Decoding runs on a small pool (#88): one worker opens photos, the others
//! make filmstrip thumbnails from fast paths (scaled JPEG decode, RAW
//! previews). Recently opened photos stay in a memory-budgeted cache; the
//! others keep a thumbnail and their edits.

use crate::{edits::Edits, privacy, proxy};
use evita_core::ImageF32;
use evita_io::{DecodeLimits, decode_file, decode_thumbnail};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, mpsc},
    time::Instant,
};

pub const THUMB_PX: u32 = 192;

#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    NotLoaded,
    Loading,
    Ready,
    Failed(String),
}

pub struct Photo {
    pub path: PathBuf,
    /// File name, shown in the UI only (never logged).
    pub name: String,
    /// Hash id for logs.
    pub id: String,
    pub edits: Edits,
    pub thumb: Option<egui::TextureHandle>,
    pub status: Status,
    pub dims: Option<[u32; 2]>,
    /// Scene analysis (#106); kept while the session lasts.
    pub analysis: crate::analysis::State,
    /// Content key its edits are saved under, once opened (#137).
    pub content: Option<String>,
    /// The committed edits last saved to disk (or restored from it).
    pub saved: evita_core::EditStack,
}

impl std::fmt::Debug for Photo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Photo")
            .field("id", &self.id)
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
}

impl Photo {
    pub fn new(path: PathBuf) -> Self {
        Self {
            name: path
                .file_name()
                .map_or_else(|| "?".into(), |n| n.to_string_lossy().into_owned()),
            id: privacy::photo_id(&path),
            path,
            edits: Edits::default(),
            thumb: None,
            status: Status::NotLoaded,
            dims: None,
            analysis: crate::analysis::State::default(),
            content: None,
            saved: evita_core::EditStack::default(),
        }
    }
}

/// A fully decoded photo, ready to edit.
#[derive(Debug)]
pub struct Loaded {
    pub full: Arc<ImageF32>,
    pub exif: Option<Vec<u8>>,
    pub proxy: ImageF32,
    /// SHA-256 of the file's bytes: the key its saved edits are stored
    /// under (#137), as the analysis cache keys results. `None` if the file
    /// could not be read again.
    pub content: Option<String>,
}

impl Loaded {
    /// Memory held by the pixels (for the open cache's budget).
    pub fn bytes(&self) -> usize {
        (self.full.pixels().len() + self.proxy.pixels().len()) * std::mem::size_of::<f32>()
    }
}

#[derive(Debug)]
pub enum Job {
    Open {
        index: usize,
        path: PathBuf,
        proxy_px: u32,
    },
    Thumb {
        index: usize,
        path: PathBuf,
    },
}

#[derive(Debug)]
pub enum Output {
    /// The photo, ready to edit, and its thumbnail.
    Opened(Arc<Loaded>, egui::ColorImage),
    Thumb(egui::ColorImage),
}

#[derive(Debug)]
pub struct Done {
    pub index: usize,
    pub path: PathBuf,
    /// Upright full size.
    pub result: Result<(Output, [u32; 2]), String>,
    /// Seconds queued before a worker took it.
    pub wait: f32,
    /// Seconds decoding.
    pub seconds: f32,
}

#[derive(Default)]
struct Queue {
    /// The photo to open: only the newest request counts.
    open: Option<(Job, Instant)>,
    thumbs: VecDeque<(Job, Instant)>,
    closed: bool,
}

/// Background decoders (#88): one worker only opens photos, so a click never
/// waits behind thumbnails; the others make thumbnails.
pub struct Loader {
    q: Arc<(Mutex<Queue>, Condvar)>,
    pub rx: mpsc::Receiver<Done>,
    pub threads: usize,
}

impl std::fmt::Debug for Loader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Loader")
    }
}

/// Decoder threads in all: 2–4 by core count (16 threads: 4; 8 threads: 2).
pub fn decoder_threads(cores: usize) -> usize {
    (cores / 4).clamp(2, 4)
}

impl Loader {
    pub fn new(repaint: egui::Context) -> Self {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let threads = decoder_threads(cores);
        let q: Arc<(Mutex<Queue>, Condvar)> = Arc::default();
        let (tx, rx) = mpsc::channel();
        for w in 0..threads {
            let opener = w == 0;
            let wq = Arc::clone(&q);
            let tx = tx.clone();
            let repaint = repaint.clone();
            std::thread::Builder::new()
                .name(if opener {
                    "evita-open".into()
                } else {
                    format!("evita-thumbs-{w}")
                })
                .spawn(move || {
                    loop {
                        let Some((job, queued)) = next(&wq, opener) else {
                            return;
                        };
                        let done = run(job, queued.elapsed().as_secs_f32());
                        if tx.send(done).is_err() {
                            return;
                        }
                        repaint.request_repaint();
                    }
                })
                .expect("spawn decoder thread");
        }
        Self { q, rx, threads }
    }

    /// Queue a job; an `Open` replaces any earlier one not yet started.
    pub fn push(&self, job: Job) {
        let (m, cv) = &*self.q;
        let mut g = m.lock().unwrap_or_else(|p| p.into_inner());
        let now = Instant::now();
        match job {
            Job::Open { .. } => g.open = Some((job, now)),
            Job::Thumb { .. } => g.thumbs.push_back((job, now)),
        }
        cv.notify_all();
    }
}

/// Block until there is work for this worker (`None`: shutting down).
fn next(q: &(Mutex<Queue>, Condvar), opener: bool) -> Option<(Job, Instant)> {
    let (m, cv) = q;
    let mut g = m.lock().unwrap_or_else(|p| p.into_inner());
    loop {
        if g.closed {
            return None;
        }
        let job = if opener {
            g.open.take()
        } else {
            g.thumbs.pop_front()
        };
        if let Some(j) = job {
            return Some(j);
        }
        g = cv.wait(g).unwrap_or_else(|p| p.into_inner());
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        let (m, cv) = &*self.q;
        m.lock().unwrap_or_else(|p| p.into_inner()).closed = true;
        cv.notify_all();
    }
}

fn run(job: Job, wait: f32) -> Done {
    let t = Instant::now();
    let (index, path, result) = match job {
        Job::Open {
            index,
            path,
            proxy_px,
        } => {
            let r = open(&path, proxy_px);
            (index, path, r)
        }
        Job::Thumb { index, path } => {
            let r = thumb(&path);
            (index, path, r)
        }
    };
    Done {
        index,
        path,
        result,
        wait,
        seconds: t.elapsed().as_secs_f32(),
    }
}

fn open(path: &Path, proxy_px: u32) -> Result<(Output, [u32; 2]), String> {
    let d = decode_file(path, &DecodeLimits::default()).map_err(|e| e.to_string())?;
    let dims = [d.image.width(), d.image.height()];
    let proxy = proxy::downscale(&d.image, proxy_px);
    // From the proxy: much cheaper than from the full image.
    let thumb = proxy::thumbnail(&proxy, THUMB_PX);
    let content = crate::autosave::content_key(path);
    let loaded = Loaded {
        proxy,
        full: Arc::new(d.image),
        exif: d.exif,
        content,
    };
    Ok((Output::Opened(Arc::new(loaded), thumb), dims))
}

fn thumb(path: &Path) -> Result<(Output, [u32; 2]), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let t =
        decode_thumbnail(&bytes, THUMB_PX, &DecodeLimits::default()).map_err(|e| e.to_string())?;
    Ok((Output::Thumb(proxy::thumbnail(&t.image, THUMB_PX)), t.full))
}

/// Recently opened photos, newest first, within a memory budget (#88), so
/// switching back is instant.
#[derive(Debug)]
pub struct OpenCache {
    entries: VecDeque<(PathBuf, Arc<Loaded>, [u32; 2])>,
    budget: usize,
}

impl OpenCache {
    /// `EVITA_OPEN_CACHE_MB`, else 1.5 GB: about three 24 MP photos, the
    /// current one included, leaving room for analysis on a 13.6 GB machine.
    pub fn from_env() -> Self {
        let mb = std::env::var("EVITA_OPEN_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1536);
        Self::with_budget(mb << 20)
    }

    pub fn with_budget(budget: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            budget,
        }
    }

    pub fn get(&mut self, path: &Path) -> Option<(Arc<Loaded>, [u32; 2])> {
        let i = self.entries.iter().position(|e| e.0 == path)?;
        let e = self.entries.remove(i).expect("found");
        let hit = (Arc::clone(&e.1), e.2);
        self.entries.push_front(e);
        Some(hit)
    }

    /// Keep `loaded`; drop the oldest entries past the budget (a photo larger
    /// than the whole budget isn't kept).
    pub fn put(&mut self, path: PathBuf, loaded: Arc<Loaded>, dims: [u32; 2]) {
        self.entries.retain(|e| e.0 != path);
        self.entries.push_front((path, loaded, dims));
        while self.bytes() > self.budget {
            self.entries.pop_back();
        }
    }

    pub fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.1.bytes()).sum()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Image files in a folder (by extension), sorted by name.
pub fn images_in(dir: &Path) -> Vec<PathBuf> {
    const EXT: &[&str] = &[
        "jpg", "jpeg", "png", "tif", "tiff", "webp", "dng", "cr2", "cr3", "nef", "arw", "raf",
        "rw2", "orf", "pef", "srw",
    ];
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| EXT.contains(&e.to_ascii_lowercase().as_str()))
        })
        .collect();
    v.sort();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_size_follows_core_count() {
        assert_eq!(decoder_threads(16), 4);
        assert_eq!(decoder_threads(8), 2);
        assert_eq!(decoder_threads(2), 2);
        assert_eq!(decoder_threads(64), 4);
    }

    fn loaded(px: u32) -> Arc<Loaded> {
        let img = ImageF32::new(px, px).unwrap();
        Arc::new(Loaded {
            full: Arc::new(img.clone()),
            exif: None,
            proxy: img,
            content: None,
        })
    }

    #[test]
    fn open_cache_keeps_the_newest_within_budget() {
        let one = loaded(10).bytes();
        let mut c = OpenCache::with_budget(one * 2);
        c.put("a".into(), loaded(10), [10, 10]);
        c.put("b".into(), loaded(10), [10, 10]);
        assert!(c.get(Path::new("a")).is_some(), "a is now the newest");
        c.put("c".into(), loaded(10), [10, 10]);
        assert_eq!(c.len(), 2);
        assert!(c.get(Path::new("b")).is_none(), "b was the oldest");
        assert!(c.get(Path::new("a")).is_some() && c.get(Path::new("c")).is_some());
        assert!(c.bytes() <= one * 2);
        // Too big for the budget on its own: not kept.
        c.put("huge".into(), loaded(100), [100, 100]);
        assert!(c.get(Path::new("huge")).is_none());
    }

    /// An `Open` never waits behind thumbnails: with a long thumbnail queue,
    /// it is picked up at once by its own worker.
    #[test]
    fn open_jumps_a_full_thumbnail_queue() {
        let q: (Mutex<Queue>, Condvar) = Default::default();
        {
            let mut g = q.0.lock().unwrap();
            for i in 0..100 {
                g.thumbs.push_back((
                    Job::Thumb {
                        index: i,
                        path: PathBuf::new(),
                    },
                    Instant::now(),
                ));
            }
            g.open = Some((
                Job::Open {
                    index: 7,
                    path: PathBuf::new(),
                    proxy_px: 1,
                },
                Instant::now(),
            ));
        }
        assert!(matches!(
            next(&q, true),
            Some((Job::Open { index: 7, .. }, _))
        ));
        assert!(matches!(
            next(&q, false),
            Some((Job::Thumb { index: 0, .. }, _))
        ));
        q.0.lock().unwrap().closed = true;
        assert!(next(&q, true).is_none());
    }

    #[test]
    fn folder_listing_keeps_images_only() {
        let d = std::env::temp_dir().join(format!("evita-app-ls-{}", std::process::id()));
        std::fs::create_dir_all(d.join("sub.jpg")).unwrap();
        for f in ["b.JPG", "a.png", "notes.txt", "c.Cr3", "d.webp"] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        let names: Vec<_> = images_in(&d)
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["a.png", "b.JPG", "c.Cr3", "d.webp"]);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn photo_name_is_for_display_and_id_is_a_hash() {
        let p = Photo::new(PathBuf::from("some/dir/IMG_1.jpg"));
        assert_eq!(p.name, "IMG_1.jpg");
        assert!(p.id.starts_with("photo-") && !p.id.contains("IMG"));
    }
}
