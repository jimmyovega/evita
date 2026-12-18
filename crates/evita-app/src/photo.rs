//! Photos in the session and the background loader that decodes them.
//!
//! One worker thread decodes in priority order: the photo being opened first,
//! then filmstrip thumbnails. Only the current photo keeps its full-size
//! pixels; the others keep a thumbnail and their edits.

use crate::{edits::Edits, privacy, proxy};
use evita_core::ImageF32;
use evita_io::{DecodeLimits, decode_file};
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
        }
    }
}

/// A fully decoded photo, ready to edit.
#[derive(Debug)]
pub struct Loaded {
    pub full: Arc<ImageF32>,
    pub exif: Option<Vec<u8>>,
    pub proxy: ImageF32,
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
pub struct Done {
    pub index: usize,
    pub path: PathBuf,
    pub result: Result<(Option<Loaded>, egui::ColorImage, [u32; 2]), String>,
    pub seconds: f32,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    closed: bool,
}

/// Background decoder.
pub struct Loader {
    q: Arc<(Mutex<Queue>, Condvar)>,
    pub rx: mpsc::Receiver<Done>,
}

impl std::fmt::Debug for Loader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Loader")
    }
}

impl Loader {
    pub fn new(repaint: egui::Context) -> Self {
        let q: Arc<(Mutex<Queue>, Condvar)> = Arc::default();
        let (tx, rx) = mpsc::channel();
        let wq = Arc::clone(&q);
        std::thread::Builder::new()
            .name("evita-loader".into())
            .spawn(move || {
                loop {
                    let job = {
                        let (m, cv) = &*wq;
                        let mut g = m.lock().unwrap_or_else(|p| p.into_inner());
                        loop {
                            if g.closed {
                                return;
                            }
                            if let Some(j) = g.jobs.pop_front() {
                                break j;
                            }
                            g = cv.wait(g).unwrap_or_else(|p| p.into_inner());
                        }
                    };
                    let done = run(job);
                    if tx.send(done).is_err() {
                        return;
                    }
                    repaint.request_repaint();
                }
            })
            .expect("spawn loader thread");
        Self { q, rx }
    }

    /// Queue a job; `Open` jumps the queue (and replaces any earlier `Open`).
    pub fn push(&self, job: Job) {
        let (m, cv) = &*self.q;
        let mut g = m.lock().unwrap_or_else(|p| p.into_inner());
        match job {
            Job::Open { .. } => {
                g.jobs.retain(|j| !matches!(j, Job::Open { .. }));
                g.jobs.push_front(job);
            }
            Job::Thumb { .. } => g.jobs.push_back(job),
        }
        cv.notify_one();
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        let (m, cv) = &*self.q;
        m.lock().unwrap_or_else(|p| p.into_inner()).closed = true;
        cv.notify_all();
    }
}

fn run(job: Job) -> Done {
    let t = Instant::now();
    let (index, path, open) = match job {
        Job::Open {
            index,
            path,
            proxy_px,
        } => (index, path, Some(proxy_px)),
        Job::Thumb { index, path } => (index, path, None),
    };
    let result = load(&path, open);
    Done {
        index,
        path,
        result,
        seconds: t.elapsed().as_secs_f32(),
    }
}

type LoadResult = Result<(Option<Loaded>, egui::ColorImage, [u32; 2]), String>;

fn load(path: &Path, open: Option<u32>) -> LoadResult {
    let d = decode_file(path, &DecodeLimits::default()).map_err(|e| e.to_string())?;
    let dims = [d.image.width(), d.image.height()];
    let thumb = proxy::thumbnail(&d.image, THUMB_PX);
    let loaded = open.map(|px| Loaded {
        proxy: proxy::downscale(&d.image, px),
        full: Arc::new(d.image),
        exif: d.exif,
    });
    Ok((loaded, thumb, dims))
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
