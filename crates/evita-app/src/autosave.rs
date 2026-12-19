//! Edits kept between sessions (#137).
//!
//! Each photo's committed edits are saved a moment after editing stops, when
//! another photo is opened and when the editor closes, and restored when the
//! photo is opened again, also after a crash. They go in the per-user data
//! folder (`%LOCALAPPDATA%\Evita\edits`, `$XDG_DATA_HOME/evita/edits`), never
//! next to the photos, and hold only the edit stack: ops, layers, mask sources
//! and brush strokes, no pixels.
//!
//! Files are named by the SHA-256 of the photo's bytes (as the analysis cache
//! is), so no file or folder name of a photo appears in Evita's folders and a
//! renamed or moved photo still finds its edits. Each photo has a latest and
//! a previous copy ([`evita_core::Autosave`]): a corrupt latest falls back to
//! the previous one.

use evita_core::{Autosave, EditStack, Project, ProjectImage, Recovered, project::PROJECT_VERSION};
use sha2::{Digest, Sha256};
use std::{
    io::Read,
    path::{Path, PathBuf},
};

/// Wait after the last change before saving.
pub const IDLE_SECS: f32 = 2.0;

/// The edits folder: `EVITA_EDITS_DIR`, else the platform's per-user data
/// folder. Tests use a fresh folder per process.
pub fn edits_dir() -> Option<PathBuf> {
    #[cfg(test)]
    {
        static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
        return Some(
            DIR.get_or_init(|| {
                let d =
                    std::env::temp_dir().join(format!("evita-edits-test-{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&d);
                d
            })
            .clone(),
        );
    }
    #[cfg_attr(test, allow(unreachable_code))]
    if let Some(d) = std::env::var_os("EVITA_EDITS_DIR") {
        return Some(d.into());
    }
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Evita").join("edits"))
    } else if let Some(d) = std::env::var_os("XDG_DATA_HOME") {
        Some(PathBuf::from(d).join("evita").join("edits"))
    } else {
        std::env::var_os("HOME").map(|d| PathBuf::from(d).join(".local/share/evita/edits"))
    }
}

/// SHA-256 of a file's bytes, lowercase hex (`None` if it can't be read).
pub fn content_key(path: &Path) -> Option<String> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Some(format!("{:x}", h.finalize()))
}

/// Saved edits in one folder.
#[derive(Debug, Clone)]
pub struct Store {
    dir: PathBuf,
}

/// What [`Store::load`] found.
#[derive(Debug, PartialEq)]
pub enum Loaded {
    /// Nothing saved for this photo.
    None,
    /// The saved edits; `from_previous` when the latest copy was unreadable.
    Edits {
        stack: EditStack,
        from_previous: bool,
    },
    /// Both copies unreadable.
    Unreadable(String),
}

impl Store {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// The store in [`edits_dir`].
    pub fn open() -> Option<Self> {
        edits_dir().map(Self::new)
    }

    fn slot(&self, key: &str) -> Autosave {
        Autosave::new(&self.dir, key)
    }

    fn files(&self, key: &str) -> [PathBuf; 2] {
        [
            self.dir.join(format!("{key}.autosave.json")),
            self.dir.join(format!("{key}.autosave.prev.json")),
        ]
    }

    /// Save `stack` for the photo with content `key`. An empty stack removes
    /// what was saved (all edits undone). Returns the bytes written.
    pub fn save(&self, key: &str, stack: &EditStack) -> Result<usize, String> {
        if stack.is_empty() {
            self.remove(key);
            return Ok(0);
        }
        std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        // The source names the content, not the file: no photo name is stored.
        let p = Project {
            version: PROJECT_VERSION,
            images: vec![ProjectImage::new(format!("sha256:{key}"), stack.clone())],
        };
        let n = p.to_json().len();
        self.slot(key).save(&p).map_err(|e| e.to_string())?;
        Ok(n)
    }

    /// The edits saved for content `key`.
    pub fn load(&self, key: &str) -> Loaded {
        if !self.files(key).iter().any(|f| f.exists()) {
            return Loaded::None;
        }
        match self.slot(key).load() {
            Ok((p, how)) => match p.images.into_iter().next() {
                Some(img) => Loaded::Edits {
                    stack: img.edits(),
                    from_previous: matches!(how, Recovered::Previous { .. }),
                },
                None => Loaded::None,
            },
            Err(e) => Loaded::Unreadable(e.to_string()),
        }
    }

    /// Forget the edits saved for content `key` (Revert to original).
    pub fn remove(&self, key: &str) {
        for f in self.files(key) {
            let _ = std::fs::remove_file(f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edits::{EXPOSURE, Edits, Target};
    use evita_core::Stroke;

    fn store(name: &str) -> Store {
        let d = edits_dir().unwrap().join(name);
        let _ = std::fs::remove_dir_all(&d);
        Store::new(d)
    }

    /// A brush mask with an adjustment, and a whole-image exposure.
    fn edited() -> Edits {
        let mut e = Edits::default();
        let l = e.brush_layer();
        e.add_stroke(
            l,
            Stroke {
                erase: false,
                radius: 0.05,
                hardness: 0.5,
                opacity: 1.0,
                points: vec![[0.2, 0.3], [0.4, 0.35]],
            },
        );
        e.commit("Brush");
        e.set_param(Target::Layer(l), EXPOSURE, "ev", 0.7);
        e.commit("Exposure");
        e.set_param(Target::Global, EXPOSURE, "ev", -0.2);
        e.commit("Exposure");
        e
    }

    #[test]
    fn edits_survive_a_restart_and_render_the_same() {
        let s = store("restart");
        let e = edited();
        s.save("abc", e.committed()).unwrap();
        let Loaded::Edits {
            stack,
            from_previous,
        } = s.load("abc")
        else {
            panic!("nothing restored");
        };
        assert!(!from_previous);
        assert_eq!(&stack, e.committed());
        let back = Edits::restored(stack);
        assert!(back.is_edited());
        assert!(!back.can_undo(), "undo can't go past the restore");
        // Pixel for pixel: the same stack renders the same image.
        let img = evita_core::ImageF32::from_raw(8, 8, [0.3f32, 0.4, 0.5, 1.0].repeat(64)).unwrap();
        let render = |st: &EditStack| {
            evita_effects::render_with(
                st,
                img.clone(),
                None,
                evita_effects::RenderOptions::default(),
                &evita_core::NoAiMasks,
            )
            .unwrap()
            .0
        };
        assert_eq!(render(back.stack()).pixels(), render(e.stack()).pixels());
    }

    #[test]
    fn a_corrupt_latest_falls_back_to_the_previous() {
        let s = store("corrupt");
        let mut e = edited();
        s.save("k", e.committed()).unwrap();
        let first = e.committed().clone();
        e.set_param(Target::Global, EXPOSURE, "ev", 1.0);
        e.commit("Exposure");
        s.save("k", e.committed()).unwrap();
        std::fs::write(&s.files("k")[0], b"{ not json").unwrap();
        assert_eq!(
            s.load("k"),
            Loaded::Edits {
                stack: first,
                from_previous: true
            }
        );
    }

    #[test]
    fn nothing_names_the_photo_and_revert_removes_the_edits() {
        let s = store("privacy");
        // A photo in a folder with a distinctive name, under the test folder.
        let dir = edits_dir().unwrap().join("Secret-Shoot-Zq7");
        std::fs::create_dir_all(&dir).unwrap();
        let photo = dir.join("IMG_4242.jpg");
        std::fs::write(&photo, b"pretend photo bytes").unwrap();
        let key = content_key(&photo).unwrap();
        s.save(&key, edited().committed()).unwrap();
        // Renamed: still found by content.
        let moved = dir.join("renamed.jpg");
        std::fs::rename(&photo, &moved).unwrap();
        assert_eq!(content_key(&moved).as_deref(), Some(key.as_str()));
        assert!(matches!(s.load(&key), Loaded::Edits { .. }));
        for f in std::fs::read_dir(&s.dir).unwrap() {
            let f = f.unwrap();
            let name = f.file_name().to_string_lossy().into_owned();
            let body = std::fs::read_to_string(f.path()).unwrap();
            for leak in ["Secret-Shoot-Zq7", "IMG_4242", "renamed"] {
                assert!(
                    !name.contains(leak) && !body.contains(leak),
                    "{name} leaks {leak}"
                );
            }
        }
        assert!(
            std::fs::read_dir(&dir).unwrap().count() == 1,
            "nothing written next to the photo"
        );
        s.remove(&key);
        assert_eq!(s.load(&key), Loaded::None);
        // Undoing every edit saves nothing.
        s.save(&key, &EditStack::default()).unwrap();
        assert_eq!(s.load(&key), Loaded::None);
    }
}
