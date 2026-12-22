//! Export of the current photo at full size, on a background thread.

use crate::{preview::Shared, privacy};
use evita_core::{AiMasks, EditStack, ImageF32};
use evita_effects::{RenderOptions, render_with};
use evita_io::{EncodeOptions, ExifPolicy, OutFormat, encode_file};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Instant,
};

/// Output format for a file name's extension (JPEG when unknown).
pub fn format_for(path: &Path) -> OutFormat {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("png") => OutFormat::Png16,
        Some("tif" | "tiff") => OutFormat::Tiff16,
        _ => OutFormat::Jpeg { quality: 92 },
    }
}

/// Suggested output name: `<stem>-edit.jpg` next to the source.
pub fn suggested_name(source: &Path) -> String {
    let stem = source
        .file_stem()
        .map_or_else(|| "photo".into(), |s| s.to_string_lossy().into_owned());
    format!("{stem}-edit.jpg")
}

/// GPS is removed unless the user ticks "Keep GPS location in exports" (#41).
pub fn exif_policy(keep_gps: bool) -> ExifPolicy {
    if keep_gps {
        ExifPolicy::KeepAll
    } else {
        ExifPolicy::KeepWithoutLocation
    }
}

pub struct Request {
    pub source: PathBuf,
    pub out: PathBuf,
    pub full: Arc<ImageF32>,
    pub exif: Option<Vec<u8>>,
    pub edits: EditStack,
    pub keep_gps: bool,
    pub id: String,
    /// The photo's AI masks, the same the preview renders with (#83).
    pub ai: Arc<dyn AiMasks + Send + Sync>,
}

impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub struct Finished {
    pub out: PathBuf,
    pub result: Result<String, String>,
    pub seconds: f32,
}

/// Shared between the editor and an export's worker (#141).
#[derive(Debug, Default)]
pub struct Control {
    /// Set by the editor: stop before writing, or remove a file this export
    /// just created.
    pub cancel: AtomicBool,
    /// Set by the worker while the file is being written (encode and rename).
    pub writing: AtomicBool,
}

/// An export in progress.
#[derive(Debug)]
pub struct Running {
    pub rx: mpsc::Receiver<Finished>,
    pub control: Arc<Control>,
    pub started: Instant,
    /// Output file name, for the close prompt only (never logged).
    pub name: String,
}

impl Running {
    /// Ask the export to stop. Before the write it ends without a file; a
    /// write already under way finishes and the file is removed if this
    /// export created it.
    pub fn cancel(&self) {
        self.control.cancel.store(true, Ordering::SeqCst);
    }

    /// Whether the file is being written now (closing then would cut it).
    pub fn writing(&self) -> bool {
        self.control.writing.load(Ordering::SeqCst)
    }
}

/// Render and write on a worker thread. The OS save dialog has already asked
/// about replacing an existing file.
pub fn spawn(req: Request, gpu: Option<Arc<Shared>>, repaint: egui::Context) -> Running {
    let (tx, rx) = mpsc::channel();
    let control = Arc::new(Control::default());
    let name = req
        .out
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let ctl = Arc::clone(&control);
    privacy::log(&format!("export {}: started", req.id));
    std::thread::spawn(move || {
        let t = Instant::now();
        let result = run_with(&req, gpu.as_deref(), &ctl);
        let seconds = t.elapsed().as_secs_f32();
        match &result {
            Ok(note) => privacy::log(&format!("export {}: {note}, {seconds:.2}s", req.id)),
            Err(e) => privacy::log(&format!("export {} failed: {e}", req.id)),
        }
        let _ = tx.send(Finished {
            out: req.out.clone(),
            result,
            seconds,
        });
        repaint.request_repaint();
    });
    Running {
        rx,
        control,
        started: Instant::now(),
        name,
    }
}

/// Message of an export stopped by [`Running::cancel`].
pub const CANCELLED: &str = "cancelled";

#[cfg(test)]
fn run(req: &Request, gpu: Option<&Shared>) -> Result<String, String> {
    run_with(req, gpu, &Control::default())
}

fn run_with(req: &Request, gpu: Option<&Shared>, ctl: &Control) -> Result<String, String> {
    if same_file(&req.source, &req.out) {
        return Err("that is the original photo; choose another name".into());
    }
    let (img, rep) = render_with(
        &req.edits,
        (*req.full).clone(),
        gpu.map(Shared::gpu),
        RenderOptions::default(),
        &*req.ai,
    )
    .map_err(|e| e.to_string())?;
    if ctl.cancel.load(Ordering::SeqCst) {
        return Err(CANCELLED.into());
    }
    let opts = EncodeOptions {
        exif: exif_policy(req.keep_gps),
        source_exif: req.exif.clone(),
    };
    let existed = req.out.exists();
    ctl.writing.store(true, Ordering::SeqCst);
    let enc = encode_file(&img, &req.out, format_for(&req.out), &opts, true);
    ctl.writing.store(false, Ordering::SeqCst);
    let enc = enc.map_err(|e| e.to_string())?;
    if ctl.cancel.load(Ordering::SeqCst) {
        // Cancelled during the write. Remove the file if this export made it;
        // a file it replaced is gone either way, so the complete new one stays.
        if !existed {
            let _ = std::fs::remove_file(&req.out);
            return Err(CANCELLED.into());
        }
    }
    let mut note = if rep.gpu_ops > 0 { "gpu" } else { "cpu" }.to_owned();
    if let Some(f) = rep.gpu_failure {
        note = format!("cpu (GPU failed: {f})");
    }
    if enc.gps_removed {
        note.push_str(", GPS removed");
    }
    Ok(note)
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_follows_the_extension() {
        assert_eq!(format_for(Path::new("a.PNG")), OutFormat::Png16);
        assert_eq!(format_for(Path::new("a.tiff")), OutFormat::Tiff16);
        assert_eq!(
            format_for(Path::new("a.jpeg")),
            OutFormat::Jpeg { quality: 92 }
        );
        assert_eq!(format_for(Path::new("a")), OutFormat::Jpeg { quality: 92 });
    }

    #[test]
    fn gps_is_stripped_unless_asked() {
        assert_eq!(exif_policy(false), ExifPolicy::KeepWithoutLocation);
        assert_eq!(exif_policy(true), ExifPolicy::KeepAll);
    }

    #[test]
    fn suggested_name_never_matches_the_source() {
        assert_eq!(suggested_name(Path::new("x/IMG_1.jpg")), "IMG_1-edit.jpg");
    }

    #[test]
    fn export_refuses_to_overwrite_the_source_and_writes_edits() {
        let d = std::env::temp_dir().join(format!("evita-app-export-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let src = d.join("in.png");
        std::fs::write(&src, b"original").unwrap();
        let img = ImageF32::from_raw(4, 2, [0.2f32, 0.3, 0.4, 1.0].repeat(8)).unwrap();
        let mut req = Request {
            source: src.clone(),
            out: src.clone(),
            full: Arc::new(img),
            exif: None,
            edits: EditStack {
                ops: vec![evita_core::EditOp::new("exposure").with("ev", 1.0)],
                layers: Vec::new(),
                spots: Vec::new(),
                blemishes: None,
            },
            keep_gps: false,
            id: "photo-test".into(),
            ai: Arc::new(evita_core::NoAiMasks),
        };
        assert!(run(&req, None).unwrap_err().contains("original"));
        assert_eq!(std::fs::read(&src).unwrap(), b"original");
        req.out = d.join("out.png");
        run(&req, None).unwrap();
        let back = evita_io::decode_file(&req.out, &Default::default()).unwrap();
        assert!((back.image.get(0, 0)[0] - 0.4).abs() < 1e-3);

        // Cancelled (#141): no output and no .part file left behind.
        let ctl = Control::default();
        ctl.cancel.store(true, Ordering::SeqCst);
        req.out = d.join("cancelled.png");
        assert_eq!(run_with(&req, None, &ctl).unwrap_err(), CANCELLED);
        let left: Vec<_> = std::fs::read_dir(&d)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("cancelled"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
        assert!(!ctl.writing.load(Ordering::SeqCst));
        std::fs::remove_dir_all(&d).ok();
    }
}
