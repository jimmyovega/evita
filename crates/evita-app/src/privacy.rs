//! Privacy rules for anything the app writes outside the photos themselves
//! (#41, docs/security.md T7):
//! - log lines name photos by a short hash of their path, never by path or
//!   file name, and never contain pixels;
//! - the system report (Help → System report) holds versions, GPU and timings
//!   only, is shown in full before it is copied, and attaches no files.
//!
//! The app has no network code at all; `cargo xtask check-offline` fails CI if
//! an HTTP or TLS client enters its dependency tree.

use sha2::{Digest, Sha256};
use std::path::Path;

/// Stable, non-reversible id for a photo in logs: `photo-` + 8 hex digits of
/// SHA-256 over the path.
pub fn photo_id(path: &Path) -> String {
    let h = Sha256::digest(path.as_os_str().as_encoded_bytes());
    format!(
        "photo-{}",
        h[..4]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    )
}

/// Write one log line (stderr and the log file, see `logging`). Callers pass
/// ids from [`photo_id`], never paths.
pub fn log(msg: &str) {
    crate::logging::line(msg);
}

/// What the system report contains.
#[derive(Debug, Clone, Default)]
pub struct ReportInfo {
    pub adapter: String,
    pub backend: String,
    pub proxy: String,
    pub photos_open: usize,
    pub last_preview_ms: Option<f32>,
    pub last_detail_ms: Option<f32>,
    pub last_export_s: Option<f32>,
}

/// Plain-text report for bug reports. No paths, file names, EXIF or pixels.
pub fn system_report(i: &ReportInfo) -> String {
    let ms = |v: Option<f32>| v.map_or("-".to_owned(), |v| format!("{v:.1} ms"));
    format!(
        "Evita {} ({} {})\n\
         GPU: {} ({})\n\
         Preview proxy: {}\n\
         Photos open: {}\n\
         Last preview render: {}\n\
         Last 1:1 detail render: {}\n\
         Last export: {}\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        i.adapter,
        i.backend,
        i.proxy,
        i.photos_open,
        ms(i.last_preview_ms),
        ms(i.last_detail_ms),
        i.last_export_s
            .map_or("-".to_owned(), |s| format!("{s:.2} s")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photo_ids_hide_the_path_and_are_stable() {
        let p = Path::new(r"C:\Users\someone\Pictures\private\IMG_0042.CR3");
        let id = photo_id(p);
        assert_eq!(id, photo_id(p));
        assert_ne!(id, photo_id(Path::new("other.jpg")));
        assert!(id.starts_with("photo-") && id.len() == 14, "{id}");
        for leak in ["someone", "private", "IMG_0042", "CR3", "\\", "/"] {
            assert!(!id.contains(leak), "{id} leaks {leak}");
        }
    }

    #[test]
    fn report_has_no_paths() {
        let r = system_report(&ReportInfo {
            adapter: "NVIDIA GeForce RTX 3050 Ti Laptop GPU".into(),
            backend: "Dx12".into(),
            proxy: "2048 px".into(),
            photos_open: 3,
            last_preview_ms: Some(4.2),
            ..Default::default()
        });
        assert!(r.contains("RTX 3050 Ti") && r.contains("4.2 ms"));
        assert!(!r.contains('\\') && !r.contains(":/"), "{r}");
        assert!(!r.contains("tests/fixtures"));
    }
}
