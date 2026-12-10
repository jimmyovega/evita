//! Log file for debugging crashes: every run writes one file, and a panic
//! (with its backtrace) or an uncaptured GPU error is recorded there before
//! the app goes away. Lines still go to stderr too.
//!
//! - Where: `%LOCALAPPDATA%\Evita\logs` (Windows), `$XDG_STATE_HOME/evita/logs`
//!   or `~/.local/state/evita/logs` (Linux); `EVITA_LOG_DIR` overrides. The
//!   newest [`KEEP`] files are kept.
//! - How much: `EVITA_LOG=debug` adds step-by-step lines (photo opened, slider
//!   changed, stroke started, render timings) and wgpu's own warnings and info.
//!   Default: our lines plus warnings and errors from wgpu.
//! - Privacy (#41): photos appear only as `photo-<hash>` ids, the user's home
//!   folder is replaced with `~`, and the file never leaves the machine.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// How many log files to keep.
pub const KEEP: usize = 10;

struct Sink {
    file: Option<File>,
    path: Option<PathBuf>,
    debug: bool,
    start: Instant,
    home: Option<String>,
}

static SINK: OnceLock<Mutex<Sink>> = OnceLock::new();

fn sink() -> &'static Mutex<Sink> {
    SINK.get_or_init(|| {
        Mutex::new(Sink {
            file: None,
            path: None,
            debug: false,
            start: Instant::now(),
            home: None,
        })
    })
}

/// Log directory for this platform (see module docs).
pub fn log_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("EVITA_LOG_DIR") {
        return Some(d.into());
    }
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Evita").join("logs"))
    } else if let Some(d) = std::env::var_os("XDG_STATE_HOME") {
        Some(PathBuf::from(d).join("evita").join("logs"))
    } else {
        std::env::var_os("HOME").map(|d| PathBuf::from(d).join(".local/state/evita/logs"))
    }
}

fn home_dir() -> Option<String> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var(var).ok().filter(|h| h.len() > 3)
}

/// Replace the home folder with `~` (both slash styles), so stray paths in
/// error text don't carry the user name.
fn scrub(msg: &str, home: Option<&str>) -> String {
    let Some(home) = home else {
        return msg.to_owned();
    };
    let mut out = msg.to_owned();
    for h in [
        home.to_owned(),
        home.replace('\\', "/"),
        home.replace('/', "\\"),
    ] {
        if !h.is_empty() {
            out = out.replace(&h, "~");
        }
    }
    out
}

/// Open this run's log file, install the panic hook and the `log` bridge.
/// Returns the file path, if one could be created.
pub fn init() -> Option<PathBuf> {
    let debug = std::env::var("EVITA_LOG").is_ok_and(|v| v.eq_ignore_ascii_case("debug"));
    let dir = log_dir();
    let (file, path) = match dir.as_deref().map(open_new) {
        Some(Ok((f, p))) => (Some(f), Some(p)),
        Some(Err(e)) => {
            eprintln!("[evita] no log file: {e}");
            (None, None)
        }
        None => (None, None),
    };
    {
        let mut s = sink().lock().unwrap_or_else(|p| p.into_inner());
        s.file = file;
        s.path = path.clone();
        s.debug = debug;
        s.home = home_dir();
    }
    install_panic_hook();
    let _ = log::set_logger(&BRIDGE);
    log::set_max_level(if debug {
        log::LevelFilter::Info
    } else {
        log::LevelFilter::Warn
    });
    line(&format!(
        "evita-app {} ({} {}), log level {}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        if debug { "debug" } else { "normal" }
    ));
    path
}

fn open_new(dir: &Path) -> std::io::Result<(File, PathBuf)> {
    std::fs::create_dir_all(dir)?;
    prune(dir, KEEP.saturating_sub(1));
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = dir.join(format!("evita-app-{secs}-{}.log", std::process::id()));
    let file = File::options().create_new(true).append(true).open(&path)?;
    Ok((file, path))
}

/// Delete the oldest `evita-app-*.log` files so at most `keep` remain.
fn prune(dir: &Path, keep: usize) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut logs: Vec<_> = rd
        .flatten()
        .filter(|e| {
            let n = e.file_name();
            let n = n.to_string_lossy();
            n.starts_with("evita-app-") && n.ends_with(".log")
        })
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    logs.sort();
    let extra = logs.len().saturating_sub(keep);
    for (_, p) in logs.into_iter().take(extra) {
        let _ = std::fs::remove_file(p);
    }
}

/// Path of this run's log file.
pub fn path() -> Option<PathBuf> {
    sink().lock().ok()?.path.clone()
}

/// Whether `EVITA_LOG=debug` is on.
pub fn debug_enabled() -> bool {
    sink().lock().is_ok_and(|s| s.debug)
}

/// Write one line (stderr and the file). Callers pass photo ids, never paths.
pub fn line(msg: &str) {
    let mut s = sink().lock().unwrap_or_else(|p| p.into_inner());
    let msg = scrub(msg, s.home.as_deref());
    let t = s.start.elapsed().as_secs_f64();
    let text = format!("[{t:9.3}] {msg}");
    eprintln!("[evita] {text}");
    if let Some(f) = s.file.as_mut() {
        let _ = writeln!(f, "{text}");
        let _ = f.flush();
    }
}

/// Write a line only when `EVITA_LOG=debug`.
pub fn debug(msg: impl FnOnce() -> String) {
    if debug_enabled() {
        line(&msg());
    }
}

fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("unnamed");
        let payload = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "(non-text panic payload)".into());
        let loc = info
            .location()
            .map(|l| format!("{}:{}", l.file(), l.line()))
            .unwrap_or_default();
        let bt = std::backtrace::Backtrace::force_capture();
        line(&format!(
            "PANIC in thread '{name}' at {loc}: {payload}\nbacktrace:\n{bt}"
        ));
        if let Some(p) = path() {
            eprintln!("[evita] crash details written to {}", p.display());
        }
        previous(info);
    }));
}

/// Forwards wgpu/egui `log` records (warnings and errors; info too in debug).
struct Bridge;
static BRIDGE: Bridge = Bridge;

impl log::Log for Bridge {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::max_level()
    }
    fn log(&self, r: &log::Record<'_>) {
        if self.enabled(r.metadata()) {
            line(&format!("{} {}: {}", r.level(), r.target(), r.args()));
        }
    }
    fn flush(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrub_hides_the_home_folder_in_both_slash_styles() {
        let home = r"C:\Users\someone";
        let s = scrub(
            r"open C:\Users\someone\Pictures\a.jpg and C:/Users/someone/b.png",
            Some(home),
        );
        assert!(!s.contains("someone"), "{s}");
        assert!(s.contains(r"~\Pictures") && s.contains("~/b.png"), "{s}");
        assert_eq!(scrub("no paths", None), "no paths");
    }

    #[test]
    fn prune_keeps_only_the_newest_logs() {
        let d = std::env::temp_dir().join(format!("evita-log-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for i in 0..5 {
            let p = d.join(format!("evita-app-{i}.log"));
            std::fs::write(&p, b"x").unwrap();
            let t = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000 + i);
            File::options()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(t)
                .unwrap();
        }
        std::fs::write(d.join("other.txt"), b"keep me").unwrap();
        prune(&d, 2);
        let mut left: Vec<_> = std::fs::read_dir(&d)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left, ["evita-app-3.log", "evita-app-4.log", "other.txt"]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
