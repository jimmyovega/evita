//! `cargo xtask gate-hyprland` (#93): Mission 6 of the milestone charter
//! (Omarchy / Hyprland), scripted for the automated Linux gate.
//!
//! It launches the release `evita-app` on a synthetic photo (`EVITA_LOG=debug`,
//! a temporary `EVITA_LOG_DIR`), finds its window through `hyprctl -j clients`
//! (app id `evita`) and drives it with `hyprctl`: tile, float, a few resizes,
//! fullscreen and back, then monitor scales 1×, 1.25× and 1.5×. After each step
//! it checks the window geometry, that the app is still running, and at each
//! scale the `pixels_per_point` the app logs. At the end the app's log must have
//! no panic, `GPU error` or `Missing texture` line. It prints an aggregate table
//! like `gate-ui`'s: no file names or paths.
//!
//! The monitor line it changes is ALWAYS put back: by a guard on return or
//! panic, and by a Ctrl+C / SIGTERM handler. Only SIGKILL can skip it; then run
//! `hyprctl reload` (or pick the scale again in the monitor panel).
//!
//! Options:
//! - `--screenshots`: save a `grim` shot of the window after each step under
//!   `target/gate-hyprland/` (synthetic photo only; never commit them).
//! - `--keep`: keep the temporary folder (photo and log) for a closer look.
//!
//! Works with Lua-configured Hyprland (0.55+, `hyprctl eval`/`hl.dsp`) and
//! falls back to the older `keyword`/dispatcher syntax.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    thread::sleep,
    time::{Duration, Instant},
};

/// Monitor scales to visit, in order; the original line is restored after.
const SCALES: [f64; 3] = [1.0, 1.25, 1.5];
/// Floating sizes to resize to (logical px), at the original scale.
const SIZES: [(i32, i32); 3] = [(800, 600), (1200, 800), (1600, 950)];
/// Geometry tolerance in logical px (rounding at fractional scales).
const SLACK: i32 = 3;
/// Time the app keeps drawing in each state, so a GPU error or a missing
/// texture caused by it has frames to show up in.
const DWELL: Duration = Duration::from_millis(1500);

// ---------------------------------------------------------------- hyprctl JSON

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Monitor {
    name: String,
    width: i32,
    height: i32,
    #[serde(rename = "refreshRate")]
    refresh: f64,
    x: i32,
    y: i32,
    scale: f64,
    #[serde(default)]
    transform: i32,
    #[serde(default)]
    focused: bool,
    #[serde(default)]
    disabled: bool,
    /// Bar/gaps space: left, top, right, bottom.
    #[serde(default)]
    reserved: [i32; 4],
}

impl Monitor {
    fn mode(&self) -> String {
        format!("{}x{}@{:.2}", self.width, self.height, self.refresh)
    }

    /// Size in logical px at this monitor's scale.
    fn logical(&self) -> (i32, i32) {
        (
            (f64::from(self.width) / self.scale).round() as i32,
            (f64::from(self.height) / self.scale).round() as i32,
        )
    }

    /// Whether `other` is the same output setup (mode, position, scale, rotation).
    fn same_setup(&self, other: &Monitor) -> bool {
        self.name == other.name
            && self.width == other.width
            && self.height == other.height
            && self.x == other.x
            && self.y == other.y
            && self.transform == other.transform
            && (self.scale - other.scale).abs() < 1e-3
            && (self.refresh - other.refresh).abs() < 0.5
    }
}

#[derive(Debug, Clone, Deserialize)]
struct Client {
    address: String,
    #[serde(default)]
    class: String,
    #[serde(default)]
    pid: i64,
    #[serde(default)]
    mapped: bool,
    #[serde(default)]
    floating: bool,
    /// 0 none, 1 maximized, 2 fullscreen (older versions: a bool).
    #[serde(default, deserialize_with = "fullscreen_mode")]
    fullscreen: i32,
    at: [i32; 2],
    size: [i32; 2],
}

fn fullscreen_mode<'de, D: serde::Deserializer<'de>>(d: D) -> Result<i32, D::Error> {
    Ok(match serde_json::Value::deserialize(d)? {
        serde_json::Value::Bool(b) => i32::from(b) * 2,
        serde_json::Value::Number(n) => n.as_i64().unwrap_or(0) as i32,
        _ => 0,
    })
}

fn parse_monitors(json: &str) -> Result<Vec<Monitor>> {
    serde_json::from_str(json).context("parsing `hyprctl -j monitors`")
}

fn parse_clients(json: &str) -> Result<Vec<Client>> {
    serde_json::from_str(json).context("parsing `hyprctl -j clients`")
}

/// The app's window: by process id, else by app id `evita`.
fn find_client(clients: &[Client], pid: u32) -> Option<&Client> {
    clients
        .iter()
        .find(|c| c.pid == i64::from(pid))
        .or_else(|| clients.iter().find(|c| c.class == "evita"))
}

// ------------------------------------------------------------- hyprctl syntax

/// Which command syntax this Hyprland speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Api {
    /// 0.55+: Lua config, `hyprctl eval` and `hl.dsp.*` dispatchers.
    Lua,
    /// Older: `hyprctl keyword monitor …` and named dispatchers.
    Legacy,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Act {
    Float(bool),
    Fullscreen(bool),
    Resize(i32, i32),
    Close,
}

impl Api {
    /// `hyprctl` arguments that set `m`'s output to `scale` (all else as `m`).
    fn monitor_args(self, m: &Monitor, scale: f64) -> Vec<String> {
        match self {
            Api::Lua => vec![
                "eval".into(),
                format!(
                    "hl.monitor({{ output = \"{}\", mode = \"{}\", position = \"{}x{}\", \
                     scale = {scale}, transform = {} }})",
                    m.name,
                    m.mode(),
                    m.x,
                    m.y,
                    m.transform
                ),
            ],
            Api::Legacy => vec![
                "keyword".into(),
                "monitor".into(),
                format!(
                    "{},{},{}x{},{scale},transform,{}",
                    m.name,
                    m.mode(),
                    m.x,
                    m.y,
                    m.transform
                ),
            ],
        }
    }

    /// `hyprctl` argument lists (run in order) for one window action.
    fn act_args(self, addr: &str, act: Act) -> Vec<Vec<String>> {
        let w = format!("address:{addr}");
        match self {
            Api::Lua => {
                let lua = match act {
                    Act::Float(on) => format!(
                        "hl.dsp.window.float({{ action = \"{}\", window = \"{w}\" }})",
                        if on { "on" } else { "off" }
                    ),
                    Act::Fullscreen(on) => format!(
                        "hl.dsp.window.fullscreen({{ mode = \"fullscreen\", action = \"{}\", \
                         window = \"{w}\" }})",
                        if on { "set" } else { "unset" }
                    ),
                    Act::Resize(x, y) => format!(
                        "hl.dsp.window.resize({{ x = {x}, y = {y}, relative = false, \
                         window = \"{w}\" }})"
                    ),
                    Act::Close => format!("hl.dsp.window.close({{ window = \"{w}\" }})"),
                };
                vec![vec!["dispatch".into(), lua]]
            }
            Api::Legacy => {
                let d = |a: &str, b: String| vec!["dispatch".to_owned(), a.to_owned(), b];
                match act {
                    Act::Float(true) => vec![d("setfloating", w)],
                    Act::Float(false) => vec![d("settiled", w)],
                    Act::Fullscreen(on) => vec![
                        d("focuswindow", w),
                        d("fullscreenstate", if on { "2 -1" } else { "0 -1" }.into()),
                    ],
                    Act::Resize(x, y) => vec![d("resizewindowpixel", format!("exact {x} {y},{w}"))],
                    Act::Close => vec![d("closewindow", w)],
                }
            }
        }
    }
}

fn hyprctl<S: AsRef<std::ffi::OsStr>>(args: &[S]) -> Result<String> {
    let out = Command::new("hyprctl")
        .args(args)
        .stderr(Stdio::null())
        .output()
        .context("running hyprctl")?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// Run a command that should answer `ok`.
fn hyprctl_ok(args: &[String]) -> Result<()> {
    let out = hyprctl(args)?;
    if out == "ok" || out.is_empty() {
        Ok(())
    } else {
        bail!("hyprctl {}: {out}", args.first().map_or("", String::as_str))
    }
}

fn monitors() -> Result<Vec<Monitor>> {
    parse_monitors(&hyprctl(&["-j", "monitors"])?)
}

fn monitor_named(name: &str) -> Result<Monitor> {
    monitors()?
        .into_iter()
        .find(|m| m.name == name)
        .with_context(|| format!("monitor {name} disappeared"))
}

fn clients() -> Result<Vec<Client>> {
    parse_clients(&hyprctl(&["-j", "clients"])?)
}

// -------------------------------------------------------------- monitor guard

/// What to put back: the original monitor and the syntax to do it with.
#[derive(Debug, Clone)]
struct Restore {
    api: Api,
    original: Monitor,
}

type Slot = Arc<Mutex<Option<Restore>>>;

/// Put the original monitor line back (once; later calls do nothing).
/// Returns whether it was applied and the live monitor matches it again.
fn restore_now(slot: &Slot) -> Result<bool> {
    let Some(r) = slot.lock().unwrap_or_else(|p| p.into_inner()).take() else {
        return Ok(false);
    };
    hyprctl_ok(&r.api.monitor_args(&r.original, r.original.scale))?;
    let ok = wait_until(Duration::from_secs(5), || {
        monitor_named(&r.original.name).is_ok_and(|m| m.same_setup(&r.original))
    });
    if !ok {
        bail!(
            "monitor {} did not come back to its original setup; run `hyprctl reload`",
            r.original.name
        );
    }
    Ok(true)
}

/// Restores the monitor when dropped (normal return, `?` or panic unwind).
#[derive(Debug)]
struct MonitorGuard(Slot);

impl Drop for MonitorGuard {
    fn drop(&mut self) {
        if let Err(e) = restore_now(&self.0) {
            eprintln!("gate-hyprland: {e:#}");
        }
    }
}

// ------------------------------------------------------------------ log scan

#[derive(Debug, Default, PartialEq)]
struct LogScan {
    panics: usize,
    gpu_errors: usize,
    missing_textures: usize,
    /// `(pixels_per_point, last preview ms)` per logged scale change.
    ppp: Vec<(f32, Option<f32>)>,
    /// Every "preview render done in … ms".
    preview_ms: Vec<f32>,
}

impl LogScan {
    fn clean(&self) -> bool {
        self.panics + self.gpu_errors + self.missing_textures == 0
    }
}

fn number_after<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = &line[line.find(key)? + key.len()..];
    rest.split(|c: char| c.is_whitespace() || c == ',').next()
}

fn scan_log(text: &str) -> LogScan {
    let mut s = LogScan::default();
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        if line.contains("PANIC in thread") || line.contains("panicked at") {
            s.panics += 1;
        }
        if line.contains("GPU error") {
            s.gpu_errors += 1;
        }
        if lower.contains("missing texture") {
            s.missing_textures += 1;
        }
        if let Some(p) = number_after(line, "pixels_per_point ").and_then(|v| v.parse().ok()) {
            let ms = number_after(line, "last preview ").and_then(|v| v.parse().ok());
            s.ppp.push((p, ms));
        }
        if let Some(ms) = number_after(line, "preview render done in ").and_then(|v| v.parse().ok())
        {
            s.preview_ms.push(ms);
        }
    }
    s
}

// ------------------------------------------------------------------- helpers

fn wait_until(timeout: Duration, mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + timeout;
    loop {
        if f() {
            return true;
        }
        if Instant::now() >= end {
            return false;
        }
        sleep(Duration::from_millis(100));
    }
}

fn near(a: i32, b: i32) -> bool {
    (a - b).abs() <= SLACK
}

/// Whether the window lies inside the monitor's usable logical area.
fn inside(c: &Client, m: &Monitor) -> bool {
    let (w, h) = m.logical();
    let [l, t, r, b] = m.reserved;
    c.size[0] > 0
        && c.size[1] > 0
        && c.at[0] + SLACK >= m.x + l
        && c.at[1] + SLACK >= m.y + t
        && c.at[0] + c.size[0] <= m.x + w - r + SLACK
        && c.at[1] + c.size[1] <= m.y + h - b + SLACK
}

fn geometry(c: &Client) -> String {
    format!("{}×{} at {},{}", c.size[0], c.size[1], c.at[0], c.at[1])
}

/// A synthetic "portrait" (gradient, skin-toned disc, light noise) as JPEG.
fn write_synthetic(path: &Path, w: u32, h: u32) -> Result<()> {
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    let (cx, cy, r) = (w as f32 * 0.5, h as f32 * 0.45, h as f32 * 0.3);
    let mut s: u32 = 0x9E37_79B9;
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let n = (s % 1000) as f32 / 1000.0 * 0.06 - 0.03;
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt() / r;
            let skin = (1.0 - d).clamp(0.0, 1.0).min(0.2) * 5.0;
            let bg = [0.15 + 0.3 * fx, 0.2 + 0.2 * fy, 0.3];
            let tone = [0.78, 0.55, 0.45];
            for c in 0..3 {
                px.push((bg[c] * (1.0 - skin) + tone[c] * skin + n).clamp(0.0, 1.0));
            }
            px.push(1.0);
        }
    }
    let img = evita_core::ImageF32::from_raw(w, h, px)?;
    let (bytes, _) = evita_io::encode(
        &img,
        evita_io::OutFormat::Jpeg { quality: 90 },
        &evita_io::EncodeOptions::default(),
    )?;
    fs::write(path, bytes)?;
    Ok(())
}

fn target_dir(root: &Path) -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), PathBuf::from)
}

// ---------------------------------------------------------------------- run

struct Row {
    step: String,
    pass: bool,
    details: String,
}

struct Run {
    api: Api,
    child: Child,
    pid: u32,
    monitor: String,
    log_dir: PathBuf,
    shots: Option<PathBuf>,
    rows: Vec<Row>,
}

impl Run {
    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn client(&self) -> Result<Client> {
        find_client(&clients()?, self.pid)
            .cloned()
            .context("window not found in `hyprctl clients`")
    }

    fn log(&self) -> LogScan {
        let text = fs::read_dir(&self.log_dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".log"))
            .filter_map(|e| fs::read_to_string(e.path()).ok())
            .collect::<Vec<_>>()
            .join("\n");
        scan_log(&text)
    }

    fn act(&self, act: Act) -> Result<()> {
        let addr = self.client()?.address;
        for args in self.api.act_args(&addr, act) {
            hyprctl_ok(&args)?;
        }
        Ok(())
    }

    /// Poll until `check` accepts the window (or time out), then report.
    fn settle(
        &self,
        timeout: Duration,
        check: impl Fn(&Client, &Monitor) -> bool,
    ) -> Result<(bool, Client)> {
        let mut last = None;
        let ok = wait_until(timeout, || {
            let (Ok(c), Ok(m)) = (self.client(), monitor_named(&self.monitor)) else {
                return false;
            };
            let ok = c.mapped && check(&c, &m);
            last = Some(c);
            ok
        });
        Ok((ok, last.context("window not found in `hyprctl clients`")?))
    }

    fn shot(&self, step: &str, c: &Client) {
        let Some(dir) = &self.shots else { return };
        let file = dir.join(format!(
            "{:02}-{}.png",
            self.rows.len(),
            step.replace([' ', '×', '.'], "-")
        ));
        let geo = format!("{},{} {}x{}", c.at[0], c.at[1], c.size[0], c.size[1]);
        let _ = Command::new("grim")
            .args(["-g", &geo])
            .arg(&file)
            .stderr(Stdio::null())
            .status();
    }

    /// Record a step; `f` returns (pass, details).
    fn step(&mut self, name: &str, f: impl FnOnce(&mut Self) -> Result<(bool, String)>) {
        let (pass, mut details) = match f(self) {
            Ok(r) => r,
            Err(e) => (false, format!("{e:#}")),
        };
        sleep(DWELL);
        if !self.alive() {
            details = format!("{details}; app exited");
        } else if let Ok(c) = self.client() {
            self.shot(name, &c);
        }
        let alive = self.alive();
        self.rows.push(Row {
            step: name.to_owned(),
            pass: pass && alive,
            details,
        });
    }
}

fn check_platform() -> Result<Api> {
    if !cfg!(target_os = "linux") {
        bail!("gate-hyprland runs only on Linux, inside a Hyprland session");
    }
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_none() {
        bail!(
            "gate-hyprland needs a running Hyprland session \
             (HYPRLAND_INSTANCE_SIGNATURE is not set)"
        );
    }
    let v = hyprctl(&["version"]).context("hyprctl not found; is Hyprland installed?")?;
    if !v.contains("Hyprland") {
        bail!("`hyprctl version` did not answer; is Hyprland running?");
    }
    Ok(if hyprctl(&["eval", "return 1"])? == "ok" {
        Api::Lua
    } else {
        Api::Legacy
    })
}

pub fn run(root: &Path, args: &[String]) -> Result<()> {
    let mut screenshots = false;
    let mut keep = false;
    for a in args {
        match a.as_str() {
            "--screenshots" => screenshots = true,
            "--keep" => keep = true,
            other => bail!("unknown option {other}; use --screenshots, --keep"),
        }
    }
    let api = check_platform()?;
    let started = Instant::now();
    let original = monitors()?
        .into_iter()
        .filter(|m| !m.disabled)
        .max_by_key(|m| m.focused)
        .context("no active monitor")?;

    eprintln!("gate-hyprland: building evita-app (release) …");
    let ok = Command::new(env!("CARGO"))
        .current_dir(root)
        .args(["build", "-p", "evita-app", "--release"])
        .status()
        .context("running cargo build")?
        .success();
    if !ok {
        bail!("cargo build -p evita-app --release failed");
    }
    let target = target_dir(root);
    let exe = target
        .join("release")
        .join(format!("evita-app{}", std::env::consts::EXE_SUFFIX));

    let tmp = std::env::temp_dir().join(format!("evita-gate-hyprland-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let log_dir = tmp.join("logs");
    fs::create_dir_all(&log_dir)?;
    let photo = tmp.join("synthetic-portrait.jpg");
    write_synthetic(&photo, 1600, 1067)?;
    let shots = screenshots.then(|| target.join("gate-hyprland"));
    if let Some(d) = &shots {
        fs::create_dir_all(d)?;
    }

    // From here on the monitor may change: guard + Ctrl+C/SIGTERM + panic hook.
    let slot: Slot = Arc::new(Mutex::new(Some(Restore {
        api,
        original: original.clone(),
    })));
    let _guard = MonitorGuard(Arc::clone(&slot));
    let child_pid = Arc::new(AtomicU32::new(0));
    {
        let slot = Arc::clone(&slot);
        let child_pid = Arc::clone(&child_pid);
        let tmp = (!keep).then(|| tmp.clone());
        ctrlc::set_handler(move || {
            eprintln!("gate-hyprland: interrupted; restoring the monitor …");
            if let Err(e) = restore_now(&slot) {
                eprintln!("gate-hyprland: {e:#}");
            }
            let pid = child_pid.load(Ordering::SeqCst);
            if pid != 0 {
                let _ = Command::new("kill").arg(pid.to_string()).status();
            }
            if let Some(t) = &tmp {
                sleep(Duration::from_millis(500)); // let the app close its log
                let _ = fs::remove_dir_all(t);
            }
            std::process::exit(130);
        })
        .context("installing the Ctrl+C handler")?;
    }
    {
        let slot = Arc::clone(&slot);
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = restore_now(&slot);
            previous(info);
        }));
    }

    eprintln!("gate-hyprland: launching the editor on a synthetic photo …");
    let child = Command::new(&exe)
        .arg(&photo)
        .env("EVITA_LOG", "debug")
        .env("EVITA_LOG_DIR", &log_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("starting evita-app")?;
    let pid = child.id();
    child_pid.store(pid, Ordering::SeqCst);
    let mut run = Run {
        api,
        child,
        pid,
        monitor: original.name.clone(),
        log_dir: log_dir.clone(),
        shots,
        rows: Vec::new(),
    };

    let result = missions(&mut run, &original);

    // Close the window politely, then make sure the process is gone.
    let _ = run.act(Act::Close);
    let closed = wait_until(Duration::from_secs(5), || !run.alive());
    if !closed {
        let _ = run.child.kill();
    }
    let _ = run.child.wait();
    let restored = restore_now(&slot);
    let scan = run.log();
    if keep {
        eprintln!("gate-hyprland: kept the photo and log (local only)");
    } else {
        let _ = fs::remove_dir_all(&tmp);
    }

    run.rows.push(Row {
        step: "Restore monitor".into(),
        pass: restored.is_ok(),
        details: match &restored {
            Ok(_) => format!(
                "back to {} {} at ×{}",
                original.name,
                original.mode(),
                original.scale
            ),
            Err(e) => format!("{e:#}"),
        },
    });
    run.rows.push(Row {
        step: "Log review".into(),
        pass: scan.clean() && !scan.ppp.is_empty(),
        details: format!(
            "{} panic, {} GPU error, {} Missing texture; {} scale changes logged; \
             preview renders {} (max {:.1} ms)",
            scan.panics,
            scan.gpu_errors,
            scan.missing_textures,
            scan.ppp.len(),
            scan.preview_ms.len(),
            scan.preview_ms.iter().copied().fold(0.0, f32::max)
        ),
    });
    if let Err(e) = &result {
        run.rows.push(Row {
            step: "Run".into(),
            pass: false,
            details: format!("stopped early: {e:#}"),
        });
    }

    println!();
    println!(
        "gate-hyprland on {} · Hyprland {} syntax · monitor {} {} ×{} · synthetic photo · {:.0} s",
        std::env::consts::OS,
        if api == Api::Lua { "Lua" } else { "legacy" },
        original.name,
        original.mode(),
        original.scale,
        started.elapsed().as_secs_f64()
    );
    println!();
    println!("| Step | Result | Details |");
    println!("|---|---|---|");
    for r in &run.rows {
        println!(
            "| {} | {} | {} |",
            r.step,
            if r.pass { "pass" } else { "FAIL" },
            r.details.replace('|', "/")
        );
    }
    println!(
        "| Drag and drop, portal open/save dialogs | not automated | need a second app or a portal mock; check by hand |"
    );
    let failed = run.rows.iter().filter(|r| !r.pass).count();
    if failed > 0 {
        bail!("gate-hyprland: {failed} step(s) failed");
    }
    println!();
    println!("gate-hyprland: {} steps passed", run.rows.len());
    Ok(())
}

fn missions(run: &mut Run, original: &Monitor) -> Result<()> {
    let t0 = Instant::now();
    let mapped = wait_until(Duration::from_secs(30), || {
        run.client().is_ok_and(|c| c.mapped && c.size[0] > 0)
    });
    if !mapped {
        bail!("the window did not appear within 30 s");
    }
    let map_s = t0.elapsed().as_secs_f64();
    let shown = wait_until(Duration::from_secs(30), || !run.log().preview_ms.is_empty());
    run.step("Window maps", |r| {
        let c = r.client()?;
        Ok((
            c.class == "evita" && shown,
            format!(
                "app id `{}`, {:.1} s to map, photo {}, {}",
                c.class,
                map_s,
                if shown { "shown" } else { "NOT shown in 30 s" },
                geometry(&c)
            ),
        ))
    });
    let long = Duration::from_secs(5);

    run.step("Tile", |r| {
        r.act(Act::Float(false))?;
        let (ok, c) = r.settle(long, |c, m| !c.floating && inside(c, m))?;
        Ok((ok, format!("tiled, {}", geometry(&c))))
    });
    run.step("Float", |r| {
        r.act(Act::Float(true))?;
        let (ok, c) = r.settle(long, |c, _| c.floating)?;
        Ok((ok, format!("floating, {}", geometry(&c))))
    });
    for (w, h) in SIZES {
        run.step(&format!("Resize {w}×{h}"), |r| {
            r.act(Act::Resize(w, h))?;
            let (ok, c) = r.settle(long, |c, _| near(c.size[0], w) && near(c.size[1], h))?;
            Ok((ok, geometry(&c)))
        });
    }
    run.step("Fullscreen", |r| {
        r.act(Act::Fullscreen(true))?;
        let (ok, c) = r.settle(long, |c, m| {
            let (w, h) = m.logical();
            c.fullscreen == 2
                && near(c.size[0], w)
                && near(c.size[1], h)
                && near(c.at[0], m.x)
                && near(c.at[1], m.y)
        })?;
        Ok((ok, format!("fullscreen, {}", geometry(&c))))
    });
    let (lw, lh) = *SIZES.last().unwrap_or(&(0, 0));
    run.step("Fullscreen off", |r| {
        r.act(Act::Fullscreen(false))?;
        let (ok, c) = r.settle(long, |c, _| {
            c.fullscreen == 0 && c.floating && near(c.size[0], lw) && near(c.size[1], lh)
        })?;
        Ok((ok, format!("floating again, {}", geometry(&c))))
    });
    run.step("Tile again", |r| {
        r.act(Act::Float(false))?;
        let (ok, c) = r.settle(long, |c, m| !c.floating && inside(c, m))?;
        Ok((ok, format!("tiled, {}", geometry(&c))))
    });

    for scale in SCALES {
        run.step(&format!("Scale ×{scale}"), |r| {
            let seen = r.log().ppp.len();
            hyprctl_ok(&r.api.monitor_args(original, scale))?;
            let applied = wait_until(long, || {
                monitor_named(&r.monitor).is_ok_and(|m| (m.scale - scale).abs() < 1e-3)
            });
            if !applied {
                bail!("Hyprland did not apply scale {scale}");
            }
            // ppp is only logged when it changes: none expected at the
            // starting scale, so look at the latest value there.
            let want = scale as f32;
            let logged = wait_until(Duration::from_secs(10), || {
                r.log()
                    .ppp
                    .last()
                    .is_some_and(|(p, _)| (p - want).abs() < 0.01)
            });
            let scan = r.log();
            let (ppp, ms) = scan.ppp.last().copied().unwrap_or((0.0, None));
            let (ok, c) = r.settle(long, inside)?;
            let new_line = scan.ppp.len() > seen;
            Ok((
                logged && ok,
                format!(
                    "ppp {ppp:.3}{}, last preview {} ms, window {}{}",
                    if new_line { "" } else { " (unchanged)" },
                    ms.map_or("-".into(), |m| format!("{m:.1}")),
                    geometry(&c),
                    if ok { "" } else { " (outside the monitor)" }
                ),
            ))
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MONITORS: &str = r#"[{"id":0,"name":"eDP-1","description":"BOE","width":1920,
        "height":1080,"refreshRate":60.00000,"x":0,"y":0,"scale":1.25,"transform":0,
        "focused":true,"disabled":false,"reserved":[0,35,0,0],
        "activeWorkspace":{"id":3,"name":"3"},"availableModes":["1920x1080@60.00Hz"]}]"#;

    const CLIENTS: &str = r#"[
        {"address":"0x1","mapped":true,"hidden":false,"at":[12,47],"size":[1896,1021],
         "workspace":{"id":3,"name":"3"},"floating":false,"monitor":0,"class":"foot",
         "title":"t","pid":100,"xwayland":false,"fullscreen":0},
        {"address":"0x55aa","mapped":true,"hidden":false,"at":[160,140],"size":[1600,950],
         "workspace":{"id":3,"name":"3"},"floating":true,"monitor":0,"class":"evita",
         "title":"Evita","pid":4242,"xwayland":false,"fullscreen":2}]"#;

    #[test]
    fn parses_monitors_and_clients() {
        let m = &parse_monitors(MONITORS).unwrap()[0];
        assert_eq!((m.name.as_str(), m.width, m.scale), ("eDP-1", 1920, 1.25));
        assert_eq!(m.logical(), (1536, 864));
        assert_eq!(m.reserved, [0, 35, 0, 0]);
        let cs = parse_clients(CLIENTS).unwrap();
        let c = find_client(&cs, 4242).unwrap();
        assert_eq!(
            (c.address.as_str(), c.fullscreen, c.floating),
            ("0x55aa", 2, true)
        );
        // Different pid (e.g. a wrapper process): fall back to the app id.
        assert_eq!(find_client(&cs, 1).unwrap().address, "0x55aa");
        assert!(find_client(&cs[..1], 1).is_none());
    }

    #[test]
    fn old_hyprland_fullscreen_bool_is_accepted() {
        let j = r#"[{"address":"0x2","at":[0,0],"size":[10,10],"fullscreen":true}]"#;
        assert_eq!(parse_clients(j).unwrap()[0].fullscreen, 2);
    }

    #[test]
    fn monitor_line_restores_the_exact_original() {
        let mut m = parse_monitors(MONITORS).unwrap().remove(0);
        m.scale = 1.0;
        let lua = Api::Lua.monitor_args(&m, m.scale);
        assert_eq!(lua[0], "eval");
        assert_eq!(
            lua[1],
            "hl.monitor({ output = \"eDP-1\", mode = \"1920x1080@60.00\", \
             position = \"0x0\", scale = 1, transform = 0 })"
        );
        let legacy = Api::Legacy.monitor_args(&m, 1.5);
        assert_eq!(
            legacy,
            [
                "keyword",
                "monitor",
                "eDP-1,1920x1080@60.00,0x0,1.5,transform,0"
            ]
        );
        let mut back = m.clone();
        assert!(back.same_setup(&m));
        back.scale = 1.25;
        assert!(!back.same_setup(&m));
        back.scale = 1.0;
        back.refresh = 60.02; // Hyprland reports the measured rate
        assert!(back.same_setup(&m));
    }

    #[test]
    fn guard_restores_once() {
        // Empty slot: nothing to restore, no hyprctl call.
        let slot: Slot = Arc::new(Mutex::new(None));
        assert!(!restore_now(&slot).unwrap());
        drop(MonitorGuard(slot));
    }

    #[test]
    fn window_actions_target_the_window_by_address() {
        let f = Api::Lua.act_args("0xab", Act::Float(true));
        assert_eq!(
            f,
            [[
                "dispatch",
                "hl.dsp.window.float({ action = \"on\", window = \"address:0xab\" })"
            ]]
        );
        let r = Api::Lua.act_args("0xab", Act::Resize(800, 600));
        assert!(r[0][1].contains("x = 800, y = 600, relative = false"));
        let fs = Api::Legacy.act_args("0xab", Act::Fullscreen(false));
        assert_eq!(fs.len(), 2);
        assert_eq!(fs[1], ["dispatch", "fullscreenstate", "0 -1"]);
        assert_eq!(
            Api::Legacy.act_args("0xab", Act::Resize(1, 2))[0][2],
            "exact 1 2,address:0xab"
        );
    }

    #[test]
    fn log_scan_counts_problems_and_reads_scale_lines() {
        let log = "\
[    0.010] evita-app 0.1.0 (linux x86_64), log level debug
[    1.200] pixels_per_point 1.000, window 1400x900 pt, last preview - ms
[    1.900] preview render done in 18.4 ms
[    5.000] pixels_per_point 1.250, window 1120x720 pt, last preview 18.4 ms
[    6.000] WARN wgpu_core: Missing texture 12
[    7.000] GPU error: Validation Error
[    8.000] PANIC in thread 'main' at src/app.rs:1: boom";
        let s = scan_log(log);
        assert_eq!((s.panics, s.gpu_errors, s.missing_textures), (1, 1, 1));
        assert_eq!(s.ppp, [(1.0, None), (1.25, Some(18.4))]);
        assert_eq!(s.preview_ms, [18.4]);
        assert!(!s.clean());
        assert!(scan_log("[ 0.1] preview render done in 3.0 ms").clean());
    }

    #[test]
    fn inside_allows_rounding_but_not_overflow() {
        let m = parse_monitors(MONITORS).unwrap().remove(0); // 1536×864 logical
        let mut c = parse_clients(CLIENTS).unwrap().remove(0);
        c.at = [0, 35];
        c.size = [1536, 829];
        assert!(inside(&c, &m));
        c.size = [1537, 830]; // within SLACK
        assert!(inside(&c, &m));
        c.size = [1600, 950];
        assert!(!inside(&c, &m));
        c.at = [0, 0]; // under the bar
        c.size = [100, 100];
        assert!(!inside(&c, &m));
    }
}
