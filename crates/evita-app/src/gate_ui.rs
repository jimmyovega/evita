//! Scripted exploratory missions (#84): drive the real editor with egui_kittest,
//! with no window, on a real or software GPU.
//!
//! The missions run in `cargo test` (software GPU, synthetic photos) and in
//! `cargo xtask gate-ui` (release build, the machine's real GPU), which prints
//! the aggregate table for the charter.
//!
//! Environment:
//! - `EVITA_GATE_GPU=hardware`: use the real GPU (default: prefer a software
//!   adapter, like CI).
//! - `EVITA_GATE_UI_REPORT=<file>`: append one line per mission (name, result,
//!   aggregate numbers). Never file names, paths or pixels.
//! - `EVITA_GATE_UI_PHOTOS=<folder>`: run the big-folder mission on this folder
//!   instead of synthetic photos (e.g. `tests/fixtures/private`, local only).
//! - `EVITA_GATE_UI_BIG=<n>`: number of synthetic photos for that mission.

use super::*;
use crate::edits::{EXPOSURE, SKIN, Target};
use egui::accesskit::Role;
use egui_kittest::{
    Harness,
    kittest::{Queryable, by},
};
use evita_core::ImageF32;
use evita_gpu::wgpu;
use evita_io::{EncodeOptions, ExifPolicy, OutFormat};
use std::path::Path;

type H = Harness<'static, EditorApp>;

/// The GPU adapter the missions ran on (name and backend; no personal data).
static ADAPTER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
type Res = Result<String, String>;

macro_rules! check {
    ($c:expr, $($m:tt)+) => {
        let ok: bool = $c;
        if !ok {
            return Err(format!($($m)+));
        }
    };
}

// ---------------------------------------------------------------- harness

fn wgpu_setup() -> egui_wgpu::WgpuSetup {
    let hardware = std::env::var("EVITA_GATE_GPU").is_ok_and(|v| v == "hardware");
    let mut s = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    if std::env::var_os("WGPU_BACKEND").is_none() {
        s.instance_descriptor.backends = if cfg!(windows) {
            wgpu::Backends::DX12
        } else {
            wgpu::Backends::VULKAN
        };
    }
    if hardware {
        s.power_preference = wgpu::PowerPreference::HighPerformance;
    } else {
        // Like CI: a software adapter if there is one.
        s.native_adapter_selector = Some(Arc::new(|adapters, _| {
            let mut v: Vec<_> = adapters.iter().collect();
            v.sort_by_key(|a| match a.get_info().device_type {
                wgpu::DeviceType::Cpu => 0,
                wgpu::DeviceType::DiscreteGpu => 1,
                _ => 2,
            });
            v.first()
                .map(|a| (*a).clone())
                .ok_or_else(|| "no GPU adapter".to_owned())
        }));
    }
    // Same as the app: the image pipeline needs the adapter's real limits.
    s.device_descriptor = Arc::new(|adapter: &wgpu::Adapter| wgpu::DeviceDescriptor {
        label: Some("evita gate-ui"),
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        ..Default::default()
    });
    egui_wgpu::WgpuSetup::CreateNew(s)
}

fn harness() -> H {
    Harness::builder()
        .with_size(vec2(1400.0, 900.0))
        .wgpu_setup(wgpu_setup())
        .build_eframe(|cc| {
            let app = EditorApp::new(cc, Vec::new());
            let _ = ADAPTER.set(app.gpu_note.clone());
            app
        })
}

/// Step frames until `cond` holds; returns how long it took.
fn wait(
    h: &mut H,
    what: &str,
    secs: f64,
    cond: impl Fn(&EditorApp) -> bool,
) -> Result<f64, String> {
    let t = Instant::now();
    loop {
        h.step();
        if let Some(e) = &h.state().error {
            return Err(format!("{what}: the app showed an error: {e}"));
        }
        if cond(h.state()) {
            return Ok(t.elapsed().as_secs_f64());
        }
        if t.elapsed().as_secs_f64() > secs {
            return Err(format!("{what}: not done after {secs} s"));
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn ready(app: &EditorApp, index: usize) -> bool {
    app.current.as_ref().is_some_and(|c| c.index == index) && !app.needs_render
}

fn open(h: &mut H, paths: Vec<PathBuf>) -> Result<f64, String> {
    h.state_mut().add_paths(paths);
    wait(h, "open the first photo", 120.0, |a| ready(a, 0))
}

/// A slider by its label (not the label widget next to it).
fn slider_rect(h: &H, label: &str) -> Rect {
    h.get(by().role(Role::Slider).label(label)).rect()
}

/// Press at `from`, move to `to` in `steps`, calling `each` after every frame
/// of the move, then release.
fn drag(
    h: &mut H,
    from: Pos2,
    to: Pos2,
    steps: usize,
    mut each: impl FnMut(&mut H) -> Result<(), String>,
) -> Result<(), String> {
    h.hover_at(from);
    h.step();
    h.drag_at(from);
    h.step();
    for i in 1..=steps {
        h.hover_at(from.lerp(to, i as f32 / steps as f32));
        h.step();
        each(h)?;
    }
    h.drop_at(to);
    h.step();
    Ok(())
}

fn history(app: &EditorApp) -> (Vec<String>, Vec<String>) {
    let e = &app.photos[app.current.as_ref().expect("a photo is open").index].edits;
    (e.history().to_vec(), e.redo_history().cloned().collect())
}

/// Record the mission's outcome (aggregate numbers only) and fail the test
/// if it failed.
fn finish(name: &str, gpu_errors_before: usize, r: Res) {
    let errors = GPU_ERRORS.load(Ordering::Relaxed) - gpu_errors_before;
    let r = r.and_then(|s| {
        if errors == 0 {
            Ok(s)
        } else {
            Err(format!("{errors} GPU validation error(s); {s}"))
        }
    });
    let gpu = ADAPTER.get().map_or("-", String::as_str);
    let line = match &r {
        Ok(s) => format!("{name}\tpass\t{s}\t{gpu}"),
        Err(e) => format!("{name}\tFAIL\t{e}\t{gpu}"),
    };
    eprintln!("[gate-ui] {line}");
    if let Some(p) = std::env::var_os("EVITA_GATE_UI_REPORT") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
        {
            let _ = writeln!(f, "{line}");
        }
    }
    if let Err(e) = r {
        panic!("mission {name} failed: {e}");
    }
}

/// `EVITA_GATE_UI=skip` turns the missions into no-ops. CI sets it per OS from
/// the `GATE_UI_CI` repository variable; `cargo xtask gate-ui` always runs them.
fn skipped(name: &str) -> bool {
    let skip = std::env::var("EVITA_GATE_UI").is_ok_and(|v| v.eq_ignore_ascii_case("skip"));
    if skip {
        eprintln!("gate-ui {name}: skipped (EVITA_GATE_UI=skip)");
    }
    skip
}

fn run(name: &str, mission: impl FnOnce(&Path) -> Res) {
    if skipped(name) {
        return;
    }
    let dir = std::env::temp_dir().join(format!("evita-gate-ui-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let before = GPU_ERRORS.load(Ordering::Relaxed);
    let r = mission(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    finish(name, before, r);
}

// ---------------------------------------------------------------- photos

/// GPS latitude seconds value written into the synthetic EXIF (4512/100).
const GPS_MARK: u32 = 4512;

/// EXIF with Orientation=1 and a GPS latitude (same layout as evita-io's tests).
fn exif_with_gps() -> Vec<u8> {
    let mut b = Vec::new();
    let le16 = |b: &mut Vec<u8>, v: u16| b.extend_from_slice(&v.to_le_bytes());
    let le32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    b.extend_from_slice(b"II");
    le16(&mut b, 42);
    le32(&mut b, 8);
    le16(&mut b, 2);
    for (tag, ty, count, val) in [(0x0112u16, 3u16, 1u32, 1u32), (0x8825, 4, 1, 38)] {
        le16(&mut b, tag);
        le16(&mut b, ty);
        le32(&mut b, count);
        le32(&mut b, val);
    }
    le32(&mut b, 0);
    le16(&mut b, 1);
    le16(&mut b, 2); // GPSLatitude
    le16(&mut b, 5);
    le32(&mut b, 3);
    le32(&mut b, 56);
    le32(&mut b, 0);
    for v in [52u32, 1, 31, 1, GPS_MARK, 100] {
        le32(&mut b, v);
    }
    b
}

fn has_gps(bytes: &[u8]) -> bool {
    let m = GPS_MARK.to_le_bytes();
    bytes.windows(4).any(|w| w == m)
}

/// A synthetic "portrait": smooth gradient, a skin-toned disc and fine noise.
fn synthetic(w: u32, h: u32, seed: u32) -> ImageF32 {
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    let (cx, cy, r) = (w as f32 * 0.5, h as f32 * 0.45, h as f32 * 0.3);
    let mut s = seed.wrapping_mul(2_654_435_761).max(1);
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
    ImageF32::from_raw(w, h, px).expect("valid size")
}

fn write_jpeg(path: &Path, img: &ImageF32, gps: bool) {
    let opts = EncodeOptions {
        exif: if gps {
            ExifPolicy::KeepAll
        } else {
            ExifPolicy::Drop
        },
        source_exif: gps.then(exif_with_gps),
    };
    let (bytes, _) =
        evita_io::encode(img, OutFormat::Jpeg { quality: 92 }, &opts).expect("encode JPEG");
    std::fs::write(path, bytes).expect("write JPEG");
}

/// Index of the two 24 MP photos in [`switch_folder`].
const BIG: [usize; 2] = [40, 41];

/// #88: a 100-photo folder from the public fixtures (copied as they are,
/// cycling), with two of them upscaled to 6000x4000 at [`BIG`]. `None`
/// without `cargo xtask fetch-fixtures`.
fn switch_folder(dir: &Path) -> Option<()> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/cache");
    let mut jpgs: Vec<PathBuf> = std::fs::read_dir(src)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg")))
        .collect();
    jpgs.sort();
    if jpgs.is_empty() {
        return None;
    }
    for i in 0..100 {
        let from = &jpgs[i % jpgs.len()];
        let to = dir.join(format!("p{i:03}.jpg"));
        if BIG.contains(&i) {
            let d = evita_io::decode_file(from, &Default::default()).ok()?;
            write_jpeg(&to, &upscale(&d.image, 6000, 4000), false);
        } else {
            std::fs::copy(from, to).ok()?;
        }
    }
    Some(())
}

/// Nearest-neighbour resize (only to make big test files).
fn upscale(img: &ImageF32, w: u32, h: u32) -> ImageF32 {
    let (sw, sh) = (img.width(), img.height());
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        let sy = (u64::from(y) * u64::from(sh) / u64::from(h)) as u32;
        for x in 0..w {
            let sx = (u64::from(x) * u64::from(sw) / u64::from(w)) as u32;
            px.extend_from_slice(&img.get(sx, sy));
        }
    }
    ImageF32::from_raw(w, h, px).expect("valid size")
}

fn photos(dir: &Path, n: usize, w: u32, h: u32) -> Vec<PathBuf> {
    (0..n)
        .map(|i| {
            let p = dir.join(format!("p{i:03}.jpg"));
            write_jpeg(&p, &synthetic(w, h, i as u32 + 1), false);
            p
        })
        .collect()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

fn p95(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get((v.len().saturating_sub(1)) * 95 / 100)
        .copied()
        .unwrap_or(0.0)
}

// ---------------------------------------------------------------- missions

/// Layout stability (#82): sweeping every slider end to end never moves the
/// canvas.
#[test]
fn gate_ui_sliders_never_move_the_canvas() {
    run("layout", |dir| {
        let mut h = harness();
        open(&mut h, photos(dir, 1, 1200, 800))?;
        let canvas = h.state().probe.canvas.ok_or("no canvas")?;
        let mut steps = 0;
        for label in [
            "Exposure",
            "Amount",
            "Blemish size",
            "Keep texture",
            "Size",
            "Hardness",
            "Opacity",
        ] {
            let r = slider_rect(&h, label);
            let (a, b) = (
                r.left_center() + vec2(1.0, 0.0),
                r.right_center() - vec2(1.0, 0.0),
            );
            for (from, to) in [(a, b), (b, a)] {
                drag(&mut h, from, to, 6, |h| {
                    steps += 1;
                    let now = h.state().probe.canvas;
                    if now == Some(canvas) {
                        Ok(())
                    } else {
                        Err(format!(
                            "dragging {label} moved the canvas: {now:?} vs {canvas:?}"
                        ))
                    }
                })?;
            }
        }
        Ok(format!(
            "7 sliders swept both ways, {steps} frames, canvas fixed"
        ))
    });
}

/// Small blur radii at preview scale (#81): no GPU validation errors, no
/// error dialog.
#[test]
fn gate_ui_tiny_blemish_size_at_preview_scale() {
    run("preview-scale", |dir| {
        let mut h = harness();
        // A small proxy so a 2 px blemish rounds to a sub-pixel radius.
        h.state_mut().proxy_px = 256;
        open(&mut h, photos(dir, 1, 1600, 1067))?;
        h.get(by().label("Whole image")).click();
        h.step();
        for label in ["Blemish size", "Keep texture", "Amount"] {
            let r = slider_rect(&h, label);
            drag(
                &mut h,
                r.right_center(),
                r.left_center() + vec2(1.0, 0.0),
                6,
                |_| Ok(()),
            )?;
        }
        wait(&mut h, "render", 30.0, |a| ready(a, 0))?;
        let size = h.state().photos[0]
            .edits
            .param(Target::Global, SKIN, "size");
        check!(
            size <= 2.5,
            "blemish size didn't reach the minimum ({size})"
        );
        Ok(format!(
            "blemish size {size:.0} px at proxy scale {:.2}",
            256.0 / 1600.0
        ))
    });
}

/// History and switching (Mission 3).
#[test]
fn gate_ui_history_and_switching() {
    run("history", |dir| {
        let mut h = harness();
        open(&mut h, photos(dir, 2, 800, 533))?;
        // 20 edits through the UI (the slider's accessibility action, which
        // takes the same path as typing a value).
        for i in 0..20 {
            let ev = if i % 2 == 0 { 0.1 } else { -0.1 } * (1 + i / 2) as f64;
            h.get(by().role(Role::Slider).label("Exposure"))
                .set_value_accesskit(ev);
            h.step();
        }
        let (done, _) = history(h.state());
        check!(
            done.len() == 20,
            "20 edits made {} history steps",
            done.len()
        );

        for _ in 0..10 {
            h.key_press_modifiers(Modifiers::COMMAND, Key::Z);
            h.step();
        }
        let (done, redo) = history(h.state());
        check!(
            done.len() == 10 && redo.len() == 10,
            "undo x10: {} done, {} redo",
            done.len(),
            redo.len()
        );

        h.get(by().role(Role::Slider).label("Exposure"))
            .set_value_accesskit(1.5);
        h.step();
        let (done, redo) = history(h.state());
        check!(
            done.len() == 11 && redo.is_empty(),
            "a new edit after undo must clear redo ({} redo)",
            redo.len()
        );

        h.get(by().label("Original")).click();
        h.step();
        let (done, redo) = history(h.state());
        check!(
            done.is_empty() && redo.len() == 11,
            "clicking Original: {} done, {} redo",
            done.len(),
            redo.len()
        );

        // Switch photos mid-edit and back: each photo keeps its own history.
        h.key_press(Key::ArrowRight);
        wait(&mut h, "switch to photo 2", 60.0, |a| ready(a, 1))?;
        h.get(by().role(Role::Slider).label("Exposure"))
            .set_value_accesskit(-0.7);
        h.step();
        h.key_press(Key::ArrowLeft);
        wait(&mut h, "switch back", 60.0, |a| ready(a, 0))?;
        let (done, redo) = history(h.state());
        check!(
            done.is_empty() && redo.len() == 11,
            "photo 1 history changed after switching: {} done, {} redo",
            done.len(),
            redo.len()
        );
        check!(
            h.state().photos[1].edits.history().len() == 1,
            "photo 2 lost its edit"
        );

        // Ctrl+Z in the middle of a stroke: the stroke ends and is undone.
        h.get(by().label("Original")).click();
        h.step();
        let c = h.state().probe.canvas.ok_or("no canvas")?.center();
        h.hover_at(c);
        h.step();
        h.drag_at(c);
        h.step();
        h.hover_at(c + vec2(40.0, 10.0));
        h.step();
        h.key_press_modifiers(Modifiers::COMMAND, Key::Z);
        h.step();
        h.hover_at(c + vec2(80.0, 20.0));
        h.step();
        h.drop_at(c + vec2(80.0, 20.0));
        h.step();
        let (done, redo) = history(h.state());
        check!(h.state().painting.is_none(), "still painting after release");
        check!(
            !done.iter().any(|l| l == "Brush") && redo.first().is_some_and(|l| l == "Brush"),
            "Ctrl+Z mid-stroke: history {done:?}, redo {redo:?}"
        );
        Ok("20 edits, undo/redo, History clicks, photo switching, Ctrl+Z mid-stroke".into())
    });
}

/// Brush mechanics (Mission 2), including the live stroke matching the
/// committed one (#80).
#[test]
fn gate_ui_brush_mechanics() {
    run("brush", |dir| {
        let mut h = harness();
        open(&mut h, photos(dir, 1, 1200, 800))?;
        let canvas = h.state().probe.canvas.ok_or("no canvas")?;
        let c = canvas.center();

        // Slow zig-zag over the same rows; compare the live preview with the
        // committed one.
        let pts: Vec<Pos2> = (0..60)
            .map(|i| {
                c + vec2(
                    -150.0 + i as f32 * 5.0,
                    if i % 2 == 0 { -20.0 } else { 20.0 },
                )
            })
            .collect();
        h.hover_at(pts[0]);
        h.step();
        h.drag_at(pts[0]);
        h.step();
        let mut frame_ms = Vec::new();
        for p in &pts[1..] {
            h.hover_at(*p);
            let t = Instant::now();
            h.step();
            frame_ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let read = |h: &H| {
            let a = h.state();
            let cur = a.current.as_ref().expect("open");
            cur.preview.after.read(cur.preview.shared())
        };
        let live = read(&h);
        h.drop_at(*pts.last().expect("points"));
        h.step();
        wait(&mut h, "render the committed stroke", 30.0, |a| ready(a, 0))?;
        let committed = read(&h);
        let diff = live
            .iter()
            .zip(&committed)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(255);
        check!(
            live.len() == committed.len() && diff <= 2,
            "live stroke differs from the committed one by {diff}/255"
        );

        // Fast stroke, dab, and an erase stroke.
        drag(
            &mut h,
            c + vec2(-200.0, 80.0),
            c + vec2(200.0, 80.0),
            3,
            |_| Ok(()),
        )?;
        drag(
            &mut h,
            c + vec2(0.0, -80.0),
            c + vec2(0.0, -80.0),
            1,
            |_| Ok(()),
        )?;
        h.key_press(Key::E);
        h.step();
        drag(
            &mut h,
            c + vec2(-100.0, 0.0),
            c + vec2(100.0, 0.0),
            20,
            |_| Ok(()),
        )?;
        // At 100 %.
        h.key_press(Key::B);
        h.key_press(Key::Num1);
        h.step();
        drag(&mut h, c, c + vec2(60.0, 60.0), 10, |_| Ok(()))?;

        let a = h.state();
        let full = a.photos[0].dims.ok_or("no size")?;
        let long = full[0].max(full[1]) as f32;
        let layers = &a.photos[0].edits.stack().layers;
        check!(
            layers.len() == 1,
            "painting on Whole image should add one mask, found {}",
            layers.len()
        );
        let strokes = &layers[0].mask.brush().ok_or("no brush source")?.strokes;
        check!(
            strokes.len() == 5,
            "expected 5 strokes, found {}",
            strokes.len()
        );
        check!(
            strokes.iter().filter(|s| s.erase).count() == 1,
            "expected one erase stroke"
        );
        for s in strokes {
            let painted = s.radius * long * 2.0;
            check!(
                (painted - a.brush.size).abs() < 0.5,
                "painted diameter {painted:.1} px vs brush size {:.1} px",
                a.brush.size
            );
        }
        let (done, _) = history(a);
        check!(
            done.iter().filter(|l| *l == "Brush").count() == 4
                && done.iter().filter(|l| *l == "Erase").count() == 1,
            "history {done:?}"
        );
        Ok(format!(
            "5 strokes (slow, fast, dab, erase, 100 %), live = committed (max diff {diff}/255), frame while painting median {:.0} ms p95 {:.0} ms",
            median(&mut frame_ms),
            p95(&mut frame_ms)
        ))
    });
}

/// GPS from the app and the System report (Mission 5).
#[test]
fn gate_ui_export_gps_and_report() {
    run("export-gps", |dir| {
        let src = dir.join("gps.jpg");
        write_jpeg(&src, &synthetic(1200, 800, 7), true);
        check!(
            has_gps(&std::fs::read(&src).map_err(|e| e.to_string())?),
            "fixture lacks GPS"
        );
        let mut h = harness();
        open(&mut h, vec![src.clone()])?;
        h.get(by().role(Role::Slider).label("Exposure"))
            .set_value_accesskit(1.0);
        h.step();

        let mut secs = Vec::new();
        let mut export = |h: &mut H, name: &str| -> Result<Vec<u8>, String> {
            let out = dir.join(name);
            let ctx = h.ctx.clone();
            h.state_mut().export_to(&ctx, out.clone());
            secs.push(wait(h, "export", 120.0, |a| a.export_rx.is_none())?);
            std::fs::read(&out).map_err(|e| format!("export wrote nothing: {e}"))
        };
        let plain = export(&mut h, "out-default.jpg")?;
        check!(!has_gps(&plain), "GPS survived the default export");

        h.get(by().label("File")).click();
        h.run_steps(3);
        h.get(by().label("Keep GPS location in exports")).click();
        h.step();
        check!(h.state().keep_gps, "the Keep GPS checkbox didn't switch on");
        let kept = export(&mut h, "out-keep.jpg")?;
        check!(has_gps(&kept), "GPS missing although Keep GPS was on");

        // The export has the edit and the right size.
        let d = evita_io::decode_bytes(&plain, &Default::default()).map_err(|e| e.to_string())?;
        let s = evita_io::decode_file(&src, &Default::default()).map_err(|e| e.to_string())?;
        check!(
            (d.image.width(), d.image.height()) == (1200, 800),
            "export size {}x{}",
            d.image.width(),
            d.image.height()
        );
        let mean = |i: &ImageF32| {
            let mut t = 0.0;
            for y in (0..i.height()).step_by(37) {
                for x in (0..i.width()).step_by(37) {
                    t += i.get(x, y)[1];
                }
            }
            t
        };
        check!(
            mean(&d.image) > mean(&s.image) * 1.3,
            "+1 EV export isn't brighter"
        );

        // No partial or temporary files left behind.
        let left: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| e.to_string())?
            .flatten()
            .collect();
        check!(
            left.len() == 3,
            "{} files in the export folder, expected 3",
            left.len()
        );

        // System report: no paths or file names.
        h.get(by().label("Help")).click();
        h.run_steps(3);
        h.get(by().label("System report…")).click();
        h.step();
        let rep = h.state().report.clone().ok_or("no system report")?;
        let dir_s = dir.to_string_lossy();
        for needle in [dir_s.as_ref(), "gps.jpg", "out-default", "evita-gate-ui"] {
            check!(
                !rep.contains(needle),
                "the System report contains a path or file name"
            );
        }
        Ok(format!(
            "GPS removed by default and kept on request; export {:.2} s / {:.2} s; report has no paths",
            secs[0], secs[1]
        ))
    });
}

/// Big folder and switching (Mission 4): thumbnails, click-to-ready, and the
/// filmstrip following the selection (#87).
#[test]
fn gate_ui_big_folder() {
    run("big-folder", |dir| {
        let (folder, synthetic_n) = match std::env::var_os("EVITA_GATE_UI_PHOTOS") {
            Some(d) => (PathBuf::from(d), None),
            // Release builds only (`cargo xtask gate-ui`): in a debug build
            // encoding the 24 MP files alone takes minutes.
            None if !cfg!(debug_assertions) && switch_folder(dir).is_some() => {
                (dir.to_path_buf(), Some(0))
            }
            None => {
                let n = std::env::var("EVITA_GATE_UI_BIG")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(30);
                photos(dir, n, 800, 533);
                (dir.to_path_buf(), Some(n))
            }
        };
        let mut h = harness();
        let t = Instant::now();
        let first = open(&mut h, vec![folder])?;
        let n = h.state().photos.len();
        check!(n >= 2, "only {n} photos found");
        // #88: open a 24 MP photo while thumbnails still load, go to another,
        // then back to the first (now cached).
        let mut speed = String::new();
        if synthetic_n == Some(0) {
            let loading = |a: &EditorApp| a.photos.iter().filter(|p| p.thumb.is_none()).count();
            let pending = loading(h.state());
            h.state_mut().select(BIG[0]);
            let cold = wait(&mut h, "open a 24 MP photo", 60.0, |a| ready(a, BIG[0]))?;
            h.state_mut().select(BIG[1]);
            let cold2 = wait(&mut h, "open another 24 MP photo", 60.0, |a| {
                ready(a, BIG[1])
            })?;
            h.state_mut().select(BIG[0]);
            let warm = wait(&mut h, "reopen a cached photo", 60.0, |a| ready(a, BIG[0]))?;
            check!(pending > 0, "all thumbnails were done before the click");
            // Timing targets hold on a real GPU (a software adapter takes
            // seconds to render); otherwise reported only.
            let timed = h.state().gpu.as_ref().is_some_and(|g| !g.ctx.is_software());
            if timed {
                check!(
                    warm <= 0.1,
                    "a cached photo took {warm:.2} s to show (target 0.1 s)"
                );
            }
            // The 0.6 s target is the RTX laptop's; other machines report it.
            if timed && cfg!(windows) {
                check!(
                    cold <= 0.6,
                    "a 24 MP photo took {cold:.2} s to show (target 0.6 s)"
                );
            }
            speed = format!(
                "; 24 MP click-to-preview {cold:.2} s / {cold2:.2} s with {pending} thumbnails pending, \
                 cached {warm:.2} s"
            );
            h.state_mut().select(0);
            wait(&mut h, "back to the first photo", 60.0, |a| ready(a, 0))?;
        }
        let thumbs = wait(&mut h, "all thumbnails", 600.0, |a| {
            a.photos
                .iter()
                .all(|p| p.thumb.is_some() || matches!(p.status, Status::Failed(_)))
        })? + first;
        let failed = h
            .state()
            .photos
            .iter()
            .filter(|p| matches!(p.status, Status::Failed(_)))
            .count();
        let _ = t;

        let steps = n.min(40) - 1;
        let (mut switch, mut followed) = (Vec::new(), 0);
        for k in 1..=steps {
            h.key_press(Key::ArrowRight);
            let s = wait(&mut h, "switch photo", 120.0, |a| {
                ready(a, k) || matches!(a.photos[k].status, Status::Failed(_))
            })?;
            switch.push(s);
            if h.state().probe.selected_thumb_visible == Some(true) {
                followed += 1;
            }
        }
        check!(
            followed == steps,
            "the filmstrip lost the selection on {} of {steps} steps",
            steps - followed
        );
        Ok(format!(
            "{n} photos ({}), {failed} unreadable; first photo {first:.2} s; all thumbnails {thumbs:.1} s; \
             switch median {:.2} s p95 {:.2} s over {steps}; filmstrip followed {followed}/{steps}{speed}",
            match synthetic_n {
                Some(0) => "public fixtures, two at 24 MP",
                Some(_) => "synthetic 800x533",
                None => "--photos folder",
            },
            median(&mut switch),
            p95(&mut switch)
        ))
    });
}

/// The first node labelled `label` in tree order: the side panel's controls
/// come before History, whose entries can share their labels.
fn first<'a>(h: &'a H, label: &'a str) -> egui_kittest::Node<'a> {
    h.query_all(by().label(label))
        .next()
        .unwrap_or_else(|| panic!("no {label:?} in the UI"))
}

/// Read the `after` preview texture (RGBA8) and its size.
fn after_pixels(h: &H) -> (Vec<u8>, u32) {
    let a = h.state();
    let cur = a.current.as_ref().expect("open");
    (cur.preview.after.read(cur.preview.shared()), cur.preview.w)
}

/// The preview pixel under screen point `p` (RGB).
fn pixel_at(h: &H, px: &[u8], w: u32, p: Pos2) -> [u8; 3] {
    let a = h.state();
    let canvas = a.probe.canvas.expect("canvas");
    let cur = a.current.as_ref().expect("open");
    let ip = a.view.screen_to_image(canvas, p);
    let (x, y) = (
        (ip.x * cur.preview.scale) as u32,
        (ip.y * cur.preview.scale) as u32,
    );
    let i = ((y * w + x) * 4) as usize;
    [px[i], px[i + 1], px[i + 2]]
}

fn luma(p: [u8; 3]) -> i32 {
    i32::from(p[0]) + i32::from(p[1]) + i32::from(p[2])
}

/// Zoomed in, the photo stays sharp (#167): zooming in further renders a finer
/// tile, and panning keeps the visible area inside the tile.
#[test]
fn gate_ui_pan_zoomed_in() {
    run("pan-zoomed", |dir| {
        let mut h = harness();
        let hardware = std::env::var("EVITA_GATE_GPU").is_ok_and(|v| v == "hardware");
        let (pw, ph) = if hardware { (6000, 4000) } else { (3000, 2000) };
        if !hardware {
            h.state_mut().proxy_px = 512;
        }
        open(&mut h, photos(dir, 1, pw, ph))?;
        wait(&mut h, "render", 60.0, |a| ready(a, 0))?;
        // New masks clear the tile, which would hide a stale one below.
        wait(&mut h, "analysis", 300.0, |a| {
            use crate::analysis::State;
            matches!(
                a.photos[0].analysis,
                State::Done(..) | State::Unavailable(_)
            )
        })?;
        let tile = |a: &EditorApp| {
            let d = a.current.as_ref()?.preview.detail.as_ref()?;
            Some((d.image_rect, d.scale))
        };
        let zoom = |h: &mut H, z: f32| {
            let ppp = h.ctx.pixels_per_point();
            h.state_mut().view.zoom = z / ppp;
            h.state_mut().view.fit = false;
            h.step();
        };
        zoom(&mut h, 0.6);
        wait(&mut h, "tile at 60 %", 60.0, |a| {
            tile(a).is_some_and(|t| (t.1 - 0.6).abs() < 0.01)
        })?;
        zoom(&mut h, 1.0);
        wait(&mut h, "a finer tile at 100 %", 60.0, |a| {
            tile(a).is_some_and(|t| t.1 > 0.99)
        })?;
        let tile_ms = |h: &H| {
            let cur = h.state().current.as_ref();
            cur.and_then(|c| c.preview.last_detail_ms).unwrap_or(0.0)
        };
        let first_ms = tile_ms(&h);

        // Pan 1200 px each way at 1500 px/s, at 60 frames a second.
        h.state_mut().tool = Tool::Hand;
        let c = h.state().probe.canvas.ok_or("no canvas")?.center();
        let full = vec2(pw as f32, ph as f32);
        let (mut sharp, mut frames, mut worst) = (0, 0, 0f64);
        for dir in [1.0f32, -1.0, -1.0, 1.0] {
            let from = c - vec2(300.0 * dir, 0.0);
            h.hover_at(from);
            h.drag_at(from);
            h.step();
            for i in 1..=24 {
                let t = Instant::now();
                h.hover_at(from + vec2(25.0 * dir * i as f32, 0.0));
                h.step();
                worst = worst.max(t.elapsed().as_secs_f64() * 1e3);
                let a = h.state();
                let canvas = a.probe.canvas.ok_or("no canvas")?;
                let seen = a.view.visible(canvas, full);
                frames += 1;
                sharp += usize::from(tile(a).is_some_and(|t| t.0.expand(1.0).contains_rect(seen)));
                std::thread::sleep(Duration::from_millis(16).saturating_sub(t.elapsed()));
            }
            h.drop_at(from + vec2(600.0 * dir, 0.0));
            h.step();
        }
        let share = f64::from(sharp as u32) / f64::from(frames as u32) * 100.0;
        // A software GPU renders too slowly to keep up; only the end counts.
        if hardware {
            check!(share >= 95.0, "sharp in only {share:.0} % of the frames");
        }
        wait(&mut h, "sharp after panning", 60.0, |a| {
            let (Some(t), Some(canvas)) = (tile(a), a.probe.canvas) else {
                return false;
            };
            t.0.expand(1.0).contains_rect(a.view.visible(canvas, full))
        })?;
        Ok(format!(
            "{pw}x{ph} at 100 %: fully sharp in {share:.0} % of {frames} panning frames, slowest frame {worst:.0} ms, tile {first_ms:.0} / {:.0} ms",
            tile_ms(&h)
        ))
    });
}

/// Set the Exposure slider (for the selected target) through the UI.
fn set_exposure(h: &mut H, ev: f64) {
    h.get(by().role(Role::Slider).label("Exposure"))
        .set_value_accesskit(ev);
    h.step();
}

/// Local adjustment layers (#91): add masks, paint, adjust each on its own,
/// delete, undo and redo; then the preview time per changed layer with ten
/// layers.
#[test]
fn gate_ui_local_layers() {
    run("layers", |dir| {
        let mut h = harness();
        // The 2048 px preview on a real GPU; smaller on a software one.
        let hardware = std::env::var("EVITA_GATE_GPU").is_ok_and(|v| v == "hardware");
        let (pw, ph) = if hardware { (3000, 2000) } else { (900, 600) };
        open(&mut h, photos(dir, 1, pw, ph))?;
        // Masks hidden, so pixel checks see only the adjustments.
        h.state_mut().show_mask = false;
        h.state_mut().needs_render = true;
        wait(&mut h, "render", 30.0, |a| ready(a, 0))?;
        let c = h.state().probe.canvas.ok_or("no canvas")?.center();
        let (left, mid, right) = (c - vec2(180.0, 0.0), c, c + vec2(180.0, 0.0));
        let (orig, w) = after_pixels(&h);

        // Mask 1: paint the left, +1 EV.
        first(&h, "Add mask").click();
        h.step();
        let id1 = h.state().photos[0]
            .edits
            .selected_layer()
            .ok_or("Add mask didn't select the new mask")?
            .id;
        drag(
            &mut h,
            left - vec2(30.0, 0.0),
            left + vec2(30.0, 0.0),
            6,
            |_| Ok(()),
        )?;
        set_exposure(&mut h, 1.0);
        // Mask 2: painting on Whole image adds it; the right, -1 EV.
        h.get(by().label("Whole image")).click();
        h.step();
        drag(
            &mut h,
            right - vec2(30.0, 0.0),
            right + vec2(30.0, 0.0),
            6,
            |_| Ok(()),
        )?;
        let e = &h.state().photos[0].edits;
        check!(
            e.stack().layers.len() == 2,
            "{} masks",
            e.stack().layers.len()
        );
        let id2 = e.selected_layer().ok_or("no mask selected")?.id;
        check!(id2 != id1, "the brush on Whole image didn't add a mask");
        set_exposure(&mut h, -1.0);
        wait(&mut h, "render two masks", 30.0, |a| ready(a, 0))?;
        let e = &h.state().photos[0].edits;
        check!(
            e.param(Target::Layer(id1), EXPOSURE, "ev") == 1.0
                && e.param(Target::Layer(id2), EXPOSURE, "ev") == -1.0
                && e.stack().ops.is_empty(),
            "each mask should hold its own exposure: {:?}",
            e.stack()
        );
        let (two, _) = after_pixels(&h);
        let at = |h: &H, px: &[u8], p| pixel_at(h, px, w, p);
        check!(
            luma(at(&h, &two, left)) > luma(at(&h, &orig, left)),
            "mask 1 didn't brighten its area"
        );
        check!(
            luma(at(&h, &two, right)) < luma(at(&h, &orig, right)),
            "mask 2 didn't darken its area"
        );
        check!(
            at(&h, &two, mid) == at(&h, &orig, mid),
            "an unmasked area changed"
        );

        // Delete mask 2: its area is back exactly; mask 1 stays.
        first(&h, "Delete").click();
        h.step();
        wait(&mut h, "render after delete", 30.0, |a| ready(a, 0))?;
        let (del, _) = after_pixels(&h);
        check!(
            at(&h, &del, right) == at(&h, &orig, right),
            "deleting mask 2 didn't restore its area"
        );
        check!(
            at(&h, &del, left) == at(&h, &two, left),
            "deleting mask 2 changed mask 1's area"
        );
        // Undo brings it back, redo deletes it again.
        h.key_press_modifiers(Modifiers::COMMAND, Key::Z);
        h.step();
        wait(&mut h, "render after undo", 30.0, |a| ready(a, 0))?;
        check!(
            after_pixels(&h).0 == two,
            "undoing the delete didn't restore the preview"
        );
        h.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z);
        h.step();
        wait(&mut h, "render after redo", 30.0, |a| ready(a, 0))?;
        check!(
            h.state().photos[0].edits.stack().layers.len() == 1,
            "redo didn't delete the mask again"
        );
        let (done, _) = history(h.state());
        for want in ["Add mask", "Brush", "Exposure", "Delete mask"] {
            check!(
                done.iter().any(|l| l == want),
                "no {want:?} in history {done:?}"
            );
        }

        // Ten masks, each with an exposure; time slider changes on the last
        // and on the first (which re-renders all ten).
        for _ in 0..9 {
            first(&h, "Add mask").click();
            h.step();
            drag(
                &mut h,
                mid - vec2(20.0, 20.0),
                mid + vec2(20.0, 20.0),
                2,
                |_| Ok(()),
            )?;
            set_exposure(&mut h, 0.2);
        }
        check!(
            h.state().photos[0].edits.stack().layers.len() == 10,
            "expected 10 masks"
        );
        // `analysis`: scene analysis lands mid-drag (it lands late on a slow
        // machine: the M3 Omarchy gate). That must not cost brush-only masks
        // their checkpoint, so simulate it here and every machine checks it.
        let time = |h: &mut H, label: &str, analysis: bool| -> Result<(f64, usize), String> {
            // The list scrolls (top mask first, #138): bring the row into view.
            h.get(by().label(label)).scroll_to_me();
            for _ in 0..5 {
                h.step();
            }
            h.get(by().label(label)).click();
            h.step();
            wait(h, "select", 30.0, |a| ready(a, 0))?;
            let r = slider_rect(h, "Exposure");
            let mut ms = Vec::new();
            let mut stages = 0;
            let mut frame = 0;
            drag(h, r.center(), r.center() + vec2(60.0, 0.0), 12, |h| {
                frame += 1;
                if analysis && frame == 4 {
                    let cur = h.state_mut().current.as_mut().expect("open");
                    cur.preview
                        .set_ai(std::sync::Arc::new(evita_core::NoAiMasks));
                }
                let pv = &h.state().current.as_ref().expect("open").preview;
                if let Some(m) = pv.last_ms {
                    ms.push(f64::from(m));
                }
                stages = stages.max(pv.last_stages_run.0);
                Ok(())
            })?;
            Ok((median(&mut ms), stages))
        };
        let (last_ms, last_stages) = time(&mut h, "Mask 10", true)?;
        let (first_ms, first_stages) = time(&mut h, "Mask 1", false)?;
        check!(
            last_stages == 1,
            "a change on the last mask re-rendered {last_stages} stages"
        );
        check!(
            first_stages == 10,
            "a change on the first mask re-rendered {first_stages} stages"
        );
        let pv = &h.state().current.as_ref().expect("open").preview;
        check!(
            pv.cached_masks() == 10,
            "{} cached masks for 10 layers",
            pv.cached_masks()
        );
        Ok(format!(
            "add/paint/adjust/delete/undo ok; {}x{} preview, 10 masks: last mask changed {last_ms:.1} ms (1 stage), first mask changed {first_ms:.1} ms (10 stages)",
            pv.w, pv.h
        ))
    });
}

/// Screen pixels (RGBA8) of the whole window and its width.
fn screen(h: &mut H) -> Result<(Vec<u8>, u32), String> {
    let img = h.render().map_err(|e| format!("render: {e}"))?;
    Ok((img.as_raw().clone(), img.width()))
}

/// Mean absolute RGB difference of two screens inside `r` (points).
fn screen_diff(h: &H, a: &(Vec<u8>, u32), b: &(Vec<u8>, u32), r: Rect) -> f64 {
    let ppp = h.ctx.pixels_per_point();
    let (w, hh) = (a.1 as i32, (a.0.len() / 4) as i32 / a.1 as i32);
    let (x0, y0) = ((r.min.x * ppp) as i32, (r.min.y * ppp) as i32);
    let (x1, y1) = ((r.max.x * ppp) as i32, (r.max.y * ppp) as i32);
    let (mut sum, mut n) = (0u64, 0u64);
    for y in y0.max(0)..y1.min(hh) {
        for x in x0.max(0)..x1.min(w) {
            let i = ((y * w + x) * 4) as usize;
            for c in 0..3 {
                sum += u64::from(a.0[i + c].abs_diff(b.0[i + c]));
            }
            n += 3;
        }
    }
    sum as f64 / n.max(1) as f64
}

/// Export the current photo and compare it, shrunk to the preview's size,
/// with the preview (#83): mean |diff| over the image and over the matte's
/// edge (alpha 0.1..0.9, hair), in 8-bit levels.
fn preview_matches_export(
    h: &mut H,
    dir: &Path,
    scene: &evita_vision::Scene,
) -> Result<(f64, f64), String> {
    // The mask tint is drawn into the preview; compare without it.
    h.state_mut().show_mask = false;
    h.state_mut().needs_render = true;
    let open = h.state().current.as_ref().map_or(0, |c| c.index);
    wait(h, "render without the mask tint", 30.0, |a| ready(a, open))?;
    let out = dir.join("export-ai.png");
    let ctx = h.ctx.clone();
    h.state_mut().export_to(&ctx, out.clone());
    wait(h, "export", 120.0, |a| a.export_rx.is_none())?;
    let full = evita_io::decode_file(&out, &Default::default())
        .map_err(|e| e.to_string())?
        .image;
    let (px, w) = after_pixels(h);
    let ph = (px.len() / 4) as u32 / w;
    // Shrunk the way the preview proxy is made from the photo.
    let small = crate::proxy::downscale(&full, w.max(ph));
    if small.width() != w || small.height() != ph {
        return Err(format!(
            "export shrinks to {}x{}, preview is {w}x{ph}",
            small.width(),
            small.height()
        ));
    }
    let matte = scene
        .matte
        .as_ref()
        .map(|m| evita_vision::matte_mask(m, evita_core::mask::Frame::whole(w, ph)));
    let enc = |v: f32| f64::from(evita_core::color::linear_to_srgb(v.clamp(0.0, 1.0))) * 255.0;
    let (mut sum, mut n, mut esum, mut en) = (0.0, 0u64, 0.0, 0u64);
    for y in 0..ph.min(small.height()) {
        for x in 0..w.min(small.width()) {
            let i = (y * w + x) as usize;
            let e = small.get(x, y);
            let d: f64 = (0..3)
                .map(|c| (enc(e[c]) - f64::from(px[i * 4 + c])).abs())
                .sum::<f64>()
                / 3.0;
            sum += d;
            n += 1;
            if matte.as_ref().is_some_and(|m| (0.1..0.9).contains(&m[i])) {
                esum += d;
                en += 1;
            }
        }
    }
    let (all, edge) = (sum / n.max(1) as f64, esum / en.max(1) as f64);
    h.state_mut().show_mask = true;
    h.state_mut().needs_render = true;
    check!(
        all < 3.0,
        "preview and export differ by {all:.2}/255 on average"
    );
    check!(
        en == 0 || edge < 6.0,
        "preview and export differ by {edge:.2}/255 at the matte edge"
    );
    Ok((edge, all))
}

/// Step frames until a scroll animation has finished.
fn settle(h: &mut H) {
    for _ in 0..30 {
        h.step();
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Analysis overlay (#106): analysis starts on open in the background, shows
/// its status, never crashes; overlays draw; the AI mask sources appear; a
/// slider or switching photos runs no model.
#[test]
fn gate_ui_analysis_overlay() {
    run("analysis_overlay", |dir| {
        use crate::analysis::State;
        use evita_core::{AiSource, Combine};
        let mut h = harness();
        // A public portrait when the fixtures are fetched; else a synthetic
        // photo (no face: the mission then checks status and stability).
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/cache/face-portrait-unsplash.jpg");
        let mut paths = photos(dir, 1, 900, 600);
        let source = if fixture.is_file() {
            paths.insert(0, fixture);
            "public portrait"
        } else {
            "synthetic photo"
        };
        let t = Instant::now();
        open(&mut h, paths)?;
        wait(&mut h, "analysis", 300.0, |a| {
            matches!(
                a.photos[0].analysis,
                State::Done(..) | State::Unavailable(_)
            )
        })?;
        let secs = t.elapsed().as_secs_f64();
        let summary = h.state().photos[0].analysis.summary();
        check!(
            h.query_all(by().label_contains("Analysis")).count() > 0,
            "no analysis status in the panel"
        );
        let (scene, timing) = match &h.state().photos[0].analysis {
            State::Done(s, t) => (Arc::clone(s), *t),
            State::Unavailable(why) => {
                return Ok(format!(
                    "{source}: analysis unavailable, shown in the panel ({why}); editor kept running"
                ));
            }
            _ => unreachable!("waited for it"),
        };
        let faces = scene.faces.as_ref().map_or(0, |f| f.faces.len());
        if source == "public portrait" {
            check!(faces >= 1, "no face found in the portrait: {summary}");
            check!(scene.matte.is_some(), "no matte: {summary}");
        }

        // Overlays draw something on the photo.
        wait(&mut h, "render", 30.0, |a| ready(a, 0))?;
        let canvas = h.state().probe.canvas.ok_or("no canvas")?;
        let before = screen(&mut h)?;
        let mut drawn = Vec::new();
        for (label, has) in [
            ("Face boxes", faces > 0),
            (
                "Landmarks",
                scene
                    .landmarks
                    .as_ref()
                    .is_some_and(|l| !l.meshes.is_empty()),
            ),
            ("Matte", scene.matte.is_some()),
            (
                "Pose",
                scene.poses.as_ref().is_some_and(|p| !p.people.is_empty()),
            ),
        ] {
            if !has {
                continue;
            }
            h.get(by().label(label)).scroll_to_me();
            settle(&mut h);
            h.get(by().label(label)).click();
            h.step();
            h.step();
            let after = screen(&mut h)?;
            let d = screen_diff(&h, &before, &after, canvas);
            check!(d > 0.05, "{label} overlay drew nothing (diff {d:.3})");
            drawn.push(label);
            h.get(by().label(label)).click();
            h.step();
        }

        // The AI mask sources: Subject from the matte.
        let ai_subject = h
            .state()
            .current
            .as_ref()
            .is_some_and(|c| c.preview.ai().has(AiSource::Subject));
        check!(
            ai_subject == scene.matte.is_some(),
            "Subject source available = {ai_subject}, matte = {}",
            scene.matte.is_some()
        );
        let mut export_note = String::new();
        // Back to the top of the panel (the checkboxes scrolled it down).
        first(&h, "Add mask").scroll_to_me();
        settle(&mut h);
        if ai_subject {
            first(&h, "Add mask").click();
            h.step();
            let id = h.state().photos[0]
                .edits
                .selected_layer()
                .ok_or("Add mask didn't select the new mask")?
                .id;
            h.state_mut().photos[0]
                .edits
                .add_ai_source(id, AiSource::Background, Combine::Add);
            h.state_mut().needs_render = true;
            set_exposure(&mut h, -1.0);
            wait(&mut h, "render the background mask", 30.0, |a| ready(a, 0))?;
            let (edge, all) = preview_matches_export(&mut h, dir, &scene)?;
            // Edge controls (#131): shrink, feather and threshold on the
            // cached matte; the preview still matches the export.
            if let Some(m) = h.state_mut().photos[0].edits.mask_mut(id) {
                m.sources[0].edge = evita_core::Edge {
                    grow: -0.005,
                    feather: 0.01,
                    threshold: 0.2,
                    people_only: true,
                };
            }
            h.state_mut().needs_render = true;
            wait(&mut h, "render the adjusted edge", 30.0, |a| ready(a, 0))?;
            let (edge2, all2) = preview_matches_export(&mut h, dir, &scene)?;
            export_note = format!(
                ", preview vs export {all:.1}/255 (matte edge {edge:.1}); with edge controls {all2:.1}/255 ({edge2:.1})"
            );
        } else {
            set_exposure(&mut h, 0.5);
            wait(&mut h, "render", 30.0, |a| ready(a, 0))?;
        }
        // Face parts (#152): Face is gone; Skin + Eyes + Lips added from the
        // buttons render in the export as in the preview.
        let ai_parts = h
            .state()
            .current
            .as_ref()
            .is_some_and(|c| c.preview.ai().has(AiSource::Eyes));
        if ai_parts {
            first(&h, "Add mask").scroll_to_me();
            settle(&mut h);
            first(&h, "Add mask").click();
            h.step();
            let id = h.state().photos[0]
                .edits
                .selected_layer()
                .ok_or("Add mask didn't select the new mask")?
                .id;
            check!(
                h.query_all(by().label("+ Face")).count() == 0,
                "+ Face is still offered"
            );
            for label in ["+ Skin", "+ Eyes", "+ Lips"] {
                first(&h, label).scroll_to_me();
                settle(&mut h);
                first(&h, label).click();
                h.step();
            }
            let n = h.state().photos[0].edits.layer(id).map_or(0, |l| {
                l.mask
                    .sources
                    .iter()
                    .filter(|s| matches!(s.source, evita_core::MaskSource::Ai(_)))
                    .count()
            });
            check!(n == 3, "the part buttons added {n} AI sources, not 3");
            set_exposure(&mut h, 0.7);
            wait(&mut h, "render the face-part mask", 30.0, |a| ready(a, 0))?;
            let (_, all) = preview_matches_export(&mut h, dir, &scene)?;
            export_note += &format!("; face parts (Skin + Eyes + Lips) {all:.1}/255");
        }
        // A slider ran no model: the same result object.
        check!(
            h.state().photos[0]
                .analysis
                .scene()
                .is_some_and(|s| Arc::ptr_eq(s, &scene)),
            "the analysis changed after a slider"
        );

        // Switching away and back reuses the result.
        h.state_mut().select(1);
        wait(&mut h, "open the second photo", 60.0, |a| ready(a, 1))?;
        h.state_mut().select(0);
        wait(&mut h, "reopen the first photo", 60.0, |a| ready(a, 0))?;
        check!(
            h.state().photos[0]
                .analysis
                .scene()
                .is_some_and(|s| Arc::ptr_eq(s, &scene)),
            "reopening the photo analysed it again"
        );
        let failed = scene.failures.len();
        Ok(format!(
            "{source}: analysis {secs:.1} s after open ({:.2} s + {:.1} s models{}), {faces} face(s), {failed} stage(s) failed, overlays drawn: {}{export_note}",
            timing.seconds,
            timing.load_seconds,
            if timing.cached { ", cached" } else { "" },
            drawn.join(", ")
        ))
    });
}

/// Press and release at `p` (a click on the canvas).
fn click(h: &mut H, p: Pos2) {
    h.hover_at(p);
    h.step();
    h.drag_at(p);
    h.step();
    h.drop_at(p);
    h.step();
}

/// Spot heal and clone (#151): heal three planted blemishes with the Heal
/// tool, check they're gone from the preview and that the export matches it,
/// clone one more, move one, undo and redo, and save and reload the spots.
#[test]
fn gate_ui_heal_spots() {
    run("heal", |dir| {
        use evita_core::SpotMode;
        let (w, hgt) = (1600u32, 1067u32);
        let mut img = synthetic(w, hgt, 7);
        let (cx, cy) = (w as f32 * 0.5, hgt as f32 * 0.45);
        let planted = [(cx - 70.0, cy), (cx + 60.0, cy + 30.0), (cx, cy - 80.0)];
        for &(px, py) in &planted {
            for y in (py - 8.0) as u32..(py + 8.0) as u32 {
                for x in (px - 8.0) as u32..(px + 8.0) as u32 {
                    if (x as f32 + 0.5 - px).hypot(y as f32 + 0.5 - py) < 6.0 {
                        let mut p = img.get(x, y);
                        for c in &mut p[..3] {
                            *c *= 0.4;
                        }
                        img.set(x, y, p);
                    }
                }
            }
        }
        let path = dir.join("spots.jpg");
        write_jpeg(&path, &img, false);
        let mut h = harness();
        open(&mut h, vec![path])?;
        let canvas = h.state().probe.canvas.ok_or("no canvas")?;
        h.key_press(Key::J);
        h.state_mut().brush.size = 30.0;
        h.step();
        let screen = |h: &H, x: f32, y: f32| h.state().view.image_to_screen(canvas, pos2(x, y));
        // How much darker each planted spot is than the skin 25 px away
        // (5x5 means, so the grain averages out).
        let contrast = |h: &H| -> Vec<i32> {
            let (px, pw) = after_pixels(h);
            let mean = |x: f32, y: f32| {
                let mut sum = 0;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let p = screen(h, x + dx as f32, y + dy as f32);
                        sum += luma(pixel_at(h, &px, pw, p));
                    }
                }
                sum / 25
            };
            planted
                .iter()
                .map(|&(x, y)| {
                    let around: i32 = [(25.0, 0.0), (-25.0, 0.0), (0.0, 25.0), (0.0, -25.0)]
                        .iter()
                        .map(|(dx, dy)| mean(x + dx, y + dy))
                        .sum::<i32>()
                        / 4;
                    around - mean(x, y)
                })
                .collect()
        };
        let before = contrast(&h);
        check!(
            before.iter().all(|d| *d > 60),
            "planted spots don't show: {before:?}"
        );
        for &(x, y) in &planted {
            let p = screen(&h, x, y);
            click(&mut h, p);
        }
        wait(&mut h, "render the healed spots", 30.0, |a| ready(a, 0))?;
        let n = h.state().photos[0].edits.spots().len();
        check!(n == 3, "three clicks made {n} spots");
        let after = contrast(&h);
        check!(
            after.iter().all(|d| d.abs() < 25),
            "spots still show after healing: {after:?} (before {before:?})"
        );
        let (_, all) = preview_matches_export(&mut h, dir, &evita_vision::Scene::default())?;
        check!(all < 0.5, "preview vs export {all:.2}/255");

        // Clone from a set source, then move that spot.
        {
            let a = h.state_mut();
            let long = w.max(hgt) as f32;
            a.heal.mode = SpotMode::Clone;
            a.heal.clone_source = Some([(cx + 120.0) / long, cy / long]);
        }
        let p = screen(&h, cx - 120.0, cy + 60.0);
        click(&mut h, p);
        let q = screen(&h, cx - 120.0, cy + 100.0);
        drag(&mut h, p, q, 4, |_| Ok(()))?;
        let spots = h.state().photos[0].edits.spots().to_vec();
        check!(
            spots.len() == 4 && spots[3].mode == SpotMode::Clone,
            "clone spot missing: {spots:?}"
        );
        let long = w.max(hgt) as f32;
        let moved = (spots[3].at[1] * long - (cy + 100.0)).abs();
        check!(
            moved < 2.0,
            "the clone spot didn't move with the drag ({moved:.1} px off)"
        );
        let (done, _) = history(h.state());
        let count = |l: &str| done.iter().filter(|d| *d == l).count();
        check!(
            count("Heal spot") == 3 && count("Clone spot") == 1 && count("Move spot") == 1,
            "history {done:?}"
        );

        // Undo the move and the clone, redo the clone.
        h.state_mut().undo();
        h.state_mut().undo();
        h.step();
        let n = h.state().photos[0].edits.spots().len();
        check!(n == 3, "undo left {n} spots");
        h.state_mut().redo();
        h.step();
        let n = h.state().photos[0].edits.spots().len();
        check!(n == 4, "redo left {n} spots");

        // Saved and read back (#137 restores edits through the project
        // format).
        let stack = h.state().photos[0].edits.committed().clone();
        let p = evita_core::Project {
            images: vec![evita_core::ProjectImage::new("spots.jpg", stack.clone())],
            ..Default::default()
        };
        let back =
            evita_core::Project::from_json(p.to_json().as_bytes()).map_err(|e| e.to_string())?;
        check!(
            back.images[0].edits().spots == stack.spots,
            "spots changed through the project file"
        );
        wait(&mut h, "render", 30.0, |a| ready(a, 0))?;
        Ok(format!(
            "3 planted spots healed by click (contrast {before:?} -> {after:?} luma), preview vs export {all:.2}/255; clone + move, undo/redo and project round trip ok"
        ))
    });
}

/// Wait for photo `i`'s analysis to finish (or be unavailable).
fn analysed(h: &mut H, i: usize, secs: f64) -> Result<Option<Arc<evita_vision::Scene>>, String> {
    use crate::analysis::State;
    wait(h, "analysis", secs, |a| {
        matches!(
            a.photos[i].analysis,
            State::Done(..) | State::Unavailable(_)
        )
    })?;
    Ok(h.state().photos[i].analysis.scene().cloned())
}

/// Coverage of the face parts that must never be healed (eyes, brows, lips,
/// mouth) at `at` (long-edge units).
fn on_parts(masks: &dyn evita_core::AiMasks, full: [u32; 2], at: [f32; 2]) -> f32 {
    use evita_core::AiSource;
    let long = full[0].max(full[1]) as f32;
    let (x, y) = (
        ((at[0] * long) as u32).min(full[0] - 1),
        ((at[1] * long) as u32).min(full[1] - 1),
    );
    let frame = evita_core::mask::Frame {
        full_w: full[0],
        full_h: full[1],
        x0: x,
        y0: y,
        w: 1,
        h: 1,
    };
    [
        AiSource::Eyes,
        AiSource::Brows,
        AiSource::Lips,
        AiSource::Mouth,
    ]
    .into_iter()
    .filter_map(|s| masks.raster(s, frame))
    .map(|v| v[0])
    .fold(0.0, f32::max)
}

/// A stroke over the whole face for the blemish brush: centre and radius in
/// long-edge units, from the facial skin's box; `None` without a face.
fn whole_face(masks: &evita_vision::VisionMasks, full: [u32; 2]) -> Option<([f32; 2], f32)> {
    let long = full[0].max(full[1]) as f32;
    let cs = 256.0 / long;
    let (cw, ch) = ((full[0] as f32 * cs) as u32, (full[1] as f32 * cs) as u32);
    let m = masks.blemish_area(evita_core::mask::Frame::whole(cw, ch))?;
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for y in 0..ch {
        for x in 0..cw {
            if m[(y * cw + x) as usize] > 0.5 {
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
            }
        }
    }
    (x1 > x0).then(|| {
        let c = [
            (x0 + x1) as f32 / 2.0 / 256.0,
            (y0 + y1) as f32 / 2.0 / 256.0,
        ];
        let r = ((x1 - x0) as f32).hypot((y1 - y0) as f32) / 2.0 / 256.0;
        (c, r)
    })
}

/// The blemish brush on the whole face of `full`, at `sensitivity`.
fn brush_whole_face(
    full: &ImageF32,
    masks: &evita_vision::VisionMasks,
    sensitivity: f32,
) -> Vec<evita_effects::blemish::Candidate> {
    use evita_effects::blemish;
    let Some((c, r)) = whole_face(masks, [full.width(), full.height()]) else {
        return Vec::new();
    };
    let skin = |f| masks.blemish_area(f);
    let keep_out = |f| masks.blemish_keep_out(f);
    let face = blemish::Face {
        skin: &skin,
        keep_out: &keep_out,
    };
    blemish::find(
        full,
        blemish::Stroke {
            points: &[c],
            radius: r,
        },
        &face,
        sensitivity,
    )
}

/// The blemish brush (#151): a stroke over each of four red spots planted on
/// the public portrait's skin heals it and little else, a stroke across an
/// eye heals nothing there even at full sensitivity, preview matches export,
/// and undo takes back a stroke. With `EVITA_GATE_UI_PHOTOS`, aggregates of
/// a whole-face stroke over up to 20 of those photos too.
#[test]
fn gate_ui_blemishes() {
    run("blemishes", |dir| {
        use evita_effects::blemish::SENSITIVITY;
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/cache/face-portrait-unsplash.jpg");
        if !fixture.is_file() {
            return Ok("skipped: no public portrait (cargo xtask fetch-fixtures)".into());
        }
        let mut h = harness();
        open(&mut h, vec![fixture.clone()])?;
        let scene = analysed(&mut h, 0, 300.0)?.ok_or("no analysis of the portrait")?;
        let masks = scene.masks();
        let full = h
            .state()
            .current
            .as_ref()
            .ok_or("open")?
            .loaded
            .full
            .clone();
        let (w, hgt) = (full.width(), full.height());
        let long = w.max(hgt) as f32;
        let t = Instant::now();
        let clean = brush_whole_face(&full, &masks, SENSITIVITY);
        let detect_ms = t.elapsed().as_secs_f64() * 1e3;

        // Plant four red spots well inside the blemish area, apart from each
        // other and from anything found on the clean photo.
        let cs = 400.0 / long;
        let (cw, ch) = ((w as f32 * cs) as u32, (hgt as f32 * cs) as u32);
        let coarse = masks
            .blemish_area(evita_core::mask::Frame::whole(cw, ch))
            .ok_or("no blemish area on the portrait")?;
        let n = coarse.iter().filter(|v| **v > 0.5).count();
        check!(n > 400, "blemish area too small ({n} px at 400 px)");
        let skin = (n as f32).sqrt() / cs; // full px
        let r = (0.007 * skin).max(3.0);
        let clear = ((4.0 * r * cs).ceil() as i32).max(2);
        let mut planted: Vec<[f32; 2]> = Vec::new();
        'scan: for y in (clear..ch as i32 - clear).step_by(clear as usize) {
            for x in (clear..cw as i32 - clear).step_by(clear as usize) {
                let all_skin = (-clear..=clear).all(|dy| {
                    (-clear..=clear)
                        .all(|dx| coarse[((y + dy) as u32 * cw + (x + dx) as u32) as usize] > 0.99)
                });
                let p = [(x as f32 + 0.5) / cs, (y as f32 + 0.5) / cs];
                // Not where the face meets the frame.
                let edge = 8.0 * r;
                let inside = p[0] > edge
                    && p[1] > edge
                    && p[0] < w as f32 - edge
                    && p[1] < hgt as f32 - edge;
                let apart = inside
                    && planted
                        .iter()
                        .all(|q| (p[0] - q[0]).hypot(p[1] - q[1]) > 0.12 * skin)
                    && clean.iter().all(|c| {
                        (p[0] - c.at[0] * long).hypot(p[1] - c.at[1] * long)
                            > c.radius * long + 4.0 * r
                    });
                if all_skin && apart {
                    planted.push(p);
                    if planted.len() == 4 {
                        break 'scan;
                    }
                }
            }
        }
        check!(
            planted.len() == 4,
            "room for only {} planted spots",
            planted.len()
        );
        let mut img = (*full).clone();
        for p in &planted {
            let (x0, x1) = ((p[0] - r - 2.0) as u32, (p[0] + r + 2.0) as u32);
            let (y0, y1) = ((p[1] - r - 2.0) as u32, (p[1] + r + 2.0) as u32);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let d = (x as f32 + 0.5 - p[0]).hypot(y as f32 + 0.5 - p[1]);
                    let t = (r + 0.5 - d).clamp(0.0, 1.0);
                    let mut c = img.get(x, y);
                    c[0] *= 1.0 - 0.1 * t;
                    c[1] *= 1.0 - 0.45 * t;
                    c[2] *= 1.0 - 0.45 * t;
                    img.set(x, y, c);
                }
            }
        }
        // The clean photo's preview at the planted spots, to compare with.
        // Re-encoded like the planted one, as a new file: a photo opened
        // before may come back with edits saved by another mission.
        let jpeg = |img: &ImageF32| {
            evita_io::encode(
                img,
                OutFormat::Jpeg { quality: 95 },
                &EncodeOptions {
                    exif: ExifPolicy::Drop,
                    source_exif: None,
                },
            )
            .map(|(b, _)| b)
            .map_err(|e| e.to_string())
        };
        let clean_path = dir.join("clean.jpg");
        std::fs::write(&clean_path, jpeg(&full)?).map_err(|e| e.to_string())?;
        h.state_mut().add_paths(vec![clean_path]);
        h.step();
        h.state_mut().select(1);
        wait(&mut h, "open the clean copy", 120.0, |a| ready(a, 1))?;
        let canvas = h.state().probe.canvas.ok_or("no canvas")?;
        let centres = |h: &H| -> Vec<i32> {
            let (px, pw) = after_pixels(h);
            // Ring minus disc: how much darker the spot is than the skin
            // around it, which is what shows. Means, because single pixels
            // on shiny skin differ by more than a healed spot does; the ring
            // is outside the heal spot.
            let mean = |p: &[f32; 2], from: f32, to: f32| {
                let n = 24i32;
                let (mut sum, mut count) = (0, 0);
                for dy in -n..=n {
                    for dx in -n..=n {
                        let (ox, oy) = (dx as f32 / n as f32 * to, dy as f32 / n as f32 * to);
                        if !(from..=to).contains(&ox.hypot(oy)) {
                            continue;
                        }
                        let s = h
                            .state()
                            .view
                            .image_to_screen(canvas, pos2(p[0] + ox * r, p[1] + oy * r));
                        sum += luma(pixel_at(h, &px, pw, s));
                        count += 1;
                    }
                }
                sum / count
            };
            planted
                .iter()
                .map(|p| mean(p, 2.8, 3.6) - mean(p, 0.0, 1.0))
                .collect()
        };
        let clean_px = centres(&h);
        let path = dir.join("planted.jpg");
        std::fs::write(&path, jpeg(&img)?).map_err(|e| e.to_string())?;
        h.state_mut().add_paths(vec![path]);
        h.step();
        h.state_mut().select(2);
        wait(&mut h, "open the planted photo", 120.0, |a| ready(a, 2))?;
        let scene = analysed(&mut h, 2, 300.0)?.ok_or("no analysis of the planted photo")?;
        let masks = scene.masks();
        wait(&mut h, "render", 30.0, |a| ready(a, 2))?;
        let before = centres(&h);

        // A short stroke across each planted spot with the blemish brush.
        h.key_press(Key::K);
        h.state_mut().brush.size = 10.0 * r;
        h.step();
        let screen = |h: &H, p: [f32; 2]| h.state().view.image_to_screen(canvas, pos2(p[0], p[1]));
        let mut per_stroke = Vec::new();
        for p in &planted {
            let n0 = h.state().photos[2].edits.spots().len();
            let (a, b) = (
                screen(&h, [p[0] - 4.0 * r, p[1]]),
                screen(&h, [p[0] + 4.0 * r, p[1]]),
            );
            drag(&mut h, a, b, 6, |_| Ok(()))?;
            per_stroke.push(h.state().photos[2].edits.spots().len() - n0);
        }
        wait(&mut h, "render the healed blemishes", 60.0, |a| ready(a, 2))?;
        let spots = h.state().photos[2].edits.spots().to_vec();
        for (i, p) in planted.iter().enumerate() {
            let hit = spots.iter().any(|s| {
                (s.at[0] * long - p[0]).hypot(s.at[1] * long - p[1]) <= r + 0.3 * s.radius * long
            });
            check!(
                hit,
                "planted spot {i} not healed (strokes healed {per_stroke:?})"
            );
        }
        check!(
            per_stroke.iter().all(|n| *n <= 3),
            "a stroke over one spot healed {per_stroke:?}"
        );
        let parts = spots
            .iter()
            .filter(|s| on_parts(&masks, [w, hgt], s.at) > 0.1)
            .count();
        check!(parts == 0, "{parts} spots on eyes, brows, lips or mouth");
        // Darker than the skin around it: by `before` planted, by `after`
        // once healed (luma sums).
        let after = centres(&h);
        check!(
            before
                .iter()
                .zip(&after)
                .all(|(b, a)| *b > 20 && a.abs() * 3 < *b),
            "planted spots still show: {before:?} -> {after:?}, clean photo {clean_px:?} (planted r {r:.1} px; spots there [r, dx, dy, source dx, dy] {:?} px)",
            planted
                .iter()
                .map(|p| spots
                    .iter()
                    .filter(|s| (s.at[0] * long - p[0]).hypot(s.at[1] * long - p[1]) <= 3.0 * r)
                    .map(|s| [
                        (s.radius * long).round(),
                        (s.at[0] * long - p[0]).round(),
                        (s.at[1] * long - p[1]).round(),
                        (s.offset[0] * long).round(),
                        (s.offset[1] * long).round()
                    ])
                    .collect::<Vec<_>>())
                .collect::<Vec<_>>()
        );
        let (_, all) = preview_matches_export(&mut h, dir, &scene)?;
        check!(all < 0.5, "preview vs export {all:.2}/255");

        // Across an eye at full sensitivity: nothing healed on it.
        let eye = {
            use evita_core::AiMasks;
            let cs = 256.0 / long;
            let (cw, ch) = ((w as f32 * cs) as u32, (hgt as f32 * cs) as u32);
            let m = masks
                .raster(
                    evita_core::AiSource::Eyes,
                    evita_core::mask::Frame::whole(cw, ch),
                )
                .ok_or("no eyes on the portrait")?;
            let pts: Vec<(u32, u32)> = (0..ch)
                .flat_map(|y| (0..cw).map(move |x| (x, y)))
                .filter(|&(x, y)| m[(y * cw + x) as usize] > 0.5)
                .collect();
            check!(!pts.is_empty(), "no eye pixels");
            let mut xs: Vec<u32> = pts.iter().map(|p| p.0).collect();
            xs.sort_unstable();
            let mid = xs[xs.len() / 2];
            let one: Vec<_> = pts.iter().filter(|p| p.0 < mid).collect();
            let one = if one.is_empty() {
                pts.iter().collect()
            } else {
                one
            };
            let n = one.len() as f32;
            [
                (one.iter().map(|p| p.0 as f32 + 0.5).sum::<f32>() / n) / cs,
                (one.iter().map(|p| p.1 as f32 + 0.5).sum::<f32>() / n) / cs,
            ]
        };
        h.state_mut().heal.blemish.sensitivity = 1.0;
        let n0 = h.state().photos[2].edits.spots().len();
        let (a, b) = (
            screen(&h, [eye[0] - 6.0 * r, eye[1]]),
            screen(&h, [eye[0] + 6.0 * r, eye[1]]),
        );
        drag(&mut h, a, b, 6, |_| Ok(()))?;
        let eye_spots: Vec<_> = h.state().photos[2].edits.spots()[n0..].to_vec();
        let on_eye = eye_spots
            .iter()
            .filter(|s| on_parts(&masks, [w, hgt], s.at) > 0.1)
            .count();
        check!(
            on_eye == 0,
            "a stroke across an eye healed {on_eye} spots on parts"
        );
        // Undo takes back one stroke.
        let before_undo = h.state().photos[2].edits.spots().len();
        let (done, _) = history(h.state());
        check!(
            done.iter().filter(|d| *d == "Blemish brush").count() >= 4,
            "history {done:?}"
        );
        h.state_mut().undo();
        h.step();
        let undone = before_undo - h.state().photos[2].edits.spots().len();
        check!(
            undone == eye_spots.len() || (eye_spots.is_empty() && undone == per_stroke[3]),
            "undo took back {undone} spots"
        );
        let mut report = format!(
            "public portrait: a whole-face stroke finds {} on the clean photo in {detect_ms:.0} ms ({} moles); 4/4 planted healed by a stroke each ({per_stroke:?} spots per stroke; darker than the skin around by {before:?} -> {after:?} luma, clean photo {clean_px:?}), 0 on parts, across an eye at full sensitivity {} spots and 0 on it, preview vs export {all:.2}/255, undo ok",
            clean.len(),
            clean.iter().filter(|c| c.mole).count(),
            eye_spots.len()
        );

        // Aggregates over the user's photos (local only; no names).
        if let Some(folder) = std::env::var_os("EVITA_GATE_UI_PHOTOS") {
            let mut h = harness();
            open(&mut h, vec![PathBuf::from(folder)])?;
            let total = h.state().photos.len();
            let (mut counts, mut ms, mut on, mut faces) = (Vec::new(), Vec::new(), 0usize, 0usize);
            let (mut low, mut high) = (Vec::new(), Vec::new());
            for i in 0..total.min(20) {
                h.state_mut().select(i);
                if wait(&mut h, "open", 120.0, |a| ready(a, i)).is_err() {
                    continue;
                }
                let Some(scene) = analysed(&mut h, i, 300.0)? else {
                    continue;
                };
                let masks = scene.masks();
                if !evita_core::AiMasks::has(&masks, evita_core::AiSource::Skin) {
                    continue;
                }
                faces += 1;
                let full = h
                    .state()
                    .current
                    .as_ref()
                    .ok_or("open")?
                    .loaded
                    .full
                    .clone();
                let t = Instant::now();
                let c = brush_whole_face(&full, &masks, SENSITIVITY);
                ms.push(t.elapsed().as_secs_f64() * 1e3);
                let chosen: Vec<_> = c.iter().filter(|c| !c.mole).collect();
                let size = [full.width(), full.height()];
                on += chosen
                    .iter()
                    .filter(|s| on_parts(&masks, size, s.at) > 0.1)
                    .count();
                counts.push(chosen.len() as f64);
                for (s, v) in [(0.0, &mut low), (1.0, &mut high)] {
                    v.push(
                        brush_whole_face(&full, &masks, s)
                            .iter()
                            .filter(|c| !c.mole)
                            .count() as f64,
                    );
                }
            }
            check!(
                on == 0,
                "your photos: {on} whole-face blemish spots on eyes, brows, lips or mouth"
            );
            if !counts.is_empty() {
                report += &format!(
                    "; your photos: {faces} with a face of {} tried; a whole-face stroke heals median {:.0} p95 {:.0} at the default sensitivity ({:.0} at 0, {:.0} at 1), 0 on parts, median {:.0} ms",
                    total.min(20),
                    median(&mut counts),
                    p95(&mut counts),
                    median(&mut low),
                    median(&mut high),
                    median(&mut ms)
                );
            }
        }
        Ok(report)
    });
}

/// The wrinkle brush (#11, part of #163): two dark lines are planted on a
/// face. Painting one softens it and leaves the other, the skin and pixels
/// outside the stroke alone; strength, erasing, undo, the export and the
/// project file follow. On the public portrait, a stroke over the whole face
/// leaves eyes, brows, lips and hair as they are.
#[test]
fn gate_ui_wrinkles() {
    run("wrinkles", |dir| {
        use crate::edits::{Target, WRINKLES};
        let (w, hgt) = (1600u32, 1067u32);
        let mut img = synthetic(w, hgt, 11);
        let (cx, cy) = (w as f32 * 0.5, hgt as f32 * 0.45);
        // Two lines 8 px wide, 140 px long.
        let rows = [cy - 60.0, cy + 60.0];
        for ry in rows {
            for y in (ry - 6.0) as u32..=(ry + 6.0) as u32 {
                let d = (y as f32 + 0.5 - ry).abs();
                let k = 1.0 - 0.35 * (4.5 - d).clamp(0.0, 1.0);
                for x in (cx - 70.0) as u32..(cx + 70.0) as u32 {
                    let mut p = img.get(x, y);
                    for c in &mut p[..3] {
                        *c *= k;
                    }
                    img.set(x, y, p);
                }
            }
        }
        let path = dir.join("lines.jpg");
        write_jpeg(&path, &img, false);
        let mut h = harness();
        open(&mut h, vec![path])?;
        h.state_mut().show_mask = false;
        h.state_mut().needs_render = true;
        wait(&mut h, "render", 30.0, |a| ready(a, 0))?;
        let canvas = h.state().probe.canvas.ok_or("no canvas")?;
        let screen = |h: &H, x: f32, y: f32| h.state().view.image_to_screen(canvas, pos2(x, y));
        // How much darker each line is than the skin 25 px above and below.
        let contrast = |h: &H| -> [i32; 2] {
            let (px, pw) = after_pixels(h);
            let mean = |y: f32| {
                let xs = (-50..=50).step_by(2);
                let n = xs.clone().count() as i32;
                xs.map(|dx| luma(pixel_at(h, &px, pw, screen(h, cx + dx as f32, y))))
                    .sum::<i32>()
                    / n
            };
            rows.map(|y| (mean(y - 25.0) + mean(y + 25.0)) / 2 - mean(y))
        };
        let (original, pw) = after_pixels(&h);
        let before = contrast(&h);
        check!(
            before.iter().all(|d| *d > 40),
            "lines don't show: {before:?}"
        );

        h.key_press(Key::W);
        h.state_mut().brush.size = 40.0;
        h.step();
        let (a, b) = (
            screen(&h, cx - 80.0, rows[0]),
            screen(&h, cx + 80.0, rows[0]),
        );
        drag(&mut h, a, b, 20, |_| Ok(()))?;
        wait(&mut h, "render the stroke", 30.0, |a| ready(a, 0))?;
        let default = contrast(&h);
        check!(
            default[0] < before[0] * 6 / 10 && (default[1] - before[1]).abs() <= 1,
            "the painted line should soften, the other stay: {before:?} -> {default:?}"
        );
        // Outside the stroke (radius 20 px, plus one proxy pixel) nothing moved.
        let (now, _) = after_pixels(&h);
        let scale = pw as f32 / w as f32;
        let moved = original
            .as_chunks::<4>()
            .0
            .iter()
            .zip(now.as_chunks::<4>().0)
            .enumerate()
            .filter(|(i, (a, b))| {
                let y = ((i / pw as usize) as f32 + 0.5) / scale;
                (y - rows[0]).abs() > 22.0 + 1.0 / scale && a != b
            })
            .count();
        check!(moved == 0, "{moved} pixels changed outside the stroke");

        let layer = match h.state().photos[0].edits.selected() {
            Target::Layer(l) => l,
            t => return Err(format!("no wrinkle mask selected: {t:?}")),
        };
        // Strength through the panel's slider: to the right end, then exactly 0.
        let strength = slider_rect(&h, "Strength");
        let width = slider_rect(&h, "Line width");
        let button = h.get(by().label("Wrinkle brush (W)")).rect();
        check!(
            strength.top() > button.bottom()
                && width.top() > strength.top()
                && width.bottom() < button.bottom() + 150.0,
            "the settings aren't right below the brush: button {button:?}, {strength:?}, {width:?}"
        );
        let at = |f: f32| pos2(strength.left() + strength.width() * f, strength.center().y);
        drag(&mut h, at(0.5), at(1.0) + vec2(300.0, 0.0), 4, |_| Ok(()))?;
        wait(&mut h, "render at full strength", 30.0, |a| ready(a, 0))?;
        let v = h.state().photos[0]
            .edits
            .param(Target::Layer(layer), WRINKLES, "amount");
        let full = contrast(&h);
        check!(v == 1.0, "strength slider went to {v}");
        check!(
            full[0] < default[0] && full[0] * 4 < before[0] && full[0] > -10,
            "full strength: {before:?} -> {full:?}"
        );
        let (_, all) = preview_matches_export(&mut h, dir, &evita_vision::Scene::default())?;
        check!(all < 0.5, "preview vs export {all:.2}/255");
        h.state_mut().show_mask = false;
        h.state_mut().photos[0]
            .edits
            .set_param(Target::Layer(layer), WRINKLES, "amount", 0.0);
        h.state_mut().needs_render = true;
        wait(&mut h, "render at strength 0", 30.0, |a| ready(a, 0))?;
        check!(after_pixels(&h).0 == original, "strength 0 changed pixels");
        h.state_mut().photos[0]
            .edits
            .set_param(Target::Layer(layer), WRINKLES, "amount", 1.0);

        // The eraser takes the paint off again; undo brings it back.
        h.key_press(Key::E);
        h.state_mut().brush.size = 80.0;
        h.state_mut().brush.hardness = 1.0;
        h.step();
        let (a, b) = (
            screen(&h, cx - 110.0, rows[0]),
            screen(&h, cx + 110.0, rows[0]),
        );
        drag(&mut h, a, b, 20, |_| Ok(()))?;
        wait(&mut h, "render the erased stroke", 30.0, |a| ready(a, 0))?;
        let erased = contrast(&h);
        check!(
            (erased[0] - before[0]).abs() <= 1,
            "erasing left {erased:?}, before painting {before:?}"
        );
        h.state_mut().undo();
        h.step();
        wait(&mut h, "render after undo", 30.0, |a| ready(a, 0))?;
        check!(
            contrast(&h) == full,
            "undo gave {:?}, not {full:?}",
            contrast(&h)
        );
        let (done, _) = history(h.state());
        check!(done == ["Wrinkle brush", "Strength"], "history {done:?}");

        let stack = h.state().photos[0].edits.committed().clone();
        let p = evita_core::Project {
            images: vec![evita_core::ProjectImage::new("lines.jpg", stack.clone())],
            ..Default::default()
        };
        let back =
            evita_core::Project::from_json(p.to_json().as_bytes()).map_err(|e| e.to_string())?;
        check!(
            back.images[0].edits() == stack,
            "the project file changed it"
        );
        let mut report = format!(
            "planted line {} -> {} luma at the default strength, {} at full; the other line {} -> {}; 0 px changed outside the stroke or at strength 0; preview vs export {all:.2}/255; erase, undo, project ok",
            before[0], default[0], full[0], before[1], full[1]
        );

        // The public portrait: one dab over the whole face.
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/cache/face-portrait-unsplash.jpg");
        if !fixture.is_file() {
            return Ok(report + "; no public portrait (cargo xtask fetch-fixtures)");
        }
        let mut h = harness();
        open(&mut h, vec![fixture])?;
        let Some(scene) = analysed(&mut h, 0, 300.0)? else {
            return Ok(report + "; portrait not checked: no analysis");
        };
        let masks = scene.masks();
        let dims = h.state().photos[0].dims.ok_or("no size")?;
        let long = dims[0].max(dims[1]) as f32;
        let (centre, radius) = whole_face(&masks, dims).ok_or("no face on the portrait")?;
        h.state_mut().show_mask = false;
        h.state_mut().needs_render = true;
        wait(&mut h, "render", 60.0, |a| ready(a, 0))?;
        let (clean, pw) = after_pixels(&h);
        {
            let a = h.state_mut();
            let e = &mut a.photos[0].edits;
            let id = e.wrinkle_layer(radius * long / 5.0);
            e.set_param(Target::Layer(id), WRINKLES, "amount", 1.0);
            e.add_stroke(
                id,
                evita_core::Stroke {
                    erase: false,
                    radius,
                    hardness: 1.0,
                    opacity: 1.0,
                    points: vec![centre],
                },
            );
            e.commit("Wrinkle brush");
            a.needs_render = true;
        }
        wait(&mut h, "render the painted face", 60.0, |a| ready(a, 0))?;
        let (painted, _) = after_pixels(&h);
        let ph = painted.len() as u32 / 4 / pw;
        let frame = evita_core::mask::Frame::whole(pw, ph);
        let parts: Vec<Vec<f32>> = evita_core::AiSource::FACE_PARTS
            .iter()
            .filter_map(|a| evita_core::AiMasks::raster(&masks, *a, frame))
            .collect();
        check!(parts.len() == 5, "only {} face parts", parts.len());
        let (mut on_parts, mut part_px, mut skin_changed) = (0, 0, 0);
        // The painted skin's mean colour, before and after.
        let mut tone = [[0f64; 3]; 2];
        for (i, (a, b)) in clean
            .as_chunks::<4>()
            .0
            .iter()
            .zip(painted.as_chunks::<4>().0)
            .enumerate()
        {
            let d = (0..3).map(|c| i32::from(b[c]) - i32::from(a[c]));
            let part = parts.iter().map(|p| p[i]).sum::<f32>() > 0.9999;
            part_px += usize::from(part);
            on_parts += usize::from(part && d.clone().any(|d| d.abs() > 1));
            if !part && d.clone().any(|d| d.abs() > 2) {
                skin_changed += 1;
                for c in 0..3 {
                    tone[0][c] += f64::from(a[c]);
                    tone[1][c] += f64::from(b[c]);
                }
            }
        }
        check!(
            part_px > 100,
            "only {part_px} pixels of eyes, brows, lips, hair"
        );
        check!(
            on_parts == 0,
            "{on_parts} pixels of eyes, brows, lips or hair changed"
        );
        check!(skin_changed > 50, "nothing softened on the portrait");
        // The skin keeps its own colour: no grey, no paler face.
        let shift: Vec<f64> = (0..3)
            .map(|c| (tone[1][c] - tone[0][c]) / skin_changed as f64)
            .collect();
        check!(
            shift.iter().all(|d| d.abs() < 6.0),
            "the skin's mean colour moved by {shift:.1?}"
        );
        // What a move of the Strength slider costs (the mask is cached).
        let mut ms = Vec::new();
        for i in 0..8 {
            let a = h.state_mut();
            let t = a.photos[0].edits.selected();
            let v = 0.3 + 0.1 * i as f32;
            a.photos[0].edits.set_param(t, WRINKLES, "amount", v);
            a.needs_render = true;
            h.step();
            wait(&mut h, "render a slider move", 30.0, |a| ready(a, 0))?;
            let last = h.state().current.as_ref().and_then(|c| c.preview.last_ms);
            ms.push(f64::from(last.ok_or("no preview time")?));
        }
        let (_, all) = preview_matches_export(&mut h, dir, &scene)?;
        check!(all < 1.0, "portrait: preview vs export {all:.2}/255");
        report += &format!(
            "; public portrait, whole face painted: {skin_changed} skin px evened out, their mean colour moved by {shift:.1?}/255, 0 of {part_px} px on eyes, brows, lips and hair, a slider move renders in median {:.0} ms, preview vs export {all:.2}/255",
            median(&mut ms)
        );
        Ok(report)
    });
}
