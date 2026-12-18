//! Time the whole scene analysis over the public fixtures (#106):
//! `cargo run --release -p evita-vision --example scene [-- <n photos>]`,
//! on the backend `EVITA_BACKEND` names. Prints aggregates only.

use evita_ml::{Manifest, ModelStore};
use evita_vision::{CancelToken, ImageId, Photo, Runner, Stage, analyze_scenes};
use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(usize::MAX);
    let manifest = Manifest::load(&root.join("models/manifest.toml")).unwrap();
    let store = ModelStore::new(manifest, root.join("models/cache"));
    let runner = Runner::from_env().unwrap();
    let mut files: Vec<_> = std::fs::read_dir(root.join("tests/fixtures/cache"))
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "jpg"))
        .collect();
    files.sort();
    files.truncate(n);
    let t = std::time::Instant::now();
    let imgs: Vec<_> = files
        .iter()
        .map(|f| {
            let bytes = std::fs::read(f).unwrap();
            let img = evita_io::decode_bytes(&bytes, &evita_io::DecodeLimits::default())
                .unwrap()
                .image;
            (ImageId::of_bytes(&bytes), img)
        })
        .collect();
    let mp: f64 = imgs
        .iter()
        .map(|(_, i)| f64::from(i.width() * i.height()) / 1e6)
        .sum::<f64>()
        / imgs.len() as f64;
    eprintln!(
        "decoded {} photos (mean {mp:.1} MP) in {:.1} s",
        imgs.len(),
        t.elapsed().as_secs_f64()
    );
    let photos: Vec<Photo<'_>> = imgs.iter().map(|(id, image)| Photo { id, image }).collect();
    let t = std::time::Instant::now();
    let r = analyze_scenes(
        &runner,
        &store,
        None,
        &photos,
        &CancelToken::default(),
        |_| {},
    );
    let wall = t.elapsed().as_secs_f64();
    for l in &r.loads {
        eprintln!(
            "{:>9}: load {:.2} s on {:?}",
            l.stage.name(),
            l.seconds,
            l.backends
        );
    }
    for st in Stage::ALL {
        let mut v: Vec<f64> = r
            .scenes
            .iter()
            .flat_map(|s| s.runs.iter().filter(|x| x.stage == st).map(|x| x.seconds))
            .collect();
        v.sort_by(f64::total_cmp);
        if v.is_empty() {
            continue;
        }
        eprintln!(
            "{:>9}: median {:.0} ms, max {:.0} ms",
            st.name(),
            v[v.len() / 2] * 1e3,
            v[v.len() - 1] * 1e3
        );
    }
    let mut per: Vec<f64> = r.scenes.iter().map(|s| s.seconds()).collect();
    per.sort_by(f64::total_cmp);
    let failures: usize = r.scenes.iter().map(|s| s.failures.len()).sum();
    eprintln!(
        "per photo: median {:.2} s, max {:.2} s; loads {:.1} s; wall {:.1} s; failures {failures}",
        per[per.len() / 2],
        per[per.len() - 1],
        r.load_seconds(),
        wall
    );
}
