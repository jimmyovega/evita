//! Prints a ready model's input/output tensor specs and times a few runs on
//! zero inputs, on the backend from `EVITA_BACKEND` (default cpu). A dynamic
//! batch (first) dimension is 1; other dynamic dimensions are 1, or `--dim N`
//! when given.
//!
//! Usage: cargo run --release -p evita-ml --example model_io -- <model-name> [--dim N] [--runs N]
use evita_ml::{BackendKind, Manifest, ModelStore, Tensor};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let name = args
        .next()
        .ok_or("usage: model_io <model-name> [--dim N] [--runs N]")?;
    let (mut dim, mut runs) = (1usize, 10usize);
    while let Some(a) = args.next() {
        let v: usize = args.next().ok_or("missing value")?.parse()?;
        match a.as_str() {
            "--dim" => dim = v,
            "--runs" => runs = v,
            _ => return Err(format!("unknown argument {a}").into()),
        }
    }
    let manifest = Manifest::load(std::path::Path::new("models/manifest.toml"))?;
    let store = ModelStore::new(manifest, "models/cache");
    let model = store.load(&name)?;
    let kind = BackendKind::from_env()?;
    let t = Instant::now();
    let mut session = kind.create()?.load(&model)?;
    println!(
        "backend {} (load {:.0} ms)",
        kind.name(),
        t.elapsed().as_secs_f64() * 1e3
    );
    for s in session.inputs() {
        println!("input  {} {:?}", s.name, s.shape);
    }
    for s in session.outputs() {
        println!("output {} {:?}", s.name, s.shape);
    }
    let inputs = session
        .inputs()
        .iter()
        .map(|s| {
            let shape: Vec<usize> = s
                .shape
                .iter()
                .enumerate()
                .map(|(i, d)| d.unwrap_or(if i == 0 { 1 } else { dim }))
                .collect();
            Tensor::new(shape.clone(), vec![0.0; shape.iter().product()])
        })
        .collect::<Result<Vec<_>, _>>()?;
    session.run(&inputs)?; // warm-up
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        session.run(&inputs)?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "run: median {:.2} ms, min {:.2} ms, max {:.2} ms over {runs}",
        times[runs / 2],
        times[0],
        times[runs - 1]
    );
    Ok(())
}
