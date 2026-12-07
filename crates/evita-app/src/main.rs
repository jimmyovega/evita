//! Evita desktop editor (egui + wgpu). The UI shell lands in M2.
#![forbid(unsafe_code)]

// Link every pipeline crate now so the app's dependency graph is exercised in CI.
use evita_effects as _;
use evita_gpu as _;
use evita_io as _;
use evita_vision as _;

fn main() {
    let graph = evita_core::EditGraph::default();
    println!(
        "evita-app {} — editor UI arrives in milestone M2 ({} edits loaded)",
        env!("CARGO_PKG_VERSION"),
        graph.ops().len()
    );
}
