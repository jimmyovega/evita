//! Project/preset parser robustness on stable Rust (#34). Replays the fuzz seeds
//! and every minimised crash in fuzz/regressions/project/, plus deterministic
//! truncations and byte mutations of the seeds. Any panic fails the test; the
//! real fuzzing campaign is `cargo +nightly fuzz run project` (fuzz/README.md).

use evita_core::{Preset, Project, project::confine};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn fuzz_dir(sub: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fuzz")
        .join(sub)
}

fn files(sub: &str) -> Vec<Vec<u8>> {
    let d = fuzz_dir(sub);
    fs::read_dir(&d)
        .unwrap_or_else(|e| panic!("{}: {e}", d.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().is_some_and(|f| f != ".gitkeep"))
        .map(|p| fs::read(p).unwrap())
        .collect()
}

fn exercise(data: &[u8]) {
    if let Ok(p) = Project::from_json(data) {
        assert_eq!(Project::from_json(p.to_json().as_bytes()).unwrap(), p);
        for img in &p.images {
            let _ = confine(&img.source, Path::new("proj"), &[]);
        }
    }
    if let Ok(p) = Preset::from_json(data) {
        assert_eq!(Preset::from_json(p.to_json().as_bytes()).unwrap(), p);
    }
}

#[test]
fn seeds_and_regressions_do_not_panic() {
    let seed = |n: &str| fs::read(fuzz_dir("seeds/project").join(n)).unwrap();
    assert!(Project::from_json(&seed("project-basic")).is_ok());
    assert!(Preset::from_json(&seed("preset-basic")).is_ok());
    let layered = Project::from_json(&seed("project-layers")).unwrap();
    assert_eq!(layered.images[0].layers.len(), 2);
    assert!(
        Project::from_json(&seed("project-newer"))
            .unwrap_err()
            .to_string()
            .contains("Update Evita")
    );
    for s in files("seeds/project")
        .iter()
        .chain(&files("regressions/project"))
    {
        exercise(s);
    }
}

#[test]
fn mutated_seeds_do_not_panic() {
    let mut rng = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    const INTERESTING: &[u8] = b"{}[]\":,\\0-9eE.+ \n\x00\xff";
    for seed in files("seeds/project") {
        for cut in 0..seed.len() {
            exercise(&seed[..cut]);
        }
        for _ in 0..2_000 {
            let mut m = seed.clone();
            for _ in 0..1 + next() % 4 {
                if m.is_empty() {
                    break;
                }
                let i = (next() as usize) % m.len();
                match next() % 3 {
                    0 => m[i] = INTERESTING[(next() as usize) % INTERESTING.len()],
                    1 => {
                        m.remove(i);
                    }
                    _ => m.insert(i, (next() & 0xff) as u8),
                }
            }
            exercise(&m);
        }
    }
}
