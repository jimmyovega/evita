//! With the `webgpu` feature, `evita` links `libwebgpu_dawn.so`, which ort's
//! `copy-dylibs` places next to the binary in `target/<profile>/`. Linux does
//! not search the executable's folder by default, so give the binary a
//! `$ORIGIN` RUNPATH. Without it, running `target/release/evita` directly (as
//! `cargo xtask gate-smoke` does) fails with "libwebgpu_dawn.so: cannot open
//! shared object file" (M3 Omarchy gate).
fn main() {
    let linux = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux");
    let webgpu = std::env::var_os("CARGO_FEATURE_WEBGPU").is_some();
    if linux && webgpu {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
    }
}
