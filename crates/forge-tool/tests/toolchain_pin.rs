//! The end-to-end scripts load `rustc_codegen_forge`, which links against the
//! rustc of the nightly that rust-toolchain.toml pins. A script that runs
//! `rustc +nightly` (or `cargo +nightly`) takes whatever rustup's `nightly`
//! is today, and fails to load the plugin as soon as it moves past the pin
//! (`Library not loaded: librustc_driver-<hash>.dylib`), before Forge
//! compiles anything. Every script reads the pin instead.

use std::fs;
use std::path::Path;

#[test]
fn e2e_scripts_use_the_pinned_toolchain() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests");
    let mut offenders = Vec::new();
    let mut scripts = 0;
    for entry in fs::read_dir(&tests).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "sh") {
            continue;
        }
        scripts += 1;
        let text = fs::read_to_string(&path).unwrap();
        for (n, line) in text.lines().enumerate() {
            let code = line.split('#').next().unwrap_or("");
            if code.contains("+nightly") || code.contains("TOOLCHAIN=${TOOLCHAIN:-nightly}") {
                offenders.push(format!("{}:{}: {}", path.display(), n + 1, line.trim()));
            }
        }
    }
    assert!(
        scripts > 10,
        "no end-to-end scripts under {}",
        tests.display()
    );
    assert!(
        offenders.is_empty(),
        "scripts that use rustup's floating `nightly` instead of rust-toolchain.toml's pin:\n{}",
        offenders.join("\n")
    );
}
