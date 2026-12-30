//! Cargo's target runner under scripts/ci/forge.sh: starts a test program
//! with the environment plain cargo would have given it.
//!
//!   clean-env PROGRAM [ARGS]
//!
//! Forge runs cargo with itself as RUSTC_WRAPPER, its own RUSTC and RUSTDOC
//! and a set of __FORGE_* variables, and puts the toolchain's bin directory
//! first in PATH; scripts/ci/forge.sh adds FORGE_HOME, FORGE_STORE and
//! FORGE_SCHEDULER. The tests start cargo, rustc and forge themselves: left
//! in, those variables would have them use the release CI builds with and
//! its store instead of this checkout.
//!
//! A program and not a shell script: macOS takes the DYLD_* variables away
//! from /bin/sh, and the tests of rustc_codegen_forge find librustc_driver
//! through the DYLD_FALLBACK_LIBRARY_PATH cargo sets.

use std::env;
use std::process::{Command, exit};

fn main() {
    let mut args = env::args_os().skip(1);
    let Some(program) = args.next() else {
        eprintln!("usage: clean-env PROGRAM [ARGS]");
        exit(2);
    };
    let mut cmd = Command::new(&program);
    cmd.args(args);
    for (name, _) in env::vars_os() {
        let text = name.to_string_lossy();
        let forge = text.starts_with("__FORGE_") || text.starts_with("CI_FORGE_");
        if forge || matches!(&*text, "FORGE_HOME" | "FORGE_STORE" | "FORGE_SCHEDULER" | "RUSTC" | "RUSTDOC" | "RUSTC_WRAPPER") {
            cmd.env_remove(&name);
        }
    }
    // Nextest exports the parent build script's OUT_DIR. Nested Cargo
    // projects must only see their own build outputs in Forge's inputs.
    if env::var_os("NEXTEST").is_some() {
        cmd.env_remove("OUT_DIR");
    }
    // Runtime selection must not affect the release's compilation keys.
    for name in [
        "BLOOD_BIN", "TOOLCHAIN", "BACKEND", "STABLE_TOOLCHAIN",
        "STABLE_BACKEND", "TEST_TRIPLE", "TEST_CC", "TEST_CXX",
    ] {
        if let Some(value) = env::var_os(format!("CI_FORGE_{name}")) {
            cmd.env(format!("FORGE_{name}"), value);
        }
    }
    // This runner itself, and the PATH scripts/ci/forge.sh was started with.
    if let Some(runner) = env::var_os("CI_FORGE_RUNNER_VAR") {
        cmd.env_remove(runner);
    }
    if let Some(path) = env::var_os("CI_FORGE_PATH") {
        cmd.env("PATH", path);
    }
    if let Some(cargo) = env::var_os("CARGO")
        && std::path::Path::new(&cargo).file_stem() == Some("nextest-cargo".as_ref())
    {
        cmd.env_remove("CARGO");
    }
    let error = run(&mut cmd);
    eprintln!("clean-env: cannot run {}: {error}", program.to_string_lossy());
    exit(127);
}

#[cfg(unix)]
fn run(cmd: &mut Command) -> std::io::Error {
    use std::os::unix::process::CommandExt;
    cmd.exec()
}

#[cfg(not(unix))]
fn run(cmd: &mut Command) -> std::io::Error {
    match cmd.status() {
        Ok(status) => exit(status.code().unwrap_or(1)),
        Err(error) => error,
    }
}
