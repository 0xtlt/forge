//! Explicit `FORGE_BUILD_STD=1` fails before Cargo runs when the build cannot
//! compile std with Forge, rather than silently linking the toolchain's std.
#![cfg(unix)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

#[cfg(not(target_os = "linux"))]
const PLUGIN: &str = "librustc_codegen_forge.dylib";
#[cfg(target_os = "linux")]
const PLUGIN: &str = "librustc_codegen_forge.so";

/// The host `forge` accepts (`HOST_TARGET` in `wrapper.rs`), whatever runs
/// the tests: the toolchains are stand-ins.
#[cfg(not(any(
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
    all(target_os = "macos", target_arch = "x86_64"),
)))]
const HOST: &str = "aarch64-apple-darwin";
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
const HOST: &str = "x86_64-apple-darwin";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
const HOST: &str = "aarch64-unknown-linux-gnu";
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
const HOST: &str = "x86_64-unknown-linux-gnu";

struct Sandbox {
    dir: PathBuf,
    cargo_log: PathBuf,
}

impl Sandbox {
    fn new(name: &str, release: &str, rust_src: bool) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-build-std-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ws = dir.join("ws");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(ws.join("Cargo.toml"), "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(ws.join("src/main.rs"), "fn main() {}\n").unwrap();
        let cargo_log = dir.join("cargo.log");
        let tc = dir.join("toolchain");
        let version = format!(
            "rustc {release} (fake)\ncommit-hash: 00112233445566778899aabbccddeeff00112233\nhost: {HOST}\nrelease: {release}\n"
        );
        script(
            &tc.join("bin/rustc"),
            &format!("if [ \"$1\" = -vV ]; then cat <<'EOF'\n{version}EOF\n  exit 0\nfi\nexit 1"),
        );
        script(
            &tc.join("bin/cargo"),
            &format!(
                "if [ \"$1\" = -vV ]; then printf 'cargo {release} (fake)\\n'; exit 0; fi\n\
                 case \" $* \" in\n  *' config get '*) echo 'error: config value `build.target` is not set' >&2; exit 1 ;;\nesac\n\
                 echo \"cargo $*\" >> '{log}'\nexit 0",
                log = cargo_log.display()
            ),
        );
        if rust_src {
            let std = tc.join("lib/rustlib/src/rust/library/std");
            fs::create_dir_all(&std).unwrap();
            fs::write(std.join("Cargo.toml"), "").unwrap();
        }
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "fake plugin").unwrap();
        fs::write(plugin.with_extension("rustc-version"), &version).unwrap();
        Sandbox { dir, cargo_log }
    }

    fn forge(&self, args: &[&str], env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(FORGE);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if ["FORGE_", "__FORGE_", "CARGO", "RUSTUP", "RUSTC", "RUSTFLAGS", "RUSTDOCFLAGS"].iter().any(|p| text.starts_with(p)) {
                cmd.env_remove(&name);
            }
        }
        cmd.args(args)
            .current_dir(self.dir.join("ws"))
            .env("FORGE_HOME", self.dir.join("home"))
            .env("CARGO_HOME", self.dir.join("cargo-home"))
            .env("FORGE_BACKEND", self.dir.join(PLUGIN))
            .env("FORGE_CARGO", self.dir.join("toolchain/bin/cargo"))
            .env("FORGE_RUSTC", self.dir.join("toolchain/bin/rustc"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .env("__FORGE_ROSETTA", "0")
            .envs(env.iter().copied());
        cmd.output().unwrap()
    }

    fn cargo_was_run(&self) -> bool {
        self.cargo_log.exists()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn script(path: &Path, text: &str) {
    common::write_executable(path, &format!("#!/bin/sh\n{text}\n"));
}

fn assert_refused(out: &Output, why: &str) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(101), "{stderr}");
    assert_eq!(stderr.trim_end(), format!("forge: error: FORGE_BUILD_STD: {why}"));
    assert!(out.stdout.is_empty(), "{}", String::from_utf8_lossy(&out.stdout));
}

#[test]
fn explicit_build_std_fails_on_stable_before_cargo() {
    let sandbox = Sandbox::new("stable", "1.100.1", true);
    let out = sandbox.forge(&["build", "--release"], &[("FORGE_BUILD_STD", "1")]);
    assert_refused(&out, "requires a nightly toolchain");
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}

#[test]
fn explicit_build_std_fails_without_rust_src_before_cargo() {
    let sandbox = Sandbox::new("no-rust-src", "1.102.0-nightly", false);
    let out = sandbox.forge(&["build", "--release"], &[("FORGE_BUILD_STD", "1")]);
    assert_refused(&out, "the toolchain has no `rust-src` component (`rustup component add rust-src`)");
    // Already passing `-Zbuild-std` still needs the component.
    let out = sandbox.forge(&["build", "--release", "-Zbuild-std=std"], &[("FORGE_BUILD_STD", "1")]);
    assert_refused(&out, "the toolchain has no `rust-src` component (`rustup component add rust-src`)");
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}

#[test]
fn explicit_build_std_fails_for_test_before_cargo() {
    let sandbox = Sandbox::new("test", "1.102.0-nightly", true);
    let out = sandbox.forge(&["test", "--no-run"], &[("FORGE_BUILD_STD", "1")]);
    assert_refused(&out, "only for `build` and `run`");
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}

#[test]
fn explicit_build_std_fails_with_llvm_before_cargo() {
    let sandbox = Sandbox::new("llvm", "1.102.0-nightly", true);
    let out = sandbox.forge(&["build", "--release", "--llvm"], &[("FORGE_BUILD_STD", "1")]);
    assert_refused(&out, "cannot be used with `--llvm`");
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}

#[test]
fn a_forge_allocator_still_requires_the_forge_backend() {
    let sandbox = Sandbox::new("allocator", "1.102.0-nightly", true);
    let out = sandbox.forge(&["build", "--llvm", "--allocator=forge"], &[("FORGE_BUILD_STD", "1")]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(101), "{err}");
    assert!(err.contains("--allocator=forge requires the Forge backend"), "{err}");
    assert!(!sandbox.cargo_was_run());
}

#[test]
fn explicit_build_std_fails_when_rustc_bootstrap_disabled_before_cargo() {
    let sandbox = Sandbox::new("bootstrap-off", "1.102.0-nightly", true);
    let out = sandbox.forge(&["build", "--release"], &[("FORGE_BUILD_STD", "1"), ("RUSTC_BOOTSTRAP", "-1")]);
    assert_refused(&out, "cannot fall back to LLVM (RUSTC_BOOTSTRAP=-1 disables -Zcodegen-backend)");
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}

#[test]
fn explicit_build_std_fails_when_plugin_is_missing_before_cargo() {
    let sandbox = Sandbox::new("missing-plugin", "1.102.0-nightly", true);
    let missing = sandbox.dir.join("missing.dll");
    let out = sandbox.forge(
        &["build", "--release"],
        &[("FORGE_BUILD_STD", "1"), ("FORGE_BACKEND", missing.to_str().unwrap())],
    );
    assert_refused(&out, "cannot fall back to LLVM (the Forge plugin is missing)");
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}

#[test]
fn explicit_build_std_fails_for_package_and_publish_before_cargo() {
    let sandbox = Sandbox::new("package", "1.102.0-nightly", true);
    let out = sandbox.forge(&["package", "--allow-dirty"], &[("FORGE_BUILD_STD", "1")]);
    assert_refused(&out, "only for `build` and `run`");
    let out = sandbox.forge(&["publish", "--dry-run", "--allow-dirty"], &[("FORGE_BUILD_STD", "1")]);
    assert_refused(&out, "only for `build` and `run`");
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}

#[test]
fn explicit_build_std_fails_for_size_on_stable_before_cargo() {
    let sandbox = Sandbox::new("size-stable", "1.100.1", true);
    let out = sandbox.forge(&["size", "--release"], &[("FORGE_BUILD_STD", "1")]);
    assert_refused(&out, "requires a nightly toolchain");
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}

#[test]
fn explicit_build_std_reaches_size_build_cargo_args() {
    let sandbox = Sandbox::new("size-nightly", "1.102.0-nightly", true);
    let out = sandbox.forge(&["size", "--release"], &[("FORGE_BUILD_STD", "1")]);
    let log = fs::read_to_string(&sandbox.cargo_log).unwrap();
    assert!(log.contains("build") && log.contains("-Zbuild-std=std,panic_unwind,panic_abort"), "{log}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("the build made no executable"), "{out:?}");
}

#[test]
fn explicit_build_std_only_applies_to_installs_built_by_forge() {
    let sandbox = Sandbox::new("install", "1.102.0-nightly", true);
    let env = [("FORGE_BUILD_STD", "1")];
    let out = sandbox.forge(&["install", "--path", ".", "--locked"], &env);
    assert_refused(&out, "only for `build` and `run`");
    assert!(!sandbox.cargo_was_run());

    let out = sandbox.forge(&["install", "--path", "."], &env);
    let log = fs::read_to_string(&sandbox.cargo_log).unwrap();
    assert!(log.contains("build") && log.contains("-Zbuild-std=std,panic_unwind,panic_abort"), "{log}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("no binaries are available for install"), "{out:?}");
}

#[test]
fn explicit_build_std_is_ignored_by_check() {
    let sandbox = Sandbox::new("check", "1.100.1", true);
    let out = sandbox.forge(&["check"], &[("FORGE_BUILD_STD", "1")]);
    assert!(out.status.success(), "{:?}", String::from_utf8_lossy(&out.stderr));
    let log = fs::read_to_string(&sandbox.cargo_log).unwrap();
    assert!(log.contains("check") && !log.contains("-Zbuild-std"), "{log}");
}

#[test]
fn explicit_build_std_is_ignored_by_other_frontend_checks() {
    let sandbox = Sandbox::new("frontend", "1.100.1", false);
    for subcommand in ["clippy", "doc", "rustdoc", "fix"] {
        let out = sandbox.forge(&[subcommand], &[("FORGE_BUILD_STD", "1")]);
        assert!(out.status.success(), "{subcommand}: {}", String::from_utf8_lossy(&out.stderr));
    }
    let log = fs::read_to_string(&sandbox.cargo_log).unwrap();
    assert!(!log.contains("-Zbuild-std"), "{log}");
}

#[test]
fn explicit_build_std_fails_when_wasm_units_would_fall_back_to_llvm_before_cargo() {
    let sandbox = Sandbox::new("wasm-fallback", "1.102.0-nightly", true);
    let args = ["build", "--release", "--target", "wasm32-unknown-unknown"];
    let env = [("FORGE_BUILD_STD", "1"), ("RUSTFLAGS", "-C panic=unwind")];
    let why = "cannot fall back to LLVM (wasm32 units with -Cpanic=unwind without -Ctarget-feature=+exception-handling use LLVM)";
    let out = sandbox.forge(&args, &env);
    assert_refused(&out, why);
    let out = sandbox.forge(&args, &[("FORGE_BUILD_STD", "1"), ("RUSTFLAGS", "-C panic=unwind"), ("FORGE_NO_LLVM_FALLBACK", "1")]);
    assert_refused(&out, why);
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}
