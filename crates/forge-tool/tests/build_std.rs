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
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}

#[test]
fn explicit_build_std_fails_for_other_codegen_commands_before_cargo() {
    let sandbox = Sandbox::new("test", "1.102.0-nightly", true);
    let out = sandbox.forge(&["test", "--no-run"], &[("FORGE_BUILD_STD", "1")]);
    assert_refused(&out, "only for `build` and `run`");
    assert!(!sandbox.cargo_was_run(), "Cargo ran despite the refused build-std request");
}
