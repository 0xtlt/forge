//! A cargo alias of a command forge builds is that command, built by forge.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

struct TempProject {
    dir: PathBuf,
}

impl TempProject {
    fn new(tag: &str, config_toml: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("forge-cargo-alias-{tag}-{}-{nonce}-{id}", std::process::id()));
        let project = Self { dir };
        fs::create_dir_all(project.dir.join("src")).unwrap();
        fs::create_dir_all(project.dir.join(".cargo")).unwrap();
        fs::write(project.dir.join("Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\nedition = '2021'\n").unwrap();
        fs::write(
            project.dir.join("src/main.rs"),
            "fn main() { let args: Vec<String> = std::env::args().skip(1).collect(); println!(\"release {} args {args:?}\", !cfg!(debug_assertions)); }\n",
        )
        .unwrap();
        fs::write(project.dir.join(".cargo/config.toml"), config_toml).unwrap();
        project
    }

    fn path(&self) -> &Path {
        &self.dir
    }

    fn run_forge(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_forge"))
            .current_dir(self.path())
            .args(args)
            .env("CARGO_NET_OFFLINE", "true")
            .env("FORGE_HOME", self.dir.join("home"))
            .env("CARGO_TARGET_DIR", self.dir.join("target"))
            .output()
            .unwrap()
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn string_list_and_chained_aliases_are_built_by_forge() {
    let project = TempProject::new(
        "build-and-run",
        "[alias]\nrr = \"run --release\"\nrq = [\"rr\", \"-q\"]\nbr = [\"build\", \"--release\"]\n",
    );

    let out = project.run_forge(&["--llvm", "br", "--offline"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "br: {stderr}");
    assert!(stderr.contains("compiling with LLVM"), "br did not build with forge: {stderr}");

    for alias in ["rr", "rq"] {
        let out = project.run_forge(&["--llvm", alias, "--offline"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{alias}: {stderr}");
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "release true args []", "{alias}");
        // (`rq` is quiet; that it accepted `--llvm` at all shows forge ran it.)
        if alias == "rr" {
            assert!(stderr.contains("compiling with LLVM"), "{alias} did not build with forge: {stderr}");
        }
    }
}

#[test]
fn alias_ending_in_double_dash_passes_forge_like_flags_to_program() {
    let project = TempProject::new(
        "double-dash",
        "[alias]\nxt = \"run -q --\"\nxtv = [\"run\", \"--\"]\n",
    );

    let out = project.run_forge(&["xt", "--llvm", "foo"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "xt: {stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "release false args [\"--llvm\", \"foo\"]");

    // Without `--llvm` before `xtv`, `--llvm` after it reaches the binary and does not select Forge's `--llvm`.
    let out = project.run_forge(&["xtv", "--llvm", "foo"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "xtv: {stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "release false args [\"--llvm\", \"foo\"]");
    assert!(!stderr.contains("compiling with LLVM: --llvm"), "trailing --llvm should not trigger Forge --llvm: {stderr}");

    // With `--llvm` before `xtv`, Forge uses `--llvm` while the trailing `--llvm` still reaches the binary.
    let out = project.run_forge(&["--llvm", "xtv", "--llvm", "foo"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "--llvm xtv: {stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "release false args [\"--llvm\", \"foo\"]");
    assert!(stderr.contains("compiling with LLVM: --llvm"), "leading --llvm should trigger Forge --llvm: {stderr}");
}

#[test]
fn cyclic_alias_is_handed_to_cargo_without_looping() {
    let project = TempProject::new(
        "cyclic",
        "[alias]\naa = \"bb\"\nbb = \"aa\"\n",
    );

    let out = project.run_forge(&["aa"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "cyclic alias unexpectedly succeeded: {stderr}");
    assert!(stderr.contains("recursive"), "expected cargo recursive alias error, got: {stderr}");
}

#[test]
fn empty_alias_does_not_execute_following_subcommand() {
    let project = TempProject::new(
        "empty",
        "[alias]\nempty = \"\"\nempty_arr = []\n",
    );

    for (alias, next) in [("empty", "run"), ("empty", "build"), ("empty_arr", "build")] {
        let out = project.run_forge(&[alias, next]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{alias} {next} unexpectedly succeeded: {stderr}");
        assert!(stdout.trim().is_empty(), "{alias} {next} unexpectedly ran binary: {stdout}");
        assert!(
            stderr.contains(&format!("alias.{alias}")) && stderr.contains("is empty"),
            "expected empty alias error for {alias} {next}, got: {stderr}"
        );
    }
}
