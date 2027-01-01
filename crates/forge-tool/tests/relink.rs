//! Exercise the real Cargo pipeline, including artifact messages and pipelining.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct Project(PathBuf, bool);

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Project {
    fn new(incremental: bool) -> Self {
        let p = Self(
            std::env::temp_dir().join(format!("forge-relink-{}-{incremental}", std::process::id())),
            incremental,
        );
        fs::create_dir(&p.0).unwrap();
        p.write(
            "Cargo.toml",
            "[workspace]\nmembers=['leaf','middle','app']\nresolver='2'\n",
        );
        for (name, deps) in [
            ("leaf", ""),
            ("middle", "leaf={path='../leaf'}"),
            ("app", "middle={path='../middle'}"),
        ] {
            fs::create_dir_all(p.0.join(name).join("src")).unwrap();
            p.write(&format!("{name}/Cargo.toml"), &format!("[package]\nname='{name}'\nversion='0.1.0'\nedition='2021'\n[dependencies]\n{deps}\n"));
        }
        p.write(
            "middle/src/lib.rs",
            "pub fn get() -> i32 { leaf::get() }\nfn unused() {}\n",
        );
        p.write(
            "app/src/main.rs",
            "fn main() { println!(\"{}\", middle::get()); }\n",
        );
        p
    }

    fn write(&self, path: &str, text: &str) {
        fs::write(self.0.join(path), text).unwrap();
    }

    fn build(&self, mode: &str, answer: &str) -> String {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        if !self.1 {
            cmd.env("CARGO_PROFILE_DEV_DEBUG", "0")
                .env("CARGO_PROFILE_DEV_LTO", "off")
                .env("RUSTFLAGS", "-Z threads=8 -Z share-generics=y");
        }
        let out = cmd
            .current_dir(&self.0)
            .env_remove("FORGE")
            .env_remove("CARGO_TARGET_DIR")
            .env("CARGO_INCREMENTAL", if self.1 { "1" } else { "0" })
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_VERBOSE", "1")
            .env("FORGE_EXPERIMENTAL_RELINK", mode)
            .args(["build", "-p", "app"])
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{log}");
        let bin = Command::new(self.0.join("target/debug/app"))
            .output()
            .unwrap();
        assert!(bin.status.success());
        assert_eq!(String::from_utf8_lossy(&bin.stdout).trim(), answer, "{log}");
        log
    }
}

#[test]
fn edit_loop() {
    if std::env::var_os("FORGE_BACKEND").is_none() {
        eprintln!("skipping: needs FORGE_BACKEND");
        return;
    }
    for incremental in [false, true] {
        let p = Project::new(incremental);
        p.write(
            "leaf/src/lib.rs",
            "pub fn get() -> i32 { 1 }\npub fn next() {}\n",
        );
        p.build("verify", "1");
        p.write(
            "leaf/src/lib.rs",
            "pub fn get() -> i32 { 2 }\npub fn next() {}\n",
        );
        let log = p.build("verify", "2");
        assert!(log.contains("relink: verified middle"), "{log}");
        p.write(
            "leaf/src/lib.rs",
            "pub fn get() -> i32 {\n  33 }\npub fn next() {}\n",
        );
        let log = p.build("verify", "33");
        assert!(log.contains("relink: verified middle"), "{log}");
        assert!(log.contains("relink: verified app"), "{log}");
        p.write(
            "leaf/src/lib.rs",
            "pub fn get() -> i32 { 1 }\npub fn next() {}\n",
        );
        let log = p.build("1", "1");
        assert!(log.contains("relink: reused middle"), "{log}");
        assert!(log.contains("relink: linked app"), "{log}");
        assert!(
            log.contains("unused") && log.contains("never used"),
            "{log}"
        );
        let log = p.build("1", "1");
        assert!(
            !log.contains("Compiling") && !log.contains("relink:"),
            "{log}"
        );
    }
}
