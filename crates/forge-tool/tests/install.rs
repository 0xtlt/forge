//! Path installs build the package at the manifest, even at a workspace root.

use std::fs;
use std::process::Command;

#[test]
fn installs_the_root_when_only_a_child_is_a_default_member() {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("forge-install-workspace-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::create_dir_all(dir.join("child/src")).unwrap();
    fs::create_dir_all(dir.join("old/src")).unwrap();
    fs::write(dir.join("Cargo.toml"), "\
[package]
name = 'app'
version = '0.1.0'
edition = '2021'

[dependencies]
old = { package = 'app', path = 'old' }

[workspace]
members = ['child']
default-members = ['child']
exclude = ['old']
").unwrap();
    fs::write(dir.join("src/main.rs"), "fn main() { println!(\"root\"); }").unwrap();
    fs::write(dir.join("child/Cargo.toml"), "[package]\nname='child'\nversion='0.1.0'\nedition='2021'\n").unwrap();
    fs::write(dir.join("child/src/main.rs"), "compile_error!(\"unexpected default member\");").unwrap();
    fs::write(dir.join("old/Cargo.toml"), "[package]\nname='app'\nversion='0.0.1'\nedition='2021'\n").unwrap();
    fs::write(dir.join("old/src/lib.rs"), "").unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_forge")).current_dir(&dir)
        .args(["install", "--llvm", "--offline", "--path", ".", "--root", "installed"])
        .env("FORGE_HOME", dir.join("home")).env_remove("FORGE_CARGO_INSTALL")
        .env("CARGO_TARGET_DIR", dir.join("target")).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let exe = dir.join("installed/bin").join(format!("app{}", std::env::consts::EXE_SUFFIX));
    assert_eq!(String::from_utf8(Command::new(exe).output().unwrap().stdout).unwrap().trim(), "root");
    fs::remove_dir_all(dir).unwrap();
}
