//! A cargo alias of a command forge builds is that command, built by forge.

use std::fs;
use std::process::Command;

#[test]
fn an_alias_of_run_is_run_by_forge() {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("forge-cargo-alias-{}-{nonce}", std::process::id()));
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::create_dir_all(dir.join(".cargo")).unwrap();
    fs::write(dir.join("Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\nedition = '2021'\n").unwrap();
    fs::write(dir.join("src/main.rs"), "fn main() { println!(\"release {}\", !cfg!(debug_assertions)); }").unwrap();
    fs::write(dir.join(".cargo/config.toml"), "[alias]\nrr = \"run --release\"\nrq = [\"rr\", \"-q\"]\n").unwrap();

    for alias in ["rr", "rq"] {
        let out = Command::new(env!("CARGO_BIN_EXE_forge")).current_dir(&dir)
            .args(["--llvm", alias, "--offline"])
            .env("FORGE_HOME", dir.join("home")).env("CARGO_TARGET_DIR", dir.join("target")).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{alias}: {stderr}");
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "release true", "{alias}");
        // (`rq` is quiet; that it accepted `--llvm` at all shows forge ran it.)
        if alias == "rr" {
            assert!(stderr.contains("compiling with LLVM"), "{alias} did not build with forge: {stderr}");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
