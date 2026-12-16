//! A program that `forge run` runs and a signal kills exits with 128 + the
//! signal's number, as with cargo.
#![cfg(unix)]

use std::fs;
use std::process::Command;

#[test]
fn run_exits_with_128_plus_the_signal() {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("forge-run-signal-{}-{nonce}", std::process::id()));
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(dir.join("Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\nedition = '2021'\n").unwrap();
    fs::write(
        dir.join("src/main.rs"),
        "fn main() {\n    match std::env::args().nth(1).as_deref() {\n        Some(\"abort\") => std::process::abort(),\n        _ => {\n            std::process::Command::new(\"kill\").args([\"-TERM\", &std::process::id().to_string()]).status().unwrap();\n            loop { std::thread::park() }\n        }\n    }\n}\n",
    )
    .unwrap();

    for (how, code) in [("abort", 134), ("term", 143)] {
        let out = Command::new(env!("CARGO_BIN_EXE_forge")).current_dir(&dir)
            .args(["--llvm", "run", "--offline", "-q", "--", how])
            .env("FORGE_HOME", dir.join("home")).env("CARGO_TARGET_DIR", dir.join("target")).output().unwrap();
        assert_eq!(out.status.code(), Some(code), "{how}: {}", String::from_utf8_lossy(&out.stderr));
    }
    fs::remove_dir_all(dir).unwrap();
}
