use std::fs;
use std::process::Command;

#[test]
fn an_inline_install_table_selects_the_install_root() {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("forge-install-root-{}-{nonce}", std::process::id()));
    fs::create_dir_all(dir.join(".cargo")).unwrap();
    fs::create_dir(dir.join("src")).unwrap();
    fs::write(dir.join(".cargo/config.toml"), "install = { root = 'installed' }\n").unwrap();
    fs::write(dir.join("Cargo.toml"), "[package]\nname='app'\nversion='1.0.0'\nedition='2021'\n").unwrap();
    fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_forge")).current_dir(&dir)
        .args(["install", "--llvm", "--offline", "--path", "."])
        .env("FORGE_HOME", dir.join("home")).env_remove("FORGE_CARGO_INSTALL")
        .env("CARGO_HOME", dir.join("cargo-home")).env_remove("CARGO_INSTALL_ROOT")
        .env("CARGO_TARGET_DIR", dir.join("target")).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let bin = dir.join("installed/bin").join(format!("app{}", std::env::consts::EXE_SUFFIX));
    let installed = bin.is_file() && dir.join("installed/.crates2.json").is_file();
    let in_cargo_home = dir.join("cargo-home/.crates2.json").exists();
    fs::remove_dir_all(dir).unwrap();
    assert!(installed && !in_cargo_home, "installed in configured root: {installed}, tracked in CARGO_HOME: {in_cargo_home}");
}
