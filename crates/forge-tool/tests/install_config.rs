use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn path_installs_use_the_packages_cargo_config() {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("forge-install-config-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let _fixture = Fixture(dir.clone());
    let project = dir.join("project/app");
    let caller = dir.join("caller");
    fs::create_dir_all(project.join("src")).unwrap();
    fs::write(project.join("Cargo.toml"), "[package]\nname='app'\nversion='1.0.0'\nedition='2021'\n").unwrap();
    fs::write(project.join("src/main.rs"), r#"fn main() { println!("{}", env!("FORGE_FIXTURE_ORIGIN")); }"#).unwrap();
    for (location, value) in [(project.parent().unwrap(), "package"), (caller.as_path(), "caller")] {
        fs::create_dir_all(location.join(".cargo")).unwrap();
        fs::write(location.join(".cargo/config.toml"), format!("[env]\nFORGE_FIXTURE_ORIGIN='{value}'\n")).unwrap();
    }

    let out = Command::new(env!("CARGO_BIN_EXE_forge")).current_dir(&caller)
        .args(["install", "--llvm", "--offline", "--path", "../project/app", "--root", "installed"])
        .env("FORGE_HOME", dir.join("home")).env_remove("FORGE_CARGO_INSTALL").env_remove("FORGE_FIXTURE_ORIGIN")
        .env("CARGO_TARGET_DIR", dir.join("target")).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let exe = caller.join("installed/bin").join(format!("app{}", std::env::consts::EXE_SUFFIX));
    let output = Command::new(exe).output().unwrap();
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap().trim(), "package");
}
