//! Switching between plain `cargo` and `forge` in the same `./target` directory
//! must rebuild rather than silently reusing the other compiler's artifacts.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

struct Sandbox(PathBuf);

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join("rustc");
    if sibling.is_file() {
        sibling
    } else {
        PathBuf::from("rustc")
    }
}

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-shared-target-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("proj/src")).unwrap();
        fs::write(
            dir.join("proj/Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            dir.join("proj/src/main.rs"),
            "#[inline(never)]\nfn work(n: u64) -> u64 {\n    let mut s = 0u64;\n    for i in 1..=n {\n        s = s.wrapping_add(i.wrapping_mul(i ^ 0x55aa));\n    }\n    s\n}\nfn main() {\n    println!(\"{}\", work(std::hint::black_box(100)));\n}\n",
        )
        .unwrap();
        Sandbox(dir)
    }

    fn clean_env(cmd: &mut Command) {
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI");
    }

    fn cargo(&self, args: &[&str]) -> Output {
        let mut cmd = Command::new(env!("CARGO"));
        Self::clean_env(&mut cmd);
        cmd.env("RUSTC", toolchain_rustc())
            .args(args)
            .current_dir(self.0.join("proj"))
            .env("CARGO_NET_OFFLINE", "true")
            .output()
            .unwrap()
    }

    fn forge(&self, args: &[&str], backend: Option<&Path>, extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(FORGE);
        Self::clean_env(&mut cmd);
        cmd.args(args).current_dir(self.0.join("proj"));
        match backend {
            Some(plugin) => {
                cmd.env("FORGE_BACKEND", plugin);
            }
            None => {
                cmd.arg("--llvm");
            }
        }
        cmd.env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.0.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied())
            .output()
            .unwrap()
    }

    fn binary_path(&self) -> PathBuf {
        self.0.join("proj/target/release/demo")
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn find_matching_backend() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FORGE_BACKEND") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let home = std::env::var_os("HOME")?;
    let plugin_name = if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let candidate = PathBuf::from(home).join(".forge/backend").join(plugin_name);
    if !candidate.is_file() {
        return None;
    }
    let marker = candidate.with_extension("rustc-version");
    let recorded = fs::read_to_string(marker).ok()?;
    let out = Command::new(toolchain_rustc()).arg("-vV").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let current = String::from_utf8_lossy(&out.stdout);
    fn commit(s: &str) -> Option<&str> {
        s.lines().find_map(|l| l.strip_prefix("commit-hash: ")).map(str::trim)
    }
    (commit(&recorded).is_some() && commit(&recorded) == commit(&current)).then_some(candidate)
}

#[test]
fn cargo_and_forge_rebuild_when_sharing_target_dir() {
    let sb = Sandbox::new("release");
    let backend = find_matching_backend();

    // 1. Plain `cargo build --release` populates `./target`.
    let cargo_first = sb.cargo(&["build", "--release", "--offline"]);
    let cargo_first_err = String::from_utf8_lossy(&cargo_first.stderr);
    assert!(cargo_first.status.success(), "{cargo_first_err}");
    assert!(cargo_first_err.contains("Compiling demo"), "{cargo_first_err}");
    let cargo_bytes = fs::read(sb.binary_path()).unwrap();
    let expected_out = Command::new(sb.binary_path()).output().unwrap();
    assert!(expected_out.status.success());

    // 2. `forge build --release --no-store` in the SAME `./target` must rebuild
    //    instead of silently reusing Cargo's LLVM artifact.
    let forge_first = sb.forge(&["build", "--release", "--no-store", "--offline"], backend.as_deref(), &[]);
    let forge_first_err = String::from_utf8_lossy(&forge_first.stderr);
    assert!(forge_first.status.success(), "{forge_first_err}");
    assert!(forge_first_err.contains("Compiling demo"), "forge reused cargo's target artifact:\n{forge_first_err}");
    let forge_bytes = fs::read(sb.binary_path()).unwrap();
    if backend.is_some() {
        assert_ne!(forge_bytes, cargo_bytes, "expected distinct binary from Forge backend vs Cargo LLVM");
    }
    let forge_run = Command::new(sb.binary_path()).output().unwrap();
    assert_eq!(forge_run.stdout, expected_out.stdout);

    // 3. A second `forge build --release --no-store` is a warm no-op.
    let forge_warm = sb.forge(&["build", "--release", "--no-store", "--offline"], backend.as_deref(), &[]);
    let forge_warm_err = String::from_utf8_lossy(&forge_warm.stderr);
    assert!(forge_warm.status.success(), "{forge_warm_err}");
    assert!(!forge_warm_err.contains("Compiling demo"), "unexpected rebuild on warm forge build:\n{forge_warm_err}");

    // 4. Switching back from `forge` to plain `cargo` rebuilds cleanly.
    let cargo_second = sb.cargo(&["build", "--release", "--offline"]);
    let cargo_second_err = String::from_utf8_lossy(&cargo_second.stderr);
    assert!(cargo_second.status.success(), "{cargo_second_err}");
    assert!(cargo_second_err.contains("Compiling demo"), "cargo did not rebuild after forge:\n{cargo_second_err}");

    // 5. `FORGE_NO_PROBE_CACHE=1` also appends the wrapper marker and rebuilds.
    let forge_nocache = sb.forge(
        &["build", "--release", "--no-store", "--offline"],
        backend.as_deref(),
        &[("FORGE_NO_PROBE_CACHE", "1")],
    );
    let forge_nocache_err = String::from_utf8_lossy(&forge_nocache.stderr);
    assert!(forge_nocache.status.success(), "{forge_nocache_err}");
    assert!(
        forge_nocache_err.contains("Compiling demo"),
        "forge with FORGE_NO_PROBE_CACHE=1 reused cargo's artifact:\n{forge_nocache_err}"
    );
}
