//! Exercise rustc's real output links and working-to-finalized rename.
//! Set FORGE_BACKEND to the plugin built from the same tree for build tests,
//! and FORGE_TOOLCHAIN to the toolchain it was built with when that is not
//! the default one (`1.99.1`, say).
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("forge-cache-doctor-{tag}-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let fixture = Self(dir);
        fs::create_dir_all(fixture.0.join("demo/src")).unwrap();
        fs::write(
            fixture.0.join("Cargo.toml"),
            "[workspace]\nresolver='2'\nmembers=['demo']\n",
        )
        .unwrap();
        fs::write(
            fixture.0.join("demo/Cargo.toml"),
            "[package]\nname='demo'\nversion='0.1.0'\nedition='2024'\n",
        )
        .unwrap();
        fs::write(
            fixture.0.join("demo/src/lib.rs"),
            "pub fn answer() -> u32 { 42 }",
        )
        .unwrap();
        fixture
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let key = name.to_string_lossy();
            if key.starts_with("CARGO_")
                || key.starts_with("FORGE_")
                || key.starts_with("__FORGE_")
                || key.starts_with("RUSTC")
                || key.ends_with("RUSTFLAGS")
                || key == "CI"
            {
                cmd.env_remove(name);
            }
        }
        cmd.current_dir(&self.0)
            .env("CARGO_HOME", self.0.join("cargo"))
            .env("FORGE_HOME", self.0.join("home"))
            .env("CARGO_NET_OFFLINE", "true")
            .env("CARGO_BUILD_JOBS", "1")
            .env("FORGE_SCHEDULER", "0");
        cmd
    }

    fn run(&self, args: &[&str], plugin: &Path) -> String {
        let out = self
            .command()
            .args(toolchain().filter(|_| args[0] != "cache"))
            .args(args)
            .env("FORGE_BACKEND", plugin)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }
}

fn toolchain() -> Option<String> {
    let name = std::env::var("FORGE_TOOLCHAIN").ok()?;
    (!name.is_empty()).then(|| format!("+{name}"))
}

/// rustc 1.99 links the previous session's files into the next one and keeps
/// both. Since 1.100 it reads the previous session in place, then removes it.
fn keeps_previous_session() -> bool {
    let out = Command::new("rustc")
        .args(toolchain())
        .arg("--version")
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let minor = text
        .strip_prefix("rustc 1.")
        .and_then(|v| v.split('.').next())
        .and_then(|v| v.parse::<u32>().ok());
    minor.unwrap_or_else(|| panic!("no rustc version in {text:?}")) < 100
}

type Files = BTreeMap<PathBuf, Vec<u8>>;

/// Each finalized session of the debug profile, with its files.
fn sessions(root: &Path) -> BTreeMap<PathBuf, Files> {
    let list = |dir: &Path| {
        fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect::<Vec<_>>()
    };
    list(&root.join("target/debug/incremental"))
        .iter()
        .flat_map(|krate| list(krate))
        .filter(|p| p.is_dir())
        .map(|session| {
            let files = list(&session)
                .into_iter()
                .map(|p| (p.clone(), fs::read(p).unwrap()))
                .collect();
            (session, files)
        })
        .collect()
}

#[test]
fn explicit_roots_store_links_and_cargo_plugin() {
    let f = Fixture::new("paths");
    let store = f.0.join("store");
    fs::create_dir(&store).unwrap();
    fs::write(store.join("blob"), [1; 17]).unwrap();
    let alias = f.0.join("alias");
    symlink(&store, &alias).unwrap();
    let out = f
        .command()
        .env("FORGE_STORE", &alias)
        .args(["cache", "doctor", "--max-size=5G"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(
        String::from_utf8(out.stdout)
            .unwrap()
            .contains("17 B logical")
    );
    let bad = f
        .command()
        .args(["cache", "doctor", "--workspace", "demo"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let plugin = f.0.join("cargo-cache");
    fs::write(&plugin, "#!/bin/sh\necho forwarded-\"$1-$2\"\n").unwrap();
    fs::set_permissions(plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let mut paths = vec![f.0.clone()];
    paths.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap()));
    let out = f
        .command()
        .env("PATH", std::env::join_paths(paths).unwrap())
        .args(["cache", "list"])
        .output()
        .unwrap();
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("forwarded-cache-list"),
        "{out:?}"
    );
}

#[test]
fn unmet_budget_fails_only_on_apply_and_preserves_unverified_files() {
    let f = Fixture::new("protected");
    let incr = f.0.join("target/debug/incremental");
    fs::create_dir_all(&incr).unwrap();
    let data = incr.join("unverified");
    fs::write(&data, b"preserve me").unwrap();
    let preview = ["cache", "doctor", "--workspace-max-size=0"];
    let result = f.command().args(preview).output().unwrap();
    assert!(result.status.success());
    assert!(String::from_utf8_lossy(&result.stdout).contains("budget unmet"));
    let result = f.command().args(preview).arg("--apply").output().unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("budget unmet"));
    let result = f
        .command()
        .env("CARGO_TARGET_DIR", f.0.join("outside"))
        .args(preview)
        .arg("--apply")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("external"));
    assert_eq!(fs::read(data).unwrap(), b"preserve me");
}

#[test]
fn real_library_outputs_survive_cold_warm_and_check_cleanup() {
    let Some(plugin) = std::env::var_os("FORGE_BACKEND")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
    else {
        eprintln!("requires a matching FORGE_BACKEND");
        return;
    };
    assert!(plugin.is_file(), "FORGE_BACKEND: no plugin at {plugin:?}");
    let f = Fixture::new("real");
    fs::write(
        f.0.join("demo/src/main.rs"),
        "fn main(){println!(\"{}\",demo::answer());}",
    )
    .unwrap();
    let preview = ["cache", "doctor", "--max-size=0"];
    f.run(&["build"], &plugin);
    assert!(
        f.run(&preview, &plugin)
            .contains("2 verified inactive sessions")
    );
    fs::write(
        f.0.join("demo/src/lib.rs"),
        "pub fn answer() -> u32 { 123 }",
    )
    .unwrap();
    f.run(&["build"], &plugin);
    let warm = f.run(&preview, &plugin);
    // The executable's object is reused. With rustc 1.99 its two sessions
    // share that file, so neither is proven to be the only owner. Neither is
    // the library's previous session, whose files rustc linked and unlinked.
    let keeps_previous = keeps_previous_session();
    let (verified, protected) = if keeps_previous { (1, 3) } else { (2, 0) };
    assert!(
        warm.contains(&format!("{verified} verified inactive sessions")),
        "{warm}"
    );
    assert_eq!(sessions(&f.0).len(), verified + protected);
    f.run(&["check", "--lib"], &plugin);
    let checked = f.run(&preview, &plugin);
    let verified = verified + 1;
    assert!(
        checked.contains(&format!("{verified} verified inactive sessions")),
        "{checked}"
    );
    fn links(root: &Path, outputs: &mut Vec<(PathBuf, Vec<u8>)>) {
        for entry in fs::read_dir(root).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let md = entry.metadata().unwrap();
            if md.is_dir() && entry.file_name() != "incremental" {
                links(&path, outputs);
            } else if md.is_file()
                && md.nlink() == 2
                && path.extension().is_some_and(|e| e == "rmeta")
            {
                outputs.push((path.clone(), fs::read(path).unwrap()));
            }
        }
    }
    let mut outputs = Vec::new();
    links(&f.0.join("target/debug"), &mut outputs);
    assert!(outputs.len() >= 2);
    let before = sessions(&f.0);
    assert_eq!(before.len(), verified + protected);
    let apply = ["cache", "doctor", "--max-size=0", "--apply"];
    if keeps_previous {
        let out = f.command().args(apply).output().unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("budget unmet"));
    } else {
        f.run(&apply, &plugin);
    }
    for (path, bytes) in outputs {
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
    let after = sessions(&f.0);
    assert_eq!(after.len(), protected);
    for (session, files) in after {
        assert_eq!(files, before[&session], "{session:?}");
    }
    assert!(
        f.run(&preview, &plugin)
            .contains("0 verified inactive sessions")
    );
    fs::write(
        f.0.join("demo/src/lib.rs"),
        "pub fn answer() -> u32 { 4567 }",
    )
    .unwrap();
    f.run(&["build"], &plugin);
    let out = Command::new(f.0.join("target/debug/demo"))
        .output()
        .unwrap();
    assert_eq!(out.stdout, b"4567\n");
    // Without a previous session, every toolchain can meet the budget.
    fs::remove_dir_all(f.0.join("target")).unwrap();
    fs::write(f.0.join("demo/src/lib.rs"), "pub fn answer() -> u32 { 89 }").unwrap();
    // The build creates the artifact lock and must not void the receipt of
    // the check before it.
    f.run(&["check", "--lib"], &plugin);
    let checked = f.run(&preview, &plugin);
    assert!(
        checked.contains("1 verified inactive sessions"),
        "{checked}"
    );
    f.run(&["build"], &plugin);
    let built = f.run(&preview, &plugin);
    assert!(built.contains("3 verified inactive sessions"), "{built}");
    assert_eq!(sessions(&f.0).len(), 3);
    f.run(&apply, &plugin);
    assert!(sessions(&f.0).is_empty());
}
