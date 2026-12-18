//! Warm-incremental wrapper fast lane (W2) and `.forge-ids` v4 integration tests:
//! - A 3-crate warm-incremental edit chain (`a -> b -> c`) performs 0 output
//!   BLAKE3 hashes and 0 extern BLAKE3 hashes on warm incremental units, writes
//!   `v4` no-content-id records and stamp-keyed sidecars, and produces identical
//!   runtime results to plain Cargo.
//! - Mixed incremental=true producer (`a`) with cacheable incremental=false
//!   consumers (`b`, `c`) hashes on demand via `v4`, detects every edit to `a`
//!   with zero stale cache hits, and updates runtime output soundly.
//! - Plain `cargo` <-> `forge` invalidation via `__FORGE_CONFIG_ID` in `.d`
//!   remains intact after warm-incremental fast-lane builds.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let exe = if cfg!(windows) { "rustc.exe" } else { "rustc" };
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join(exe);
    if sibling.is_file() { sibling } else { PathBuf::from(exe) }
}

struct ChainSandbox {
    root: PathBuf,
}

impl ChainSandbox {
    fn new(name: &str, extra_workspace_toml: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "forge-warm-incr-{}-{}-{name}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&root);
        let ws = root.join("ws");

        let pkg = |rel: &str, toml: &str, files: &[(&str, &str)]| {
            let dir = ws.join(rel);
            fs::create_dir_all(dir.join("src")).unwrap();
            fs::write(dir.join("Cargo.toml"), toml).unwrap();
            for (path, body) in files {
                fs::write(dir.join(path), body).unwrap();
            }
        };

        pkg(
            "a",
            "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            &[("src/lib.rs", "#[inline(never)]\npub fn base() -> u64 { 10 }\n")],
        );
        pkg(
            "b",
            "[package]\nname = \"b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\na = { path = \"../a\" }\n",
            &[(
                "src/lib.rs",
                "#[inline(never)]\npub fn compute(x: u64) -> u64 { a::base().wrapping_mul(3).wrapping_add(x) }\n",
            )],
        );
        pkg(
            "c",
            "[package]\nname = \"c\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nb = { path = \"../b\" }\n",
            &[("src/main.rs", "fn main() { println!(\"{}\", b::compute(7)); }\n")],
        );

        fs::write(
            ws.join("Cargo.toml"),
            format!("[workspace]\nmembers = [\"a\", \"b\", \"c\"]\nresolver = \"2\"\n{extra_workspace_toml}"),
        )
        .unwrap();

        Self { root }
    }

    fn ws(&self) -> PathBuf {
        self.root.join("ws")
    }

    fn profile_dir(&self) -> PathBuf {
        self.ws().join("target/debug")
    }

    fn bin_path(&self) -> PathBuf {
        let name = if cfg!(windows) { "c.exe" } else { "c" };
        self.ws().join("target/debug").join(name)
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

    fn forge(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(FORGE);
        Self::clean_env(&mut cmd);
        cmd.args(args)
            .arg("--llvm")
            .arg("--offline")
            .current_dir(self.ws())
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.root.join("home"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied())
            .output()
            .unwrap()
    }

    fn cargo(&self, args: &[&str]) -> Output {
        let mut cmd = Command::new(env!("CARGO"));
        Self::clean_env(&mut cmd);
        cmd.args(args)
            .arg("--offline")
            .current_dir(self.ws())
            .env("RUSTC", toolchain_rustc())
            .env("CARGO_NET_OFFLINE", "true")
            .output()
            .unwrap()
    }

    fn run_bin(&self) -> String {
        let out = Command::new(self.bin_path()).output().unwrap();
        assert!(
            out.status.success(),
            "binary failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    fn edit_a(&self, val: u64) {
        std::thread::sleep(Duration::from_millis(50));
        fs::write(
            self.ws().join("a/src/lib.rs"),
            format!("#[inline(never)]\npub fn base() -> u64 {{ {val} }}\n"),
        )
        .unwrap();
    }
}

impl Drop for ChainSandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Parses `forge:   hash <crate> 0 0 outputs=<N> externs=<M>` lines from
/// `FORGE_VERBOSE=1` stderr output.
fn parse_hash_stats(stderr: &str) -> BTreeMap<String, (usize, usize)> {
    let mut out = BTreeMap::new();
    for line in stderr.lines() {
        let Some(rest) = line.strip_prefix("forge:   hash ") else {
            continue;
        };
        let parts: Vec<&str> = rest.split_whitespace().collect();
        if parts.len() < 5 {
            continue;
        }
        let crate_name = parts[0].to_string();
        let mut outputs = 0usize;
        let mut externs = 0usize;
        for tok in &parts[3..] {
            if let Some(v) = tok.strip_prefix("outputs=") {
                outputs = v.parse().unwrap();
            } else if let Some(v) = tok.strip_prefix("externs=") {
                externs = v.parse().unwrap();
            }
        }
        out.insert(crate_name, (outputs, externs));
    }
    out
}

fn recompiled(stderr: &str) -> BTreeSet<String> {
    stderr
        .lines()
        .filter_map(|line| {
            let rest = line.trim_start();
            let rest = rest.strip_prefix("Compiling ").or_else(|| rest.strip_prefix("Checking "))?;
            Some(rest.split_whitespace().next()?.to_string())
        })
        .collect()
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn stem_matches(file_name: &str, stem_base: &str, ext: &str) -> bool {
    let Some(stem) = file_name.strip_suffix(ext) else {
        return false;
    };
    stem == stem_base || stem.starts_with(&format!("{stem_base}-"))
}

fn find_forge_id_records(profile_dir: &Path, stem_base: &str, ext: &str) -> Vec<PathBuf> {
    let mut all = Vec::new();
    walk_files(profile_dir, &mut all);
    all.into_iter()
        .filter(|p| {
            p.parent().and_then(|d| d.file_name()).and_then(|n| n.to_str()) == Some(".forge-ids")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| stem_matches(n, stem_base, ext))
        })
        .collect()
}

fn find_dep_files(profile_dir: &Path, crate_name: &str) -> Vec<PathBuf> {
    let mut all = Vec::new();
    walk_files(profile_dir, &mut all);
    all.into_iter()
        .filter(|p| {
            // Skip `.fingerprint` and `.forge-ids` directories and uplifted top-level files.
            let in_meta = p.ancestors().any(|a| {
                a.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| matches!(n, ".fingerprint" | ".forge-ids" | "incremental"))
            });
            !in_meta
                && p.parent() != Some(profile_dir)
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| stem_matches(n, crate_name, ".d"))
        })
        .collect()
}

#[test]
fn warm_incremental_three_crate_chain_skips_output_and_extern_hashing() {
    let sb = ChainSandbox::new("chain", "");

    // Cold build populates the target directory and store.
    let cold = sb.forge(&["build", "-p", "c"], &[("FORGE_VERBOSE", "1")]);
    let cold_err = String::from_utf8_lossy(&cold.stderr);
    assert!(cold.status.success(), "cold build failed:\n{cold_err}");
    assert_eq!(sb.run_bin(), "37");

    // Warm edit 1 on `a` propagates through `a -> b -> c` in warm-incremental mode.
    sb.edit_a(20);
    let edit1 = sb.forge(&["build", "-p", "c"], &[("FORGE_VERBOSE", "1")]);
    let edit1_err = String::from_utf8_lossy(&edit1.stderr);
    assert!(edit1.status.success(), "edit1 build failed:\n{edit1_err}");
    assert_eq!(sb.run_bin(), "67");

    let stats1 = parse_hash_stats(&edit1_err);
    assert_eq!(
        stats1.get("a"),
        Some(&(0, 0)),
        "warm-incremental lib `a` must do 0 output and 0 extern BLAKE3 hashes:\n{edit1_err}"
    );
    assert_eq!(
        stats1.get("b"),
        Some(&(0, 0)),
        "warm-incremental lib `b` must do 0 output and 0 extern BLAKE3 hashes:\n{edit1_err}"
    );
    assert_eq!(
        stats1.get("c"),
        Some(&(0, 0)),
        "warm-incremental bin `c` must do 0 output and 0 extern BLAKE3 hashes:\n{edit1_err}"
    );
    assert!(
        edit1_err.lines().any(|l| l.starts_with("forge:   miss a ") && l.ends_with(" incremental")),
        "expected incremental session line for `a`:\n{edit1_err}"
    );
    assert!(
        edit1_err.lines().any(|l| l.starts_with("forge:   miss b ") && l.ends_with(" incremental")),
        "expected incremental session line for `b`:\n{edit1_err}"
    );

    // Verify `v4` no-content-id records and stamp-keyed sidecars were written for `a` and `b`.
    let profile_dir = sb.profile_dir();
    for stem_base in ["liba", "libb"] {
        let rlibs = find_forge_id_records(&profile_dir, stem_base, ".rlib");
        assert!(
            !rlibs.is_empty(),
            "missing .forge-ids rlib record for {stem_base} under {}",
            profile_dir.display()
        );
        for rec_path in &rlibs {
            let rec = fs::read_to_string(rec_path).unwrap();
            assert!(
                rec.starts_with("v4\t-\t-\t0"),
                "expected v4 no-content-id record in {}: {rec:?}",
                rec_path.display()
            );
            let mr_path = PathBuf::from(format!("{}.manifest-reader", rec_path.display()));
            let mr = fs::read_to_string(&mr_path).expect("stamp-keyed .manifest-reader sidecar");
            assert!(
                mr.starts_with("2\t0\t-\t"),
                "expected stamp-only .manifest-reader sidecar in {}: {mr:?}",
                mr_path.display()
            );
            let imp_path = PathBuf::from(format!("{}.impure-macro", rec_path.display()));
            let imp = fs::read_to_string(&imp_path).expect("stamp-keyed .impure-macro sidecar");
            assert!(
                imp.starts_with("2\t0\t-\t"),
                "expected stamp-only .impure-macro sidecar in {}: {imp:?}",
                imp_path.display()
            );
        }
    }

    // Warm edit 2 confirms repeated warm edits stay on the fast lane and match plain Cargo.
    sb.edit_a(100);
    let edit2 = sb.forge(&["build", "-p", "c"], &[("FORGE_VERBOSE", "1"), ("FORGE_TIME", "1")]);
    let edit2_err = String::from_utf8_lossy(&edit2.stderr);
    assert!(edit2.status.success(), "edit2 build failed:\n{edit2_err}");
    let forge_output = sb.run_bin();
    assert_eq!(forge_output, "307");

    let stats2 = parse_hash_stats(&edit2_err);
    assert_eq!(stats2.get("a"), Some(&(0, 0)), "edit2 `a`:\n{edit2_err}");
    assert_eq!(stats2.get("b"), Some(&(0, 0)), "edit2 `b`:\n{edit2_err}");
    assert_eq!(stats2.get("c"), Some(&(0, 0)), "edit2 `c`:\n{edit2_err}");

    let cargo_out = sb.cargo(&["build", "-p", "c"]);
    assert!(
        cargo_out.status.success(),
        "plain cargo build failed:\n{}",
        String::from_utf8_lossy(&cargo_out.stderr)
    );
    assert_eq!(sb.run_bin(), forge_output);
}

#[test]
fn cacheable_consumer_of_warm_incremental_producer_detects_every_edit() {
    let sb = ChainSandbox::new(
        "mixed",
        "[profile.dev.package.b]\nincremental = false\n[profile.dev.package.c]\nincremental = false\n",
    );

    // Cold build warms store + target.
    let cold = sb.forge(&["build", "-p", "c"], &[("FORGE_VERBOSE", "1")]);
    let cold_err = String::from_utf8_lossy(&cold.stderr);
    assert!(cold.status.success(), "cold build failed:\n{cold_err}");
    assert_eq!(sb.run_bin(), "37");

    // Edit `a` (incremental=true); `b` and `c` (incremental=false) must detect the edit.
    sb.edit_a(25);
    let edit1 = sb.forge(&["build", "-p", "c"], &[("FORGE_VERBOSE", "1")]);
    let edit1_err = String::from_utf8_lossy(&edit1.stderr);
    assert!(edit1.status.success(), "edit1 build failed:\n{edit1_err}");
    assert_eq!(sb.run_bin(), "82");

    let stats1 = parse_hash_stats(&edit1_err);
    assert_eq!(
        stats1.get("a"),
        Some(&(0, 0)),
        "warm-incremental producer `a` must skip output & extern hashing:\n{edit1_err}"
    );
    assert!(
        stats1.get("b").is_some_and(|&(_, externs)| externs >= 1),
        "cacheable consumer `b` must hash `a`'s v4 artifact on demand:\n{edit1_err}"
    );

    // Second edit to `a` must NOT produce a stale cache hit in `b` or `c`.
    sb.edit_a(40);
    let edit2 = sb.forge(&["build", "-p", "c"], &[("FORGE_VERBOSE", "1")]);
    let edit2_err = String::from_utf8_lossy(&edit2.stderr);
    assert!(edit2.status.success(), "edit2 build failed:\n{edit2_err}");
    assert_eq!(sb.run_bin(), "127");
    let stats2 = parse_hash_stats(&edit2_err);
    assert_eq!(stats2.get("a"), Some(&(0, 0)), "edit2 `a`:\n{edit2_err}");
    assert!(
        stats2.get("b").is_some_and(|&(_, externs)| externs >= 1),
        "cacheable consumer `b` must re-hash edited `a`:\n{edit2_err}"
    );
}

#[test]
fn warm_incremental_fast_lane_preserves_plain_cargo_config_id_invalidation() {
    let sb = ChainSandbox::new("config-id", "");

    let cold = sb.forge(&["build", "-p", "c"], &[]);
    assert!(cold.status.success(), "cold build failed:\n{}", String::from_utf8_lossy(&cold.stderr));

    // Warm-incremental edit rebuild via fast lane.
    sb.edit_a(15);
    let warm = sb.forge(&["build", "-p", "c"], &[("FORGE_VERBOSE", "1")]);
    let warm_err = String::from_utf8_lossy(&warm.stderr);
    assert!(warm.status.success(), "warm build failed:\n{warm_err}");
    assert_eq!(sb.run_bin(), "52");

    // Dep-info files for `a` and `b` must still record `__FORGE_CONFIG_ID`.
    let profile_dir = sb.profile_dir();
    for crate_name in ["a", "b"] {
        let dep_files = find_dep_files(&profile_dir, crate_name);
        assert!(
            !dep_files.is_empty(),
            "missing dep-info for {crate_name} under {}",
            profile_dir.display()
        );
        for dep in dep_files {
            let text = fs::read_to_string(&dep).unwrap();
            assert!(
                text.contains("# env-dep:__FORGE_CONFIG_ID="),
                "missing __FORGE_CONFIG_ID in {}:\n{text}",
                dep.display()
            );
        }
    }

    // Changing a Forge config setting changes `__FORGE_CONFIG_ID`, which must
    // invalidate the warm-incremental outputs immediately.
    let opt = sb.forge(&["build", "-p", "c"], &[("FORGE_OPT", "1")]);
    let opt_err = String::from_utf8_lossy(&opt.stderr);
    assert!(opt.status.success(), "forge config change rebuild failed:\n{opt_err}");
    let opt_built = recompiled(&opt_err);
    assert!(
        opt_built.contains("a") && opt_built.contains("b") && opt_built.contains("c"),
        "changed __FORGE_CONFIG_ID must invalidate warm-incremental outputs, rebuilt={opt_built:?}:\n{opt_err}"
    );

    // Plain `cargo build` (where `__FORGE_CONFIG_ID` is unset) must also see
    // the `# env-dep:__FORGE_CONFIG_ID=` line and rebuild `a`, `b`, `c`.
    let plain = sb.cargo(&["build", "-p", "c"]);
    let plain_err = String::from_utf8_lossy(&plain.stderr);
    assert!(plain.status.success(), "plain cargo build failed:\n{plain_err}");
    let plain_built = recompiled(&plain_err);
    assert!(
        plain_built.contains("a") && plain_built.contains("b") && plain_built.contains("c"),
        "plain cargo must invalidate warm-incremental Forge outputs, rebuilt={plain_built:?}:\n{plain_err}"
    );
    assert_eq!(sb.run_bin(), "52");
}
