//! End-to-end integration tests for cross-worktree single-flight compilation
//! deduplication (`v2/inflight/<ab>/<k1>.lock`).
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Arc, Barrier};

struct Fixture {
    dir: PathBuf,
    forge_home: PathBuf,
    store_root: PathBuf,
    real_cargo: PathBuf,
    real_rustc: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn write_file(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn make_executable(path: &Path) {
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-sf-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        let forge_home = dir.join("forge-home");
        fs::create_dir_all(&forge_home).unwrap();
        fs::set_permissions(&forge_home, fs::Permissions::from_mode(0o700)).unwrap();
        let store_root = forge_home.join("store");

        let real_cargo = PathBuf::from(env!("CARGO"));
        let real_rustc = std::env::var_os("RUSTC")
            .map(PathBuf::from)
            .unwrap_or_else(|| real_cargo.with_file_name("rustc"));

        Self { dir, forge_home, store_root, real_cargo, real_rustc }
    }

    fn create_worktrees(&self, count: usize) -> Vec<(PathBuf, PathBuf)> {
        let mut out = Vec::with_capacity(count);
        for i in 1..=count {
            let wt = self.dir.join(format!("wt-{i}"));
            let target = self.dir.join(format!("target-{i}"));
            write_file(
                &wt.join("Cargo.toml"),
                "[package]\nname = \"sf_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            );
            write_file(
                &wt.join("src/lib.rs"),
                "pub fn compute(x: u64) -> u64 { x.wrapping_mul(31).wrapping_add(7) }\n",
            );
            out.push((wt, target));
        }
        out
    }

    fn write_counting_rustc(&self, log_file: &Path, sleep_secs: &str, fail_first_gate: Option<&Path>) -> PathBuf {
        let script = self.dir.join("bin/rustc");
        let fail_block = match fail_first_gate {
            Some(gate) => format!(
                "  if mkdir {:?} 2>/dev/null; then\n\
                 \x20   sleep {sleep_secs}\n\
                 \x20   echo 'simulated leader crash' >&2\n\
                 \x20   exit 101\n\
                 \x20 fi\n",
                gate
            ),
            None => format!("  sleep {sleep_secs}\n"),
        };
        let body = format!(
            "#!/bin/sh\n\
             is_target=0\n\
             prev=''\n\
             for arg in \"$@\"; do\n\
             \x20 if [ \"$prev\" = \"--crate-name\" ] && [ \"$arg\" = \"sf_demo\" ]; then\n\
             \x20   is_target=1\n\
             \x20 fi\n\
             \x20 prev=\"$arg\"\n\
             done\n\
             if [ \"$is_target\" = \"1\" ]; then\n\
             \x20 printf '%s\\n' \"$$\" >> {log:?}\n\
             {fail_block}\
             fi\n\
             exec {rustc:?} \"$@\"\n",
            log = log_file,
            rustc = self.real_rustc,
        );
        write_file(&script, &body);
        make_executable(&script);
        script
    }

    fn forge_build(&self, wt: &Path, target: &Path, rustc_script: &Path, extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        cmd.current_dir(wt)
            .args(["--llvm", "build", "--offline"])
            .env("FORGE_HOME", &self.forge_home)
            .env("FORGE_STORE", &self.store_root)
            .env("FORGE_CARGO", &self.real_cargo)
            .env("FORGE_RUSTC", rustc_script)
            .env("CARGO_TARGET_DIR", target)
            .env("FORGE_NO_PROBE_CACHE", "1")
            .env_remove("FORGE_SINGLE_FLIGHT");
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if (text.starts_with("CARGO_") && text != "CARGO_HOME")
                || text.contains("RUSTFLAGS")
                || text.starts_with("RUSTC")
                || text.starts_with("__FORGE_")
            {
                cmd.env_remove(&name);
            }
        }
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }
}

#[test]
fn four_concurrent_worktrees_compile_uncached_crate_once() {
    let f = Fixture::new("dedup4");
    let worktrees = f.create_worktrees(4);
    let log = f.dir.join("rustc-runs.log");
    let script = f.write_counting_rustc(&log, "0.4", None);

    let barrier = Arc::new(Barrier::new(4));
    let outputs: Vec<Output> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (wt, target) in &worktrees {
            let barrier = barrier.clone();
            let f = &f;
            let script = &script;
            handles.push(s.spawn(move || {
                barrier.wait();
                f.forge_build(wt, target, script, &[])
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (i, out) in outputs.iter().enumerate() {
        assert!(
            out.status.success(),
            "worktree {} failed: {}",
            i + 1,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let runs = fs::read_to_string(&log).unwrap_or_default();
    let run_count = runs.lines().count();
    assert_eq!(run_count, 1, "expected 1 rustc invocation across 4 parallel worktrees, got {run_count}:\n{runs}");

    let stats = fs::read_to_string(f.store_root.join("v2/stats.log")).unwrap_or_default();
    let puts = stats.lines().filter(|l| l.starts_with("put\t")).count();
    let hits = stats.lines().filter(|l| l.starts_with("hit\t")).count();
    assert_eq!(puts, 1, "expected 1 store put, stats:\n{stats}");
    assert_eq!(hits, 3, "expected 3 store hits, stats:\n{stats}");
}

#[test]
fn failing_leader_recovers_cleanly_for_waiting_worktree() {
    let f = Fixture::new("recover");
    let worktrees = f.create_worktrees(2);
    let log = f.dir.join("rustc-runs.log");
    let gate = f.dir.join("fail-once-gate");
    let script = f.write_counting_rustc(&log, "0.3", Some(&gate));

    let barrier = Arc::new(Barrier::new(2));
    let outputs: Vec<Output> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (wt, target) in &worktrees {
            let barrier = barrier.clone();
            let f = &f;
            let script = &script;
            handles.push(s.spawn(move || {
                barrier.wait();
                f.forge_build(wt, target, script, &[])
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let successes = outputs.iter().filter(|o| o.status.success()).count();
    let failures = outputs.iter().filter(|o| !o.status.success()).count();
    assert_eq!(failures, 1, "exactly the failing leader should fail");
    assert_eq!(successes, 1, "waiting worktree must recover and compile cleanly");

    let runs = fs::read_to_string(&log).unwrap_or_default();
    assert_eq!(runs.lines().count(), 2, "expected 1 failed leader + 1 recovered compile:\n{runs}");
}

#[test]
fn single_flight_opt_out_disables_dedup() {
    let f = Fixture::new("optout");
    let worktrees = f.create_worktrees(2);
    let log = f.dir.join("rustc-runs.log");
    let script = f.write_counting_rustc(&log, "0.4", None);

    let barrier = Arc::new(Barrier::new(2));
    let outputs: Vec<Output> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (wt, target) in &worktrees {
            let barrier = barrier.clone();
            let f = &f;
            let script = &script;
            handles.push(s.spawn(move || {
                barrier.wait();
                f.forge_build(wt, target, script, &[("FORGE_SINGLE_FLIGHT", "0")])
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (i, out) in outputs.iter().enumerate() {
        assert!(out.status.success(), "wt {} failed: {}", i + 1, String::from_utf8_lossy(&out.stderr));
    }
    let runs = fs::read_to_string(&log).unwrap_or_default();
    assert_eq!(runs.lines().count(), 2, "FORGE_SINGLE_FLIGHT=0 should allow both builds to compile:\n{runs}");
}
