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
        self.write_instrumented_rustc(log_file, sleep_secs, fail_first_gate, None, None)
    }

    fn write_instrumented_rustc(
        &self,
        log_file: &Path,
        sleep_secs: &str,
        fail_first_gate: Option<&Path>,
        active_dir: Option<&Path>,
        concurrency_log: Option<&Path>,
    ) -> PathBuf {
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
            None => match (active_dir, concurrency_log) {
                (Some(adir), Some(clog)) => format!(
                    "  mkdir -p {adir:?}\n\
                     \x20 marker={adir:?}/\"running.$$\"\n\
                     \x20 : > \"$marker\"\n\
                     \x20 sleep {sleep_secs}\n\
                     \x20 count=$(ls -1 {adir:?}/running.* 2>/dev/null | wc -l | tr -d ' ')\n\
                     \x20 printf '%s\\n' \"$count\" >> {clog:?}\n\
                     \x20 sleep {sleep_secs}\n\
                     \x20 rm -f \"$marker\"\n",
                    adir = adir,
                    clog = clog,
                ),
                _ => format!("  sleep {sleep_secs}\n"),
            },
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
fn four_concurrent_worktrees_hardlink_restore_dedups_once() {
    let f = Fixture::new("dedup4-hardlink");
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
                f.forge_build(wt, target, script, &[("FORGE_STORE_LINK_MODE", "hardlink")])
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
    assert_eq!(run_count, 1, "expected 1 rustc invocation across 4 parallel worktrees (hardlink), got {run_count}:\n{runs}");

    let stats = fs::read_to_string(f.store_root.join("v2/stats.log")).unwrap_or_default();
    let puts = stats.lines().filter(|l| l.starts_with("put\t")).count();
    let hits = stats.lines().filter(|l| l.starts_with("hit\t")).count();
    assert_eq!(puts, 1, "expected 1 store put, stats:\n{stats}");
    assert_eq!(hits, 3, "expected 3 store hits, stats:\n{stats}");
    if std::env::var_os("FORGE_STORE_NO_CLONE").is_none() {
        use std::os::unix::fs::MetadataExt;
        fn collect_files(dir: &Path, out: &mut Vec<fs::Metadata>) {
            for e in fs::read_dir(dir).into_iter().flatten().flatten() {
                let p = e.path();
                let Ok(md) = fs::symlink_metadata(&p) else {
                    continue;
                };
                if md.is_dir() {
                    collect_files(&p, out);
                } else if md.is_file() {
                    out.push(md);
                }
            }
        }
        let mut blobs = Vec::new();
        collect_files(&f.store_root.join("v2/blobs"), &mut blobs);
        let blob_inodes: std::collections::HashSet<(u64, u64)> =
            blobs.iter().map(|md| (md.dev(), md.ino())).collect();

        let mut linked = Vec::new();
        for (_, target) in &worktrees {
            let mut rlibs = Vec::new();
            fn collect_rlibs(dir: &Path, out: &mut Vec<fs::Metadata>) {
                for e in fs::read_dir(dir).into_iter().flatten().flatten() {
                    let p = e.path();
                    let Ok(md) = fs::symlink_metadata(&p) else {
                        continue;
                    };
                    if md.is_dir() && p.file_name().is_some_and(|n| n != ".forge-ids") {
                        collect_rlibs(&p, out);
                    } else if md.is_file() && p.extension().is_some_and(|x| x == "rlib") {
                        out.push(md);
                    }
                }
            }
            collect_rlibs(target, &mut rlibs);
            if let Some(md) = rlibs.into_iter().find(|md| {
                md.nlink() > 1
                    && (md.mode() & 0o333) == 0
                    && blob_inodes.contains(&(md.dev(), md.ino()))
            }) {
                linked.push(md);
            }
        }
        // Non-root ingest hard-links back the leader's `.rlib` into the store
        // as well, so all 4 worktrees share the single read-only store inode
        // (`nlink >= 5`: store + 4 worktrees). Root skips ingest link-back.
        let expected_linked = if unsafe { libc::geteuid() == 0 } { 3 } else { 4 };
        let expected_nlink = (expected_linked + 1) as u64;
        assert_eq!(
            linked.len(),
            expected_linked,
            "expected {expected_linked} worktrees with read-only hardlinked .rlib files matching a store blob (blobs={}), stats:\n{stats}",
            blob_inodes.len(),
        );
        let first = (linked[0].dev(), linked[0].ino());
        assert!(
            linked.iter().all(|md| (md.dev(), md.ino()) == first && md.nlink() >= expected_nlink),
            "expected all {expected_linked} .rlib files to share the same store blob inode (nlink >= {expected_nlink})"
        );
    }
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

fn max_concurrency(path: &Path) -> usize {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.trim().parse::<usize>().ok())
        .max()
        .unwrap_or(0)
}

#[test]
fn divergent_root_edits_compile_concurrently_without_serialization() {
    let f = Fixture::new("div-root");
    let worktrees = f.create_worktrees(4);
    for (i, (wt, _)) in worktrees.iter().enumerate() {
        write_file(
            &wt.join("src/lib.rs"),
            &format!("pub fn compute(x: u64) -> u64 {{ x.wrapping_add({}) }}\n", i + 1),
        );
    }
    let log = f.dir.join("rustc-runs.log");
    let active_dir = f.dir.join("active");
    let clog = f.dir.join("concurrency.log");
    let script = f.write_instrumented_rustc(&log, "0.25", None, Some(&active_dir), Some(&clog));

    let barrier = Arc::new(Barrier::new(4));
    let outputs: Vec<Output> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (wt, target) in &worktrees {
            let barrier = barrier.clone();
            let f = &f;
            let script = &script;
            handles.push(s.spawn(move || {
                barrier.wait();
                f.forge_build(wt, target, script, &[("FORGE_SCHEDULER", "0")])
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (i, out) in outputs.iter().enumerate() {
        assert!(out.status.success(), "wt {} failed: {}", i + 1, String::from_utf8_lossy(&out.stderr));
    }
    assert_eq!(fs::read_to_string(&log).unwrap_or_default().lines().count(), 4);
    let peak = max_concurrency(&clog);
    assert!(peak >= 3, "divergent root edits should compile concurrently immediately, peak concurrency was {peak}");
}

#[test]
fn divergent_submodule_edits_do_not_serialize_remaining_waiters() {
    let f = Fixture::new("div-sub");
    let worktrees = f.create_worktrees(4);
    for (i, (wt, _)) in worktrees.iter().enumerate() {
        // Identical root src/lib.rs so all 4 share one single-flight key,
        // but divergent submodule src/sub.rs so waiters miss on store restore.
        write_file(&wt.join("src/lib.rs"), "mod sub;\npub fn compute(x: u64) -> u64 { sub::val(x) }\n");
        write_file(&wt.join("src/sub.rs"), &format!("pub fn val(x: u64) -> u64 {{ x.wrapping_add({}) }}\n", i + 10));
    }
    let log = f.dir.join("rustc-runs.log");
    let active_dir = f.dir.join("active");
    let clog = f.dir.join("concurrency.log");
    let script = f.write_instrumented_rustc(&log, "0.25", None, Some(&active_dir), Some(&clog));

    let barrier = Arc::new(Barrier::new(4));
    let outputs: Vec<Output> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (wt, target) in &worktrees {
            let barrier = barrier.clone();
            let f = &f;
            let script = &script;
            handles.push(s.spawn(move || {
                barrier.wait();
                f.forge_build(wt, target, script, &[("FORGE_SCHEDULER", "0")])
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (i, out) in outputs.iter().enumerate() {
        assert!(out.status.success(), "wt {} failed: {}", i + 1, String::from_utf8_lossy(&out.stderr));
    }
    assert_eq!(fs::read_to_string(&log).unwrap_or_default().lines().count(), 4);
    // Leader compiles first (1), then the 3 waiters see `state=shared` + miss
    // and compile concurrently (peak >= 2, typically 3) instead of serializing 3x.
    let peak = max_concurrency(&clog);
    assert!(peak >= 2, "waiters with divergent submodule must compile concurrently, not serialize 3x (peak={peak})");
}

/// `--explain-misses` across single-flight: the waiter that misses after
/// the leader stored the unit (same key, other submodule sources) found the
/// key in its lookup after the wait, and explains its miss by the sources.
#[test]
fn a_waiter_explains_its_miss_by_the_leaders_sources() {
    let f = Fixture::new("explain");
    let worktrees = f.create_worktrees(2);
    for (i, (wt, _)) in worktrees.iter().enumerate() {
        write_file(&wt.join("src/lib.rs"), "mod sub;\npub fn compute(x: u64) -> u64 { sub::val(x) }\n");
        write_file(&wt.join("src/sub.rs"), &format!("pub fn val(x: u64) -> u64 {{ x.wrapping_add({}) }}\n", i + 10));
    }
    let log = f.dir.join("rustc-runs.log");
    // Long enough for the other build to start waiting on the leader.
    let script = f.write_counting_rustc(&log, "1", None);

    let barrier = Arc::new(Barrier::new(2));
    let outputs: Vec<Output> = std::thread::scope(|s| {
        let handles: Vec<_> = worktrees
            .iter()
            .map(|(wt, target)| {
                let (barrier, f, script) = (barrier.clone(), &f, &script);
                s.spawn(move || {
                    barrier.wait();
                    f.forge_build(wt, target, script, &[("FORGE_SCHEDULER", "0"), ("FORGE_EXPLAIN_MISSES", "1")])
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let stderr: Vec<String> = outputs.iter().map(|out| String::from_utf8_lossy(&out.stderr).into_owned()).collect();
    for (out, stderr) in outputs.iter().zip(&stderr) {
        assert!(out.status.success(), "{stderr}");
    }
    assert_eq!(fs::read_to_string(&log).unwrap_or_default().lines().count(), 2);
    let saying = |what: &str| stderr.iter().filter(|s| s.contains(what)).count();
    assert_eq!(saying("forge:      1  nothing stored to compare with: sf_demo 0.1.0\n"), 1, "{stderr:?}");
    assert_eq!(saying("forge:      1  sources or env!() values: src/sub.rs changed\n"), 1, "{stderr:?}");
}

#[test]
fn failing_crate_does_not_serialize_remaining_waiters() {
    let f = Fixture::new("fail-parallel");
    let worktrees = f.create_worktrees(4);
    for (wt, _) in &worktrees {
        write_file(&wt.join("src/lib.rs"), "pub fn broken() -> u64 { \"not_a_u64\" }\n");
    }
    let log = f.dir.join("rustc-runs.log");
    let active_dir = f.dir.join("active");
    let clog = f.dir.join("concurrency.log");
    let script = f.write_instrumented_rustc(&log, "0.25", None, Some(&active_dir), Some(&clog));

    let barrier = Arc::new(Barrier::new(4));
    let outputs: Vec<Output> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (wt, target) in &worktrees {
            let barrier = barrier.clone();
            let f = &f;
            let script = &script;
            handles.push(s.spawn(move || {
                barrier.wait();
                f.forge_build(wt, target, script, &[("FORGE_SCHEDULER", "0")])
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (i, out) in outputs.iter().enumerate() {
        assert!(!out.status.success(), "wt {} should fail compile error", i + 1);
    }
    assert_eq!(fs::read_to_string(&log).unwrap_or_default().lines().count(), 4);
    let peak = max_concurrency(&clog);
    assert!(peak >= 2, "waiters after state=failed must compile concurrently, not serialize (peak={peak})");
}

#[test]
fn unshareable_crate_does_not_serialize_remaining_waiters() {
    let f = Fixture::new("unshareable");
    let worktrees = f.create_worktrees(4);
    for (wt, _) in &worktrees {
        // Reading CARGO_MANIFEST_DIR marks the unit checkout-only (`state=unshareable`).
        write_file(&wt.join("src/lib.rs"), "pub const MANIFEST_DIR: &str = env!(\"CARGO_MANIFEST_DIR\");\n");
    }
    let log = f.dir.join("rustc-runs.log");
    let active_dir = f.dir.join("active");
    let clog = f.dir.join("concurrency.log");
    let script = f.write_instrumented_rustc(&log, "0.25", None, Some(&active_dir), Some(&clog));

    let barrier = Arc::new(Barrier::new(4));
    let outputs: Vec<Output> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (wt, target) in &worktrees {
            let barrier = barrier.clone();
            let f = &f;
            let script = &script;
            handles.push(s.spawn(move || {
                barrier.wait();
                f.forge_build(wt, target, script, &[("FORGE_SCHEDULER", "0")])
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (i, out) in outputs.iter().enumerate() {
        assert!(out.status.success(), "wt {} failed: {}", i + 1, String::from_utf8_lossy(&out.stderr));
    }
    assert_eq!(fs::read_to_string(&log).unwrap_or_default().lines().count(), 4);
    let peak = max_concurrency(&clog);
    assert!(peak >= 2, "waiters after state=unshareable must compile concurrently, not serialize (peak={peak})");
}
