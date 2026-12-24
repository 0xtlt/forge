//! Cross-worktree single-flight compilation deduplication (`v2/inflight/<ab>/<k1>.lock`).
#![cfg(unix)]

mod common;

use common::{Sandbox, stderr};
use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Output;
use std::sync::{Arc, Barrier};

struct SfFixture {
    sb: Sandbox,
    home: PathBuf,
    store: PathBuf,
}

impl SfFixture {
    fn new(tag: &str) -> Self {
        let sb = Sandbox::new_canon(tag);
        let home = sb.home();
        fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();
        let store = home.join("store");
        Self { sb, home, store }
    }

    fn worktrees(&self, count: usize, lib_fn: impl Fn(usize) -> Vec<(&'static str, String)>) -> Vec<(PathBuf, PathBuf)> {
        (1..=count)
            .map(|i| {
                let wt = self.sb.join(format!("wt-{i}"));
                self.sb.write(wt.join("Cargo.toml"), "[package]\nname = \"sf_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
                for (rel, body) in lib_fn(i) {
                    self.sb.write(wt.join(rel), body);
                }
                (wt, self.sb.join(format!("target-{i}")))
            })
            .collect()
    }

    fn rustc_wrapper(&self, log: &Path, sleep: &str, fail_gate: Option<&Path>, clog: Option<(&Path, &Path)>) -> PathBuf {
        let extra = match (fail_gate, clog) {
            (Some(gate), _) => format!("  if mkdir {gate:?} 2>/dev/null; then sleep {sleep}; echo 'leader crash' >&2; exit 101; fi\n"),
            (None, Some((adir, cl))) => format!("  mkdir -p {adir:?}; m={adir:?}/running.$$; : > \"$m\"; sleep {sleep}; ls -1 {adir:?}/running.* 2>/dev/null | wc -l | tr -d ' ' >> {cl:?}; sleep {sleep}; rm -f \"$m\"\n"),
            _ => format!("  sleep {sleep}\n"),
        };
        let p = self.sb.join("bin/rustc");
        common::fake_script(&p, &format!(
            "is_target=0; prev=''\nfor a in \"$@\"; do [ \"$prev\" = --crate-name ] && [ \"$a\" = sf_demo ] && is_target=1; prev=\"$a\"; done\n\
             if [ \"$is_target\" = 1 ]; then printf '%s\\n' \"$$\" >> {log:?}\n{extra}fi\nexec {:?} \"$@\"",
            common::toolchain_rustc()
        ));
        p
    }

    fn run_parallel(&self, wts: &[(PathBuf, PathBuf)], rustc: &Path, extra_env: &[(&str, &str)]) -> Vec<Output> {
        let barrier = Arc::new(Barrier::new(wts.len()));
        std::thread::scope(|s| {
            let handles: Vec<_> = wts
                .iter()
                .map(|(wt, target)| {
                    let b = barrier.clone();
                    s.spawn(move || {
                        b.wait();
                        let mut cmd = common::forge_cmd(&self.home, wt, &["--llvm", "build", "--offline"], extra_env);
                        cmd.env("FORGE_STORE", &self.store)
                            .env("FORGE_RUSTC", rustc)
                            .env("CARGO_TARGET_DIR", target)
                            .env("FORGE_NO_PROBE_CACHE", "1");
                        cmd.output().unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }
}

fn peak_concurrency(path: &Path) -> usize {
    fs::read_to_string(path).unwrap_or_default().lines().filter_map(|l| l.trim().parse().ok()).max().unwrap_or(0)
}

#[test]
fn concurrent_worktrees_dedup_once_with_hardlink_restore_and_opt_out() {
    // 1. 4 concurrent worktrees in hardlink mode compile once, store 1 put + 3 hits, and share 0444 blob inode.
    let f = SfFixture::new("sf-dedup4");
    let wts = f.worktrees(4, |_| vec![("src/lib.rs", "pub fn compute(x: u64) -> u64 { x.wrapping_mul(31) }\n".into())]);
    let log = f.sb.join("runs.log");
    let rustc = f.rustc_wrapper(&log, "0.4", None, None);
    let outs = f.run_parallel(&wts, &rustc, &[("FORGE_STORE_LINK_MODE", "hardlink")]);
    for out in &outs {
        assert!(out.status.success(), "{}", stderr(out));
    }
    assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), 1);
    let stats = fs::read_to_string(f.store.join("v2/stats.log")).unwrap();
    assert_eq!((stats.lines().filter(|l| l.starts_with("put\t")).count(), stats.lines().filter(|l| l.starts_with("hit\t")).count()), (1, 3), "{stats}");

    fn walk_meta(dir: &Path, filter: &dyn Fn(&Path) -> bool, out: &mut Vec<fs::Metadata>) {
        for e in fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if let Ok(md) = fs::symlink_metadata(&p) {
                if md.is_dir() && p.file_name().is_none_or(|n| n != ".forge-ids") {
                    walk_meta(&p, filter, out);
                } else if md.is_file() && filter(&p) {
                    out.push(md);
                }
            }
        }
    }
    let mut blobs = Vec::new();
    walk_meta(&f.store.join("v2/blobs"), &|_| true, &mut blobs);
    let blob_inodes: HashSet<(u64, u64)> = blobs.iter().map(|m| (m.dev(), m.ino())).collect();
    let linked: Vec<_> = wts.iter().filter_map(|(_, t)| {
        let mut rlibs = Vec::new();
        walk_meta(t, &|p| p.extension().is_some_and(|x| x == "rlib"), &mut rlibs);
        rlibs.into_iter().find(|m| m.nlink() > 1 && (m.mode() & 0o333) == 0 && blob_inodes.contains(&(m.dev(), m.ino())))
    }).collect();
    let expect = if unsafe { libc::geteuid() == 0 } { 3 } else { 4 };
    assert_eq!(linked.len(), expect);
    assert!(linked.iter().all(|m| (m.dev(), m.ino()) == (linked[0].dev(), linked[0].ino()) && m.nlink() >= expect as u64 + 1));

    // 2. `FORGE_SINGLE_FLIGHT=0` disables dedup.
    let f2 = SfFixture::new("sf-optout");
    let wts2 = f2.worktrees(2, |_| vec![("src/lib.rs", "pub fn f() -> u64 { 1 }\n".into())]);
    let log2 = f2.sb.join("runs.log");
    let r2 = f2.rustc_wrapper(&log2, "0.4", None, None);
    for out in f2.run_parallel(&wts2, &r2, &[("FORGE_SINGLE_FLIGHT", "0")]) {
        assert!(out.status.success(), "{}", stderr(&out));
    }
    assert_eq!(fs::read_to_string(&log2).unwrap().lines().count(), 2);
}

#[test]
fn failing_leader_recovers_and_waiter_explains_submodule_miss() {
    // 1. Failing leader lets waiting worktree recover cleanly.
    let f = SfFixture::new("sf-recover");
    let wts = f.worktrees(2, |_| vec![("src/lib.rs", "pub fn f() -> u64 { 2 }\n".into())]);
    let log = f.sb.join("runs.log");
    let gate = f.sb.join("fail-gate");
    let rustc = f.rustc_wrapper(&log, "0.3", Some(&gate), None);
    let outs = f.run_parallel(&wts, &rustc, &[]);
    assert_eq!((outs.iter().filter(|o| o.status.success()).count(), outs.iter().filter(|o| !o.status.success()).count()), (1, 1));
    assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), 2);

    // 2. Waiter missing on divergent submodule explains miss by leader's sources.
    let f2 = SfFixture::new("sf-explain");
    let wts2 = f2.worktrees(2, |i| vec![
        ("src/lib.rs", "mod sub;\npub fn compute(x: u64) -> u64 { sub::val(x) }\n".into()),
        ("src/sub.rs", format!("pub fn val(x: u64) -> u64 {{ x.wrapping_add({}) }}\n", i + 10)),
    ]);
    let log2 = f2.sb.join("runs.log");
    let r2 = f2.rustc_wrapper(&log2, "1", None, None);
    let outs2 = f2.run_parallel(&wts2, &r2, &[("FORGE_SCHEDULER", "0"), ("FORGE_EXPLAIN_MISSES", "1")]);
    let errs: Vec<String> = outs2.iter().map(|o| { assert!(o.status.success(), "{}", stderr(o)); stderr(o) }).collect();
    assert_eq!(errs.iter().filter(|s| s.contains("nothing stored to compare with: sf_demo 0.1.0")).count(), 1, "{errs:?}");
    assert_eq!(errs.iter().filter(|s| s.contains("sources or env!() values: src/sub.rs changed")).count(), 1, "{errs:?}");
}

#[test]
fn divergent_failing_and_unshareable_crates_do_not_serialize_waiters() {
    let cases: &[(&str, bool, usize, fn(usize) -> Vec<(&'static str, String)>)] = &[
        ("div-root", true, 3, |i| vec![("src/lib.rs", format!("pub fn f(x: u64) -> u64 {{ x.wrapping_add({i}) }}\n"))]),
        ("div-sub", true, 2, |i| vec![("src/lib.rs", "mod sub;\npub fn f(x: u64) -> u64 { sub::v(x) }\n".into()), ("src/sub.rs", format!("pub fn v(x: u64) -> u64 {{ x + {i} }}\n"))]),
        ("compile-err", false, 2, |_| vec![("src/lib.rs", "pub fn broken() -> u64 { \"nope\" }\n".into())]),
        ("unshareable", true, 2, |_| vec![("src/lib.rs", "pub const D: &str = env!(\"CARGO_MANIFEST_DIR\");\n".into())]),
    ];
    for &(tag, expect_ok, min_peak, make_files) in cases {
        let f = SfFixture::new(tag);
        let wts = f.worktrees(4, make_files);
        let (log, adir, clog) = (f.sb.join("runs.log"), f.sb.join("active"), f.sb.join("conc.log"));
        let rustc = f.rustc_wrapper(&log, "0.25", None, Some((&adir, &clog)));
        for out in f.run_parallel(&wts, &rustc, &[("FORGE_SCHEDULER", "0")]) {
            assert_eq!(out.status.success(), expect_ok, "{tag}: {}", stderr(&out));
        }
        assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), 4, "{tag}");
        assert!(peak_concurrency(&clog) >= min_peak, "{tag}: peak={}", peak_concurrency(&clog));
    }
}
