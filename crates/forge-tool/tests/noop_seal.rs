//! End-to-end integration tests for Direct No-Op Seal (`FORGE_FAST_NOOP` / `FORGE_TURBO`).
//!
//! Verifies golden stderr parity, the two-phase lifecycle (build -> pending -> active -> hit),
//! `FORGE_TRACE=front` reporting `noop_seal_hit` without `cargo_wait`, all soundness invalidation
//! triggers, warning/vendored refusal, `FORGE_FAST_NOOP=shadow` + `FALSE_FRESH` in `forge doctor`,
//! and `FORGE_TURBO` overrides and child `rustc` env forwarding.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

fn wait_for_fs_settle() {
    std::thread::sleep(Duration::from_millis(if cfg!(target_os = "macos") { 5 } else { 40 }));
}

fn is_noop_hit(out: &Output) -> bool {
    common::stderr(out).contains("noop_seal_hit")
}

fn normalize_timing(stderr: &str) -> String {
    stderr
        .lines()
        .map(|l| match l.split_once("target(s) in ") {
            Some((prefix, _)) => format!("{prefix}target(s) in X.XXs\n"),
            None => format!("{l}\n"),
        })
        .collect()
}

fn active_seal_file(proj: &Path) -> PathBuf {
    fs::read_dir(proj.join("target/debug/.forge-noop"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|e| e.to_str()) == Some("seal"))
        .expect("expected active .seal file in .forge-noop/")
}

struct NoopSandbox {
    sb: common::Sandbox,
}

impl NoopSandbox {
    fn new(name: &str) -> Self {
        let sb = common::Sandbox::new(&format!("noop-{name}"));
        sb.write_crate("proj", "demo", "src/main.rs", "fn main() { println!(\"v1\"); }\n", "");
        fs::create_dir_all(sb.join("cargo_home")).unwrap();
        Self { sb }
    }

    fn root(&self) -> &Path { self.sb.path() }
    fn proj(&self) -> PathBuf { self.sb.join("proj") }
    fn home(&self) -> PathBuf { self.sb.home() }
    fn cargo_home(&self) -> PathBuf { self.sb.join("cargo_home") }
    fn write(&self, rel: &str, content: &str) { self.sb.write(self.proj().join(rel), content); }
    fn reset_seals(&self) { let _ = fs::remove_dir_all(self.proj().join("target/debug/.forge-noop")); }

    fn bin_path(&self, name: &str) -> PathBuf {
        let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
        self.proj().join("target/debug").join(file)
    }

    fn strip_term(cmd: &mut Command) {
        for v in ["NO_COLOR", "CLICOLOR", "CLICOLOR_FORCE", "TERM"] {
            cmd.env_remove(v);
        }
    }

    fn forge_cmd(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Command {
        let mut cmd = self.sb.forge_cmd(&self.proj(), args, &[]);
        Self::strip_term(&mut cmd);
        cmd.env("CARGO_HOME", self.cargo_home())
            .env("FORGE_NATIVE_CACHE", "0")
            .envs(extra_env.iter().copied());
        cmd
    }

    fn forge_raw(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        self.forge_cmd(args, extra_env).output().unwrap()
    }

    fn forge(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut full = args.to_vec();
        full.extend(["--llvm", "--offline"]);
        self.forge_raw(&full, extra_env)
    }

    fn cargo(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(common::toolchain_cargo());
        common::clean_env(&mut cmd);
        Self::strip_term(&mut cmd);
        cmd.args(args)
            .arg("--offline")
            .current_dir(self.proj())
            .env("RUSTC", common::toolchain_rustc())
            .env("CARGO_HOME", self.cargo_home())
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied())
            .output()
            .unwrap()
    }

    fn run_bin(&self, name: &str) -> String {
        let out = Command::new(self.bin_path(name)).output().unwrap();
        assert!(out.status.success(), "binary `{name}` failed: {}", common::stderr(&out));
        common::stdout(&out).trim().to_string()
    }

    fn warm_to_active_seal(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut env_on = extra_env.to_vec();
        env_on.extend([("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front,noop")]);
        let b0 = self.forge(args, &env_on);
        assert!(b0.status.success() && !is_noop_hit(&b0), "initial build: {}", common::stderr(&b0));
        wait_for_fs_settle();
        self.warm_clean_to_active_seal(args, extra_env)
    }

    fn warm_clean_to_active_seal(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut env_on = extra_env.to_vec();
        env_on.extend([("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front,noop")]);
        for phase in ["1st noop (pending)", "2nd noop (active)"] {
            let b = self.forge(args, &env_on);
            assert!(b.status.success() && !is_noop_hit(&b) && b.stdout.is_empty(), "{phase}: {}", common::combined(&b));
            wait_for_fs_settle();
        }
        let hit = self.forge(args, &env_on);
        let err = common::stderr(&hit);
        assert!(hit.status.success() && is_noop_hit(&hit) && !err.contains("cargo_wait") && hit.stdout.is_empty(), "3rd noop expected hit:\n{err}");
        hit
    }

    fn assert_misses(&self, args: &[&str], extra_env: &[(&str, &str)], why: &str) {
        let mut env = extra_env.to_vec();
        env.extend([("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
        let out = self.forge(args, &env);
        assert!(out.status.success(), "{why} build failed:\n{}", common::stderr(&out));
        assert!(!is_noop_hit(&out), "{why}: seal MUST miss:\n{}", common::stderr(&out));
    }

    fn rewarm(&self, args: &[&str], extra_env: &[(&str, &str)]) {
        self.reset_seals();
        wait_for_fs_settle();
        self.warm_clean_to_active_seal(args, extra_env);
    }
}

#[cfg(unix)]
fn copy_mtime(from: &fs::Metadata, to: &Path) {
    use std::os::unix::fs::MetadataExt;
    let times = [
        libc::timespec { tv_sec: from.atime() as libc::time_t, tv_nsec: from.atime_nsec() as libc::c_long },
        libc::timespec { tv_sec: from.mtime() as libc::time_t, tv_nsec: from.mtime_nsec() as libc::c_long },
    ];
    let cpath = std::ffi::CString::new(to.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), times.as_ptr(), 0) }, 0);
}

/// Advance past the `FNOOPSL1` header/metadata fields to the `entry_len` offset.
fn seal_entries_offset(payload: &[u8]) -> usize {
    assert!(payload.len() > 12 && &payload[..8] == b"FNOOPSL1");
    let mut pos = 8 + 4 + 1 + 8 + 32 + 32 + 64;
    let take_u32 = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes(payload[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let skip = |p: &mut usize| {
        let len = take_u32(p) as usize;
        *p += len;
    };
    for _ in 0..4 { skip(&mut pos); } // cwd, seal_path, profile_name, profile_desc
    for _ in 0..3 { for _ in 0..take_u32(&mut pos) { skip(&mut pos); } } // argv, locks, notes
    for _ in 0..take_u32(&mut pos) {
        skip(&mut pos);
        let has_val = payload[pos];
        pos += 1;
        if has_val == 1 { skip(&mut pos); }
    }
    pos
}

/// Strip watched entries from a valid `FNOOPSL1` seal and re-sign BLAKE3 so
/// shadow mode catches a simulated missing input (`FALSE_FRESH`).
fn poison_seal_clear_entries(bytes: &[u8]) -> Vec<u8> {
    let payload = &bytes[..bytes.len() - 32];
    let mut out = payload[..seal_entries_offset(payload)].to_vec();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(blake3::hash(&out).as_bytes());
    out
}

#[cfg(unix)]
fn decode_seal_paths(bytes: &[u8]) -> Vec<PathBuf> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let payload = &bytes[..bytes.len() - 32];
    let mut pos = seal_entries_offset(payload);
    let take_u32 = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes(payload[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let entry_len = take_u32(&mut pos);
    let mut entries = Vec::with_capacity(entry_len as usize);
    for _ in 0..entry_len {
        let len = take_u32(&mut pos) as usize;
        entries.push(PathBuf::from(OsStr::from_bytes(&payload[pos..pos + len])));
        pos += len;
        let tag = payload[pos];
        pos += 1 + if tag != 0 { 64 } else { 0 };
    }
    assert_eq!(pos, payload.len(), "seal decoder drifted from FNOOPSL1 layout");
    entries
}

#[test]
fn golden_stderr_parity_lifecycle_formats_and_ancestor_cargo_home() {
    let sb = NoopSandbox::new("golden-lifecycle");
    let plain_sb = NoopSandbox::new("golden-plain");
    assert!(plain_sb.cargo(&["build", "--color=never"], &[]).status.success());

    // 1. Warning parity (`FORGE_FAST_NOOP=0` vs `shadow`) and compile error parity (`0` vs `1`).
    sb.write("src/main.rs", "fn main() { let unused_var = 42; println!(\"hi\"); }\n");
    assert!(sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "0")]).status.success());
    let base_noop = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    let shadow_noop = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "shadow")]);
    assert!(base_noop.status.success() && shadow_noop.status.success() && shadow_noop.stdout.is_empty());
    assert_eq!(normalize_timing(&common::stderr(&base_noop)), normalize_timing(&common::stderr(&shadow_noop)));

    sb.write("src/main.rs", "fn main() { let x: u32 = \"bad\"; }\n");
    let err_off = sb.forge(&["check", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    let err_on = sb.forge(&["check", "--color=never"], &[("FORGE_FAST_NOOP", "1")]);
    assert!(!err_on.status.success() && err_off.status.code() == err_on.status.code() && err_on.stdout.is_empty());
    assert_eq!(normalize_timing(&common::stderr(&err_off)), normalize_timing(&common::stderr(&err_on)));

    // 2. Clean build lifecycle, exact Finished parity with plain cargo (plain & colored), check, release, quiet/verbose.
    sb.write("src/main.rs", "fn main() {}\n");
    let hit = sb.warm_to_active_seal(&["build", "--color=never"], &[]);
    let hit_err = common::stderr(&hit);
    assert!(hit_err.contains("    Finished `dev` profile [unoptimized + debuginfo] target(s) in "), "{hit_err}");
    assert!(hit_err.contains("forge: compiling with LLVM: --llvm"), "{hit_err}");

    let strip_forge = |out: &Output| -> String {
        common::stderr(out).lines().filter(|l| !l.starts_with("forge: ")).map(|l| format!("{l}\n")).collect()
    };
    for color in ["--color=never", "--color=always"] {
        if color == "--color=always" {
            let color_hit = sb.warm_clean_to_active_seal(&["build", color], &[]);
            assert!(common::stderr(&color_hit).contains("\x1b[1m\x1b[92m    Finished\x1b[0m `dev` profile"), "{:?}", common::stderr(&color_hit));
        }
        let forge_hit = sb.forge(&["build", color], &[("FORGE_FAST_NOOP", "1")]);
        let plain = plain_sb.cargo(&["build", color], &[]);
        assert!(forge_hit.status.success() && plain.status.success());
        assert_eq!(normalize_timing(&strip_forge(&forge_hit)), normalize_timing(&common::stderr(&plain)), "{color}");
    }

    let check_hit = sb.warm_to_active_seal(&["check", "--color=never"], &[]);
    assert!(common::stderr(&check_hit).contains("    Finished `dev` profile [unoptimized + debuginfo] target(s) in "));
    let rel_hit = sb.warm_to_active_seal(&["build", "--release", "--color=never"], &[]);
    assert!(common::stderr(&rel_hit).contains("    Finished `release` profile [optimized] target(s) in "));

    // `-q` and `CARGO_TERM_QUIET=true` suppress Finished; `CARGO_TERM_VERBOSE=true` bypasses seal; toggling =0 doesn't recompile.
    let _ = sb.warm_clean_to_active_seal(&["build", "-q"], &[]);
    let quiet = sb.forge(&["build", "-q"], &[("FORGE_FAST_NOOP", "1")]);
    assert!(quiet.status.success() && quiet.stderr.is_empty(), "{:?}", common::stderr(&quiet));

    let _ = sb.warm_clean_to_active_seal(&["build"], &[("CARGO_TERM_QUIET", "true")]);
    let q_env = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("CARGO_TERM_QUIET", "true")]);
    assert!(q_env.status.success() && !common::stderr(&q_env).contains("Finished"));
    sb.assert_misses(&["build"], &[("CARGO_TERM_VERBOSE", "true")], "CARGO_TERM_VERBOSE=true");

    let toggle = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    assert!(toggle.status.success() && !common::stderr(&toggle).contains("Compiling"));

    // 3. Ancestor `CARGO_HOME` (`.cargo/config.toml` above project) hits seal without cycle false-positive.
    let anc = NoopSandbox::new("ancestor-ch");
    let anc_ch = anc.root().join(".cargo");
    fs::create_dir_all(&anc_ch).unwrap();
    fs::write(anc_ch.join("config.toml"), "[build]\njobs = 2\n").unwrap();
    let ch = anc_ch.to_string_lossy().into_owned();
    assert!(is_noop_hit(&anc.warm_to_active_seal(&["build"], &[("CARGO_HOME", ch.as_str())])));
}

#[test]
fn invalidation_on_sources_targets_outputs_config_env_clean_and_lock() {
    let sb = NoopSandbox::new("invalidation-lifecycle");
    sb.warm_to_active_seal(&["build"], &[]);
    assert_eq!(sb.run_bin("demo"), "v1");

    // 1. Source edit, mtime-preserving in-place overwrite, and mtime-preserving inode swap.
    sb.write("src/main.rs", "fn main() { println!(\"v2\"); }\n");
    sb.assert_misses(&["build"], &[], "source edit");
    assert_eq!(sb.run_bin("demo"), "v2");

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let main_rs = sb.proj().join("src/main.rs");
        sb.rewarm(&["build"], &[]);
        let orig = fs::metadata(&main_rs).unwrap();
        sb.write("src/main.rs", "fn main() { println!(\"v3\"); }\n");
        copy_mtime(&orig, &main_rs);
        assert_eq!(fs::metadata(&main_rs).unwrap().len(), orig.len());
        sb.assert_misses(&["build"], &[], "mtime-preserving overwrite");

        sb.rewarm(&["build"], &[]);
        let orig2 = fs::metadata(&main_rs).unwrap();
        let swap = sb.proj().join("src/.main.rs.swap");
        fs::write(&swap, "fn main() { println!(\"v9\"); }\n").unwrap();
        copy_mtime(&orig2, &swap);
        fs::rename(&swap, &main_rs).unwrap();
        assert_ne!(fs::metadata(&main_rs).unwrap().ino(), orig2.ino());
        sb.assert_misses(&["build"], &[], "mtime-preserving inode swap");
    }

    // 2. Output binary deletion, backing binary deletion, truncated fingerprint, and plain cargo interference.
    sb.rewarm(&["build"], &[]);
    fs::remove_file(sb.bin_path("demo")).unwrap();
    sb.assert_misses(&["build"], &[], "delete uplifted binary");
    assert!(sb.bin_path("demo").is_file());

    sb.rewarm(&["build"], &[]);
    let bin_name = if cfg!(windows) { "demo.exe" } else { "demo" };
    let mut removed_backing = 0;
    if let Ok(hashes) = fs::read_dir(sb.proj().join("target/debug/build/demo")) {
        for h in hashes.flatten() {
            let p = h.path().join("out").join(bin_name);
            if p.is_file() { fs::remove_file(&p).unwrap(); removed_backing += 1; }
        }
    }
    if let Ok(deps) = fs::read_dir(sb.proj().join("target/debug/deps")) {
        for e in deps.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            let hit = if cfg!(windows) { n.starts_with("demo-") && n.ends_with(".exe") } else { n.starts_with("demo-") && !n.contains('.') };
            if hit && e.path().is_file() { fs::remove_file(e.path()).unwrap(); removed_backing += 1; }
        }
    }
    assert!(removed_backing > 0 && sb.bin_path("demo").is_file());
    sb.assert_misses(&["build"], &[], "delete backing binary");

    sb.rewarm(&["build"], &[]);
    let mut truncated = 0;
    let mut stack = vec![sb.proj().join("target/debug")];
    while let Some(dir) = stack.pop() {
        for e in fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() { stack.push(p); } else if p.file_name().and_then(|n| n.to_str()) == Some("bin-demo") {
                fs::write(&p, b"").unwrap();
                truncated += 1;
            }
        }
    }
    assert!(truncated > 0);
    sb.assert_misses(&["build"], &[], "truncated fingerprint");

    sb.rewarm(&["build"], &[]);
    wait_for_fs_settle();
    assert!(sb.cargo(&["build"], &[("CARGO_CACHE_RUSTC_INFO", "0")]).status.success());
    sb.assert_misses(&["build"], &[], "plain cargo with CARGO_CACHE_RUSTC_INFO=0");

    sb.rewarm(&["build"], &[]);
    assert!(sb.cargo(&["build"], &[("RUSTFLAGS", "-C debug-assertions=off")]).status.success());
    sb.assert_misses(&["build"], &[], "plain cargo with different RUSTFLAGS");

    // 3. Target auto-discovery (new bin + new test target).
    sb.rewarm(&["build"], &[]);
    sb.write("src/bin/extra.rs", "fn main() { println!(\"extra\"); }\n");
    sb.assert_misses(&["build"], &[], "add src/bin/extra.rs");
    assert_eq!(sb.run_bin("extra"), "extra");

    sb.warm_to_active_seal(&["build", "--all-targets"], &[]);
    sb.write("tests/new_test.rs", "#[test] fn ok() {}\n");
    sb.assert_misses(&["build", "--all-targets"], &[], "add tests/new_test.rs");

    // 4. Env var changes (`RUSTFLAGS` and custom env var), Cargo.toml, dev-dep manifest, .cargo/config.toml, rust-toolchain.toml, ancestor workspace.
    sb.rewarm(&["build"], &[]);
    sb.assert_misses(&["build"], &[("RUSTFLAGS", "-C debug-assertions=on")], "RUSTFLAGS change");
    sb.assert_misses(&["build"], &[("MY_CUSTOM_FLAG", "yes")], "custom env var");

    sb.write("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
    sb.write("helper/src/lib.rs", "pub fn help() -> u32 { 1 }\n");
    sb.write("Cargo.toml", "[package]\nname = \"demo\"\nversion = \"0.1.1\"\nedition = \"2021\"\n[dev-dependencies]\nhelper = { path = \"helper\" }\n");
    sb.assert_misses(&["build"], &[], "edit Cargo.toml");

    sb.rewarm(&["build"], &[]);
    sb.write("helper/Cargo.toml", "[package]\nname = \"helper\"\nversion = \"0.2.0\"\nedition = \"2021\"\n");
    sb.assert_misses(&["build"], &[], "edit [dev-dependencies] Cargo.toml");

    sb.rewarm(&["build"], &[]);
    sb.write(".cargo/config.toml", "[build]\njobs = 2\n");
    sb.assert_misses(&["build"], &[], "add .cargo/config.toml");

    // 5. Held Cargo lock falls back to Cargo, then `cargo clean` invalidates seal.
    sb.rewarm(&["build"], &[]);
    {
        use std::io::{BufRead, BufReader};
        use std::process::Stdio;
        use std::sync::mpsc;
        let lock_path = [".cargo-build-lock", ".cargo-lock"]
            .into_iter()
            .map(|n| sb.proj().join("target/debug").join(n))
            .find(|p| p.is_file())
            .expect("expected Cargo lock file");
        let lock_file = fs::File::options().read(true).write(true).open(&lock_path).unwrap();
        lock_file.lock().unwrap();
        let mut cmd = sb.forge_cmd(&["build", "--llvm", "--offline"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
        let mut child = cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let err_pipe = child.stderr.take().unwrap();
        let (tx, rx) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            let (mut out, mut sent, mut line, mut buf) = (String::new(), false, String::new(), BufReader::new(err_pipe));
            while buf.read_line(&mut line).unwrap_or(0) > 0 {
                if !sent && line.contains("Blocking waiting for file lock") { let _ = tx.send(()); sent = true; }
                out.push_str(&line);
                line.clear();
            }
            if !sent { let _ = tx.send(()); }
            out
        });
        let _ = rx.recv_timeout(Duration::from_secs(5));
        let _ = lock_file.unlock();
        drop(lock_file);
        let status = child.wait().unwrap();
        let stderr = reader.join().unwrap();
        assert!(status.success() && !stderr.contains("noop_seal_hit"), "held lock must fall back:\n{stderr}");
    }

    sb.rewarm(&["build"], &[]);
    assert!(sb.cargo(&["clean"], &[]).status.success());
    sb.assert_misses(&["build"], &[], "cargo clean");

    // 6. Adding `rust-toolchain.toml` and parent workspace `Cargo.toml` (Absent -> Present sentinels).
    sb.rewarm(&["build"], &[]);
    sb.write("rust-toolchain.toml", "[toolchain]\n");
    let after_tc = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(!is_noop_hit(&after_tc), "adding rust-toolchain.toml must miss");
    let _ = fs::remove_file(sb.proj().join("rust-toolchain.toml"));

    sb.rewarm(&["build"], &[]);
    fs::write(sb.root().join("Cargo.toml"), "[workspace]\nmembers = []\n").unwrap();
    let after_anc = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(!is_noop_hit(&after_anc), "creating parent workspace Cargo.toml must miss");
}

#[test]
fn build_script_and_compile_time_env_invalidation() {
    let sb = NoopSandbox::new("build-script-and-env");
    sb.write("config.txt", "cfg1");
    sb.write("assets/a.txt", "a1");
    sb.write("build.rs", r#"
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=config.txt");
    println!("cargo::rerun-if-changed=assets");
    println!("cargo::rerun-if-env-changed=BUILD_STAMP");
    let cfg = std::fs::read_to_string("config.txt").unwrap();
    let a = std::fs::read_to_string("assets/a.txt").unwrap();
    let mut names: Vec<_> = std::fs::read_dir("assets").unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    let stamp = std::env::var("BUILD_STAMP").unwrap_or_else(|_| "none".into());
    std::fs::write(format!("{}/meta.txt", std::env::var("OUT_DIR").unwrap()), format!("{cfg}|{a}|{}|{stamp}", names.join(","))).unwrap();
}
"#);
    sb.write("src/main.rs", r#"fn main() {
    println!("{}|{}|{}", include_str!(concat!(env!("OUT_DIR"), "/meta.txt")), env!("APP_REQ"), option_env!("APP_OPT").unwrap_or("none"));
}"#);

    let env1 = [("BUILD_STAMP", "s1"), ("APP_REQ", "r1")];
    sb.warm_to_active_seal(&["build"], &env1);
    assert_eq!(sb.run_bin("demo"), "cfg1|a1|a.txt|s1|r1|none");

    // 1. Edit rerun-if-changed=<file>, edit file inside rerun-if-changed=<dir>, add new file in dir.
    sb.write("config.txt", "cfg2");
    sb.assert_misses(&["build"], &env1, "edit rerun-if-changed file");
    assert_eq!(sb.run_bin("demo"), "cfg2|a1|a.txt|s1|r1|none");

    sb.rewarm(&["build"], &env1);
    sb.write("assets/a.txt", "a2");
    sb.assert_misses(&["build"], &env1, "edit file in rerun-if-changed dir");
    assert_eq!(sb.run_bin("demo"), "cfg2|a2|a.txt|s1|r1|none");

    sb.rewarm(&["build"], &env1);
    sb.write("assets/b.txt", "b1");
    sb.assert_misses(&["build"], &env1, "add file in rerun-if-changed dir");
    assert_eq!(sb.run_bin("demo"), "cfg2|a2|a.txt,b.txt|s1|r1|none");

    // 2. `rerun-if-env-changed`, `option_env!()` set/unset, and `env!()` change.
    sb.rewarm(&["build"], &env1);
    let env2 = [("BUILD_STAMP", "s2"), ("APP_REQ", "r1")];
    sb.assert_misses(&["build"], &env2, "rerun-if-env-changed");
    assert_eq!(sb.run_bin("demo"), "cfg2|a2|a.txt,b.txt|s2|r1|none");

    sb.rewarm(&["build"], &env2);
    let env3 = [("BUILD_STAMP", "s2"), ("APP_REQ", "r1"), ("APP_OPT", "t1")];
    sb.assert_misses(&["build"], &env3, "set option_env!()");
    assert_eq!(sb.run_bin("demo"), "cfg2|a2|a.txt,b.txt|s2|r1|t1");

    sb.rewarm(&["build"], &env3);
    let env4 = [("BUILD_STAMP", "s2"), ("APP_REQ", "r2"), ("APP_OPT", "t1")];
    sb.assert_misses(&["build"], &env4, "change env!()");
    assert_eq!(sb.run_bin("demo"), "cfg2|a2|a.txt,b.txt|s2|r2|t1");

    sb.rewarm(&["build"], &env4);
    sb.assert_misses(&["build"], &[("BUILD_STAMP", "s2"), ("APP_REQ", "r2")], "unset option_env!()");
    assert_eq!(sb.run_bin("demo"), "cfg2|a2|a.txt,b.txt|s2|r2|none");

    // 3. Legacy build script (no rerun-if-changed) watches package files.
    let legacy = NoopSandbox::new("legacy-build-script");
    legacy.write("build.rs", "fn main() {}\n");
    legacy.write("extra.dat", "one");
    legacy.warm_to_active_seal(&["build"], &[]);
    legacy.write("extra.dat", "two");
    legacy.assert_misses(&["build"], &[], "legacy build script package file edit");
}

#[test]
fn ineligible_units_refuse_to_seal_warnings_and_vendored() {
    let env = [("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front,noop")];
    let assert_never_seals = |sb: &NoopSandbox, expected_stderr: &str, check_after_first: bool| {
        for attempt in 0..4 {
            let out = sb.forge(&["build", "--color=never"], &env);
            let err = common::stderr(&out);
            assert!(out.status.success() && !is_noop_hit(&out), "attempt {attempt} must not seal:\n{err}");
            if !check_after_first || attempt >= 1 {
                assert!(err.contains(expected_stderr), "attempt {attempt} missing `{expected_stderr}`:\n{err}");
            }
            wait_for_fs_settle();
        }
    };

    // 1. Compiler warnings refuse to seal and are replayed every run.
    let sb_warn = NoopSandbox::new("warn-no-seal");
    sb_warn.write("src/main.rs", "fn main() { let never_used = 123; println!(\"ok\"); }\n");
    assert_never_seals(&sb_warn, "unused variable: `never_used`", false);

    // 2. Cargo manifest warnings refuse to seal and are replayed every run.
    let sb_manifest = NoopSandbox::new("manifest-warn");
    sb_manifest.write("Cargo.toml", "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\nbogus_unused_key = 1\n");
    assert_never_seals(&sb_manifest, "bogus_unused_key", false);

    // 3. Vendored directory source outside CARGO_HOME refuses to seal.
    let sb_vendor = NoopSandbox::new("vendored");
    sb_vendor.write("vendor/mydep/Cargo.toml", "[package]\nname = \"mydep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
    sb_vendor.write("vendor/mydep/src/lib.rs", "pub fn val() -> u32 { 7 }\n");
    sb_vendor.write("vendor/mydep/.cargo-checksum.json", "{\"files\":{},\"package\":null}\n");
    sb_vendor.write(".cargo/config.toml", "[source.crates-io]\nreplace-with = \"vendored-sources\"\n[source.vendored-sources]\ndirectory = \"vendor\"\n");
    sb_vendor.write("Cargo.toml", "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmydep = \"0.1.0\"\n");
    sb_vendor.write("src/main.rs", "fn main() { println!(\"{}\", mydep::val()); }\n");
    assert_never_seals(&sb_vendor, "vendored or non-CARGO_HOME external package", true);
    assert_eq!(sb_vendor.run_bin("demo"), "7");
}

#[test]
fn shadow_mode_poisoned_seal_doctor_and_multi_crate_workspace() {
    let sb = NoopSandbox::new("shadow-ws");
    let _ = fs::remove_dir_all(sb.proj().join("src"));
    sb.write("Cargo.toml", "[workspace]\nresolver = \"2\"\nmembers = [\"crates/corelib\", \"crates/app\"]\n");
    sb.write("crates/corelib/Cargo.toml", "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
    sb.write("crates/corelib/data/seed.txt", "seed-v1");
    sb.write("crates/corelib/build.rs", r#"
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=data/seed.txt");
    println!("cargo::rerun-if-changed=data");
    let v = std::fs::read_to_string("data/seed.txt").unwrap();
    std::fs::write(format!("{}/seed.txt", std::env::var("OUT_DIR").unwrap()), v).unwrap();
}
"#);
    sb.write("crates/corelib/src/lib.rs", "pub fn seed() -> &'static str { include_str!(concat!(env!(\"OUT_DIR\"), \"/seed.txt\")) }");
    sb.write("crates/app/Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ncorelib = { path = \"../corelib\" }\n");
    sb.write("crates/app/src/main.rs", "fn main() { println!(\"app:{}\", corelib::seed()); }\n");

    // 1. Clean shadow runs across cold -> pending -> active -> shadow produce 0 disagreements.
    for _ in 0..4 {
        let out = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "shadow")]);
        assert!(out.status.success() && out.stdout.is_empty(), "{}", common::stderr(&out));
        wait_for_fs_settle();
    }
    let shadow_log = sb.home().join("noop-shadow.log");
    assert!(!shadow_log.exists(), "unexpected disagreements: {:?}", fs::read_to_string(&shadow_log));
    assert_eq!(sb.run_bin("app"), "app:seed-v1");

    // 2. Poisoning the active seal + editing source triggers `FALSE_FRESH` logged & surfaced by `forge doctor`.
    let seal_file = active_seal_file(&sb.proj());
    let poisoned = poison_seal_clear_entries(&fs::read(&seal_file).unwrap());
    fs::write(&seal_file, poisoned).unwrap();
    sb.write("crates/app/src/main.rs", "fn main() { println!(\"poisoned:{}\", corelib::seed()); }\n");
    assert!(sb.forge(&["build"], &[("FORGE_FAST_NOOP", "shadow")]).status.success());
    let log_text = fs::read_to_string(&shadow_log).expect("expected FALSE_FRESH shadow log");
    assert!(log_text.contains("FALSE_FRESH"), "{log_text}");
    let doc = sb.forge_raw(&["doctor"], &[]);
    let doc_out = common::stdout(&doc);
    assert!(doc_out.contains("noop-seal") && doc_out.contains("shadow disagreement"), "{doc_out}");

    // 3. `FORGE_TURBO=true` hits fast-path on multi-crate workspace, invalidates on member build.rs input edit, and encodes watched paths.
    sb.reset_seals();
    wait_for_fs_settle();
    let turbo_env = [("FORGE_TURBO", "true"), ("FORGE_TRACE", "front,noop")];
    let mut hit = false;
    for _ in 0..4 {
        let out = sb.forge(&["build"], &turbo_env);
        assert!(out.status.success(), "{}", common::stderr(&out));
        if is_noop_hit(&out) { hit = true; break; }
        wait_for_fs_settle();
    }
    assert!(hit, "expected FORGE_TURBO=true hit on multi-crate workspace");

    #[cfg(unix)]
    {
        let watched = decode_seal_paths(&fs::read(active_seal_file(&sb.proj())).unwrap());
        assert!(watched.iter().any(|p| p.ends_with("crates/corelib/data/seed.txt")));
        assert!(watched.iter().any(|p| p.ends_with("crates/app/src/main.rs")));
    }

    sb.write("crates/corelib/data/seed.txt", "seed-v2");
    let after = sb.forge(&["build"], &turbo_env);
    assert!(after.status.success() && !is_noop_hit(&after));
    assert_eq!(sb.run_bin("app"), "poisoned:seed-v2");
}

#[test]
fn forge_turbo_overrides_doctor_and_rustc_env() {
    let sb = NoopSandbox::new("turbo-mode");

    // 1. `FORGE_TURBO=true|1|TRUE` hits seal without `cargo_wait`.
    for val in ["true", "1", "TRUE"] {
        let env = [("FORGE_TURBO", val), ("FORGE_TRACE", "front,noop")];
        let mut hit = None;
        for _ in 0..4 {
            let out = sb.forge(&["build"], &env);
            assert!(out.status.success(), "FORGE_TURBO={val}:\n{}", common::stderr(&out));
            if is_noop_hit(&out) { hit = Some(out); break; }
            wait_for_fs_settle();
        }
        let hit = hit.unwrap_or_else(|| panic!("expected hit under FORGE_TURBO={val}"));
        assert!(!common::stderr(&hit).contains("cargo_wait"));
    }

    // 2. Explicit `FORGE_FAST_NOOP=0` overrides `FORGE_TURBO=true`; `FORGE_TURBO=0|false` stays off without recompile.
    let ovr = sb.forge(&["build"], &[("FORGE_TURBO", "true"), ("FORGE_FAST_NOOP", "0"), ("FORGE_TRACE", "front")]);
    assert!(ovr.status.success() && !is_noop_hit(&ovr));
    for off in ["0", "false"] {
        let out = sb.forge(&["build", "--color=never"], &[("FORGE_TURBO", off), ("FORGE_TRACE", "front")]);
        assert!(out.status.success() && !is_noop_hit(&out) && !common::stderr(&out).contains("Compiling"));
    }

    // 3. Source edit invalidates turbo seal; `forge doctor` surfaces turbo state & overrides.
    sb.write("src/main.rs", "fn main() { println!(\"turbo-v2\"); }\n");
    let after_edit = sb.forge(&["build"], &[("FORGE_TURBO", "true"), ("FORGE_TRACE", "front")]);
    assert!(after_edit.status.success() && !is_noop_hit(&after_edit));
    assert_eq!(sb.run_bin("demo"), "turbo-v2");

    let doc_on = common::stdout(&sb.forge_raw(&["doctor"], &[("FORGE_TURBO", "true")]));
    assert!(doc_on.contains("pass  turbo      on (FORGE_FAST_NOOP=1, FORGE_CGU_CACHE=1, FORGE_LINKER=auto)"), "{doc_on}");
    let doc_ovr = common::stdout(&sb.forge_raw(
        &["doctor"],
        &[("FORGE_TURBO", "true"), ("FORGE_FAST_NOOP", "0"), ("FORGE_CGU_CACHE", "0"), ("FORGE_LINKER", "lld")],
    ));
    assert!(doc_ovr.contains("FORGE_FAST_NOOP=0 [override]") && doc_ovr.contains("FORGE_CGU_CACHE=0 [override]") && doc_ovr.contains("FORGE_LINKER="), "{doc_ovr}");
    assert!(!common::stdout(&sb.forge_raw(&["doctor"], &[("FORGE_TURBO", "0")])).contains("pass  turbo"));

    // 4. Child `rustc` never sees `FORGE_TURBO`, receives `FORGE_CGU_CACHE=1`, and honors explicit overrides.
    #[cfg(unix)]
    {
        let spy_log = sb.root().join("rustc-env.log");
        let spy_bin = sb.root().join("spy-bin/rustc");
        common::fake_script(
            &spy_bin,
            &format!(
                "case \" $* \" in\n  *' --crate-name '*) printf 'TURBO=%s CGU=%s\\n' \"${{FORGE_TURBO-<unset>}}\" \"${{FORGE_CGU_CACHE-<unset>}}\" >> '{}' ;;\nesac\nexec '{}' \"$@\"",
                spy_log.display(),
                common::toolchain_rustc().display(),
            ),
        );
        let spy_str = spy_bin.to_string_lossy().into_owned();
        for (i, (extra, expected)) in [
            (&[("FORGE_TURBO", "true"), ("FORGE_FAST_NOOP", "0")][..], "TURBO=<unset> CGU=1"),
            (&[("FORGE_TURBO", "true"), ("FORGE_FAST_NOOP", "0"), ("FORGE_CGU_CACHE", "0")], "TURBO=<unset> CGU=0"),
            (&[("FORGE_TURBO", "true"), ("FORGE_FAST_NOOP", "0"), ("FORGE_CGU_CACHE", "verify")], "TURBO=<unset> CGU=verify"),
            (&[("FORGE_TURBO", "0")], "TURBO=<unset> CGU=<unset>"),
        ]
        .into_iter()
        .enumerate()
        {
            sb.write("src/main.rs", &format!("fn main() {{ println!(\"spy-{i}\"); }}\n"));
            let _ = fs::remove_file(&spy_log);
            let mut env = vec![("FORGE_RUSTC", spy_str.as_str()), ("FORGE_NO_PROBE_CACHE", "1")];
            env.extend_from_slice(extra);
            let out = sb.forge(&["check"], &env);
            assert!(out.status.success(), "spy {i}:\n{}", common::stderr(&out));
            let log = fs::read_to_string(&spy_log).unwrap_or_default();
            assert!(!log.is_empty() && log.lines().all(|l| l == expected), "spy {i} expected `{expected}`:\n{log}");
        }
    }
}
