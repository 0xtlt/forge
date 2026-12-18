//! End-to-end integration tests for Phase 2: Direct No-Op Seal (`FORGE_FAST_NOOP`).
//!
//! Tests run real `cargo` and `forge` binaries against real temporary projects
//! to verify:
//! - Golden stderr parity with JSON injection active (warnings, errors, `-q`, colors)
//! - Two-phase lifecycle: build -> 1st no-op (pending) -> 2nd no-op (active) -> 3rd no-op (hit)
//! - `FORGE_TRACE=front` reports `noop_seal_hit` with `cargo_wait` absent on hits
//! - Every soundness corner case misses the seal and falls back to Cargo:
//!   - Plain `cargo build` with `CARGO_CACHE_RUSTC_INFO=0`
//!   - Interrupted/truncated fingerprint or output
//!   - Editing `.rs` source (including mtime-preserving overwrite on Unix)
//!   - Adding `src/bin/extra.rs` or `tests/new_test.rs` (target auto-discovery)
//!   - Deleting an output binary in `target/debug/`
//!   - Editing `Cargo.toml`, adding `.cargo/config.toml`, adding `rust-toolchain.toml`
//!   - Changing `RUSTFLAGS` or any custom environment variable
//!   - Editing a `build.rs` `rerun-if-changed` file or directory entry
//!   - Units with compiler warnings (refused to seal; warnings still replayed)
//!   - `FORGE_FAST_NOOP=shadow` (0 disagreements on clean runs; logs `FALSE_FRESH`
//!     and surfaces in `forge doctor` when a seal is artificially poisoned)
//!   - `cargo clean` invalidates the seal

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

/// Sleep briefly on filesystems with coarse timestamp ticks (Linux ext4/Windows NTFS)
/// so files written right before a build are strictly settled before `run_started`.
fn wait_for_fs_settle() {
    if !cfg!(target_os = "macos") {
        std::thread::sleep(Duration::from_millis(40));
    } else {
        std::thread::sleep(Duration::from_millis(5));
    }
}

struct Sandbox {
    root: PathBuf,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "forge-noop-seal-{}-{}-{name}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&root);
        let proj = root.join("proj");
        fs::create_dir_all(proj.join("src")).unwrap();
        fs::create_dir_all(root.join("home")).unwrap();
        fs::create_dir_all(root.join("cargo_home")).unwrap();
        fs::write(
            proj.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            proj.join("src/main.rs"),
            "fn main() { println!(\"v1\"); }\n",
        )
        .unwrap();
        Self { root }
    }

    fn proj(&self) -> PathBuf {
        self.root.join("proj")
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn cargo_home(&self) -> PathBuf {
        self.root.join("cargo_home")
    }

    fn bin_path(&self, name: &str) -> PathBuf {
        let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
        self.proj().join("target/debug").join(file)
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
        cmd.env_remove("NO_COLOR");
        cmd.env_remove("CLICOLOR");
        cmd.env_remove("CLICOLOR_FORCE");
        cmd.env_remove("TERM");
    }

    fn forge_cmd(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Command {
        let mut cmd = Command::new(FORGE);
        Self::clean_env(&mut cmd);
        cmd.args(args)
            .current_dir(self.proj())
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.home())
            .env("CARGO_HOME", self.cargo_home())
            .env("FORGE_NATIVE_CACHE", "0")
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied());
        cmd
    }

    fn forge_raw(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        self.forge_cmd(args, extra_env).output().unwrap()
    }

    fn forge(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut full = args.to_vec();
        full.push("--llvm");
        full.push("--offline");
        self.forge_raw(&full, extra_env)
    }

    fn cargo(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO"));
        Self::clean_env(&mut cmd);
        cmd.args(args)
            .arg("--offline")
            .current_dir(self.proj())
            .env("RUSTC", toolchain_rustc())
            .env("CARGO_HOME", self.cargo_home())
            .env("CARGO_NET_OFFLINE", "true")
            .envs(extra_env.iter().copied())
            .output()
            .unwrap()
    }

    fn run_bin(&self, name: &str) -> String {
        let out = Command::new(self.bin_path(name)).output().unwrap();
        assert!(
            out.status.success(),
            "binary `{name}` failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    /// Drive a build from a dirty/cold state through the full 2-phase seal
    /// lifecycle: build -> 1st no-op (pending) -> 2nd no-op (active) -> 3rd no-op (hit).
    fn warm_to_active_seal(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut env_on = extra_env.to_vec();
        env_on.push(("FORGE_FAST_NOOP", "1"));
        env_on.push(("FORGE_TRACE", "front,noop"));

        // 0. Initial build (compiles)
        let b0 = self.forge(args, &env_on);
        assert!(b0.status.success(), "initial build failed: {}", String::from_utf8_lossy(&b0.stderr));
        assert!(!is_noop_hit(&b0), "initial build must not hit seal");
        wait_for_fs_settle();

        self.warm_clean_to_active_seal(args, extra_env)
    }

    /// Starting from an already-up-to-date build with no seal for `args`,
    /// verify the exact 2-phase lifecycle: 1st no-op (pending) -> 2nd no-op
    /// (promotes active) -> 3rd no-op (fast-path hit!).
    fn warm_clean_to_active_seal(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut env_on = extra_env.to_vec();
        env_on.push(("FORGE_FAST_NOOP", "1"));
        env_on.push(("FORGE_TRACE", "front,noop"));

        // 1. 1st clean no-op -> writes pending seal
        let b1 = self.forge(args, &env_on);
        assert!(b1.status.success(), "1st noop failed: {}", String::from_utf8_lossy(&b1.stderr));
        assert!(!is_noop_hit(&b1), "1st noop writes pending seal, must not hit yet");
        assert!(b1.stdout.is_empty(), "must never leak Cargo JSON to stdout: {}", String::from_utf8_lossy(&b1.stdout));
        wait_for_fs_settle();

        // 2. 2nd clean no-op -> verifies I_pre == I_post and promotes to active
        let b2 = self.forge(args, &env_on);
        assert!(b2.status.success(), "2nd noop failed: {}", String::from_utf8_lossy(&b2.stderr));
        assert!(!is_noop_hit(&b2), "2nd noop promotes pending -> active, must not hit yet");
        assert!(b2.stdout.is_empty(), "must never leak Cargo JSON to stdout: {}", String::from_utf8_lossy(&b2.stdout));
        wait_for_fs_settle();

        // 3. 3rd clean no-op -> hits active seal!
        let b3 = self.forge(args, &env_on);
        assert!(b3.status.success(), "3rd noop failed: {}", String::from_utf8_lossy(&b3.stderr));
        assert!(
            is_noop_hit(&b3),
            "expected noop_seal_hit on 3rd no-op;\n--- b1 stderr ---\n{}\n--- b2 stderr ---\n{}\n--- b3 stderr ---\n{}",
            String::from_utf8_lossy(&b1.stderr),
            String::from_utf8_lossy(&b2.stderr),
            String::from_utf8_lossy(&b3.stderr),
        );
        assert!(
            !String::from_utf8_lossy(&b3.stderr).contains("cargo_wait"),
            "fast-path hit must not spawn Cargo (cargo_wait should be absent):\n{}",
            String::from_utf8_lossy(&b3.stderr)
        );
        assert!(b3.stdout.is_empty(), "hit must produce empty stdout");
        b3
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn is_noop_hit(out: &Output) -> bool {
    let err = String::from_utf8_lossy(&out.stderr);
    err.contains("noop_seal_hit")
}

fn normalize_timing(stderr: &str) -> String {
    let mut out = String::new();
    for line in stderr.lines() {
        if let Some((prefix, _)) = line.split_once("target(s) in ") {
            out.push_str(prefix);
            out.push_str("target(s) in X.XXs\n");
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

#[test]
fn golden_stderr_parity_with_json_injection() {
    let sb = Sandbox::new("golden-stderr");

    // 1. Warnings parity (FORGE_FAST_NOOP=0 vs shadow vs 1, colors off)
    fs::write(
        sb.proj().join("src/main.rs"),
        "fn main() { let unused_var = 42; println!(\"hi\"); }\n",
    )
    .unwrap();
    let baseline_build = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    assert!(baseline_build.status.success());
    let baseline_noop = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    assert!(baseline_noop.status.success());
    let shadow_noop = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "shadow")]);
    assert!(shadow_noop.status.success());
    assert!(shadow_noop.stdout.is_empty(), "JSON leaked to stdout: {:?}", String::from_utf8_lossy(&shadow_noop.stdout));
    assert_eq!(
        normalize_timing(&String::from_utf8_lossy(&baseline_noop.stderr)),
        normalize_timing(&String::from_utf8_lossy(&shadow_noop.stderr)),
        "stderr mismatch with warnings"
    );

    // 2. Compile error parity
    fs::write(sb.proj().join("src/main.rs"), "fn main() { let x: u32 = \"bad\"; }\n").unwrap();
    let err_off = sb.forge(&["check", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    let err_on = sb.forge(&["check", "--color=never"], &[("FORGE_FAST_NOOP", "1")]);
    assert_eq!(err_off.status.code(), err_on.status.code());
    assert!(!err_on.status.success());
    assert!(err_on.stdout.is_empty(), "JSON leaked on error");
    assert_eq!(
        normalize_timing(&String::from_utf8_lossy(&err_off.stderr)),
        normalize_timing(&String::from_utf8_lossy(&err_on.stderr)),
        "stderr mismatch on compile error"
    );

    // 3. Quiet mode (`-q`) parity on fast-path hit
    fs::write(sb.proj().join("src/main.rs"), "fn main() {}\n").unwrap();
    let _hit = sb.warm_to_active_seal(&["build", "-q"], &[]);
    let quiet_hit = sb.forge(&["build", "-q"], &[("FORGE_FAST_NOOP", "1")]);
    assert!(quiet_hit.status.success());
    assert!(
        quiet_hit.stderr.is_empty(),
        "expected empty stderr on `-q` hit, got: {:?}",
        String::from_utf8_lossy(&quiet_hit.stderr)
    );
}

#[test]
fn lifecycle_fast_path_hit_and_finished_format() {
    let sb = Sandbox::new("lifecycle-hit");

    // Dev build lifecycle + Finished format
    let hit = sb.warm_to_active_seal(&["build", "--color=never"], &[]);
    let err = String::from_utf8_lossy(&hit.stderr);
    assert!(
        err.contains("    Finished `dev` profile [unoptimized + debuginfo] target(s) in "),
        "unexpected dev Finished line:\n{err}"
    );
    assert!(
        err.contains("forge: compiling with LLVM: --llvm"),
        "expected replayed Forge note:\n{err}"
    );

    // Colored Finished line (build is already up to date, new key because of --color=always)
    let hit_color = sb.warm_clean_to_active_seal(&["build", "--color=always"], &[]);
    let err_color = String::from_utf8_lossy(&hit_color.stderr);
    assert!(
        err_color.contains("\x1b[1m\x1b[92m    Finished\x1b[0m `dev` profile [unoptimized + debuginfo] target(s) in "),
        "unexpected colored Finished line:\n{err_color:?}"
    );

    // `forge check` fast-path hit
    let check_hit = sb.warm_to_active_seal(&["check", "--color=never"], &[]);
    let check_err = String::from_utf8_lossy(&check_hit.stderr);
    assert!(
        check_err.contains("    Finished `dev` profile [unoptimized + debuginfo] target(s) in "),
        "unexpected check Finished line:\n{check_err}"
    );

    // Release build Finished format
    let rel_hit = sb.warm_to_active_seal(&["build", "--release", "--color=never"], &[]);
    let rel_err = String::from_utf8_lossy(&rel_hit.stderr);
    assert!(
        rel_err.contains("    Finished `release` profile [optimized] target(s) in "),
        "unexpected release Finished line:\n{rel_err}"
    );

    // Toggling FORGE_FAST_NOOP between 0, shadow, and 1 must NEVER trigger a recompile
    let toggle_off = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "0")]);
    assert!(toggle_off.status.success());
    assert!(
        !String::from_utf8_lossy(&toggle_off.stderr).contains("Compiling"),
        "toggling FORGE_FAST_NOOP=0 caused recompile:\n{}",
        String::from_utf8_lossy(&toggle_off.stderr)
    );
}

#[test]
fn plain_cargo_with_disabled_rustc_info_cache_invalidates_seal() {
    let sb = Sandbox::new("plain-cargo-1504");
    sb.warm_to_active_seal(&["build"], &[]);

    // Plain `cargo build` with CARGO_CACHE_RUSTC_INFO=0 modifies outputs and
    // fingerprints (defeats #1504's `.rustc_info.json` blind spot!).
    wait_for_fs_settle();
    let plain = sb.cargo(&["build"], &[("CARGO_CACHE_RUSTC_INFO", "0")]);
    assert!(plain.status.success(), "plain cargo failed: {}", String::from_utf8_lossy(&plain.stderr));

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after plain cargo build with CARGO_CACHE_RUSTC_INFO=0:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn truncated_fingerprint_invalidates_seal() {
    let sb = Sandbox::new("truncated-fp");
    sb.warm_to_active_seal(&["build"], &[]);

    // Simulate a plain `cargo` killed mid-run that truncated a unit's hash file
    // in place (Cargo's "Truncate instead of delete").
    let mut truncated = 0usize;
    let mut stack = vec![sb.proj().join("target/debug")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().and_then(|n| n.to_str()) == Some("bin-demo") {
                fs::write(&p, b"").unwrap();
                truncated += 1;
            }
        }
    }
    assert!(truncated > 0, "expected to find at least one bin-demo fingerprint hash file");

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after truncated fingerprint:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn source_edit_and_mtime_preserving_overwrite_invalidate_seal() {
    let sb = Sandbox::new("source-edit");
    sb.warm_to_active_seal(&["build"], &[]);
    assert_eq!(sb.run_bin("demo"), "v1");

    // 1. Standard edit
    let main_rs = sb.proj().join("src/main.rs");
    fs::write(&main_rs, "fn main() { println!(\"v2\"); }\n").unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss after editing src/main.rs");
    assert_eq!(sb.run_bin("demo"), "v2");

    // 2. Re-warm to active seal, then overwrite src/main.rs preserving exact
    //    length AND exact mtime (on Unix `ctime` still advances!).
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        wait_for_fs_settle();
        sb.warm_clean_to_active_seal(&["build"], &[]);
        let orig_md = fs::metadata(&main_rs).unwrap();
        let orig_atime = libc::timespec {
            tv_sec: orig_md.atime() as libc::time_t,
            tv_nsec: orig_md.atime_nsec() as libc::c_long,
        };
        let orig_mtime = libc::timespec {
            tv_sec: orig_md.mtime() as libc::time_t,
            tv_nsec: orig_md.mtime_nsec() as libc::c_long,
        };
        // Same byte length ("v2" -> "v3")
        fs::write(&main_rs, "fn main() { println!(\"v3\"); }\n").unwrap();
        let cpath = std::ffi::CString::new(main_rs.to_str().unwrap()).unwrap();
        let times = [orig_atime, orig_mtime];
        let rc = unsafe { libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), times.as_ptr(), 0) };
        assert_eq!(rc, 0, "utimensat failed");
        let after_md = fs::metadata(&main_rs).unwrap();
        assert_eq!(after_md.len(), orig_md.len());
        assert_eq!((after_md.mtime(), after_md.mtime_nsec()), (orig_md.mtime(), orig_md.mtime_nsec()));

        let after_mtime = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
        assert!(after_mtime.status.success());
        assert!(
            !is_noop_hit(&after_mtime),
            "seal MUST miss on mtime-preserving overwrite (ctime changed):\n{}",
            String::from_utf8_lossy(&after_mtime.stderr)
        );
    }
}

#[test]
fn target_autodiscovery_new_bin_and_test_invalidate_seal() {
    let sb = Sandbox::new("autodiscovery");
    sb.warm_to_active_seal(&["build"], &[]);

    // Adding `src/bin/extra.rs` must invalidate the seal via dir identity / Absent sentinel!
    fs::create_dir_all(sb.proj().join("src/bin")).unwrap();
    fs::write(sb.proj().join("src/bin/extra.rs"), "fn main() { println!(\"extra\"); }\n").unwrap();

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss when src/bin/extra.rs is added");
    assert_eq!(sb.run_bin("extra"), "extra");

    // Re-warm with `--all-targets` and add `tests/new_test.rs`
    sb.warm_to_active_seal(&["build", "--all-targets"], &[]);
    fs::create_dir_all(sb.proj().join("tests")).unwrap();
    fs::write(sb.proj().join("tests/new_test.rs"), "#[test] fn ok() {}\n").unwrap();

    let after_test = sb.forge(&["build", "--all-targets"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after_test.status.success());
    assert!(!is_noop_hit(&after_test), "seal MUST miss when tests/new_test.rs is added");
}

#[test]
fn deleting_output_binary_invalidates_seal() {
    let sb = Sandbox::new("delete-output");
    sb.warm_to_active_seal(&["build"], &[]);
    assert!(sb.bin_path("demo").is_file());

    fs::remove_file(sb.bin_path("demo")).unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss after output binary is deleted");
    assert!(sb.bin_path("demo").is_file(), "output binary must be recreated");
}

#[test]
fn manifest_cargo_config_and_toolchain_changes_invalidate_seal() {
    let sb = Sandbox::new("config-changes");

    // 1. Editing Cargo.toml
    sb.warm_to_active_seal(&["build"], &[]);
    fs::write(
        sb.proj().join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.1\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let after_toml = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after_toml.status.success());
    assert!(!is_noop_hit(&after_toml), "seal MUST miss after editing Cargo.toml");

    // 2. Adding .cargo/config.toml
    wait_for_fs_settle();
    sb.warm_clean_to_active_seal(&["build"], &[]);
    fs::create_dir_all(sb.proj().join(".cargo")).unwrap();
    fs::write(sb.proj().join(".cargo/config.toml"), "[build]\njobs = 2\n").unwrap();
    let after_cfg = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after_cfg.status.success());
    assert!(!is_noop_hit(&after_cfg), "seal MUST miss after adding .cargo/config.toml");

    // 3. Adding rust-toolchain.toml (Absent sentinel -> Present)
    // Note: `after_cfg` was already a clean no-op that wrote a pending seal for the new config,
    // so promote pending -> active -> hit by running two more no-ops or cleaning `.forge-noop`.
    let _ = fs::remove_dir_all(sb.proj().join("target/debug/.forge-noop"));
    wait_for_fs_settle();
    sb.warm_clean_to_active_seal(&["build"], &[]);
    fs::write(sb.proj().join("rust-toolchain.toml"), "[toolchain]\n").unwrap();
    let after_tc = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(!is_noop_hit(&after_tc), "seal MUST miss after adding rust-toolchain.toml");
}

#[test]
fn env_var_changes_invalidate_seal() {
    let sb = Sandbox::new("env-changes");
    sb.warm_to_active_seal(&["build"], &[]);

    // Changing RUSTFLAGS
    let after_rf = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("RUSTFLAGS", "-C debug-assertions=on")],
    );
    assert!(after_rf.status.success());
    assert!(!is_noop_hit(&after_rf), "seal MUST miss when RUSTFLAGS changes");

    // Changing any custom env var
    let after_custom = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front"), ("MY_CUSTOM_FLAG", "yes")],
    );
    assert!(after_custom.status.success());
    assert!(!is_noop_hit(&after_custom), "seal MUST miss when custom env var is added");
}

#[test]
fn build_script_rerun_if_changed_invalidates_seal() {
    let sb = Sandbox::new("build-script");
    fs::create_dir_all(sb.proj().join("data")).unwrap();
    fs::write(sb.proj().join("data/val.txt"), "alpha").unwrap();
    fs::write(
        sb.proj().join("build.rs"),
        r#"
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=data");
    let v = std::fs::read_to_string("data/val.txt").unwrap();
    let out = std::env::var("OUT_DIR").unwrap();
    std::fs::write(format!("{out}/gen.txt"), v).unwrap();
}
"#,
    )
    .unwrap();
    fs::write(
        sb.proj().join("src/main.rs"),
        r#"fn main() { println!("{}", include_str!(concat!(env!("OUT_DIR"), "/gen.txt"))); }"#,
    )
    .unwrap();

    sb.warm_to_active_seal(&["build"], &[]);
    assert_eq!(sb.run_bin("demo"), "alpha");

    // Edit file inside `rerun-if-changed=data` directory
    fs::write(sb.proj().join("data/val.txt"), "beta").unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss when rerun-if-changed file is edited");
    assert_eq!(sb.run_bin("demo"), "beta");
}

#[test]
fn unit_with_compiler_warnings_refuses_to_seal_and_replays_warnings() {
    let sb = Sandbox::new("warnings-no-seal");
    fs::write(
        sb.proj().join("src/main.rs"),
        "fn main() { let never_used = 123; println!(\"ok\"); }\n",
    )
    .unwrap();

    let env = [("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")];
    for attempt in 0..4 {
        let out = sb.forge(&["build", "--color=never"], &env);
        assert!(out.status.success());
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !is_noop_hit(&out),
            "attempt {attempt}: unit with compiler warnings must NEVER seal:\n{err}"
        );
        assert!(
            err.contains("unused variable: `never_used`"),
            "attempt {attempt}: warning must still be displayed on repeat build:\n{err}"
        );
        wait_for_fs_settle();
    }
}

#[test]
fn shadow_mode_clean_zero_disagreements_and_poisoned_seal_logs_and_doctor_surfaces() {
    let sb = Sandbox::new("shadow-mode");
    let shadow_env = [("FORGE_FAST_NOOP", "shadow")];

    // Warm through cold -> pending -> active -> active-shadow in shadow mode
    for _ in 0..4 {
        let out = sb.forge(&["build"], &shadow_env);
        assert!(out.status.success(), "shadow build failed: {}", String::from_utf8_lossy(&out.stderr));
        assert!(out.stdout.is_empty(), "shadow build leaked JSON to stdout");
        wait_for_fs_settle();
    }

    let shadow_log = sb.home().join("noop-shadow.log");
    assert!(
        !shadow_log.exists(),
        "clean shadow runs must produce 0 disagreements; got: {:?}",
        fs::read_to_string(&shadow_log)
    );

    // Poison the active seal by stripping its watched entries and re-signing
    // the BLAKE3 checksum so verification passes on the poisoned seal while
    // Cargo actually has to recompile a modified `src/main.rs`!
    let seal_dir = sb.proj().join("target/debug/.forge-noop");
    let seal_file = fs::read_dir(&seal_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|e| e.to_str()) == Some("seal"))
        .expect("expected active seal file in .forge-noop/");
    let raw = fs::read(&seal_file).unwrap();
    let poisoned = poison_seal_clear_entries(&raw);
    fs::write(&seal_file, poisoned).unwrap();

    // Edit src/main.rs so Cargo MUST recompile (`fresh: false`) while our
    // artificially poisoned seal (with 0 entries) falsely believes it is fresh!
    fs::write(sb.proj().join("src/main.rs"), "fn main() { println!(\"poisoned\"); }\n").unwrap();
    let out = sb.forge(&["build"], &shadow_env);
    assert!(out.status.success());

    let log_text = fs::read_to_string(&shadow_log)
        .expect("shadow mode MUST log FALSE_FRESH disagreement for poisoned seal");
    assert!(log_text.contains("FALSE_FRESH"), "expected FALSE_FRESH in shadow log:\n{log_text}");

    // `forge doctor` must surface the shadow disagreement log!
    let doc = sb.forge_raw(&["doctor"], &[]);
    let doc_out = String::from_utf8_lossy(&doc.stdout);
    assert!(
        doc_out.contains("noop-seal") && doc_out.contains("shadow disagreement"),
        "expected forge doctor to display noop-seal shadow disagreement:\nstdout:\n{doc_out}\nstderr:\n{}",
        String::from_utf8_lossy(&doc.stderr)
    );
}

#[test]
fn legacy_build_script_without_rerun_tracks_package_files() {
    let sb = Sandbox::new("legacy-build-script");
    fs::write(sb.proj().join("build.rs"), "fn main() {}\n").unwrap();
    fs::write(sb.proj().join("extra.dat"), "one").unwrap();

    sb.warm_to_active_seal(&["build"], &[]);

    // Editing a file in the package root must invalidate the seal for a legacy build script!
    fs::write(sb.proj().join("extra.dat"), "two").unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss when a package file changes under a legacy build script"
    );
}

#[test]
fn held_cargo_lock_falls_back_to_cargo() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::sync::mpsc;

    let sb = Sandbox::new("held-lock");
    sb.warm_to_active_seal(&["build"], &[]);

    // Hold Cargo's build-dir lock in the test thread, spawn `forge`, wait
    // deterministically until Cargo reports blocking on the lock (proving fast
    // path saw the busy lock and fell back to Cargo), then release the lock.
    let lock_path = [".cargo-build-lock", ".cargo-lock"]
        .into_iter()
        .map(|n| sb.proj().join("target/debug").join(n))
        .find(|p| p.is_file())
        .expect("expected Cargo lock file in target/debug");
    let lock_file = fs::File::options().read(true).write(true).open(&lock_path).unwrap();
    lock_file.lock().unwrap();

    let mut cmd = sb.forge_cmd(
        &["build", "--llvm", "--offline"],
        &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")],
    );
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    let child_stderr = child.stderr.take().unwrap();

    let (tx, rx) = mpsc::channel::<()>();
    let reader = std::thread::spawn(move || {
        let mut out = String::new();
        let mut signaled = false;
        let mut buf = BufReader::new(child_stderr);
        let mut line = String::new();
        while buf.read_line(&mut line).unwrap_or(0) > 0 {
            if !signaled && line.contains("Blocking waiting for file lock") {
                let _ = tx.send(());
                signaled = true;
            }
            out.push_str(&line);
            line.clear();
        }
        if !signaled {
            let _ = tx.send(());
        }
        out
    });

    // Wait until Cargo prints its lock-wait message (or exits/timeout).
    let _ = rx.recv_timeout(Duration::from_secs(5));
    let _ = lock_file.unlock();
    drop(lock_file);

    let status = child.wait().unwrap();
    let stderr = reader.join().unwrap();
    assert!(status.success(), "forge failed after lock release:\n{stderr}");
    assert!(
        !stderr.contains("noop_seal_hit"),
        "held Cargo lock MUST cause fast path to fall back to Cargo:\n{stderr}"
    );
}

#[test]
fn ancestor_cargo_home_config_hits_seal() {
    // F1: When CARGO_HOME is an ancestor `.cargo/` directory of the project
    // (the standard `$HOME/.cargo` layout), duplicate config directory visits
    // must NOT trigger the `include` cycle guard.
    let sb = Sandbox::new("ancestor-cargo-home");
    let ancestor_cargo_home = sb.root.join(".cargo");
    fs::create_dir_all(&ancestor_cargo_home).unwrap();
    fs::write(ancestor_cargo_home.join("config.toml"), "[build]\njobs = 2\n").unwrap();
    let ch = ancestor_cargo_home.to_string_lossy().into_owned();

    let hit = sb.warm_to_active_seal(&["build"], &[("CARGO_HOME", ch.as_str())]);
    assert!(is_noop_hit(&hit));
}

#[test]
fn creating_ancestor_workspace_cargo_toml_invalidates_seal() {
    // B2: Creating a parent `Cargo.toml` with `[workspace] members = []`
    // changes Cargo's workspace discovery and MUST invalidate the seal.
    let sb = Sandbox::new("ancestor-cargo-toml");
    sb.warm_to_active_seal(&["build"], &[]);

    fs::write(sb.root.join("Cargo.toml"), "[workspace]\nmembers = []\n").unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after creating parent workspace Cargo.toml:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn deleting_backing_binary_invalidates_seal() {
    // B4: Deleting the backing binary in `deps/<bin>-*` (classic layout) or
    // `build/demo/<hash>/out/<bin>` (Cargo 1.100 fine-grained layout) MUST
    // invalidate the seal even when the uplifted `target/debug/demo` stays intact.
    let sb = Sandbox::new("delete-backing-bin");
    sb.warm_to_active_seal(&["build"], &[]);

    let bin_name = if cfg!(windows) { "demo.exe" } else { "demo" };
    let mut removed = Vec::new();
    // Fine-grained backing binary: `target/debug/build/demo/<hash>/out/demo[.exe]`
    if let Ok(hashes) = fs::read_dir(sb.proj().join("target/debug/build/demo")) {
        for h in hashes.flatten() {
            let p = h.path().join("out").join(bin_name);
            if p.is_file() {
                fs::remove_file(&p).unwrap();
                removed.push(p);
            }
        }
    }
    // Classic backing binary: `target/debug/deps/demo-<hash>[.exe]`
    if let Ok(deps) = fs::read_dir(sb.proj().join("target/debug/deps")) {
        for e in deps.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let is_demo_bin = if cfg!(windows) {
                name.starts_with("demo-") && name.ends_with(".exe")
            } else {
                name.starts_with("demo-") && !name.contains('.')
            };
            if is_demo_bin && e.path().is_file() {
                fs::remove_file(e.path()).unwrap();
                removed.push(e.path());
            }
        }
    }
    assert!(!removed.is_empty(), "expected at least one backing binary to delete");
    assert!(sb.bin_path("demo").is_file(), "uplifted binary should still exist");

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after deleting backing binary {removed:?}:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn editing_dev_dependency_path_manifest_invalidates_seal() {
    // B1: Unbuilt path dependencies (such as `[dev-dependencies]`) must have
    // their `Cargo.toml` tracked so editing them invalidates the seal.
    let sb = Sandbox::new("dev-dep-manifest");
    let helper = sb.proj().join("helper");
    fs::create_dir_all(helper.join("src")).unwrap();
    fs::write(
        helper.join("Cargo.toml"),
        "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(helper.join("src/lib.rs"), "pub fn help() -> u32 { 1 }\n").unwrap();
    fs::write(
        sb.proj().join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dev-dependencies]\nhelper = { path = \"helper\" }\n",
    )
    .unwrap();

    sb.warm_to_active_seal(&["build"], &[]);

    fs::write(
        helper.join("Cargo.toml"),
        "[package]\nname = \"helper\"\nversion = \"0.2.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(
        !is_noop_hit(&after),
        "seal MUST miss after editing [dev-dependencies] path crate Cargo.toml:\n{}",
        String::from_utf8_lossy(&after.stderr)
    );
}

#[test]
fn cargo_manifest_warning_refuses_to_seal_and_replays_warning() {
    // P1: Cargo's own stderr warnings (e.g. unused manifest key) must never be
    // swallowed by a seal hit.
    let sb = Sandbox::new("cargo-manifest-warning");
    fs::write(
        sb.proj().join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\nbogus_unused_key = 1\n",
    )
    .unwrap();

    let env = [("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")];
    for attempt in 0..4 {
        let out = sb.forge(&["build", "--color=never"], &env);
        assert!(out.status.success());
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !is_noop_hit(&out),
            "attempt {attempt}: Cargo manifest warning must refuse to seal:\n{err}"
        );
        assert!(
            err.contains("unused manifest key") && err.contains("bogus_unused_key"),
            "attempt {attempt}: Cargo warning must still be printed:\n{err}"
        );
        wait_for_fs_settle();
    }
}

#[test]
fn fast_path_hit_stderr_matches_plain_cargo_and_honors_term_env() {
    let sb = Sandbox::new("golden-hit-vs-cargo");
    let plain_sb = Sandbox::new("golden-plain-cargo");
    // Warm plain cargo once so its subsequent runs are pure no-ops.
    assert!(plain_sb.cargo(&["build", "--color=never"], &[]).status.success());

    // 1. Plain color=never parity against plain `cargo build --color=never`.
    let _hit = sb.warm_to_active_seal(&["build", "--color=never"], &[]);
    let forge_hit = sb.forge(&["build", "--color=never"], &[("FORGE_FAST_NOOP", "1")]);
    assert!(forge_hit.status.success());
    let plain_cargo = plain_sb.cargo(&["build", "--color=never"], &[]);
    assert!(plain_cargo.status.success());
    let forge_lines: String = String::from_utf8_lossy(&forge_hit.stderr)
        .lines()
        .filter(|l| !l.starts_with("forge: "))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(
        normalize_timing(&forge_lines),
        normalize_timing(&String::from_utf8_lossy(&plain_cargo.stderr)),
        "fast-path hit Finished line must match plain cargo (--color=never)"
    );

    // 2. Color=always parity against plain `cargo build --color=always`.
    let _ = sb.warm_clean_to_active_seal(&["build", "--color=always"], &[]);
    let forge_color = sb.forge(&["build", "--color=always"], &[("FORGE_FAST_NOOP", "1")]);
    let plain_color = plain_sb.cargo(&["build", "--color=always"], &[]);
    let forge_color_lines: String = String::from_utf8_lossy(&forge_color.stderr)
        .lines()
        .filter(|l| !l.starts_with("forge: "))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(
        normalize_timing(&forge_color_lines),
        normalize_timing(&String::from_utf8_lossy(&plain_color.stderr)),
        "fast-path hit Finished line must match plain cargo (--color=always)"
    );

    // 3. CARGO_TERM_QUIET=true suppresses Finished on seal hit.
    let _ = sb.warm_clean_to_active_seal(&["build"], &[("CARGO_TERM_QUIET", "true")]);
    let quiet_env_hit = sb.forge(
        &["build"],
        &[("FORGE_FAST_NOOP", "1"), ("CARGO_TERM_QUIET", "true")],
    );
    assert!(quiet_env_hit.status.success());
    assert!(
        !String::from_utf8_lossy(&quiet_env_hit.stderr).contains("Finished"),
        "CARGO_TERM_QUIET=true must suppress Finished on hit:\n{}",
        String::from_utf8_lossy(&quiet_env_hit.stderr)
    );

    // 4. CARGO_TERM_VERBOSE=true is ineligible and falls back to Cargo.
    let verbose_out = sb.forge(
        &["build"],
        &[
            ("FORGE_FAST_NOOP", "1"),
            ("FORGE_TRACE", "front"),
            ("CARGO_TERM_VERBOSE", "true"),
        ],
    );
    assert!(verbose_out.status.success());
    assert!(!is_noop_hit(&verbose_out), "CARGO_TERM_VERBOSE=true must bypass seal");
}

#[test]
fn vendored_directory_source_refuses_to_seal() {
    // Non-path dependencies whose manifests live outside `$CARGO_HOME` (such as
    // a local `vendor/` directory configured via `[source.crates-io]`) must
    // refuse to seal so edits inside `vendor/` cannot bypass Cargo's checksum checks.
    let sb = Sandbox::new("vendored-source");
    let vendor_dep = sb.proj().join("vendor/mydep");
    fs::create_dir_all(vendor_dep.join("src")).unwrap();
    fs::create_dir_all(sb.proj().join(".cargo")).unwrap();
    fs::write(
        vendor_dep.join("Cargo.toml"),
        "[package]\nname = \"mydep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(vendor_dep.join("src/lib.rs"), "pub fn val() -> u32 { 7 }\n").unwrap();
    fs::write(
        vendor_dep.join(".cargo-checksum.json"),
        "{\"files\":{},\"package\":null}\n",
    )
    .unwrap();
    fs::write(
        sb.proj().join(".cargo/config.toml"),
        "[source.crates-io]\nreplace-with = \"vendored-sources\"\n\n[source.vendored-sources]\ndirectory = \"vendor\"\n",
    )
    .unwrap();
    fs::write(
        sb.proj().join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nmydep = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(
        sb.proj().join("src/main.rs"),
        "fn main() { println!(\"{}\", mydep::val()); }\n",
    )
    .unwrap();

    let env = [("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front,noop")];
    for attempt in 0..4 {
        let out = sb.forge(&["build"], &env);
        assert!(
            out.status.success(),
            "attempt {attempt} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !is_noop_hit(&out),
            "attempt {attempt}: vendored dependency outside CARGO_HOME must refuse to seal:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        if attempt >= 1 {
            assert!(
                String::from_utf8_lossy(&out.stderr).contains("vendored or non-CARGO_HOME external package"),
                "attempt {attempt}: expected vendored skip reason:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        wait_for_fs_settle();
    }
    assert_eq!(sb.run_bin("demo"), "7");
}

#[test]
fn cargo_clean_invalidates_seal() {
    let sb = Sandbox::new("cargo-clean");
    sb.warm_to_active_seal(&["build"], &[]);

    let clean = sb.cargo(&["clean"], &[]);
    assert!(clean.status.success());

    let after = sb.forge(&["build"], &[("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front")]);
    assert!(after.status.success());
    assert!(!is_noop_hit(&after), "seal MUST miss after cargo clean");
    assert_eq!(sb.run_bin("demo"), "v1");
}

/// Test helper: take a valid encoded `FNOOPSL1` seal, replace its `entries`
/// vector with 0 entries (while keeping header/key/locks intact) and recompute
/// the trailing 32-byte BLAKE3 checksum. This simulates a hypothetical missing
/// input in `S` to test `FORGE_FAST_NOOP=shadow` disagreement detection.
fn poison_seal_clear_entries(bytes: &[u8]) -> Vec<u8> {
    assert!(bytes.len() > 44 && &bytes[..8] == b"FNOOPSL1");
    let payload = &bytes[..bytes.len() - 32];
    let mut pos = 8; // magic
    pos += 4; // version
    pos += 1; // flags
    pos += 8; // created_unix_secs
    pos += 32; // key
    pos += 32; // env_digest
    pos += 64; // forge_exe_id

    let skip_bytes = |pos: &mut usize| {
        let len = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().unwrap()) as usize;
        *pos += 4 + len;
    };
    let take_u32 = |pos: &mut usize| -> u32 {
        let v = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    };

    skip_bytes(&mut pos); // cwd
    skip_bytes(&mut pos); // seal_path
    skip_bytes(&mut pos); // profile_name
    skip_bytes(&mut pos); // profile_desc

    let argv_len = take_u32(&mut pos);
    for _ in 0..argv_len {
        skip_bytes(&mut pos);
    }
    let lock_len = take_u32(&mut pos);
    for _ in 0..lock_len {
        skip_bytes(&mut pos);
    }
    let notes_len = take_u32(&mut pos);
    for _ in 0..notes_len {
        skip_bytes(&mut pos);
    }
    let extra_env_len = take_u32(&mut pos);
    for _ in 0..extra_env_len {
        skip_bytes(&mut pos);
        let has_val = payload[pos];
        pos += 1;
        if has_val == 1 {
            skip_bytes(&mut pos);
        }
    }

    // Truncate right before `entry_len`, write `entry_len = 0`, and re-sign.
    let mut out = payload[..pos].to_vec();
    out.extend_from_slice(&0u32.to_le_bytes());
    let sum = blake3::hash(&out);
    out.extend_from_slice(sum.as_bytes());
    out
}
