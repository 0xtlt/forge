//! End-to-end integration tests for transparent secondary Git worktree
//! auto-seeding and read-only `0444` hardlink fallback on non-reflink
//! filesystems.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

struct Fixture {
    dir: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .args([
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@localhost",
            "-c",
            "commit.gpgsign=false",
            "-C",
        ])
        .arg(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn write(path: PathBuf, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn running_as_root() -> bool {
    // SAFETY: `geteuid` has no preconditions and always succeeds.
    unsafe { libc::geteuid() == 0 }
}

fn fs_supports_reflink(dir: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        let _ = dir;
        true
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let src = dir.join(".reflink-probe-src");
        let dst = dir.join(".reflink-probe-dst");
        let _ = fs::write(&src, b"probe");
        let ok = fs::File::open(&src)
            .and_then(|from| {
                let to = fs::File::create(&dst)?;
                // SAFETY: both descriptors stay open for the ioctl.
                let rc = unsafe { libc::ioctl(to.as_raw_fd(), libc::FICLONE, from.as_raw_fd()) };
                Ok(rc == 0)
            })
            .unwrap_or(false);
        let _ = fs::remove_file(&src);
        let _ = fs::remove_file(&dst);
        ok
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = dir;
        false
    }
}

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-auto-seed-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        for (krate, code) in [
            ("dep", "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));"),
            ("embeds", "pub fn out() -> &'static str { env!(\"OUT_DIR\") }"),
        ] {
            let repo = dir.join(krate);
            write(
                repo.join("Cargo.toml"),
                &format!("[package]\nname = \"{krate}\"\nversion = \"1.0.0\"\nedition = \"2021\"\n"),
            );
            write(repo.join("src/lib.rs"), code);
            write(
                repo.join("build.rs"),
                &format!(
                    "use std::{{env, fs, io::Write}};\nfn main() {{\n\
                     fs::write(format!(\"{{}}/gen.rs\", env::var(\"OUT_DIR\").unwrap()), \"pub fn v() -> i32 {{ 40 }}\").unwrap();\n\
                     println!(\"cargo:rerun-if-changed=build.rs\");\n\
                     println!(\"cargo:rustc-link-search=native={{}}\", env::var(\"OUT_DIR\").unwrap());\n\
                     fs::File::options().create(true).append(true).open({:?}).unwrap().write_all(b\"{krate}\\n\").unwrap();\n}}\n",
                    dir.join("runs")
                ),
            );
            git(&repo, &["init", "-q"]);
            git(&repo, &["add", "."]);
            git(&repo, &["commit", "-qm", "init"]);
        }
        // Pure library dependency (no `OUT_DIR` path embedded in debuginfo) so
        // its `.rlib` and IR sidecars are relocatable and eligible for `0444`
        // hardlink seeding across worktrees.
        let pure = dir.join("puredep");
        write(
            pure.join("Cargo.toml"),
            "[package]\nname = \"puredep\"\nversion = \"1.0.0\"\nedition = \"2021\"\n",
        );
        write(pure.join("src/lib.rs"), "pub fn bonus() -> i32 { 0 }\n");
        git(&pure, &["init", "-q"]);
        git(&pure, &["add", "."]);
        git(&pure, &["commit", "-qm", "init"]);

        let main = dir.join("main");
        write(
            main.join("Cargo.toml"),
            &format!(
                "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
                 [workspace]\nmembers = [\"member\"]\n\
                 [dependencies]\n\
                 dep = {{ git = \"file://{0}/dep\" }}\n\
                 puredep = {{ git = \"file://{0}/puredep\" }}\n\
                 embeds = {{ git = \"file://{0}/embeds\" }}\n\
                 member = {{ path = \"member\" }}\n",
                dir.display()
            ),
        );
        write(
            main.join("src/main.rs"),
            "fn main() { println!(\"{} {}\", dep::v() + puredep::bonus() + member::v(), embeds::out()); }\n\
             #[test] fn smoke() { assert_eq!(dep::v() + puredep::bonus(), 40); }\n",
        );
        write(
            main.join("member/Cargo.toml"),
            "[package]\nname = \"member\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        );
        write(main.join("member/src/lib.rs"), "pub fn v() -> i32 { 1 }");
        write(main.join(".gitignore"), "target\n");
        let f = Self { dir };
        git(&main, &["init", "-q"]);
        assert!(f.cargo("main", &["generate-lockfile"]).status.success());
        git(&main, &["add", "."]);
        git(&main, &["commit", "-qm", "init"]);
        f.add_worktree("two");
        f
    }

    fn add_worktree(&self, name: &str) {
        git(
            &self.dir.join("main"),
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                name,
                self.dir.join(name).to_str().unwrap(),
            ],
        );
    }

    fn command(&self, program: impl AsRef<std::ffi::OsStr>, dir: &str) -> Command {
        let mut cmd = Command::new(program);
        cmd.current_dir(self.dir.join(dir))
            .env("CARGO_HOME", self.dir.join("cargo-home"))
            .env("FORGE_HOME", self.dir.join("forge-home"));
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if text.starts_with("CARGO_") && text != "CARGO_HOME"
                || text == "OUT_DIR"
                || text.starts_with("GIT_")
                || text.contains("RUSTFLAGS")
                || text.contains("RUSTC")
                || text == "CI"
                || text == "FORGE_AUTO_SEED"
                || text == "FORGE_STORE"
                || text == "FORGE_STORE_LINK_MODE"
                || text == "FORGE_STORE_NO_CLONE"
                || text == "FORGE_STORE_INCREMENTAL"
                || text == "FORGE_STORE_INCR_MAX_SIZE"
            {
                cmd.env_remove(&name);
            }
        }
        cmd
    }

    fn cargo(&self, dir: &str, args: &[&str]) -> Output {
        self.command(env!("CARGO"), dir).args(args).output().unwrap()
    }

    fn forge(&self, dir: &str, args: &[&str]) -> Command {
        let mut cmd = self.command(FORGE, dir);
        cmd.args(args)
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_NATIVE_CACHE", "0");
        cmd
    }

    fn script_runs(&self, krate: &str) -> usize {
        fs::read_to_string(self.dir.join("runs"))
            .unwrap_or_default()
            .lines()
            .filter(|l| *l == krate)
            .count()
    }
}

fn find_files_with_ext(root: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            if md.is_dir() {
                if path.file_name().and_then(|n| n.to_str()) != Some(".forge-ids") {
                    stack.push(path);
                }
            } else if md.is_file() && path.extension().and_then(|e| e.to_str()) == Some(ext) {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn auto_seed_triggers_for_build_check_test_run_and_release_profile() {
    let f = Fixture::new("subcommands");
    f.add_worktree("three");
    f.add_worktree("four");
    f.add_worktree("five");
    // Give `two` distinct workspace sources before main builds.
    fs::write(f.dir.join("two/member/src/lib.rs"), "pub fn v() -> i32 { 2 }").unwrap();
    fs::write(f.dir.join("five/member/src/lib.rs"), "pub fn v() -> i32 { 5 }").unwrap();

    // Build main first.
    let main_out = f
        .forge("main", &["build", "--llvm", "--offline"])
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    assert!(
        main_out.status.success(),
        "{}",
        String::from_utf8_lossy(&main_out.stderr)
    );
    assert_eq!(f.script_runs("dep"), 1);

    // A refused build must leave a fresh worktree untouched.
    let refused = f
        .forge("two", &["build", "--llvm", "--offline"])
        .env("FORGE_BUILD_STD", "1")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&refused.stderr);
    assert_eq!(refused.status.code(), Some(101), "{err}");
    assert!(err.contains("FORGE_BUILD_STD: cannot be used with `--llvm`"), "{err}");
    assert!(!f.dir.join("two/target").exists(), "{err}");

    // 1. `forge build` in fresh secondary worktree `two` auto-seeds transparently.
    let build_out = f
        .forge("two", &["build", "--llvm", "--offline"])
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let build_err = String::from_utf8_lossy(&build_out.stderr);
    assert!(build_out.status.success(), "{build_err}");
    assert!(
        build_err.contains("forge: auto-seeded "),
        "expected transparent auto-seed log:\n{build_err}"
    );
    assert_eq!(f.script_runs("dep"), 1, "dep build script must be reused via auto-seed");
    assert!(
        !f.dir.join("two/target/debug/.forge-seeded").exists(),
        ".forge-seeded must be cleared after successful build"
    );
    let app_out = Command::new(f.dir.join("two/target/debug/app")).output().unwrap();
    let app_stdout = String::from_utf8_lossy(&app_out.stdout);
    assert!(app_stdout.starts_with("42 "), "expected worktree's own crate: {app_stdout}");
    assert!(app_stdout.contains("/two/target/"), "embeds must rebuild locally: {app_stdout}");

    // Second `forge build` in `two` sees a populated `target/debug` and skips auto-seed.
    let second_out = f
        .forge("two", &["build", "--llvm", "--offline"])
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let second_err = String::from_utf8_lossy(&second_out.stderr);
    assert!(second_out.status.success(), "{second_err}");
    assert!(!second_err.contains("forge: auto-seeded "), "populated target must skip auto-seed:\n{second_err}");
    assert!(!second_err.contains("Compiling"), "second build should be up to date:\n{second_err}");

    // 2. `forge check` in fresh secondary worktree `three` auto-seeds transparently.
    let check_out = f
        .forge("three", &["check", "--llvm", "--offline"])
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let check_err = String::from_utf8_lossy(&check_out.stderr);
    assert!(check_out.status.success(), "{check_err}");
    assert!(check_err.contains("forge: auto-seeded "), "{check_err}");
    assert_eq!(f.script_runs("dep"), 1, "check must reuse auto-seeded dep");

    // 3. `forge test` in fresh secondary worktree `four` auto-seeds transparently.
    let test_out = f
        .forge("four", &["test", "--llvm", "--offline", "--bin", "app"])
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let test_err = String::from_utf8_lossy(&test_out.stderr);
    assert!(test_out.status.success(), "{test_err}");
    assert!(test_err.contains("forge: auto-seeded "), "{test_err}");
    assert_eq!(f.script_runs("dep"), 1, "test must reuse auto-seeded dep");

    // 4. `forge run` in fresh secondary worktree `five` auto-seeds transparently.
    let run_out = f
        .forge("five", &["run", "--llvm", "--offline"])
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let run_err = String::from_utf8_lossy(&run_out.stderr);
    let run_stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(run_out.status.success(), "{run_err}");
    assert!(run_err.contains("forge: auto-seeded "), "{run_err}");
    assert!(run_stdout.trim().starts_with("45 "), "{run_stdout}");
    assert_eq!(f.script_runs("dep"), 1, "run must reuse auto-seeded dep");

    // 5. Profile-aware seeding: `two/target/debug` is populated, now build `--release`.
    let main_rel = f
        .forge("main", &["build", "--llvm", "--offline", "--release"])
        .output()
        .unwrap();
    assert!(main_rel.status.success(), "{}", String::from_utf8_lossy(&main_rel.stderr));
    assert_eq!(f.script_runs("dep"), 2);

    let two_rel = f
        .forge("two", &["build", "--llvm", "--offline", "--release"])
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let two_rel_err = String::from_utf8_lossy(&two_rel.stderr);
    assert!(two_rel.status.success(), "{two_rel_err}");
    assert!(
        two_rel_err.contains("forge: auto-seeded "),
        "missing release profile must auto-seed even when debug exists:\n{two_rel_err}"
    );
    assert_eq!(f.script_runs("dep"), 2, "release dep build script must be reused");
    assert!(f.dir.join("two/target/debug/app").is_file(), "existing debug profile must stay intact");
    assert!(f.dir.join("two/target/release/app").is_file());
}

#[test]
fn auto_seed_reuses_build_script_runs_with_an_explicit_target() {
    let f = Fixture::new("explicit-target");
    let version = f.cargo("main", &["-vV"]);
    assert!(version.status.success());
    let version = String::from_utf8_lossy(&version.stdout);
    let host = version.lines().find_map(|line| line.strip_prefix("host: ")).unwrap();
    let args = ["build", "--llvm", "--offline", "--target", host];
    let main = f.forge("main", &args).output().unwrap();
    assert!(main.status.success(), "{}", String::from_utf8_lossy(&main.stderr));
    assert_eq!(f.script_runs("dep"), 1);

    // Cargo compiles build scripts for the host and runs them for the target.
    // Both a fresh worktree and a missing target with a warm host need the run.
    let host_profile = f.dir.join("two/target/debug");
    let target_profile = f.dir.join("two/target").join(host).join("debug");
    let build = || {
        let out = f.forge("two", &args).env("FORGE_VERBOSE", "1").output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && err.contains("forge: auto-seeded "), "{err}");
        assert!(target_profile.join("app").is_file(), "{err}");
        assert_eq!(f.script_runs("dep"), 1, "{err}");
    };
    build();
    fs::write(host_profile.join("keep"), "original").unwrap();
    fs::remove_dir_all(&target_profile).unwrap();
    build();
    assert_eq!(fs::read_to_string(host_profile.join("keep")).unwrap(), "original");
}

#[test]
fn auto_seed_locks_stay_in_forge_home_with_a_custom_store() {
    let f = Fixture::new("custom-store");
    let store = f.dir.join("external/cache");
    for dir in ["main", "two"] {
        let out = f
            .forge(dir, &["build", "--llvm", "--offline"])
            .env("FORGE_STORE", &store)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }
    assert_eq!(f.script_runs("dep"), 1);
    assert!(store.is_dir());
    assert!(!f.dir.join("external/locks").exists());
    assert!(
        fs::read_dir(f.dir.join("forge-home/locks"))
            .unwrap()
            .any(|entry| entry.unwrap().file_name().to_string_lossy().starts_with("worktree-seed-"))
    );
}

#[test]
fn auto_seed_opt_out_disables_seeding_without_busting_store_keys() {
    let f = Fixture::new("opt-out");
    f.add_worktree("three");

    // Cold build in main populates store and main/target.
    let main_out = f
        .forge("main", &["build", "--llvm", "--offline"])
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    assert!(main_out.status.success(), "{}", String::from_utf8_lossy(&main_out.stderr));
    assert_eq!(f.script_runs("dep"), 1);

    // FORGE_AUTO_SEED=0 skips auto-seed so `dep` builds from scratch, while `member` still hits the store!
    let two_out = f
        .forge("two", &["build", "--llvm", "--offline"])
        .env("FORGE_AUTO_SEED", "0")
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let two_err = String::from_utf8_lossy(&two_out.stderr);
    assert!(two_out.status.success(), "{two_err}");
    assert!(!two_err.contains("forge: auto-seeded "), "{two_err}");
    assert_eq!(f.script_runs("dep"), 2, "FORGE_AUTO_SEED=0 must skip auto-seeding dep");
    assert!(
        two_err.contains("hit member "),
        "FORGE_AUTO_SEED=0 must not leak into wrapper keys and bust store hits:\n{two_err}"
    );

    // FORGE_AUTO_SEED=false also disables auto-seeding.
    let three_out = f
        .forge("three", &["build", "--llvm", "--offline"])
        .env("FORGE_AUTO_SEED", "false")
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let three_err = String::from_utf8_lossy(&three_out.stderr);
    assert!(three_out.status.success(), "{three_err}");
    assert!(!three_err.contains("forge: auto-seeded "), "{three_err}");
    assert_eq!(f.script_runs("dep"), 3, "FORGE_AUTO_SEED=false must skip auto-seeding");
}

#[test]
fn auto_seed_respects_target_dir_and_prevents_self_seeding() {
    let f = Fixture::new("target-dir");
    f.add_worktree("three");

    let main_out = f
        .forge("main", &["build", "--llvm", "--offline"])
        .output()
        .unwrap();
    assert!(main_out.status.success(), "{}", String::from_utf8_lossy(&main_out.stderr));
    assert_eq!(f.script_runs("dep"), 1);

    let main_target = f.dir.join("main/target");
    let link_to_main = f.dir.join("link-main-target");
    symlink(&main_target, &link_to_main).unwrap();

    // 1. CARGO_TARGET_DIR pointing at main/target (and via symlink) must NOT self-seed.
    for target_env in [&main_target, &link_to_main] {
        let out = f
            .forge("two", &["build", "--llvm", "--offline"])
            .env("CARGO_TARGET_DIR", target_env)
            .env("FORGE_VERBOSE", "1")
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{err}");
        assert!(!err.contains("forge: auto-seeded "), "must not self-seed shared target:\n{err}");
        assert!(!f.dir.join("two/target").exists());
    }

    // 2. `--target-dir` pointing at main/target must NOT self-seed.
    let out = f
        .forge(
            "two",
            &[
                "build",
                "--llvm",
                "--offline",
                "--target-dir",
                main_target.to_str().unwrap(),
            ],
        )
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(!err.contains("forge: auto-seeded "), "must not self-seed --target-dir:\n{err}");
    assert!(!f.dir.join("two/target").exists());

    // 3. Distinct custom `--target-dir` DOES auto-seed into that custom target dir (and leaves `three/target` untouched).
    let custom_target = f.dir.join("custom-three-target");
    let out = f
        .forge(
            "three",
            &[
                "build",
                "--llvm",
                "--offline",
                "--target-dir",
                custom_target.to_str().unwrap(),
            ],
        )
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(err.contains("forge: auto-seeded "), "distinct --target-dir should auto-seed:\n{err}");
    assert_eq!(f.script_runs("dep"), 1, "distinct --target-dir must reuse dep");
    assert!(custom_target.join("debug/app").is_file());
    assert!(!f.dir.join("three/target").exists());
}

#[test]
fn auto_seed_fails_open_on_missing_corrupt_unreadable_and_locked_main_target() {
    let f = Fixture::new("fail-open");
    f.add_worktree("three");
    f.add_worktree("four");
    f.add_worktree("five");

    // 1. Missing main/target: build in `two` succeeds cleanly.
    let out = f.forge("two", &["build", "--llvm", "--offline"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(f.script_runs("dep"), 1);

    // 2. Corrupt main/target: truncated/garbage files in main/target/debug -> build in `three` still succeeds.
    let corrupt_dir = f.dir.join("main/target/debug/.fingerprint/dep-0123456789abcdef");
    write(corrupt_dir.join("lib-dep"), "deadbeef");
    write(corrupt_dir.join("lib-dep.json"), "{not-valid-json");
    write(f.dir.join("main/target/debug/deps/libdep-0123456789abcdef.rlib"), "corrupt");
    let out = f.forge("three", &["build", "--llvm", "--offline"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(
        fs::read_dir(f.dir.join("three/target"))
            .unwrap()
            .all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".forge-seed")),
        "no leftover staging dirs after fail-open"
    );

    // 3. Unreadable main/target (non-root only): build in `four` still succeeds.
    if !running_as_root() {
        let main_target = f.dir.join("main/target");
        fs::set_permissions(&main_target, fs::Permissions::from_mode(0o000)).unwrap();
        let out = f.forge("four", &["build", "--llvm", "--offline"]).output().unwrap();
        fs::set_permissions(&main_target, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }

    // 4. Active Cargo lock on main/target: auto-seed does not block; build in `five` succeeds.
    fs::remove_dir_all(f.dir.join("main/target")).unwrap();
    let main_ok = f.forge("main", &["build", "--llvm", "--offline"]).output().unwrap();
    assert!(main_ok.status.success(), "{}", String::from_utf8_lossy(&main_ok.stderr));
    let lock_path = f.dir.join("main/target/debug/.cargo-lock");
    write(lock_path.clone(), "");
    let lock_file = fs::File::options().read(true).write(true).open(&lock_path).unwrap();
    lock_file.lock().unwrap();
    let out = f
        .forge("five", &["build", "--llvm", "--offline"])
        .env("FORGE_VERBOSE", "1")
        .output()
        .unwrap();
    drop(lock_file);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(err.contains("auto-seed skipped"), "locked main target should fail open:\n{err}");
}

#[test]
fn auto_seed_parallel_builds_in_fresh_worktree_do_not_race() {
    let f = Fixture::new("parallel");
    let main_out = f.forge("main", &["build", "--llvm", "--offline"]).output().unwrap();
    assert!(main_out.status.success(), "{}", String::from_utf8_lossy(&main_out.stderr));
    assert_eq!(f.script_runs("dep"), 1);

    let results: Vec<Output> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let mut cmd = f.forge("two", &["build", "--llvm", "--offline"]);
                s.spawn(move || cmd.output().unwrap())
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for out in &results {
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }
    assert_eq!(f.script_runs("dep"), 1, "parallel builds in fresh worktree must reuse seeded dep");
    assert!(
        fs::read_dir(f.dir.join("two/target"))
            .unwrap()
            .all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".forge-seed")),
        "no leftover staging dirs after parallel builds"
    );
}

#[test]
fn worktree_seed_non_reflink_hardlinks_immutable_0444_and_copies_mutable() {
    if running_as_root() {
        return;
    }
    let f = Fixture::new("hardlink-0444");
    f.add_worktree("three");

    // Build main with plain Cargo so dep's `.rlib` starts out writable (0644) and unshared.
    let main_run = f.cargo("main", &["build", "--offline"]);
    assert!(main_run.status.success(), "{}", String::from_utf8_lossy(&main_run.stderr));
    assert_eq!(f.script_runs("dep"), 1);

    let main_debug = f.dir.join("main/target/debug");
    let pure_rlibs: Vec<PathBuf> = find_files_with_ext(&main_debug, "rlib")
        .into_iter()
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("libpuredep-")))
        .collect();
    assert!(!pure_rlibs.is_empty(), "expected libpuredep-*.rlib in {}", main_debug.display());

    // Place synthetic `.forge-lto` and `.forge-c-ir` sidecars beside `puredep`'s `.rlib`
    // so all three immutable extensions are verified end-to-end.
    let dep_rlib = &pure_rlibs[0];
    let dep_lto = dep_rlib.with_extension("forge-lto");
    let dep_cir = dep_rlib.with_extension("forge-c-ir");
    fs::write(&dep_lto, b"synthetic-forge-lto-module").unwrap();
    fs::write(&dep_cir, b"synthetic-forge-c-ir-module").unwrap();

    // 1. Explicit `forge worktree seed` under forced non-reflink (`FORGE_STORE_LINK_MODE=hardlink`,
    //    and default `auto` on ext4/tmpfs).
    let seed_out = f
        .command(FORGE, "two")
        .args(["worktree", "seed"])
        .env("FORGE_STORE_LINK_MODE", "hardlink")
        .output()
        .unwrap();
    let seed_stdout = String::from_utf8_lossy(&seed_out.stdout);
    let seed_stderr = String::from_utf8_lossy(&seed_out.stderr);
    assert!(seed_out.status.success(), "stdout: {seed_stdout}\nstderr: {seed_stderr}");
    assert!(seed_stdout.contains("hardlinked"), "expected hardlink summary: {seed_stdout}");

    let two_debug = f.dir.join("two/target/debug");
    for src in [dep_rlib, &dep_lto, &dep_cir] {
        let rel = src.strip_prefix(&main_debug).unwrap();
        let dst = two_debug.join(rel);
        assert!(dst.is_file(), "missing seeded immutable artifact: {}", dst.display());
        let smd = fs::symlink_metadata(src).unwrap();
        let dmd = fs::symlink_metadata(&dst).unwrap();
        assert_eq!(smd.dev(), dmd.dev());
        assert_eq!(smd.ino(), dmd.ino(), "expected shared inode for {}", rel.display());
        assert_eq!(smd.permissions().mode() & 0o777, 0o444, "source must be 0444: {}", src.display());
        assert_eq!(dmd.permissions().mode() & 0o777, 0o444, "dest must be 0444: {}", dst.display());
    }

    // Mutable artifacts (`.rmeta`, `.d`, fingerprints, build-script `out/gen.rs`) MUST have distinct inodes.
    for ext in ["rmeta", "d", "json", "rs"] {
        let found = find_files_with_ext(&two_debug, ext);
        assert!(!found.is_empty(), "expected seeded .{ext} files in {}", two_debug.display());
        for dst in found {
            let rel = dst.strip_prefix(&two_debug).unwrap();
            let src = main_debug.join(rel);
            if src.is_file() {
                let smd = fs::symlink_metadata(&src).unwrap();
                let dmd = fs::symlink_metadata(&dst).unwrap();
                assert_ne!(
                    smd.ino(),
                    dmd.ino(),
                    "mutable .{ext} file must NEVER share inode: {}",
                    rel.display()
                );
            }
        }
    }
    // Seeded build-script binaries must also get distinct copied inodes (never hardlinked).
    let mut found_build_script_bin = false;
    let mut stack = vec![two_debug.clone()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else { continue };
            if md.is_dir() {
                stack.push(path);
            } else if md.is_file()
                && path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("build_script_build") && path.extension().is_none())
            {
                let rel = path.strip_prefix(&two_debug).unwrap();
                let src = main_debug.join(rel);
                if src.is_file() {
                    found_build_script_bin = true;
                    assert_ne!(
                        fs::symlink_metadata(&src).unwrap().ino(),
                        md.ino(),
                        "build-script binary must NEVER share inode: {}",
                        rel.display()
                    );
                }
            }
        }
    }
    assert!(found_build_script_bin, "expected seeded build_script_build binary in {}", two_debug.display());
    assert!(!two_debug.join("app").exists(), "final binary must not be seeded");

    // 2. Transparent auto-seed on `three` also shares the 0444 immutable inode.
    //    Run under default `auto` mode (no `FORGE_STORE_LINK_MODE` override) on
    //    non-reflink filesystems (such as Linux ext4/tmpfs), and under
    //    `FORGE_STORE_LINK_MODE=hardlink` when the test temp filesystem supports CoW.
    let mut auto_cmd = f.forge("three", &["build", "--llvm", "--offline"]);
    if fs_supports_reflink(&f.dir) {
        auto_cmd.env("FORGE_STORE_LINK_MODE", "hardlink");
    }
    let auto_out = auto_cmd.env("FORGE_VERBOSE", "1").output().unwrap();
    let auto_err = String::from_utf8_lossy(&auto_out.stderr);
    assert!(auto_out.status.success(), "{auto_err}");
    assert!(auto_err.contains("forge: auto-seeded "), "{auto_err}");
    assert_eq!(f.script_runs("dep"), 1);

    let three_rlib = f.dir.join("three/target/debug").join(dep_rlib.strip_prefix(&main_debug).unwrap());
    let three_md = fs::symlink_metadata(&three_rlib).unwrap();
    assert_eq!(three_md.ino(), fs::symlink_metadata(dep_rlib).unwrap().ino());
    assert_eq!(three_md.permissions().mode() & 0o777, 0o444);

    // 3. Both `two` and `main` build cleanly and remain fresh; removing `main/target` leaves `two` working.
    let two_run = f.cargo("two", &["run", "--offline"]);
    assert!(two_run.status.success(), "{}", String::from_utf8_lossy(&two_run.stderr));
    assert!(String::from_utf8_lossy(&two_run.stdout).starts_with("41 "));
    assert_eq!(f.script_runs("dep"), 1);

    let main_check = f.cargo("main", &["build", "--offline"]);
    assert!(main_check.status.success());
    assert!(
        !String::from_utf8_lossy(&main_check.stderr).contains("Compiling"),
        "main must remain fresh after 0444 hardlink seeding"
    );

    fs::remove_dir_all(f.dir.join("main/target")).unwrap();
    let two_after = f.cargo("two", &["run", "--offline"]);
    assert!(two_after.status.success(), "{}", String::from_utf8_lossy(&two_after.stderr));
    assert!(String::from_utf8_lossy(&two_after.stdout).starts_with("41 "));
}
