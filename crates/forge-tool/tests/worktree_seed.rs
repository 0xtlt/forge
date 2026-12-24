//! `forge worktree seed` with real cargo/git deps, plus non-Unix unsupported check.

mod common;

#[cfg(not(unix))]
#[test]
fn worktree_seed_says_it_is_unix_only() {
    let sb = common::Sandbox::new("worktree-unsupported");
    let out = std::process::Command::new(common::FORGE)
        .args(["worktree", "seed"])
        .env("FORGE_HOME", sb.home())
        .env("FORGE_CARGO", "forge-test-no-such-cargo")
        .output()
        .unwrap();
    let err = common::stderr(&out);
    assert!(out.status.code() == Some(1) && err.contains("only available on Unix"), "{err}");
}

#[cfg(unix)]
use {
    std::fs,
    std::os::unix::fs::symlink,
    std::path::{Path, PathBuf},
    std::process::{Command, Output},
};

#[cfg(unix)]
struct Fixture(common::Sandbox);

#[cfg(unix)]
fn git(dir: &Path, args: &[&str]) {
    let out = Command::new("git").args(["-c", "user.name=test", "-c", "user.email=test@localhost", "-c", "commit.gpgsign=false", "-C"]).arg(dir).args(args).output().unwrap();
    assert!(out.status.success(), "git {args:?}: {}", common::stderr(&out));
}

#[cfg(unix)]
fn write(path: PathBuf, text: &str) { fs::create_dir_all(path.parent().unwrap()).unwrap(); fs::write(path, text).unwrap(); }

#[cfg(unix)]
impl Fixture {
    fn new(name: &str) -> Self {
        let sb = common::Sandbox::new_canon(&format!("seed-{name}"));
        let dir = sb.path().to_path_buf();
        for (krate, code) in [
            ("dep", "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));"),
            ("embeds", "pub fn out() -> &'static str { env!(\"OUT_DIR\") }"),
        ] {
            let repo = sb.write_crate(krate, krate, "src/lib.rs", code, "");
            write(
                repo.join("build.rs"),
                &format!(
                    "use std::{{env, fs, io::Write}};\nfn main() {{\n\
                     fs::write(format!(\"{{}}/gen.rs\", env::var(\"OUT_DIR\").unwrap()), \"pub fn v() -> i32 {{ 40 }}\").unwrap();\n\
                     println!(\"cargo:rerun-if-changed=build.rs\");\nprintln!(\"cargo:rustc-link-search=native={{}}\", env::var(\"OUT_DIR\").unwrap());\n\
                     fs::File::options().create(true).append(true).open({:?}).unwrap().write_all(b\"{krate}\\n\").unwrap();\n}}\n",
                    dir.join("runs")
                ),
            );
            for args in [&["init", "-q"][..], &["add", "."], &["commit", "-qm", "init"]] { git(&repo, args); }
        }
        let main = sb.write_files("main", &[
            ("Cargo.toml", &format!(
                "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\nmembers = [\"member\"]\n[dependencies]\n\
                 dep = {{ git = \"file://{0}/dep\" }}\nembeds = {{ git = \"file://{0}/embeds\" }}\nmember = {{ path = \"member\" }}\n", dir.display()
            )),
            ("src/main.rs", "fn main() { println!(\"{} {}\", dep::v() + member::v(), embeds::out()); }"),
            ("member/Cargo.toml", "[package]\nname = \"member\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
            ("member/src/lib.rs", "pub fn v() -> i32 { 1 }"),
            (".gitignore", "target\n"),
        ]);
        let f = Self(sb);
        git(&main, &["init", "-q"]);
        assert!(f.cargo("main", &["generate-lockfile"]).status.success());
        let two = f.join("two");
        for args in [&["add", "."][..], &["commit", "-qm", "init"], &["worktree", "add", "-q", "-b", "two", two.to_str().unwrap()]] { git(&main, args); }
        f
    }

    fn join(&self, rel: impl AsRef<Path>) -> PathBuf { self.0.join(rel) }

    fn command(&self, program: impl AsRef<std::ffi::OsStr>, dir: &str) -> Command {
        let mut cmd = Command::new(program);
        common::clean_env(&mut cmd);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if text.starts_with("GIT_") || text.contains("RUSTFLAGS") || text.contains("RUSTC") {
                cmd.env_remove(&name);
            }
        }
        cmd.current_dir(self.join(dir)).env("CARGO_HOME", self.join("cargo-home")).env("FORGE_HOME", self.join("forge-home"));
        cmd
    }

    fn cargo(&self, dir: &str, args: &[&str]) -> Output { self.command(common::toolchain_cargo(), dir).args(args).output().unwrap() }

    fn run(&self, dir: &str) -> String {
        let out = self.cargo(dir, &["run", "--offline"]);
        assert!(out.status.success(), "{}", common::stderr(&out));
        common::stdout(&out).trim().to_string()
    }

    fn seed(&self, dir: &str, args: &[&str]) -> (bool, String) {
        let out = self.command(common::FORGE, dir).args(["worktree", "seed"]).args(args).output().unwrap();
        (out.status.success(), if out.status.success() { common::stdout(&out) } else { common::stderr(&out) })
    }

    fn script_runs(&self, krate: &str) -> usize {
        fs::read_to_string(self.join("runs")).unwrap_or_default().lines().filter(|l| *l == krate).count()
    }
}

#[cfg(unix)]
#[test]
fn a_worktree_reuses_dependencies_and_sees_its_own_sources() {
    let f = Fixture::new("reuse");
    let two = f.join("two");
    fs::write(two.join("member/src/lib.rs"), "pub fn v() -> i32 { 2 }").unwrap();
    let (ok, why) = f.seed("two", &[]);
    assert!(!ok && why.contains("nothing to seed from"), "{why}");
    assert!(f.run("main").starts_with("41 "));
    let (ok, line) = f.seed("two", &[]);
    assert!(ok && line.contains("seeded") && !two.join("target/debug/incremental").exists() && !two.join("target/debug/app").exists(), "{line}");
    assert!(fs::read_dir(&two).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".forge-seed")));

    let out = f.run("two");
    assert!(out.starts_with("42 ") && out.contains("/two/target/") && f.script_runs("dep") == 1, "{out}");
    assert!(!common::stderr(&f.cargo("two", &["build", "--offline"])).contains("Compiling"));

    fs::write(two.join("member/src/lib.rs"), "pub fn v() -> i32 { 3 }").unwrap();
    assert!(f.run("two").starts_with("43 ") && !common::stderr(&f.cargo("main", &["build", "--offline"])).contains("Compiling"));
    fs::remove_dir_all(f.join("main/target")).unwrap();
    assert!(f.run("two").starts_with("43 "));
}

#[cfg(unix)]
#[test]
fn an_existing_target_directory_is_left_alone() {
    let f = Fixture::new("existing");
    let target = f.join("two/target");
    f.run("main");
    let seed = |args: &[&str], expected: &str| {
        let (ok, text) = f.seed("two", args);
        assert!(ok == (expected == "seeded") && text.contains(expected), "{text}");
    };
    write(target.join("mine"), "x");
    seed(&[], "--force");
    assert_eq!(fs::read_to_string(target.join("mine")).unwrap(), "x");
    for name in [".cargo-lock", "debug/.cargo-lock", "some-triple/release/.cargo-lock"] {
        write(target.join(name), "");
        let lock = fs::File::options().write(true).open(target.join(name)).unwrap();
        lock.lock().unwrap();
        seed(&["--force"], "a build is running");
    }
    seed(&["--force"], "seeded");
    assert!(!target.join("mine").exists());

    fs::remove_dir_all(&target).unwrap();
    fs::create_dir(&target).unwrap();
    seed(&[f.join("main").to_str().unwrap()], "seeded");
    let lock = fs::File::options().write(true).open(f.join("main/target/debug/.cargo-lock")).unwrap();
    lock.lock().unwrap();
    seed(&["--force"], "a build is running");
    drop(lock);

    let shared = f.join("shared");
    write(shared.join("theirs"), "x");
    fs::remove_dir_all(&target).unwrap();
    let (main_t, absent) = (f.join("main/target"), f.join("absent"));
    for (to, args) in [(&shared, &[][..]), (&shared, &["--force"]), (&main_t, &["--force"]), (&absent, &["--force"])] {
        symlink(to, &target).unwrap();
        seed(args, "symbolic link");
        assert_eq!(&fs::read_link(&target).unwrap(), to);
        fs::remove_file(&target).unwrap();
    }
    assert!(fs::read_to_string(shared.join("theirs")).unwrap() == "x" && f.join("main/target/debug").is_dir());

    fs::write(&target, "").unwrap();
    seed(&["--force"], "not a directory");
    fs::remove_file(&target).unwrap();
    seed(&["."], "FROM is this worktree");
    seed(&["../dep"], "not a checkout of this repository");
    let (ok, why) = f.seed("main", &[]);
    assert!(!ok && why.contains("main worktree"), "{why}");
    let out = f.command(common::FORGE, "two").args(["worktree", "seed"]).env("CARGO_TARGET_DIR", &shared).output().unwrap();
    assert!(!out.status.success() && common::stderr(&out).contains("CARGO_TARGET_DIR") && !target.exists());
}

#[cfg(unix)]
#[test]
fn worktree_seed_first_forge_build_hits_store_and_restores_incremental() {
    let f = Fixture::new("seed-portable-incr");
    let forge_raw = |dir: &str| {
        f.command(common::FORGE, dir)
            .args(["build", "--llvm", "--offline"])
            .env("FORGE_CARGO", common::toolchain_cargo())
            .env("FORGE_VERBOSE", "1").env("FORGE_NATIVE_CACHE", "0").env("FORGE_STORE_INCREMENTAL", "1")
            .output().unwrap()
    };
    let forge_ok = |dir: &str| { let o = forge_raw(dir); let e = common::stderr(&o); assert!(o.status.success(), "{e}"); e };

    let log1 = forge_ok("main");
    assert!(log1.contains("miss member ") && log1.contains("stored"), "{log1}");
    let (ok, line) = f.seed("two", &[]);
    assert!(ok && line.contains("seeded") && f.join("two/target/debug/.forge-seeded").is_file() && !f.join("two/target/debug/incremental").exists(), "{line}");

    // Failed build preserves `.forge-seeded`.
    let member_lib = f.join("two/member/src/lib.rs");
    let orig = fs::read_to_string(&member_lib).unwrap();
    fs::write(&member_lib, "pub fn v() -> i32 { compile_error!(\"boom\") }").unwrap();
    assert!(!forge_raw("two").status.success() && f.join("two/target/debug/.forge-seeded").is_file());
    fs::write(&member_lib, &orig).unwrap();

    let log2 = forge_ok("two");
    assert!(log2.contains("hit member ") && f.script_runs("dep") == 1 && !f.join("two/target/debug/.forge-seeded").exists(), "{log2}");
    let vv = Command::new(common::toolchain_rustc()).arg("-vV").output().ok().map(|o| common::stdout(&o)).unwrap_or_default();
    if !(vv.contains("nightly") || vv.contains("dev")) { return; }

    let (incr, pending) = (f.join("two/target/debug/incremental"), f.join("two/target/debug/incremental/.forge-pending"));
    let has = |d: &Path, p: fn(&str) -> bool| fs::read_dir(d).into_iter().flatten().flatten().any(|e| p(&e.file_name().to_string_lossy()));
    assert!(has(&pending, |n| n.starts_with("member") && n.ends_with(".ptr")) && !has(&incr, |n| n.starts_with("member-")));
    fs::write(&member_lib, "pub fn v() -> i32 { 2 }").unwrap();
    let log3 = forge_ok("two");
    assert!(!log3.contains("completely ignoring cache") && !log3.contains("could not create session directory lock file"), "{log3}");
    assert!(has(&incr, |n| n.starts_with("member-")) && !has(&pending, |n| n.starts_with("member")));
}

#[cfg(unix)]
#[path = "worktree_seed/snapshots.rs"]
mod snapshots;
