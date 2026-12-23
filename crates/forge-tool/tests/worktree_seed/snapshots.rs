//! Exercise the real Cargo / rustc path, with no registry or network.
//! Each scenario runs with LLVM, and with the plugin `FORGE_BACKEND` names.
use super::{Fixture, common, git, write};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn rustc() -> PathBuf {
    let compiler = Path::new(env!("CARGO")).with_file_name("rustc");
    if compiler.is_file() {
        compiler
    } else {
        "rustc".into()
    }
}

/// Run `scenario` with LLVM on a nightly. Portable sessions need one.
fn with_llvm(scenario: impl FnOnce(Option<&Path>)) {
    let out = Command::new(rustc()).arg("-vV").output().unwrap();
    let version = String::from_utf8_lossy(&out.stdout);
    if version.contains("nightly") || version.contains("dev") {
        scenario(None);
    }
}

/// Run `scenario` with the Forge backend. CI names the plugin.
fn with_forge(scenario: impl FnOnce(Option<&Path>)) {
    let Some(plugin) = std::env::var_os("FORGE_BACKEND").map(PathBuf::from) else {
        eprintln!("skipped: FORGE_BACKEND names no plugin");
        return;
    };
    assert!(plugin.is_file(), "FORGE_BACKEND: {}", plugin.display());
    scenario(Some(&plugin));
}

const FLAGS: &str = "-Zquery-dep-graph --cfg=proof -Ccodegen-units=16";

fn build(f: &Fixture, tree: &str, plugin: Option<&Path>) -> Command {
    let mut cmd = default_build(f, tree);
    match plugin {
        // A unit that went to LLVM would prove nothing about Forge.
        Some(plugin) => cmd.arg("--no-llvm-fallback").env("FORGE_BACKEND", plugin),
        None => cmd.arg("--llvm").env_remove("FORGE_BACKEND"),
    };
    cmd
}

fn default_build(f: &Fixture, tree: &str) -> Command {
    let mut cmd = f.command(env!("CARGO_BIN_EXE_forge"), tree);
    cmd.args(["build", "--offline", "-j1"])
        .env("FORGE_CARGO", env!("CARGO"))
        .env("FORGE_VERBOSE", "1")
        .env("FORGE_NATIVE_CACHE", "0")
        .env("FORGE_STORE_INCREMENTAL", "1")
        .env("RUSTFLAGS", FLAGS);
    cmd
}

fn run(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{log}");
    log
}

fn fail(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!out.status.success(), "{log}");
    log
}

fn pack(log: &str, name: &str, fate: &str) -> bool {
    log.lines()
        .any(|line| line.contains(&format!("incr-pack {name} ")) && line.ends_with(fate))
}

fn restored(log: &str) -> bool {
    pack(log, "member", " restored")
}

fn edit(f: &Fixture, tree: &str, value: u32, proof: bool) {
    // A cold compile cannot satisfy this rustc assertion. A restore event
    // alone would only prove extraction, not reuse of an unchanged CGU.
    let assertion = if proof {
        r#"#![rustc_partition_reused(module="member-stable", cfg="proof")]"#
    } else {
        ""
    };
    write(
        f.dir.join(tree).join("member/src/lib.rs"),
        &format!(
            r#"
#![feature(rustc_attrs)]
#![allow(internal_features)]
{assertion}
pub mod stable {{
    #[inline(never)]
    pub fn identity(v: i32) -> i32 {{ v }}
}}
pub fn v() -> i32 {{ stable::identity({value}) }}
"#
        ),
    );
}

fn check(f: &Fixture, tree: &str, expected: i32) {
    let out = f
        .command(f.dir.join(tree).join("target/debug/app"), tree)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).starts_with(&format!("{expected} ")));
}

#[test]
fn divergent_first_builds_reuse_one_snapshot_with_private_writers_llvm() {
    with_llvm(|plugin| divergent_first_builds("divergent-llvm", plugin));
}

#[test]
fn divergent_first_builds_reuse_one_snapshot_with_private_writers_forge() {
    with_forge(|plugin| divergent_first_builds("divergent-forge", plugin));
}

fn divergent_first_builds(name: &str, plugin: Option<&Path>) {
    let f = Fixture::new(name);
    git(
        &f.dir.join("main"),
        &["worktree", "add", "-q", "-b", "three", "../three"],
    );
    edit(&f, "main", 1, false);
    let log = run(&mut build(&f, "main", plugin));
    assert!(pack(&log, "member", " stored"), "{log}");
    for (tree, value) in [("two", 2), ("three", 3)] {
        edit(&f, tree, value, true);
        let (ok, line) = f.seed(tree, &[]);
        assert!(ok && !line.contains(", 0 snapshot"), "{line}\n{log}");
        assert!(!f.dir.join(tree).join("target/debug/incremental").exists());
    }
    // An error in the crate is reported once and keeps the snapshot for the
    // build that fixes it.
    let source = f.dir.join("two/member/src/lib.rs");
    let good = fs::read_to_string(&source).unwrap();
    fs::write(&source, format!("{good}pub fn bad() -> i32 {{ \"no\" }}\n")).unwrap();
    let log = fail(&mut build(&f, "two", plugin));
    assert!(restored(&log), "{log}");
    assert_eq!(log.matches("error[E0308]").count(), 1, "{log}");
    fs::write(&source, good).unwrap();
    std::thread::scope(|scope| {
        for (tree, expected) in [("two", 42), ("three", 43)] {
            let f = &f;
            scope.spawn(move || {
                let log = run(&mut build(f, tree, plugin));
                assert!(restored(&log) && log.contains("miss member "), "{log}");
                check(f, tree, expected);
            });
        }
    });
    edit(&f, "two", 4, false);
    run(&mut build(&f, "two", plugin));
    check(&f, "two", 44);
    check(&f, "three", 43);
    check(&f, "main", 41);

    // The assertion is live with this backend: the same sources fail it
    // without a session.
    fs::remove_dir_all(f.dir.join("three/target")).unwrap();
    let log = fail(build(&f, "three", plugin).env("FORGE_HOME", f.dir.join("cold-home")));
    assert!(!restored(&log) && log.contains("member-stable"), "{log}");
}

/// Make the existing workspace dependency-free. The only possible reason
/// for a successful seed is then a portable session.
fn dependency_free(f: &Fixture, members: &str) {
    for tree in ["main", "two"] {
        write(
            f.dir.join(tree).join("Cargo.toml"),
            &format!("[workspace]\nmembers = [{members}]\nresolver = \"2\"\n"),
        );
    }
}

#[test]
fn an_edit_restores_its_crate_and_not_its_dependents_llvm() {
    with_llvm(|plugin| edited_crate_and_dependents("scope-llvm", plugin));
}

#[test]
fn an_edit_restores_its_crate_and_not_its_dependents_forge() {
    with_forge(|plugin| edited_crate_and_dependents("scope-forge", plugin));
}

fn edited_crate_and_dependents(name: &str, plugin: Option<&Path>) {
    let f = Fixture::new(name);
    dependency_free(&f, "\"member\", \"mid\"");
    for tree in ["main", "two"] {
        let mid = f.dir.join(tree).join("mid");
        write(
            mid.join("Cargo.toml"),
            "[package]\nname = \"mid\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmember = { path = \"../member\" }\n",
        );
        write(mid.join("src/lib.rs"), "pub fn m() -> i32 { member::v() }");
    }
    let log = run(&mut build(&f, "main", plugin));
    for name in ["member", "mid"] {
        assert!(pack(&log, name, " stored"), "{name}: {log}");
    }
    let seed = || {
        let (ok, line) = f.seed("two", &["--force"]);
        assert!(ok && line.contains("2 snapshot"), "{line}\n{log}");
    };
    // The key of `mid` has the contents of `member`.
    let member = f.dir.join("two/member/src/lib.rs");
    let original = fs::read_to_string(&member).unwrap();
    fs::write(&member, "pub fn v() -> i32 { 2 }").unwrap();
    seed();
    let log = run(&mut build(&f, "two", plugin));
    assert!(restored(&log) && log.contains("miss mid "), "{log}");
    assert!(!pack(&log, "mid", " restored"), "{log}");

    // With `member` as it was, `mid` starts from its own snapshot.
    fs::write(&member, original).unwrap();
    write(
        f.dir.join("two/mid/src/lib.rs"),
        "pub fn m() -> i32 { member::v() + 1 }",
    );
    seed();
    let log = run(&mut build(&f, "two", plugin));
    assert!(
        log.contains("hit member ") && pack(&log, "mid", " restored"),
        "{log}"
    );
}

/// The compiler in front of the real one, for `member`. It notes what
/// generates the code of each rustc it runs: `llvm`, `forge`, or `forge+llvm`
/// (the plugin told to use LLVM). The files next to it change what it does.
struct Front<'a> {
    f: &'a Fixture,
    plugin: Option<&'a Path>,
    /// Leave out `--no-llvm-fallback`: what `forge build` does by itself.
    fallback: bool,
}

impl<'a> Front<'a> {
    fn new(f: &'a Fixture, plugin: Option<&'a Path>, fallback: bool) -> Self {
        let script = r#"#!/bin/sh
case " $* " in *" --crate-name member "*) ;; *) exec RUSTC "$@" ;; esac
case " $* " in *codegen-backend=*) by=forge ;; *) by=llvm ;; esac
[ "${__FORGE_LLVM_CODEGEN:-0}" = 1 ] && by=forge+llvm
echo $by >> DIR/calls
# The plugin fails by itself: a panic, or something it does not support.
if [ $by = forge ] && [ -e DIR/panic ]; then export FORGE_TEST_PANIC=member; fi
if [ $by = forge ] && [ -e DIR/unsupported ]; then
    echo '{"$message_type":"diagnostic","message":"forge failed to compile member: unsupported","code":null,"level":"error","spans":[],"children":[],"rendered":"error: unsupported"}' >&2
    exit 1
fi
[ -e DIR/poison ] || exec RUSTC "$@"
# The store only proves that a pack is what was stored. This session is bad
# from the start: the real rustc panics when it loads the query cache.
RUSTC "$@" || exit
for arg; do case $arg in incremental=*) dir=${arg#incremental=} ;; esac; done
[ -n "$dir" ] || exit 0
# The position of the footer, before the 13 bytes that end the file.
find "$dir" -name query-cache.bin | while read -r file; do
    size=$(wc -c < "$file")
    printf '\377\377\377\377\377\377\377\377' | dd of="$file" bs=1 seek=$((size - 21)) conv=notrunc 2>/dev/null
done
"#;
        let dir = f.dir.join("bin");
        common::write_executable(
            &dir.join("rustc"),
            &script
                .replace("RUSTC", &format!("{:?}", rustc()))
                .replace("DIR", &dir.display().to_string()),
        );
        Front {
            f,
            plugin,
            fallback,
        }
    }

    fn set(&self, what: &str, on: bool) {
        let file = self.f.dir.join("bin").join(what);
        if on {
            fs::write(file, "").unwrap();
        } else {
            fs::remove_file(file).unwrap();
        }
    }

    fn build(&self, tree: &str) -> Command {
        let _ = fs::remove_file(self.f.dir.join("bin/calls"));
        let mut cmd = if self.fallback {
            default_build(self.f, tree)
        } else {
            build(self.f, tree, self.plugin)
        };
        if let Some(plugin) = self.plugin {
            cmd.env("FORGE_BACKEND", plugin);
        }
        cmd.env("FORGE_RUSTC", self.f.dir.join("bin/rustc"));
        cmd
    }

    /// What generated the code of `member` in the last build, run by run.
    fn calls(&self) -> Vec<String> {
        let text = fs::read_to_string(self.f.dir.join("bin/calls")).unwrap_or_default();
        text.lines().map(str::to_owned).collect()
    }

    /// The store of a build of `main` whose session of `member` is bad.
    fn poisoned_main(&self) {
        self.set("poison", true);
        let log = run(&mut self.build("main"));
        assert!(pack(&log, "member", " stored"), "{log}");
        self.set("poison", false);
    }

    fn seed(&self, tree: &str) {
        let (ok, line) = self.f.seed(tree, &[]);
        assert!(ok && !line.contains(", 0 snapshot"), "{line}");
    }

    fn value(&self, tree: &str, value: i32) {
        let source = self.f.dir.join(tree).join("member/src/lib.rs");
        write(source, &format!("pub fn v() -> i32 {{ {value} }}"));
    }

    /// The build that meets the bad session. The crash is said, by rustc or
    /// in Forge's warning, and nothing is remembered of it.
    fn crashes(&self, tree: &str) {
        let mut cmd = self.build(tree);
        let log = if self.fallback {
            run(&mut cmd)
        } else {
            fail(&mut cmd)
        };
        assert!(restored(&log), "{log}");
        assert!(log.contains("MemDecoder exhausted"), "{log}");
        assert!(
            log.contains("rustc crashed on `member` with an incremental session restored"),
            "{log}"
        );
        assert!(!log.contains("the Forge backend panicked"), "{log}");
        assert_eq!(log.contains("using LLVM"), self.fallback, "{log}");
        // The report of rustc once, and nothing run again behind it but the
        // fallback the warning is about.
        let shown = log.matches("the compiler unexpectedly panicked").count();
        assert_eq!(shown, usize::from(!self.fallback), "{log}");
        let expected: &[&str] = match (self.plugin, self.fallback) {
            (None, _) => &["llvm"],
            (_, false) => &["forge"],
            (_, true) => &["forge", "forge+llvm"],
        };
        assert_eq!(self.calls(), expected, "{log}");
        assert_eq!(llvm_only(self.f), [""; 0], "{log}");
    }

    /// The backend asked for compiles `member`, at once and without the
    /// store's session.
    fn compiles(&self, tree: &str, expected: i32) {
        let log = run(&mut self.build(tree));
        assert!(log.contains("miss member ") && !restored(&log), "{log}");
        assert!(
            !log.contains("forge: warning") && !log.contains("rustc crashed"),
            "{log}"
        );
        assert_eq!(
            self.calls(),
            [if self.plugin.is_some() {
                "forge"
            } else {
                "llvm"
            }],
            "{log}"
        );
        assert_eq!(llvm_only(self.f), [""; 0], "{log}");
        check(self.f, tree, expected);
    }
}

/// What the store remembers as LLVM's: `<crate>: <reason>`.
fn llvm_only(f: &Fixture) -> Vec<String> {
    let dir = f.dir.join("forge-home/store/v2/llvm-only");
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.file_name().len() == 64)
        .map(|entry| fs::read_to_string(entry.path()).unwrap())
        .collect()
}

#[test]
fn a_snapshot_that_crashes_rustc_is_used_once_llvm() {
    with_llvm(|plugin| crashing_snapshot("crash-llvm", plugin, false));
}

#[test]
fn a_snapshot_that_crashes_rustc_is_used_once_forge() {
    with_forge(|plugin| crashing_snapshot("crash-forge", plugin, false));
}

#[test]
fn a_snapshot_that_crashes_rustc_is_used_once_forge_or_llvm() {
    with_forge(|plugin| crashing_snapshot("crash-default", plugin, true));
}

fn crashing_snapshot(name: &str, plugin: Option<&Path>, fallback: bool) {
    let f = Fixture::new(name);
    git(
        &f.dir.join("main"),
        &["worktree", "add", "-q", "-b", "three", "../three"],
    );
    let front = Front::new(&f, plugin, fallback);
    front.poisoned_main();
    front.value("two", 2);
    front.seed("two");
    front.crashes("two");
    if fallback {
        check(&f, "two", 42);
        front.value("two", 3);
        front.compiles("two", 43);
    } else {
        assert!(f.dir.join("two/target/debug/.forge-seeded").is_file());
        front.compiles("two", 42);
    }
    // `main` still names the snapshot, so another worktree meets it, once.
    front.value("three", 4);
    front.seed("three");
    front.crashes("three");
    front.value("three", 5);
    front.compiles("three", 45);
}

#[test]
fn a_session_restored_after_a_hit_that_crashes_rustc_is_used_once_llvm() {
    with_llvm(|plugin| crashing_lazy_session("crash-lazy-llvm", plugin, false));
}

#[test]
fn a_session_restored_after_a_hit_that_crashes_rustc_is_used_once_forge() {
    with_forge(|plugin| crashing_lazy_session("crash-lazy-forge", plugin, false));
}

#[test]
fn a_session_restored_after_a_hit_that_crashes_rustc_is_used_once_forge_or_llvm() {
    with_forge(|plugin| crashing_lazy_session("crash-lazy-default", plugin, true));
}

/// The first build of the seeded worktree hits the store, and its first edit
/// loads the session.
fn crashing_lazy_session(name: &str, plugin: Option<&Path>, fallback: bool) {
    let f = Fixture::new(name);
    let front = Front::new(&f, plugin, fallback);
    front.poisoned_main();
    front.seed("two");
    let log = run(&mut front.build("two"));
    assert!(log.contains("hit member ") && !restored(&log), "{log}");
    front.value("two", 2);
    front.crashes("two");
    front.value("two", 3);
    front.compiles("two", 43);
}

/// The bad session crashes rustc before macro expansion is over. With a
/// proc-macro of Forge's to load, rustc is run again before that one is
/// blamed, as Forge says. The second run must not get the session too.
#[cfg(any(target_os = "macos", target_env = "gnu"))]
#[test]
fn a_restored_session_that_crashes_rustc_does_not_blame_a_proc_macro() {
    with_forge(|plugin| {
        for lazy in [false, true] {
            let f = Fixture::new(&format!("crash-macro-{lazy}"));
            for tree in ["main", "two"] {
                let root = f.dir.join(tree);
                write(
                    root.join("mac/Cargo.toml"),
                    "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
                );
                write(
                    root.join("mac/src/lib.rs"),
                    "#[proc_macro]\npub fn id(t: proc_macro::TokenStream) -> proc_macro::TokenStream { t }",
                );
                write(
                    root.join("member/Cargo.toml"),
                    "[package]\nname = \"member\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmac = { path = \"../mac\" }\n",
                );
                write(
                    root.join("member/src/lib.rs"),
                    "pub fn v() -> i32 { mac::id!(1) }",
                );
            }
            let front = Front::new(&f, plugin, true);
            front.poisoned_main();
            front.seed("two");
            if lazy {
                let log = run(&mut front.build("two"));
                assert!(log.contains("hit member ") && !restored(&log), "{log}");
            }
            write(
                f.dir.join("two/member/src/lib.rs"),
                "pub fn v() -> i32 { mac::id!(2) }",
            );
            let log = run(&mut front.build("two"));
            assert!(restored(&log) && log.contains("nothing is blamed"), "{log}");
            assert!(!log.contains("forge: warning"), "{log}");
            assert_eq!(front.calls(), ["forge", "forge"], "{log}");
            assert_eq!(llvm_only(&f), [""; 0], "{log}");
            check(&f, "two", 42);
        }
    });
}

/// With a good snapshot, what fails is the source or the backend.
#[test]
fn a_restored_snapshot_does_not_hide_whose_failure_it_is() {
    with_forge(|plugin| {
        let f = Fixture::new("blame");
        git(
            &f.dir.join("main"),
            &["worktree", "add", "-q", "-b", "three", "../three"],
        );
        let front = Front::new(&f, plugin, true);
        let log = run(&mut front.build("main"));
        assert!(pack(&log, "member", " stored"), "{log}");

        // An error of the crate: said once, and the snapshot stays.
        write(
            f.dir.join("two/member/src/lib.rs"),
            "pub fn v() -> i32 { \"no\" }",
        );
        front.seed("two");
        for _ in 0..2 {
            let log = fail(&mut front.build("two"));
            assert!(restored(&log) && !log.contains("rustc crashed"), "{log}");
            assert_eq!(log.matches("error[E0308]").count(), 1, "{log}");
            assert_eq!(front.calls(), ["forge"], "{log}");
            assert_eq!(llvm_only(&f), [""; 0], "{log}");
        }

        // The plugin panics. On a restored session that proves nothing yet;
        // on the next compile, without one, it does.
        front.set("panic", true);
        front.value("two", 2);
        let log = run(&mut front.build("two"));
        assert!(
            restored(&log)
                && log.contains("rustc crashed on `member`")
                && log.contains("FORGE_TEST_PANIC"),
            "{log}"
        );
        assert_eq!(front.calls(), ["forge", "forge+llvm"], "{log}");
        assert_eq!(llvm_only(&f), [""; 0], "{log}");
        front.value("two", 3);
        let log = run(&mut front.build("two"));
        assert!(
            !restored(&log) && log.contains("the Forge backend panicked on `member`"),
            "{log}"
        );
        assert_eq!(front.calls(), ["forge", "forge+llvm"], "{log}");
        let known = llvm_only(&f);
        assert!(
            known.len() == 1 && known[0].starts_with("member: the backend panicked at "),
            "{known:?}"
        );
        front.value("two", 4);
        run(&mut front.build("two"));
        assert_eq!(front.calls(), ["llvm"]);
        check(&f, "two", 44);
        front.set("panic", false);

        // What the backend says it does not support is no crash: remembered
        // at once, restored session or not.
        fs::remove_dir_all(f.dir.join("forge-home/store/v2/llvm-only")).unwrap();
        front.set("unsupported", true);
        front.value("three", 5);
        front.seed("three");
        let log = run(&mut front.build("three"));
        assert!(
            restored(&log) && log.contains("the Forge backend cannot compile `member` yet"),
            "{log}"
        );
        assert_eq!(front.calls(), ["forge", "forge+llvm"], "{log}");
        assert_eq!(
            llvm_only(&f),
            ["member: forge failed to compile member: unsupported\n"],
            "{log}"
        );
        check(&f, "three", 45);
    });
}

#[test]
fn snapshot_only_seed_falls_back_on_changed_inputs_or_damage_llvm() {
    with_llvm(|plugin| changed_inputs_or_damage("snapshot-only-llvm", plugin));
}

#[test]
fn snapshot_only_seed_falls_back_on_changed_inputs_or_damage_forge() {
    with_forge(|plugin| changed_inputs_or_damage("snapshot-only-forge", plugin));
}

fn changed_inputs_or_damage(name: &str, plugin: Option<&Path>) {
    let f = Fixture::new(name);
    dependency_free(&f, "\"member\"");
    for tree in ["main", "two"] {
        let root = f.dir.join(tree);
        write(
            root.join("member/Cargo.toml"),
            "[package]\nname = \"member\"\nversion = \"1.0.0\"\nedition = \"2021\"\n[features]\nextra = []\n",
        );
        write(
            root.join("member/src/lib.rs"),
            "pub const INPUT: &str = env!(\"SNAPSHOT_INPUT\");",
        );
    }
    let compile = |tree: &str| {
        let mut cmd = build(&f, tree, plugin);
        cmd.env("SNAPSHOT_INPUT", "same");
        cmd
    };
    let log = run(&mut compile("main"));
    let hints = |tree: &str| f.dir.join(tree).join("target/debug/.forge-snapshots");
    let hint = fs::read_dir(hints("main"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .file_name();
    let pack = fs::read_dir(f.dir.join("forge-home/store/v2/incr-packs"))
        .unwrap()
        .flat_map(|shard| fs::read_dir(shard.unwrap().path()).unwrap())
        .next()
        .unwrap()
        .unwrap()
        .path();
    let seed = || {
        let (ok, line) = f.seed("two", &["--force"]);
        assert!(ok && line.contains("1 snapshot"), "{line}\n{log}");
    };
    let cold = |cmd: &mut Command| {
        let log = run(cmd);
        assert!(log.contains("miss member ") && !restored(&log), "{log}");
    };
    let edit = |n: usize| {
        write(
            f.dir.join("two/member/src/lib.rs"),
            &format!(
                "pub const INPUT: &str = env!(\"SNAPSHOT_INPUT\");\npub const N: usize = {n};"
            ),
        )
    };
    edit(1);
    seed();
    cold(compile("two").env("SNAPSHOT_INPUT", "other"));
    seed();
    cold(compile("two").args(["--features", "extra"]));
    seed();
    cold(compile("two").env("RUSTFLAGS", format!("{FLAGS} --cfg=other")));
    seed();
    cold(compile("two").env("CARGO_PROFILE_DEV_OPT_LEVEL", "1"));
    seed();
    cold(compile("two").env("FORGE_STORE_INCREMENTAL", "0"));

    seed();
    edit(2);
    fs::write(hints("two").join(&hint), "../not-a-key\n").unwrap();
    cold(&mut compile("two"));
    seed();
    edit(3);
    let mut bytes = fs::read(&pack).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x80;
    fs::write(&pack, bytes).unwrap();
    cold(&mut compile("two"));
    seed();
    fs::remove_file(pack).unwrap();
    edit(4);
    cold(&mut compile("two"));

    // A symlink to otherwise valid metadata must never be followed. A
    // failed force seed must leave the existing target intact.
    let original = hints("main").join(&hint);
    let saved = f.dir.join("saved");
    fs::rename(&original, &saved).unwrap();
    std::os::unix::fs::symlink(&saved, &original).unwrap();
    let sentinel = f.dir.join("two/target/sentinel");
    fs::write(&sentinel, "keep").unwrap();
    let (ok, line) = f.seed("two", &["--force"]);
    assert!(!ok && line.contains("no dependency or snapshot"), "{line}");
    assert_eq!(fs::read_to_string(sentinel).unwrap(), "keep");
}
