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
    let mut cmd = f.command(env!("CARGO_BIN_EXE_forge"), tree);
    cmd.args(["build", "--offline", "-j1"]);
    match plugin {
        // A unit that went to LLVM would prove nothing about Forge.
        Some(plugin) => cmd.arg("--no-llvm-fallback").env("FORGE_BACKEND", plugin),
        None => cmd.arg("--llvm").env_remove("FORGE_BACKEND"),
    };
    cmd.env("FORGE_CARGO", env!("CARGO"))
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

#[test]
fn a_snapshot_that_crashes_rustc_is_used_once_llvm() {
    with_llvm(|plugin| crashing_snapshot("crash-llvm", plugin));
}

#[test]
fn a_snapshot_that_crashes_rustc_is_used_once_forge() {
    with_forge(|plugin| crashing_snapshot("crash-forge", plugin));
}

/// The store only proves that a pack is what was stored. Here rustc's own
/// session was already bad: the compiler in front of the real one damages
/// the query cache it just wrote, and the real rustc panics when it loads it.
fn crashing_snapshot(name: &str, plugin: Option<&Path>) {
    let f = Fixture::new(name);
    let (shim, poison) = (f.dir.join("bin/rustc"), f.dir.join("poison"));
    common::write_executable(
        &shim,
        &format!(
            r#"#!/bin/sh
[ -e {poison:?} ] || exec {rustc:?} "$@"
{rustc:?} "$@" || exit
for arg; do case $arg in incremental=*) dir=${{arg#incremental=}} ;; esac; done
[ -n "$dir" ] || exit 0
# The position of the footer, before the 13 bytes that end the file.
find "$dir" -name query-cache.bin | while read -r file; do
    size=$(wc -c < "$file")
    printf '\377\377\377\377\377\377\377\377' | dd of="$file" bs=1 seek=$((size - 21)) conv=notrunc 2>/dev/null
done
"#,
            rustc = rustc(),
        ),
    );
    let build = |tree: &str| {
        let mut cmd = build(&f, tree, plugin);
        cmd.env("FORGE_RUSTC", &shim);
        cmd
    };
    fs::write(&poison, "").unwrap();
    let log = run(&mut build("main"));
    assert!(pack(&log, "member", " stored"), "{log}");
    fs::remove_file(&poison).unwrap();

    write(
        f.dir.join("two/member/src/lib.rs"),
        "pub fn v() -> i32 { 2 }",
    );
    let (ok, line) = f.seed("two", &[]);
    assert!(ok && !line.contains(", 0 snapshot"), "{line}");
    // The crash is shown, and nothing is run again behind it.
    let log = fail(&mut build("two"));
    assert!(restored(&log), "{log}");
    assert_eq!(
        log.matches("the compiler unexpectedly panicked").count(),
        1,
        "{log}"
    );
    assert!(f.dir.join("two/target/debug/.forge-seeded").is_file());
    // The next build does not take the same snapshot.
    let log = run(&mut build("two"));
    assert!(log.contains("miss member ") && !restored(&log), "{log}");
    check(&f, "two", 42);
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
