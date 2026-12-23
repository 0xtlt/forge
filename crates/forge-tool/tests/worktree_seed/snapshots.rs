//! Exercise the real Cargo / rustc path, with no registry or network.
use super::{Fixture, git, write};
use std::fs;
use std::path::Path;
use std::process::Command;

fn nightly() -> bool {
    let compiler = Path::new(env!("CARGO")).with_file_name("rustc");
    let out = Command::new(if compiler.is_file() {
        compiler
    } else {
        "rustc".into()
    })
    .arg("-vV")
    .output()
    .unwrap();
    let version = String::from_utf8_lossy(&out.stdout);
    version.contains("nightly") || version.contains("dev")
}

const FLAGS: &str = "-Zquery-dep-graph --cfg=proof -Ccodegen-units=16";

fn build(f: &Fixture, tree: &str) -> Command {
    let mut cmd = f.command(env!("CARGO_BIN_EXE_forge"), tree);
    cmd.args(["build", "--llvm", "--offline", "-j1"])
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

fn restored(log: &str) -> bool {
    log.lines()
        .any(|line| line.contains("incr-pack member ") && line.ends_with(" restored"))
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
fn divergent_first_builds_reuse_one_snapshot_with_private_writers() {
    if !nightly() {
        return;
    }
    let f = Fixture::new("divergent");
    git(
        &f.dir.join("main"),
        &["worktree", "add", "-q", "-b", "three", "../three"],
    );
    edit(&f, "main", 1, false);
    let log = run(&mut build(&f, "main"));
    assert!(
        log.contains("incr-pack member ") && log.contains(" stored"),
        "{log}"
    );
    for (tree, value) in [("two", 2), ("three", 3)] {
        edit(&f, tree, value, true);
        let (ok, line) = f.seed(tree, &[]);
        assert!(ok && !line.contains(", 0 snapshot"), "{line}\n{log}");
        assert!(!f.dir.join(tree).join("target/debug/incremental").exists());
    }
    std::thread::scope(|scope| {
        for (tree, expected) in [("two", 42), ("three", 43)] {
            let f = &f;
            scope.spawn(move || {
                let log = run(&mut build(f, tree));
                assert!(restored(&log) && log.contains("miss member "), "{log}");
                check(f, tree, expected);
            });
        }
    });
    edit(&f, "two", 4, false);
    run(&mut build(&f, "two"));
    check(&f, "two", 44);
    check(&f, "three", 43);
    check(&f, "main", 41);
}

#[test]
fn snapshot_only_seed_falls_back_on_changed_inputs_or_damage() {
    if !nightly() {
        return;
    }
    let f = Fixture::new("snapshot-only");
    // Make the existing workspace dependency-free. The only possible
    // reason for a successful seed is a portable session.
    for tree in ["main", "two"] {
        let root = f.dir.join(tree);
        write(
            root.join("Cargo.toml"),
            "[workspace]\nmembers = [\"member\"]\nresolver = \"2\"\n",
        );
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
        let mut cmd = build(&f, tree);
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
