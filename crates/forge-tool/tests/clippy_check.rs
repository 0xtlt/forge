//! `forge check` and `forge clippy` take their units from the store.
//!
//! The same clippy scenario runs twice: with a stand-in for clippy-driver,
//! which every toolchain can run, and with the clippy of an installed
//! toolchain, if any has one.
#![cfg(unix)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// What cargo-clippy puts between the arguments in `CLIPPY_ARGS`.
const SEPARATOR: &str = "__CLIPPY_HACKERY__";

/// Like clippy-driver: skips the path to rustc, appends `CLIPPY_ARGS`, and
/// reads a configuration file no argument names.
const STAND_IN: &str = r#"#!/bin/sh
case "$1" in */rustc) rustc=$1; shift ;; *) exit 90 ;; esac
flags=$(printf %s "$CLIPPY_ARGS" | sed 's/__CLIPPY_HACKERY__/ /g')
if [ -f "$CARGO_MANIFEST_DIR/clippy.toml" ]; then flags="$flags -W missing-docs"; fi
exec "$rustc" "$@" $flags
"#;

enum Clippy {
    StandIn,
    Toolchain(String),
}

struct Project {
    dir: PathBuf,
    clippy: Clippy,
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

struct Run {
    ok: bool,
    hits: BTreeSet<String>,
    compiled: BTreeSet<String>,
    stderr: String,
    /// Cargo's JSON messages, sorted: units finish in any order.
    messages: Vec<String>,
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| s.to_string()).collect()
}

impl Project {
    /// `app` depends on `util` (both workspace members, for clippy-driver)
    /// and `util` on `outside` (not a member, for rustc).
    fn new(name: &str, clippy: Clippy) -> Project {
        let dir = std::env::temp_dir().join(format!("forge-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let project = Project { dir: { fs::create_dir_all(&dir).unwrap(); dir.canonicalize().unwrap() }, clippy };
        let package = |name: &str, deps: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\n{deps}");
        project.write("ws/Cargo.toml", "[workspace]\nmembers = [\"app\", \"util\"]\nresolver = \"2\"\n");
        project.write("ws/app/Cargo.toml", &package("app", "util = { path = \"../util\" }\n"));
        project.write("ws/app/src/main.rs", "fn main() {\n    println!(\"{}\", util::add(1, 2));\n}\n");
        project.write("ws/util/Cargo.toml", &package("util", "outside = { path = \"../../outside\" }\n"));
        project.write("ws/util/src/lib.rs", "//! Docs.\n\npub fn add(a: u32, b: u32) -> u32 {\n    let leftover = 1;\n    return outside::add(a, b);\n}\n");
        project.write("outside/Cargo.toml", &package("outside", ""));
        project.write("outside/src/lib.rs", "//! Docs.\n\n/// Adds.\npub fn add(a: u32, b: u32) -> u32 {\n    a + b\n}\n");
        project.write("bin/clippy-driver", STAND_IN);
        fs::set_permissions(project.dir.join("bin/clippy-driver"), fs::Permissions::from_mode(0o755)).unwrap();
        project
    }

    fn write(&self, path: &str, text: &str) {
        let path = self.dir.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn clean(&self) {
        fs::remove_dir_all(self.dir.join("ws/target")).unwrap();
    }

    fn forge(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        // The cargo running this test describes itself in the environment.
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy();
            let prefixed = ["CARGO", "RUSTC", "RUSTDOC", "RUSTFLAGS", "CLIPPY_", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if (prefixed && name != "CARGO_HOME") || name == "SYSROOT" {
                cmd.env_remove(&*name);
            }
        }
        cmd.current_dir(self.dir.join("ws")).env("FORGE_HOME", self.dir.join("home")).env("FORGE_VERBOSE", "1").env("CARGO_NET_OFFLINE", "true");
        cmd
    }

    fn check(&self, args: &[&str]) -> Run {
        Run::of(self.forge().arg("check").args(args).output().unwrap())
    }

    fn clippy(&self, args: &[&str]) -> Run {
        self.clippy_with(args, &[])
    }

    /// `forge clippy <args> -- <lints>`.
    fn clippy_with(&self, args: &[&str], lints: &[&str]) -> Run {
        Run::of(self.clippy_command(args, lints).output().unwrap())
    }

    fn clippy_command(&self, args: &[&str], lints: &[&str]) -> Command {
        let mut cmd = self.forge();
        match &self.clippy {
            // What cargo-clippy does.
            Clippy::StandIn => {
                let lints: String = lints.iter().map(|l| format!("{l}{SEPARATOR}")).collect();
                cmd.arg("check").args(args).env("RUSTC_WORKSPACE_WRAPPER", self.dir.join("bin/clippy-driver")).env("CLIPPY_ARGS", lints);
            }
            Clippy::Toolchain(name) => {
                cmd.arg(format!("+{name}")).arg("clippy").args(args).arg("--").args(lints);
            }
        }
        cmd
    }

    /// Runs the wrapper itself, as cargo does, on a one-file crate.
    fn wrapper(&self, compiler: &[&str], flags: &[&str], env: &BTreeMap<&str, String>) -> (String, Output) {
        let out = self.dir.join("direct/target/debug/deps");
        fs::create_dir_all(&out).unwrap();
        for entry in fs::read_dir(&out).unwrap().flatten().filter(|e| e.path().is_file()) {
            fs::remove_file(entry.path()).unwrap();
        }
        self.write("direct/target/CACHEDIR.TAG", "");
        self.write("direct/session", "");
        let mut cmd = self.forge();
        cmd.current_dir(self.dir.join("direct"))
            .args(compiler)
            .args(["--crate-name", "direct", "--edition=2021", "src/lib.rs", "--crate-type", "lib", "--emit=dep-info,metadata", "-Cextra-filename=-1", "--out-dir"])
            .arg(&out)
            .args(flags)
            .env("__FORGE_WRAPPER", "1")
            .env("__FORGE_STORE", self.dir.join("home/store"))
            .env("__FORGE_RUSTC_ID", "direct")
            .env("__FORGE_SESSION", self.dir.join("direct/session"))
            .envs(env);
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(out.join("libdirect-1.rmeta").is_file() && out.join("direct-1.d").is_file());
        let session = fs::read_to_string(self.dir.join("direct/session")).unwrap();
        (session.split('\t').next().unwrap().to_string(), output)
    }
}

/// A direct run of the wrapper needs no rustup proxy.
fn rustc() -> String {
    let out = Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    format!("{}/bin/rustc", String::from_utf8(out.stdout).unwrap().trim())
}

impl Run {
    fn of(out: Output) -> Run {
        let stderr = String::from_utf8(out.stderr).unwrap();
        let units = |kind: &str| {
            let prefix = format!("forge:   {kind} ");
            stderr.lines().filter_map(|l| l.strip_prefix(&prefix)?.split(' ').next()).map(str::to_string).collect()
        };
        let mut messages: Vec<_> = String::from_utf8(out.stdout).unwrap().lines().map(str::to_string).collect();
        messages.sort();
        Run { ok: out.status.success(), hits: units("hit"), compiled: units("miss"), messages, stderr }
    }

    #[track_caller]
    fn expect(self, ok: bool, hits: &[&str], compiled: &[&str]) -> Run {
        assert_eq!((self.ok, &self.hits, &self.compiled), (ok, &set(hits), &set(compiled)), "{}", self.stderr);
        self
    }

    /// What the compiler said, without cargo's progress and counts (which
    /// depend on the order units finish in) and forge's summary.
    fn diagnostics(&self) -> Vec<&str> {
        let other = |l: &str| l.starts_with("forge:") || l.contains(" generated ") || ["Locking", "Checking", "Finished", "Blocking"].iter().any(|w| l.trim_start().starts_with(w));
        let mut lines: Vec<_> = self.stderr.lines().filter(|l| !other(l)).collect();
        lines.sort();
        lines
    }
}

const ALL: &[&str] = &["app", "outside", "util"];
const MEMBERS: &[&str] = &["app", "util"];

fn clippy_scenario(project: &Project) {
    let warning = match project.clippy {
        Clippy::StandIn => "unused variable",
        Clippy::Toolchain(_) => "needless_return",
    };

    // A clean target directory: everything comes from the store, and says
    // the same. Cargo asks the compiler for the same JSON in both formats.
    let cold = project.clippy(&[]).expect(true, &[], ALL);
    assert!(cold.stderr.contains(warning), "{}", cold.stderr);
    project.clean();
    let warm = project.clippy(&[]).expect(true, ALL, &[]);
    assert_eq!(cold.diagnostics(), warm.diagnostics());
    project.clean();
    let compiled = project.clippy(&["--message-format=json", "--no-store"]).expect(true, &[], &[]);
    assert!(compiled.messages.iter().any(|m| m.contains("compiler-message") && m.contains(warning)), "{:?}", compiled.messages);
    project.clean();
    let replayed = project.clippy(&["--message-format=json"]).expect(true, ALL, &[]);
    assert_eq!(replayed.messages, compiled.messages);
    project.clean();

    // A lint flag is another unit. One that fails is never stored.
    for _ in 0..2 {
        let denied = project.clippy_with(&[], &["-Dwarnings"]);
        assert!(!denied.ok && denied.stderr.contains("error: unused variable"), "{}", denied.stderr);
        assert_eq!(denied.hits, set(&["outside"]), "{}", denied.stderr);
        project.clean();
    }
    let warned = project.clippy_with(&[], &["-Wunreachable-pub"]).expect(true, &["outside"], MEMBERS);
    assert!(warned.stderr.contains(warning));
    project.clean();
    project.clippy_with(&[], &["-Wunreachable-pub"]).expect(true, ALL, &[]);
    project.clean();

    // So is a configuration file, which no cargo argument names.
    let config_warning = match project.clippy {
        Clippy::StandIn => "missing documentation",
        Clippy::Toolchain(_) => "too_many_arguments",
    };
    project.write("ws/util/clippy.toml", "too-many-arguments-threshold = 1\n");
    let configured = project.clippy(&[]);
    assert!(configured.ok && configured.compiled.contains("util"), "{}", configured.stderr);
    assert!(configured.stderr.contains(config_warning), "{}", configured.stderr);
    project.clean();
    let replayed = project.clippy(&[]).expect(true, ALL, &[]);
    assert!(replayed.stderr.contains(config_warning), "{}", replayed.stderr);
    project.clean();
    let denied = project.clippy_with(&[], &["-Dwarnings"]);
    assert!(!denied.ok && !denied.hits.contains("util"), "{}", denied.stderr);
    project.clean();
    fs::remove_file(project.dir.join("ws/util/clippy.toml")).unwrap();
    let back = project.clippy(&[]).expect(true, ALL, &[]);
    assert!(back.stderr.contains(warning) && !back.stderr.contains(config_warning), "{}", back.stderr);
    project.clean();

    // `check` does not take what clippy said.
    let checked = project.check(&[]);
    assert!(checked.ok && checked.compiled.contains("util"), "{}", checked.stderr);
    project.clean();

    // With nothing left to warn about, -Dwarnings passes and is stored.
    project.write("ws/util/src/lib.rs", "//! Docs.\n\npub fn add(a: u32, b: u32) -> u32 {\n    outside::add(a, b)\n}\n");
    let fixed = project.clippy_with(&[], &["-Dwarnings"]);
    assert!(fixed.ok && fixed.compiled.contains("util"), "{}", fixed.stderr);
    project.clean();
    project.clippy_with(&[], &["-Dwarnings"]).expect(true, ALL, &[]);
    project.clean();

    // Through the store's hits, cargo's own freshness still works.
    project.clippy(&[]);
    project.clippy(&[]).expect(true, &[], &[]);

    // Cargo runs a fresh unit again when the links are turned off.
    let mut unlinked = project.clippy_command(&[], &[]);
    unlinked.env("CLIPPY_DISABLE_DOCS_LINKS", "1");
    let run = |cmd: &mut Command| Run::of(cmd.output().unwrap());
    run(&mut unlinked).expect(true, &[], MEMBERS);
    run(&mut unlinked).expect(true, &[], &[]);
    project.clippy(&[]).expect(true, MEMBERS, &[]);

    // A driver that changed is another compiler.
    if let Clippy::StandIn = project.clippy {
        project.clean();
        project.write("bin/clippy-driver", &format!("{STAND_IN}# rebuilt\n"));
        assert_eq!(project.clippy(&[]).hits, set(&["outside"]));
    }
}

#[test]
fn clippy_units_come_from_the_store() {
    clippy_scenario(&Project::new("clippy-stand-in", Clippy::StandIn));
}

/// An installed toolchain with clippy, the running one first.
fn toolchain_with_clippy() -> Option<String> {
    let list = Command::new("rustup").args(["toolchain", "list", "-q"]).output().ok().filter(|o| o.status.success())?;
    let installed = String::from_utf8(list.stdout).ok()?;
    let running = std::env::var("RUSTUP_TOOLCHAIN").ok();
    let names = running.into_iter().chain(installed.lines().filter_map(|l| l.split_whitespace().next()).map(str::to_string));
    names.into_iter().find(|name| {
        let cargo = Command::new("rustup").args(["which", "cargo", "--toolchain", name]).output();
        cargo.is_ok_and(|o| o.status.success() && Path::new(String::from_utf8_lossy(&o.stdout).trim()).with_file_name("clippy-driver").is_file())
    })
}

#[test]
fn installed_clippy_units_come_from_the_store() {
    match toolchain_with_clippy() {
        Some(name) => clippy_scenario(&Project::new("clippy-real", Clippy::Toolchain(name))),
        None => eprintln!("no installed toolchain has clippy: only the stand-in was tested"),
    }
}

#[test]
fn check_units_come_from_the_store() {
    let project = Project::new("check", Clippy::StandIn);
    // Dev builds of workspace members are incremental.
    let cold = project.check(&["--all-targets"]).expect(true, &[], ALL);
    assert!(cold.stderr.contains("unused variable"), "{}", cold.stderr);
    project.clean();
    let warm = project.check(&["--all-targets"]).expect(true, ALL, &[]);
    assert_eq!(cold.diagnostics(), warm.diagnostics());
    project.clean();

    // A failure is not stored, and an edit is seen.
    let source = project.dir.join("ws/util/src/lib.rs");
    let good = fs::read_to_string(&source).unwrap();
    fs::write(&source, good.replace("outside::add(a, b)", "outside::missing(a, b)")).unwrap();
    for _ in 0..2 {
        let failed = project.check(&[]);
        assert!(!failed.ok && failed.stderr.contains("cannot find function"), "{}", failed.stderr);
        project.clean();
    }
    fs::write(&source, good).unwrap();
    project.check(&["--all-targets"]).expect(true, ALL, &[]);

    // The checked metadata is not what a build links.
    let built = Run::of(project.forge().args(["build", "--llvm"]).output().unwrap());
    assert!(built.ok && built.compiled.contains("util"), "{}", built.stderr);
}

/// Without JSON messages, rustc prints text whose look depends on flags
/// that change nothing else.
#[test]
fn text_diagnostics_come_back_as_they_were_rendered() {
    let project = Project::new("text", Clippy::StandIn);
    project.write("direct/src/lib.rs", "pub fn f() { let a_rather_long_name_for_a_variable_nobody_reads = \"and a rather long string that does not fit\"; }\n");
    let rustc = rustc();
    let run = |flags: &[&str]| project.wrapper(&[&rustc], flags, &BTreeMap::new());
    let mut seen = BTreeSet::new();
    for flags in [&[][..], &["--color=always"], &["--diagnostic-width=40"], &["--color=always", "--diagnostic-width=40"]] {
        let (kind, cold) = run(flags);
        assert_eq!(kind, "miss", "{flags:?}");
        let (kind, warm) = run(flags);
        assert_eq!(kind, "hit", "{flags:?}");
        assert_eq!(warm.stderr, cold.stderr, "{flags:?}");
        assert!(String::from_utf8(cold.stderr.clone()).unwrap().contains("unused variable"));
        assert!(seen.insert(cold.stderr), "{flags:?}");
    }
    // With nothing to print, the flags are the same unit.
    project.write("direct/src/lib.rs", "pub fn f() {}\n");
    assert_eq!(run(&[]).0, "miss");
    let (kind, quiet) = run(&["--color=always", "--diagnostic-width=40"]);
    assert_eq!((kind.as_str(), quiet.stderr.as_slice()), ("hit", &b""[..]));
}

/// A wrapper named without its path is the one `PATH` finds.
#[test]
fn a_bare_clippy_driver_is_the_one_in_path() {
    let project = Project::new("bare-driver", Clippy::StandIn);
    project.write("direct/src/lib.rs", "pub fn f() {}\n");
    for (dir, extra) in [("one", ""), ("two", "# another\n")] {
        project.write(&format!("{dir}/clippy-driver"), &format!("{STAND_IN}{extra}"));
        fs::set_permissions(project.dir.join(dir).join("clippy-driver"), fs::Permissions::from_mode(0o755)).unwrap();
    }
    let rustc = rustc();
    let run = |dir: &str| {
        let path = format!("{}:{}", project.dir.join(dir).display(), std::env::var("PATH").unwrap());
        project.wrapper(&["clippy-driver", &rustc], &[], &BTreeMap::from([("PATH", path)])).0
    };
    assert_eq!([run("one"), run("one"), run("two"), run("two"), run("one")], ["miss", "hit", "miss", "hit", "hit"]);
    // Nothing the key can describe: the proxy of a toolchain manager.
    fs::copy(project.dir.join("two/clippy-driver"), project.dir.join("two/rustup")).unwrap();
    assert_eq!(run("two"), "miss");
}
