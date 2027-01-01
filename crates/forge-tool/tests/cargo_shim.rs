//! End-to-end tests of `FORGE_EXPERIMENTAL_CARGO_SHIM`: a link named `cargo` to
//! Forge stands in for Cargo, and Forge never takes that link for Cargo.
#![cfg(unix)]

mod common;

use std::ffi::{OsStr, OsString};
use std::fs;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::symlink;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Duration;

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
const SHIM: &str = "FORGE_EXPERIMENTAL_CARGO_SHIM";
const DEPTH: &str = "__FORGE_CARGO_SHIM_DEPTH";

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC").map(PathBuf::from).filter(|rustc| rustc.is_file()) {
        return rustc;
    }
    let sibling = Path::new(env!("CARGO")).with_file_name("rustc");
    if sibling.is_file() { sibling } else { "rustc".into() }
}

/// A package, a Cargo that notes how it is called, and Forge as the first
/// `cargo` on `PATH`, before that one.
struct Sandbox {
    dir: PathBuf,
    /// In the target directory, for a copy of Forge.
    copies: PathBuf,
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
        let _ = fs::remove_dir_all(&self.copies);
    }
}

impl Sandbox {
    fn new(name: &str) -> Sandbox {
        let [dir, copies] = [std::env::temp_dir(), env!("CARGO_TARGET_TMPDIR").into()].map(|dir: PathBuf| {
            let dir = dir.join(format!("forge-cargo-shim-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            dir.canonicalize().unwrap()
        });
        let sandbox = Sandbox { dir, copies };
        sandbox.package("ws", "demo");
        fs::write(sandbox.path("ws/src/main.rs"), "fn main() {\n    println!(\"{}\", demo::val());\n}\n").unwrap();
        fs::create_dir_all(sandbox.path("shims")).unwrap();
        symlink(FORGE, sandbox.path("shims/cargo")).unwrap();
        fs::create_dir_all(sandbox.path("cargo-home/bin")).unwrap();
        sandbox.script("real/cargo", &format!("printf '%s\\n' \"$*\" >> {:?}\nexec {:?} \"$@\"", sandbox.path("cargo.log"), env!("CARGO")));
        // Not a plugin rustc can load: its flag stays here, and tells who
        // compiles.
        fs::write(sandbox.path(&format!("librustc_codegen_forge.{}", std::env::consts::DLL_EXTENSION)), "backend").unwrap();
        for tool in ["rustc", "rustdoc"] {
            sandbox.script(
                &format!("rustc/{tool}"),
                &format!(
                    "for arg; do\n    shift\n    case \"$arg\" in -Zcodegen-backend=*) echo \"$*\" >> {:?}; continue ;; esac\n    set -- \"$@\" \"$arg\"\ndone\nexec {:?} \"$@\"",
                    sandbox.path("forge.log"),
                    toolchain_rustc().with_file_name(tool),
                ),
            );
        }
        sandbox
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    fn script(&self, name: &str, text: &str) -> PathBuf {
        let path = self.path(name);
        common::write_executable(&path, &format!("#!/bin/sh\n{text}\n"));
        path
    }

    fn package(&self, dir: &str, name: &str) {
        fs::create_dir_all(self.path(dir).join("src")).unwrap();
        fs::write(self.path(dir).join("Cargo.toml"), format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n")).unwrap();
        fs::write(self.path(dir).join("src/lib.rs"), "pub fn val() -> u32 {\n    7\n}\n").unwrap();
    }

    /// `program` in the package, with the shim turned on and first on `PATH`.
    fn command(&self, program: impl AsRef<OsStr>) -> Command {
        let mut cmd = Command::new(program);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|prefix| text.starts_with(prefix)) {
                cmd.env_remove(&name);
            }
        }
        let system = std::env::var_os("PATH").unwrap_or_default();
        let dirs = [self.path("shims"), self.path("real")].into_iter().chain(std::env::split_paths(&system));
        cmd.env_remove("CI")
            .current_dir(self.path("ws"))
            .env("PATH", std::env::join_paths(dirs).unwrap())
            .env("CARGO_HOME", self.path("cargo-home"))
            .env("CARGO_NET_OFFLINE", "true")
            .env("FORGE_HOME", self.path("forge-home"))
            .env("FORGE_STORE", self.path("store"))
            .env("FORGE_BACKEND", self.path(&format!("librustc_codegen_forge.{}", std::env::consts::DLL_EXTENSION)))
            .env("FORGE_RUSTC", self.path("rustc/rustc"))
            .env("FORGE_NATIVE_CACHE", "0")
            .env(SHIM, "1");
        cmd
    }

    fn cargo(&self) -> Command {
        self.command(self.path("shims/cargo"))
    }

    /// The symbolic link, and Forge as a file named `cargo`. That is its own
    /// path then, by which Cargo starts it in front of the compilers. On macOS
    /// a symbolic link is enough for that.
    ///
    /// Both are of a copy: a hard link to Forge itself changes its `ctime`, and
    /// breaks the no-op seals that other tests make at the same time.
    fn shims(&self) -> [PathBuf; 2] {
        let [forge, file] = ["forge", "cargo"].map(|name| self.copies.join(name));
        ok(Command::new("cp").args([Path::new(FORGE), &forge]));
        fs::hard_link(&forge, &file).unwrap();
        let link = self.path("shims/cargo");
        fs::remove_file(&link).unwrap();
        symlink(&forge, &link).unwrap();
        [link, file]
    }

    /// The commands Cargo itself got since the last call, without the
    /// questions about its version.
    fn cargo_calls(&self) -> Vec<String> {
        let log = fs::read(self.path("cargo.log")).unwrap_or_default();
        let _ = fs::remove_file(self.path("cargo.log"));
        String::from_utf8_lossy(&log).lines().filter(|line| *line != "-vV").map(str::to_owned).collect()
    }

    /// Whether Forge compiled something since the last call.
    fn forge_compiled(&self) -> bool {
        fs::remove_file(self.path("forge.log")).is_ok()
    }

    fn clean(&self) {
        let _ = fs::remove_dir_all(self.path("ws/target"));
    }
}

#[track_caller]
fn ok(cmd: &mut Command) -> Output {
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{cmd:?}: {}\n{}{}", out.status, text(&out.stdout), text(&out.stderr));
    out
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Runs `cmd`, which has to end by itself. A Forge that starts itself again
/// and again does not, and all those processes are stopped.
#[track_caller]
fn ends(cmd: &mut Command) -> Output {
    let child = cmd.process_group(0).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let group = libc::pid_t::try_from(child.id()).unwrap();
    let (send, ended) = std::sync::mpsc::channel();
    std::thread::spawn(move || send.send(child.wait_with_output()));
    ended.recv_timeout(Duration::from_secs(20)).map(Result::unwrap).unwrap_or_else(|_| {
        // SAFETY: the group of our own child, which still runs.
        unsafe { libc::kill(-group, libc::SIGKILL) };
        panic!("{cmd:?} does not end")
    })
}

#[test]
fn a_link_named_cargo_builds_with_forge() {
    let sandbox = Sandbox::new("build");
    for shim in sandbox.shims() {
        for (args, stdout) in [(&["build"][..], ""), (&["run", "--no-store"], "7\n"), (&["check", "--no-store", "--offline"], "")] {
            sandbox.clean();
            let out = ok(sandbox.command(&shim).args(args));
            assert_eq!(text(&out.stdout), stdout, "{shim:?} {args:?}");
            assert_eq!(sandbox.forge_compiled(), args[0] != "check", "{shim:?} {args:?}:\n{}", text(&out.stderr));
            let calls = sandbox.cargo_calls();
            assert!(matches!(&calls[..], [only] if only.starts_with(args[0])), "{shim:?} {args:?}: {calls:?}");
        }
        let _ = fs::remove_dir_all(sandbox.path("store"));
    }
}

#[test]
fn what_cargo_answers_stays_the_same() {
    let sandbox = Sandbox::new("answers");
    let same = |args: &[&str]| {
        let [shim, cargo] = [sandbox.cargo(), sandbox.command(sandbox.path("real/cargo"))].map(|mut cmd| cmd.args(args).output().unwrap());
        assert_eq!(shim.status, cargo.status, "{args:?}:\n{}", text(&shim.stderr));
        assert_eq!(text(&shim.stdout), text(&cargo.stdout), "{args:?}");
        assert_eq!(text(&shim.stderr), text(&cargo.stderr), "{args:?}");
    };
    let metadata = ["metadata", "--no-deps", "--format-version=1"];
    for args in [
        &["--version"][..],
        &["-V"],
        &["-vV"],
        &["--help"],
        &["help"],
        &[],
        &["--list"],
        &["build", "--help"],
        &metadata,
        // Commands of Forge that Cargo does not have.
        &["doctor"],
        &["store", "path"],
        &["hub", "build"],
        &["dist"],
        &["--forge-version"],
    ] {
        same(args);
    }
    // `forge` adds a note when it compiles with another Cargo than this one.
    sandbox.script("rustc/cargo", &format!("exec {:?} \"$@\"", env!("CARGO")));
    let forge = ok(sandbox.command(FORGE).args(metadata));
    assert!(text(&forge.stderr).contains("pass-through commands use"), "{}", text(&forge.stderr));
    same(&metadata);
}

#[test]
fn a_plugin_keeps_its_name_and_builds_with_forge() {
    let sandbox = Sandbox::new("plugin");
    let log = sandbox.path("plugin.log");
    // `size` is a command of Forge's, and of cargo-binutils.
    sandbox.script(
        "real/cargo-size",
        &format!("set -e\nprintf '%s\\n' \"$*\" >> {log:?}\n\"$CARGO\" --version\n\"$CARGO\" build --no-store\ncargo build --no-store --release"),
    );
    let out = ok(sandbox.cargo().args(["size", "--flag", "value"]));
    assert_eq!(fs::read_to_string(&log).unwrap(), "size --flag value\n");
    assert!(text(&out.stdout).starts_with("cargo "), "{}", text(&out.stdout));
    assert!(sandbox.forge_compiled());
    let calls = sandbox.cargo_calls();
    assert_eq!(calls.iter().filter(|call| call.starts_with("build")).count(), 2, "{calls:?}");
}

#[test]
fn forge_never_takes_the_link_for_cargo() {
    let sandbox = Sandbox::new("resolve");
    // First on `PATH`, where rustup has its own `cargo`, and in `CARGO`.
    symlink(FORGE, sandbox.path("cargo-home/bin/cargo")).unwrap();
    let link = sandbox.path("shims/cargo");
    let link = link.to_str().unwrap();
    let cases: [&[(&str, &str)]; 3] = [&[], &[("CARGO", link)], &[("CARGO", "cargo")]];
    for program in [link, FORGE] {
        for vars in cases {
            for args in [&["metadata", "--no-deps", "--format-version=1"][..], &["build", "--no-store"]] {
                sandbox.clean();
                let mut cmd = sandbox.command(program);
                let out = ok(cmd.args(args).envs(vars.iter().copied()));
                let calls = sandbox.cargo_calls();
                assert_eq!(calls.iter().filter(|call| call.starts_with(args[0])).count(), 1, "{cmd:?}: {calls:?}\n{}", text(&out.stderr));
            }
        }
    }
}

#[test]
fn forge_cargo_must_not_lead_back_to_forge() {
    let sandbox = Sandbox::new("override");
    let link = sandbox.path("shims/cargo");
    let runs = sandbox.path("runs");
    let wrapper = sandbox.script("wrapper", &format!("echo \"$*\" >> {runs:?}\nexec cargo \"$@\""));
    // Even with a working Cargo next on PATH, an explicit choice must stand.
    for program in [&link, Path::new(FORGE)] {
        for cargo in [&wrapper, &link, Path::new("cargo"), Path::new(FORGE)] {
            for command in ["metadata", "build"] {
                let out = ends(sandbox.command(program).arg(command).env("FORGE_CARGO", cargo));
                let stderr = text(&out.stderr);
                assert_eq!(out.status.code(), Some(101), "{program:?} {cargo:?} {command}: {stderr}");
                assert!(stderr.contains("FORGE_CARGO") && !stderr.contains("calls deep"), "{stderr}");
                if cargo == wrapper {
                    assert_eq!(fs::read_to_string(&runs).unwrap(), "-vV\n");
                    fs::remove_file(&runs).unwrap();
                }
            }
        }
    }
    let out = ok(sandbox.cargo().arg("--version").env("FORGE_CARGO", env!("CARGO")));
    assert!(out.stdout.starts_with(b"cargo "), "{}", text(&out.stdout));
    assert!(sandbox.cargo_calls().is_empty());
}

#[test]
fn cargo_below_a_build_is_cargo() {
    let sandbox = Sandbox::new("nested");
    sandbox.package("other", "other");
    fs::write(
        sandbox.path("ws/src/lib.rs"),
        r#"/// ```
/// assert_eq!(demo::val(), 7);
/// ```
pub fn val() -> u32 {
    7
}

#[test]
fn cargo_has_its_version() {
    let out = std::process::Command::new("cargo").env("PATH", env!("USER_PATH")).arg("--version").output().unwrap();
    assert!(out.stdout.starts_with(b"cargo "), "{out:?}");
}
"#,
    )
    .unwrap();
    // A script that puts the user's `PATH` back finds the link again.
    fs::write(
        sandbox.path("ws/build.rs"),
        r#"use std::process::Command;
fn main() {
    let run = |args: &[&str]| {
        let out = Command::new("cargo").env("PATH", env!("USER_PATH")).args(args).output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    assert!(run(&["--version"]).starts_with("cargo "));
    assert!(run(&["metadata", "--no-deps", "--format-version=1"]).starts_with('{'));
    let target = format!("{}/other", std::env::var("OUT_DIR").unwrap());
    run(&["rustc", "--manifest-path", env!("OTHER"), "--target-dir", &target, "--", "-Cdebuginfo=0"]);
}
"#,
    )
    .unwrap();
    for shim in sandbox.shims() {
        sandbox.clean();
        let dirs = [shim.parent().unwrap().to_path_buf(), sandbox.path("real"), "/usr/bin".into(), "/bin".into()];
        let dirs = std::env::join_paths(dirs).unwrap();
        for (command, below) in [("build", &["--version", "metadata", "rustc"][..]), ("test", &["--version"])] {
            let mut cmd = sandbox.command(&shim);
            let out = ok(cmd.args([command, "--no-store"]).env("USER_PATH", &dirs).env("OTHER", sandbox.path("other/Cargo.toml")));
            let calls = sandbox.cargo_calls();
            let first: Vec<&str> = calls.iter().map(|call| call.split(' ').next().unwrap()).collect();
            assert_eq!(first, [&[command], below].concat(), "{shim:?}: {calls:?}");
            // The unit test and the documentation's: Cargo runs rustdoc by
            // Forge's own path as well.
            assert_eq!(text(&out.stdout).matches("1 passed").count(), if command == "test" { 2 } else { 0 }, "{}", text(&out.stdout));
        }
    }
}

#[test]
fn a_cargo_that_finds_the_link_is_passed_over() {
    let sandbox = Sandbox::new("trampoline");
    // As the shim of a version manager, when it has no Cargo of its own.
    let runs = sandbox.path("runs");
    let trampoline = |answers: &str| sandbox.script("cargo-home/bin/cargo", &format!("{answers}echo run >> {runs:?}\nexec cargo \"$@\""));
    trampoline("");
    for program in [sandbox.path("shims/cargo"), FORGE.into()] {
        for args in [&["metadata", "--no-deps", "--format-version=1"][..], &["build", "--no-store"]] {
            sandbox.clean();
            ok(sandbox.command(&program).args(args));
            let calls = sandbox.cargo_calls();
            assert_eq!(calls.iter().filter(|call| call.starts_with(args[0])).count(), 1, "{program:?} {args:?}: {calls:?}");
        }
    }

    // One that hides it is stopped.
    trampoline(&format!("[ \"$1\" = -vV ] && exec {:?} -vV\n", sandbox.path("real/cargo")));
    let _ = fs::remove_file(&runs);
    let out = sandbox.cargo().arg("metadata").output().unwrap();
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(101), "{stderr}");
    assert_eq!(stderr.matches("Set FORGE_CARGO to the path of Cargo itself").count(), 1, "{stderr}");
    assert_eq!(fs::read_to_string(&runs).unwrap().lines().count(), 20);
    ok(sandbox.cargo().args(["metadata", "--no-deps", "--format-version=1"]).env("FORGE_CARGO", sandbox.path("real/cargo")));

    // With no Cargo behind it, it is asked for its version and never run.
    trampoline("");
    let _ = fs::remove_file(&runs);
    let out = ends(sandbox.cargo().arg("metadata").env("PATH", sandbox.path("shims")));
    assert_eq!((out.status.code(), text(&out.stderr)), (Some(101), NO_CARGO.to_owned()));
    assert!(fs::read_to_string(&runs).unwrap().lines().count() <= 2);
}

const NO_CARGO: &str = "forge: error: no Cargo to run: every `cargo` found is Forge itself or does not work. \
                        Set FORGE_CARGO to the path of Cargo itself (`rustup which cargo` prints it)\n";

#[test]
fn an_absolute_shim_with_no_cargo_reports_the_resolution_error() {
    let sandbox = Sandbox::new("empty-path");
    let empty = sandbox.path("empty");
    fs::create_dir(&empty).unwrap();
    let mut cmd = sandbox.cargo();
    cmd.env("PATH", "").env("CARGO_HOME", &empty).env("RUSTUP_HOME", &empty).env_remove("FORGE_RUSTC");
    let out = ends(cmd.arg("--version"));
    assert_eq!((out.status.code(), text(&out.stderr)), (Some(101), NO_CARGO.to_owned()));
}

#[test]
fn with_no_other_cargo_the_first_call_says_so() {
    let sandbox = Sandbox::new("alone");
    let link = sandbox.path("shims/cargo");
    let bytes = OsStr::from_bytes(b"no\xffsuch");
    // Without the shim nothing counts the calls, and any would be one of an
    // endless number.
    for (program, shim) in [(&link, "1"), (&FORGE.into(), "1"), (&link, "0"), (&FORGE.into(), "0")] {
        let run = |args: &[&OsStr]| {
            let mut cmd = sandbox.command(program);
            // With it, a second call would be refused, with another error.
            ends(cmd.args(args).env("PATH", sandbox.path("shims")).env(SHIM, shim).env(DEPTH, "19"))
        };
        for args in [&["metadata".as_ref()][..], &["tree".as_ref(), "--offline".as_ref()], &["metadata".as_ref(), bytes]] {
            let out = run(args);
            assert_eq!((out.status.code(), text(&out.stderr)), (Some(101), NO_CARGO.to_owned()), "{program:?} {shim} {args:?}");
            assert!(out.stdout.is_empty(), "{program:?} {shim} {args:?}: {}", text(&out.stdout));
        }
        let version = run(&["--version".as_ref()]);
        if program == &link && shim == "1" {
            assert_eq!((version.status.code(), text(&version.stderr)), (Some(101), NO_CARGO.to_owned()));
        } else {
            // Forge has a version without Cargo's.
            assert!(version.status.success() && version.stderr.is_empty(), "{}", text(&version.stderr));
            assert_eq!(text(&version.stdout).lines().count(), 1, "{}", text(&version.stdout));
        }
        let build = run(&["build".as_ref()]);
        let stderr = text(&build.stderr);
        assert_eq!(build.status.code(), Some(101), "{program:?} {shim}: {stderr}");
        assert!(stderr.contains("FORGE_CARGO") && !stderr.contains("calls deep"), "{program:?} {shim}: {stderr}");
    }
}

/// Where the shim is off, the version Forge would ask of itself has no end:
/// the answer needs a Cargo, which is looked for in the same toolchain.
#[test]
fn a_toolchain_whose_cargo_is_the_link_has_none() {
    let sandbox = Sandbox::new("toolchain");
    fs::create_dir_all(sandbox.path("rustup/toolchains/nightly/bin")).unwrap();
    symlink(sandbox.path("rustc/rustc"), sandbox.path("rustup/toolchains/nightly/bin/rustc")).unwrap();
    symlink(FORGE, sandbox.path("rustup/toolchains/nightly/bin/cargo")).unwrap();
    for shim in ["1", "0"] {
        let run = |command: &str| {
            let mut cmd = sandbox.cargo();
            cmd.env_remove("FORGE_RUSTC").env("RUSTUP_HOME", sandbox.path("rustup")).env("PATH", sandbox.path("shims"));
            let out = ends(cmd.arg(command).env(SHIM, shim));
            assert_eq!(out.status.code(), Some(101), "{shim} {command}: {}", text(&out.stderr));
            text(&out.stderr)
        };
        assert_eq!(run("metadata"), NO_CARGO, "{shim}");
        let build = run("build");
        assert!(build.contains("no Rust toolchain found") && !build.contains("calls deep"), "{shim}: {build}");
    }
}

#[test]
fn turned_off_it_leaves_the_environment_alone() {
    let sandbox = Sandbox::new("neutral");
    let log = sandbox.path("env.log");
    // macOS itself adds the one left out to what a program hands on.
    let environment = "env | grep -v '^__CF_USER_TEXT_ENCODING=' | sort";
    let cargo = sandbox.script("real/cargo", &format!("{environment} >> {log:?}\nexec {:?} \"$@\"", env!("CARGO")));
    // What every Cargo started by `program` finds in its environment.
    let environments = |program: &Path, shim: Option<&str>, depth: Option<&str>| {
        let _ = fs::remove_file(&log);
        let mut cmd = sandbox.command(program);
        cmd.env_remove(SHIM).envs(shim.map(|value| (SHIM, value))).envs(depth.map(|value| (DEPTH, value)));
        ok(cmd.args(["metadata", "--no-deps", "--format-version=1"]));
        fs::read_to_string(&log).unwrap()
    };
    for shim in [None, Some(""), Some("0"), Some("true")] {
        // The count of a shim further up is nothing to stop at either.
        for depth in [None, Some("3"), Some("20")] {
            let given = environments(&cargo, shim, depth);
            for program in [Path::new(FORGE), &sandbox.path("shims/cargo")] {
                let found = environments(program, shim, depth);
                // The one that runs the command, and those asked for their
                // version before.
                let calls = found.len() / given.len();
                assert!(calls >= 1);
                assert_eq!(found, given.repeat(calls), "{program:?} {SHIM}={shim:?} {DEPTH}={depth:?}");
            }
        }
    }
    // The comparison does see the count of a shim that is on.
    let depth = |program: &Path| environments(program, Some("1"), None).lines().filter(|line| *line == format!("{DEPTH}=1")).count();
    assert_eq!((depth(Path::new(FORGE)), depth(&sandbox.path("shims/cargo"))), (0, 1));
}

#[test]
fn without_the_variable_the_link_is_forge() {
    let sandbox = Sandbox::new("off");
    let run = |program: &Path, value: Option<&str>, args: &[&str]| {
        let mut cmd = sandbox.command(program);
        match value {
            Some(value) => cmd.env(SHIM, value),
            None => cmd.env_remove(SHIM),
        };
        let out = cmd.args(args).output().unwrap();
        (out.status.code(), text(&out.stdout), text(&out.stderr))
    };
    for args in [&["--version"][..], &["--forge-version"], &["--help"], &[], &["store", "path"], &["metadata", "--no-deps", "--format-version=1"]] {
        let forge = run(Path::new(FORGE), None, args);
        assert!(!forge.1.is_empty() || !forge.2.is_empty(), "{args:?}");
        for value in [None, Some(""), Some("0"), Some("true")] {
            assert_eq!(run(&sandbox.path("shims/cargo"), value, args), forge, "{value:?} {args:?}");
        }
        // Nor does it change what `forge` does.
        assert_eq!(run(Path::new(FORGE), Some("1"), args), forge, "{args:?}");
    }
}

#[test]
fn both_names_share_the_store() {
    let sandbox = Sandbox::new("store");
    let [forge, cargo] = [PathBuf::from(FORGE), sandbox.path("shims/cargo")];
    for (first, second) in [(&forge, &cargo), (&cargo, &forge)] {
        let _ = fs::remove_dir_all(sandbox.path("store"));
        sandbox.clean();
        let mut cmd = sandbox.command(first);
        if first == &forge {
            cmd.env_remove(SHIM);
        }
        ok(cmd.args(["build", "--lib"]));
        assert!(sandbox.forge_compiled());
        sandbox.clean();
        let out = ok(sandbox.command(second).args(["build", "--lib"]));
        assert!(!sandbox.forge_compiled(), "{first:?}, then {second:?}:\n{}", text(&out.stderr));
    }
}

#[test]
fn arguments_that_are_not_text_reach_cargo() {
    let sandbox = Sandbox::new("bytes");
    let name = OsString::from_vec(b"no\xffsuch/Cargo.toml".to_vec());
    let [shim, cargo] = [sandbox.cargo(), sandbox.command(sandbox.path("real/cargo"))]
        .map(|mut cmd| cmd.args(["metadata", "--manifest-path"]).arg(&name).output().unwrap());
    assert_eq!((shim.status, text(&shim.stderr)), (cargo.status, text(&cargo.stderr)));
    let log = fs::read(sandbox.path("cargo.log")).unwrap();
    let expected = [b"metadata --manifest-path ", name.as_bytes(), b"\n"].concat();
    assert_eq!(log.windows(expected.len()).filter(|line| *line == expected).count(), 2, "{}", text(&log));
}
