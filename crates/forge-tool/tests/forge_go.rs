//! `forge go`: the go command, with Forge's store as Go's build cache.
//!
//! The first tests stand a script in for `go`: what reaches it, in which
//! environment, and how its end reaches the caller. The last ones run the
//! official toolchain when one is installed, offline, in temporary
//! directories only.
#![cfg(unix)]

mod common;

use std::ffi::OsStr;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use base64::Engine as _;
use serde_json::{Value, json};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
const BASE64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

/// A stand-in for `go`: notes its arguments and the settings Forge passes
/// in `LOG`, then exits with `FAKE_GO_EXIT`, or dies of SIGTERM.
const FAKE_GO: &str = r#"#!/bin/sh
{
  for a in "$@"; do printf 'arg:%s\n' "$a"; done
  printf 'GOCACHEPROG=%s\n' "${GOCACHEPROG-<unset>}"
  printf 'GOFLAGS=%s\n' "${GOFLAGS-<unset>}"
  printf 'STORE=%s\n' "${__FORGE_GO_STORE-<unset>}"
  printf 'NEXT=%s\n' "${__FORGE_GO_TOOLEXEC_NEXT-<unset>}"
  printf 'MARK=%s\n' "${MARK-<unset>}"
} > "$LOG"
case "$FAKE_GO_EXIT" in
  term) kill -TERM $$; sleep 5 ;;
  *) exit "${FAKE_GO_EXIT:-0}" ;;
esac
"#;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Scratch {
    fn new(name: &str) -> Scratch {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("forge-go-{}-{id}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin")).unwrap();
        fs::create_dir_all(dir.join("home")).unwrap();
        Scratch(dir.canonicalize().unwrap())
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    /// `program` without the test's Forge and Go settings, with Forge's
    /// directories and `HOME` in the scratch directory.
    fn command(&self, program: impl AsRef<OsStr>) -> Command {
        let mut cmd = Command::new(program);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if text.starts_with("FORGE_") || text.starts_with("__FORGE_") || text.starts_with("GO") || text == "CGO_ENABLED" {
                cmd.env_remove(&name);
            }
        }
        cmd.env("FORGE_HOME", self.path("forge-home"))
            .env("FORGE_STORE", self.path("store"))
            .env("HOME", self.path("home"))
            .env("GOENV", "off")
            .env("LOG", self.path("log"));
        cmd
    }

    /// `forge go ARGS` with the fake `go` first on `PATH`.
    fn fake(&self, args: &[&str], envs: &[(&str, &str)]) -> Output {
        common::write_executable(&self.path("bin/go"), FAKE_GO);
        let mut cmd = self.command(FORGE);
        cmd.arg("go").args(args).env("PATH", format!("{}:/usr/bin:/bin", self.path("bin").display()));
        for (name, value) in envs {
            cmd.env(name, value);
        }
        let _ = fs::remove_file(self.path("log"));
        cmd.output().unwrap()
    }

    fn log(&self) -> Vec<String> {
        fs::read_to_string(self.path("log")).unwrap_or_default().lines().map(str::to_string).collect()
    }

    fn logged(&self, name: &str) -> String {
        let prefix = format!("{name}=");
        self.log().iter().find_map(|line| line.strip_prefix(&prefix).map(str::to_string)).unwrap_or_else(|| panic!("no {name} in {:?}", self.log()))
    }

    fn args(&self) -> Vec<String> {
        self.log().iter().filter_map(|line| line.strip_prefix("arg:").map(str::to_string)).collect()
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn arguments_settings_and_exit_codes_reach_go() {
    let s = Scratch::new("args");
    let args = ["build", "-C", "sub dir", "-ldflags=-X 'main.v=a b'", "./...", "--", "--forge-explain", "--forge-mode=off"];
    let out = s.fake(&args, &[("FORGE_GO", "cache"), ("FAKE_GO_EXIT", "3"), ("MARK", "kept")]);
    assert_eq!(out.status.code(), Some(3), "{}", text(&out.stderr));
    assert!(out.stdout.is_empty() && out.stderr.is_empty(), "{}{}", text(&out.stdout), text(&out.stderr));
    assert_eq!(s.args(), args);
    assert_eq!(s.logged("GOCACHEPROG"), format!("{FORGE} go --forge-internal-cacheprog"));
    assert_eq!(s.logged("STORE"), s.path("store").display().to_string());
    assert_eq!((s.logged("GOFLAGS"), s.logged("MARK")), ("<unset>".to_string(), "kept".to_string()));
    // `forge go -- ARGS`: the `--` ends Forge's options.
    let out = s.fake(&["--forge-mode=cache", "--", "version"], &[]);
    assert!(out.status.success());
    assert_eq!(s.args(), ["version"]);
}

#[test]
fn off_leaves_go_untouched() {
    let s = Scratch::new("off");
    for (args, envs) in [
        (&["--forge-mode=off", "env", "GOCACHEPROG"][..], &[][..]),
        (&["--forge-mode", "off", "env", "GOCACHEPROG"], &[("FORGE_GO", "cache")]),
        (&["env", "GOCACHEPROG"], &[("FORGE_GO", "off")]),
        (&["env", "GOCACHEPROG"], &[("FORGE_GO_MODE", "off")]),
        (&["env", "GOCACHEPROG"], &[("FORGE_GO", "off"), ("FORGE_GO_MODE", "forge")]),
    ] {
        let mut envs = envs.to_vec();
        envs.push(("MARK", "same"));
        envs.push(("__FORGE_GO_STORE", "/inherited"));
        let out = s.fake(args, &envs);
        assert!(out.status.success(), "{args:?}: {}", text(&out.stderr));
        assert_eq!(s.args(), ["env", "GOCACHEPROG"]);
        assert_eq!(s.logged("GOCACHEPROG"), "<unset>", "{args:?}");
        assert_eq!(s.logged("STORE"), "/inherited", "{args:?}: off changes nothing");
        assert_eq!(s.logged("MARK"), "same");
    }
    // A flag wins over FORGE_GO, and a FORGE_GO that is no mode is `cache`.
    let out = s.fake(&["--forge-mode=forge", "build"], &[("FORGE_GO", "off")]);
    assert!(out.status.success());
    assert!(s.logged("GOCACHEPROG").ends_with("go --forge-internal-cacheprog"));
    let out = s.fake(&["build"], &[("FORGE_GO", "fast")]);
    assert!(text(&out.stderr).contains("FORGE_GO=fast"), "{}", text(&out.stderr));
    assert!(s.logged("GOCACHEPROG").ends_with("go --forge-internal-cacheprog"));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn run_keeps_the_wrapper_for_native_targets_and_program_flags_only() {
    let s = Scratch::new("program-flags");
    let args = ["run", "-p", "2", "-ldflags", "-x", ".", "-n", "1000", "-x", "-exec=x", "-toolexec=test"];
    let out = s.fake(&["--forge-explain"].into_iter().chain(args).collect::<Vec<_>>(), &[("GOARCH", "arm64"), ("GOOS", "darwin")]);
    assert!(out.status.success());
    assert!(s.args()[1].starts_with("-exec="));
    assert_eq!(&s.args()[2..], &args[1..]);
    assert!(s.logged("GOFLAGS").contains("--forge-internal-toolexec"));
    for flags in [&["run", "-C", ".", "-n", "main.go"][..], &["run", "-p", "1", "-exec=x", "."]] {
        assert!(s.fake(flags, &[]).status.success());
        assert_eq!(s.args(), flags);
        assert_eq!(s.logged("GOCACHEPROG"), "<unset>");
    }
    assert!(s.fake(&args, &[("GOOS", "linux")]).status.success());
    assert_eq!(s.args(), args);
    assert_eq!(s.logged("GOCACHEPROG"), "<unset>");
}

#[test]
fn the_tool_wrapper_preserves_flags_from_the_go_installation() {
    let s = Scratch::new("go-env");
    fs::create_dir_all(s.path("pkg/tool")).unwrap();
    fs::write(s.path("go.env"), "GOFLAGS=-tags=corp -trimpath\n").unwrap();
    let out = s.fake(&["--forge-explain", "build", "."], &[]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(s.logged("GOFLAGS"), format!("-tags=corp -trimpath \"-toolexec={FORGE} go --forge-internal-toolexec\""));
}

#[test]
fn a_go_launcher_can_select_an_installed_environment_outside_of_path() {
    let s = Scratch::new("go-launcher");
    fs::create_dir(s.path("other distribution")).unwrap();
    fs::write(s.path("other distribution/go.env"), "GOFLAGS=-tags=corp -trimpath\n").unwrap();
    let script = format!(
        r#"#!/bin/sh
if [ "$*" = "-C src env GOROOT" ]; then
    printf '%s\n' "$REAL_ROOT"
    exit 0
fi
{FAKE_GO}"#
    );
    common::write_executable(&s.path("bin/go"), &script);
    let out = s
        .command(FORGE)
        .env("REAL_ROOT", s.path("other distribution"))
        .env("PATH", format!("{}:/usr/bin:/bin", s.path("bin").display()))
        .args(["go", "--forge-explain", "build", "-C", "src", "."])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(s.args(), ["build", "-C", "src", "."]);
    assert_eq!(s.logged("GOFLAGS"), format!("-tags=corp -trimpath \"-toolexec={FORGE} go --forge-internal-toolexec\""));
}

#[test]
fn the_selected_go_toolchain_supplies_the_defaults_once() {
    for mode in ["cache", "forge"] {
        let s = Scratch::new("go-switch");
        fs::create_dir_all(s.path("pkg/tool")).unwrap();
        fs::create_dir(s.path("selected")).unwrap();
        fs::write(s.path("go.env"), "GOFLAGS=-tags=local\n").unwrap();
        fs::write(s.path("selected/go.env"), "GOFLAGS=-tags=selected\n").unwrap();
        let script = format!(
            r#"#!/bin/sh
case "$*" in
  "-C src env GOROOT") echo "$REAL_ROOT" ;;
  "-C src env -json "*) printf '{{"GOROOT":"%s","GOVERSION":"go1.18"}}\n' "$REAL_ROOT" ;;
  *env*) exit 7 ;;
  *) {FAKE_GO}
esac
echo "$*" >> "$QUERIES"
"#
        );
        common::write_executable(&s.path("bin/go"), &script);
        let out = s
            .command(FORGE)
            .env("REAL_ROOT", s.path("selected"))
            .env("QUERIES", s.path("queries"))
            .env("GOTOOLCHAIN", "auto")
            .env("PATH", format!("{}:/usr/bin:/bin", s.path("bin").display()))
            .args(["go", &format!("--forge-mode={mode}"), "--forge-explain", "build", "-C", "src", "."])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        assert_eq!(s.logged("GOFLAGS"), format!("-tags=selected \"-toolexec={FORGE} go --forge-internal-toolexec\""));
        assert_eq!(fs::read_to_string(s.path("queries")).unwrap().lines().count(), 1);
    }
}

#[test]
fn a_users_cache_helper_and_toolexec_are_kept() {
    let s = Scratch::new("theirs");
    let out = s.fake(&["build", "./..."], &[("GOCACHEPROG", "my-cacher --dir /x")]);
    assert!(out.status.success());
    assert_eq!(s.logged("GOCACHEPROG"), "my-cacher --dir /x");
    let out = s.fake(&["--forge-mode=cache", "--forge-explain", "build", "./..."], &[("GOFLAGS", "-mod=mod \"-toolexec=mytool -v\"")]);
    assert!(out.status.success());
    assert_eq!(s.logged("NEXT"), "mytool -v");
    assert_eq!(s.logged("GOFLAGS"), format!("-mod=mod \"-toolexec={FORGE} go --forge-internal-toolexec\""));
    let stderr = text(&out.stderr);
    assert!(stderr.contains("forge go: mode cache: Go's build cache is the Forge store"), "{stderr}");
    assert!(stderr.contains("forge go: stock tools: compile 0, asm 0, link 0"), "{stderr}");
    assert!(out.stdout.is_empty());
    // On the command line, -toolexec is the user's alone.
    let out = s.fake(&["--forge-explain", "build", "-toolexec=strace", "."], &[]);
    assert_eq!(s.logged("GOFLAGS"), "<unset>");
    assert!(text(&out.stderr).contains("-toolexec is on the command line"));
}

#[test]
fn a_signal_that_ends_go_ends_forge_go() {
    let s = Scratch::new("signal");
    for args in [&["build"][..], &["--forge-explain", "build"]] {
        let out = s.fake(args, &[("FAKE_GO_EXIT", "term")]);
        assert_eq!(out.status.signal(), Some(libc::SIGTERM), "{args:?}: {:?} {}", out.status, text(&out.stderr));
    }
    // The report came before.
    assert!(text(&s.fake(&["--forge-explain", "build"], &[("FAKE_GO_EXIT", "term")]).stderr).contains("forge go: mode forge"));
}

#[test]
fn usage_errors_and_a_missing_go() {
    let s = Scratch::new("usage");
    let out = s.fake(&["--forge-mode=fast", "build"], &[]);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).contains("usage: forge go"));
    assert!(!s.path("log").exists());
    for help in [&["go", "--help"][..], &["help", "go"]] {
        let out = s.command(FORGE).args(help).output().unwrap();
        assert!(out.status.success() && text(&out.stdout).starts_with("usage: forge go"), "{help:?}");
    }
    let out = s.command(FORGE).args(["go", "version"]).env("PATH", s.path("empty")).output().unwrap();
    assert_eq!(out.status.code(), Some(127), "{}", text(&out.stderr));
}

#[test]
fn the_tool_wrapper_counts_runs_and_chains_the_users() {
    let s = Scratch::new("toolexec");
    common::write_executable(&s.path("bin/compile"), "#!/bin/sh\necho \"compile $*\"\nexit 4\n");
    common::write_executable(&s.path("bin/wrap"), "#!/bin/sh\n[ \"$1\" = -x ] && shift\necho wrapped\nexec \"$@\"\n");
    let stats = s.path("stats");
    fs::create_dir(&stats).unwrap();
    let run = |args: &[&str], next: Option<&str>| {
        let mut cmd = s.command(FORGE);
        cmd.args(["go", "--forge-internal-toolexec"]).args(args).env("__FORGE_GO_STATS", &stats);
        if let Some(next) = next {
            cmd.env("__FORGE_GO_TOOLEXEC_NEXT", next);
        }
        cmd.output().unwrap()
    };
    let tool = s.path("bin/compile").display().to_string();
    let out = run(&[&tool, "-o", "x.a"], None);
    assert_eq!((out.status.code(), text(&out.stdout)), (Some(4), "compile -o x.a\n".to_string()));
    let out = run(&[&tool, "-V=full"], Some(&format!("'{}' -x", s.path("bin/wrap").display())));
    assert_eq!(text(&out.stdout), "wrapped\ncompile -V=full\n");
    let log = fs::read_to_string(stats.join("actions.log")).unwrap();
    assert_eq!(log.lines().count(), 1, "the -V=full probe is not counted: {log}");
    assert!(log.starts_with("compile\t"));
}

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect()
}

#[test]
fn the_helper_speaks_the_protocol_on_stdout_alone() {
    let s = Scratch::new("cacheprog");
    let body = b"hello forge go\n";
    // `printf 'hello forge go\n' | shasum -a 256`
    let output_id = unhex("1cf9bad4ed3d7844799fed12f46d0921d94e2626b8660bc2e9bf49a202707424");
    let action = BASE64.encode([7u8; 32]);
    let helper = |gocache: &str| {
        s.command(FORGE)
            .args(["go", "--forge-internal-cacheprog"])
            .env("GOCACHE", s.path(gocache))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let mut child = helper("gocache-a");
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    // The capabilities come before any request.
    stdout.read_line(&mut line).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&line).unwrap(), json!({ "ID": 0, "KnownCommands": ["get", "put", "close"] }));
    let mut stdin = child.stdin.take().unwrap();
    let put = json!({ "ID": 1, "Command": "put", "ActionID": action, "OutputID": BASE64.encode(&output_id), "BodySize": body.len() });
    write!(stdin, "{put}\n\n\"{}\"\n{}\n", BASE64.encode(body), json!({ "ID": 2, "Command": "close" })).unwrap();
    drop(stdin);
    let rest: Vec<Value> = stdout.lines().map(|line| serde_json::from_str(&line.unwrap()).unwrap()).collect();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(rest.len(), 2, "{rest:?}");
    assert_eq!(rest[1], json!({ "ID": 2 }));
    let staged = PathBuf::from(rest[0]["DiskPath"].as_str().unwrap());
    assert!(staged.starts_with(s.path("gocache-a/forge-go-v1")), "{staged:?}");
    assert_eq!(fs::read(&staged).unwrap(), body);
    // A second GOCACHE gets it from the store.
    let mut child = helper("gocache-b");
    let mut stdin = child.stdin.take().unwrap();
    writeln!(stdin, "{}\n{}", json!({ "ID": 1, "Command": "get", "ActionID": action }), json!({ "ID": 2, "Command": "close" })).unwrap();
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    let lines: Vec<Value> = text(&out.stdout).lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    assert_eq!(lines.len(), 3, "{}", text(&out.stdout));
    assert_eq!(lines[1]["OutputID"], json!(BASE64.encode(&output_id)));
    assert_eq!(lines[1]["Size"], json!(body.len()));
    let staged = PathBuf::from(lines[1]["DiskPath"].as_str().unwrap());
    assert!(staged.starts_with(s.path("gocache-b/forge-go-v1")));
    assert_eq!(fs::read(staged).unwrap(), body);
}

// ------------------------------------------------------------ the official toolchain

/// The `go` on `PATH`, when it is Go 1.24 or newer (`GOCACHEPROG`).
fn official_go(s: &Scratch) -> bool {
    let out = s.command("go").arg("version").env("GOTOOLCHAIN", "local").output();
    let version = out.map(|out| text(&out.stdout)).unwrap_or_default();
    let minor = version.split_whitespace().nth(2).and_then(|v| v.strip_prefix("go1.")).and_then(|v| v.split(['.', '-', 'r']).next()?.parse::<u32>().ok());
    let ok = minor.is_some_and(|minor| minor >= 24);
    if !ok {
        eprintln!("no go 1.24 or newer on PATH ({}): skipped", version.trim());
    }
    ok
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn an_interrupt_after_bootstrap_removes_the_compiler_cache() {
    use std::os::unix::process::CommandExt;
    let s = Scratch::new("interrupt-bootstrap");
    let version = s.command("go").args(["env", "GOVERSION"]).env("GOTOOLCHAIN", "local").output();
    if !matches!(version.as_ref().map(|v| text(&v.stdout)).as_deref().map(str::trim), Ok("go1.27.4" | "go1.27.5")) {
        eprintln!("no matching host compiler: skipped");
        return;
    }
    // Let the real installation build the compiler. Interrupt the command
    // using it only after observing the temporary cache on disk.
    common::write_executable(
        &s.path("bin/go"),
        r#"#!/bin/sh
if [ "$1" = build ]; then
    test -d "$__FORGE_GO_BOOTSTRAP" || exit 98
    printf '%s' "$__FORGE_GO_BOOTSTRAP" > "$LOG"
    kill -INT $$
    exit 99
fi
PATH="$REAL_PATH" exec go "$@"
"#,
    );
    let path = std::env::var("PATH").unwrap();
    let mut cmd = s.command(FORGE);
    cmd.args(["go", "--forge-mode=forge", "--forge-explain", "build", "."])
        .current_dir(&s.0)
        .env("PATH", format!("{}:{path}", s.path("bin").display()))
        .env("REAL_PATH", path)
        .env("GOCACHE", s.path("cache"))
        .env("GOMAXPROCS", "2")
        .env("GOTOOLCHAIN", "local");
    // SAFETY: signal is async-signal-safe. The parent may ignore SIGINT.
    unsafe {
        cmd.pre_exec(|| {
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            Ok(())
        });
    }
    let out = cmd.output().unwrap();
    assert_eq!(out.status.signal(), Some(libc::SIGINT), "{out:?}");
    let cache = PathBuf::from(fs::read_to_string(s.path("log")).unwrap());
    assert!(cache.starts_with(s.path("forge-home/go-overlays")));
    assert!(!cache.parent().unwrap().exists(), "left {}", cache.display());
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn a_local_driver_requires_matching_tools_and_an_ordinary_go_environment() {
    let s = Scratch::new("go-local-driver");
    let Ok(env) = s.command("go").args(["env", "GOVERSION", "GOROOT"]).env("GOTOOLCHAIN", "local").output() else { return };
    let env = text(&env.stdout);
    let Some(root) = env.strip_prefix("go1.27.5\n") else { return };
    let path = format!("{}/bin:/usr/bin:/bin", root.trim());
    let Some(c) = codegen() else { return };
    // Share the bootstrap cost but never change the other tests' tools.
    let overlay = fs::read_dir(c.home.join("go-overlays")).unwrap().flatten().find(|e| e.path().join("compile").is_file()).unwrap();
    let local = s.path("forge-home/go-overlays").join(overlay.file_name());
    fs::create_dir_all(&local).unwrap();
    for file in ["compile", "compile.blake3", "compiler.id", "forge-go", "forge-go-link", "forge-go-asm"] {
        fs::copy(overlay.path().join(file), local.join(file)).unwrap();
    }
    fs::write(s.path("main.go"), "package main\n//go:noinline\nfunc Times(x int) int { return x*43+1 }\nfunc main(){println(Times(7))}\n").unwrap();
    let command = |program: &str| {
        let mut cmd = s.command(program);
        for (name, _) in std::env::vars_os() {
            if name.as_encoded_bytes().starts_with(b"DYLD_") {
                cmd.env_remove(name);
            }
        }
        cmd.current_dir(&s.0).env_remove("GOENV").env("PATH", &path).env("GOCACHE", s.path("cache")).env("GOPROXY", "off").env("GOWORK", "off");
        cmd
    };
    let build = |cmd: &mut Command| {
        let _ = fs::remove_file(s.path("product"));
        let out = cmd.args(["build", "-trimpath", "-buildvcs=false", "-o", "product", "main.go"]).output().unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        let result = Command::new(s.path("product")).output().unwrap();
        assert!(result.status.success() && result.stdout.is_empty());
        assert_eq!(result.stderr, b"302\n");
        text(&out.stderr)
    };
    let forge = || {
        let mut cmd = command(FORGE);
        cmd.args(["go", "--forge-explain", "--forge-go-only=Times"]);
        cmd
    };
    let log = build(&mut forge());
    assert!(log.contains("verified native Go driver") && log.contains("1 verified and emitted") && !log.contains("built in"), "{log}");
    let log = build(forge().env("GODEBUG", "gocacheverify=1"));
    assert!(!log.contains("verified native Go driver"), "{log}");
    fs::write(s.path("settings"), "GOFLAGS=-p=2\n").unwrap();
    let log = build(forge().env("GOENV", s.path("settings")));
    assert!(!log.contains("verified native Go driver"), "{log}");
    build(command("go").env("GOCACHE", s.path("stock")));
    let stock = fs::read(s.path("product")).unwrap();
    let log = build(command(FORGE).args(["go", "--forge-mode=cache", "--forge-explain"]).env("FORGE_STORE", s.path("stock-store")).env("GOCACHE", s.path("stock-cache")));
    assert!(log.contains("verified native Go driver") && !log.contains("codegen:"), "{log}");
    assert!(stock == fs::read(s.path("product")).unwrap());

    // Exercise the warm identity receipts after replacing a tool.
    fs::remove_file(local.join("forge-go")).unwrap();
    common::write_executable(&local.join("forge-go"), "#!/bin/sh\nexit 99\n");
    let log = build(&mut forge());
    assert!(!log.contains("verified native Go driver") && !log.contains("built in"), "{log}");

    let log = build(command(FORGE).args(["go", "--forge-mode=cache", "--forge-explain"]).env("FORGE_HOME", s.path("empty-home")));
    assert!(!log.contains("verified native Go driver") && !log.contains("built in"), "{log}");
    assert!(stock == fs::read(s.path("product")).unwrap());
}

#[test]
fn an_installed_compiler_works_with_empty_caches() {
    let s = Scratch::new("go-toolchain");
    if !official_go(&s) {
        return;
    }
    let env = s.command("go").args(["env", "GOVERSION", "GOHOSTOS", "GOHOSTARCH"]).env("GOTOOLCHAIN", "local").output().unwrap();
    assert!(env.status.success());
    let platform = text(&env.stdout).lines().collect::<Vec<_>>().join("-");
    let root = s.path("home/.cache/forge/go-toolchains");
    // Discovery requires a trusted SDK root regardless of the umask.
    fs::DirBuilder::new().recursive(true).mode(0o700).create(&root).unwrap();
    let bin = root.join(&platform);
    let forge = || {
        let mut cmd = s.command(FORGE);
        cmd.current_dir(&s.0).arg("go").envs([("GOMAXPROCS", "2"), ("GOWORK", "off"), ("GOPROXY", "off"), ("GOTOOLCHAIN", "local"), ("CGO_ENABLED", "0")]);
        cmd
    };
    let install = || forge().arg("--forge-install-compiler").arg(&bin).env("FORGE_HOME", s.path("installation")).output().unwrap();
    let out = install();
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(bin.join("compile").is_file() && bin.join("compiler.id").is_file());
    let manifest: Value = serde_json::from_slice(&fs::read(bin.join("compiler.id")).unwrap()).unwrap();
    assert_eq!(manifest["platform"], platform);
    let driver = platform == "go1.27.5-darwin-arm64";
    if driver {
        for (name, key) in [("forge-go", "sha256"), ("forge-go-asm", "asm_sha256"), ("forge-go-link", "link_sha256")] {
            let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, &fs::read(bin.join(name)).unwrap());
            assert_eq!(manifest["driver"][key], digest.as_ref().iter().map(|b| format!("{b:02x}")).collect::<String>());
        }
        check_assembler(&s, &bin);
        check_standby(&s, &bin);
    }
    let entries = if driver { 5 } else { 2 };
    assert_eq!(fs::read_dir(&bin).unwrap().count(), entries);
    let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, &fs::read(bin.join("compile")).unwrap());
    assert_eq!(manifest["sha256"], digest.as_ref().iter().map(|b| format!("{b:02x}")).collect::<String>());
    assert!(!install().status.success());
    assert!(!s.path("forge-home").exists() && !s.path("store").exists() && !s.path("cache").exists());
    fs::write(s.path("go.mod"), "module example.com/m\n\ngo 1.24\n").unwrap();
    fs::write(s.path("main.go"), "package main\n//go:noinline\nfunc Times(x int) int { return x*43+1 }\nfunc main(){println(Times(7))}\n").unwrap();
    let build = |trim: bool| {
        let mut cmd = forge();
        if trim {
            cmd.env("FORGE_GO_SDK", &bin);
        }
        let out = cmd
            .args(["--forge-explain", "--forge-go-only=Times", "build", "-p", "2"])
            .args(trim.then_some("-trimpath"))
            .args(["-buildvcs=false", "-o", "product", "."])
            .env("GOCACHE", s.path("cache"))
            .output()
            .unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success() && log.contains("1 verified and emitted") && log.contains("0 stock fallbacks"), "{log}");
        assert!(!log.contains("built in") && log.contains("installed compiler"), "{log}");
        assert_eq!(Command::new(s.path("product")).output().unwrap().stderr, b"302\n");
        if driver {
            let code = s.command("go").args(["tool", "objdump", "-s", r"^main\.Times$"]).arg(s.path("product")).output().unwrap();
            let body = text(&code.stdout);
            assert!(code.status.success() && body.matches("RET").count() == 1, "{body}");
        }
    };
    build(true);
    build(false);
    if driver {
        fs::write(s.path("main.go"), INTERFACES).unwrap();
        let run = |mut cmd: Command| {
            let build = cmd
                .current_dir(&s.0)
                .envs([("GOMAXPROCS", "2"), ("GOWORK", "off"), ("GOPROXY", "off"), ("GOTOOLCHAIN", "local"), ("CGO_ENABLED", "0")])
                .env("GOCACHE", s.path("cache"))
                .args(["build", "-p", "2", "-trimpath", "-buildvcs=false", "-o", "interfaces", "."])
                .output()
                .unwrap();
            assert!(build.status.success(), "{}", text(&build.stderr));
            let out = Command::new(s.path("interfaces")).env("GOGC", "1").env("GODEBUG", "clobberfree=1").output().unwrap();
            assert!(out.status.success() && out.stderr.is_empty(), "{}", text(&out.stderr));
            (out.stdout, text(&build.stderr))
        };
        let (want, _) = run(s.command("go"));
        fs::remove_file(s.path("interfaces")).unwrap();
        let mut cmd = forge();
        cmd.args(["--forge-mode=forge", "--forge-explain"]);
        let (got, report) = run(cmd);
        assert!(report.contains("1 compiles with Forge") && report.contains("0 with Go's alone"), "{report}");
        assert_eq!(got, want);
        assert!(text(&got).contains("comparing uncomparable type"));
    }
    // The compilers started ahead end with their driver.
    let left = Command::new("ps").args(["-axo", "command"]).output().unwrap();
    assert!(!text(&left.stdout).lines().any(|l| l.starts_with(bin.to_str().unwrap()) && l.contains("--forge-standby")));
    assert_eq!(fs::read_dir(&bin).unwrap().count(), entries);
    assert!(fs::read_dir(s.path("forge-home/go-overlays")).unwrap().flatten().all(|e| !e.path().join("compile").is_file()));
}

/// A compiler started ahead does exactly what one started with the same
/// arguments does, and nothing without a whole request.
fn check_standby(s: &Scratch, bin: &Path) {
    let dir = s.path("standby request");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("p.go"), "package p\n\nfunc F(a, b []int) (n int) {\n\tfor i := range a {\n\t\tn += a[i] * b[i]\n\t}\n\treturn n\n}\n").unwrap();
    fs::write(dir.join("bad.go"), "package p\n\nfunc F() int { return missing }\n").unwrap();
    let (mark, done) = ("forge compile 1", "\nforge compiled 7f3a\n");
    let run = |request: &str| {
        let mut child = s.command(bin.join("compile")).arg("--forge-standby").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        child.stdin.take().unwrap().write_all(request.as_bytes()).unwrap();
        child.wait_with_output().unwrap()
    };
    let request = |file: &str| {
        let dir = dir.to_str().unwrap();
        [mark, done, dir, "1", "TOOLEXEC_IMPORTPATH=p", "compile", "-p", "p", "-o", "ahead.a", "-trimpath", dir, file, mark].join("\0")
    };
    let direct = |file: &str| {
        let args = ["-p", "p", "-o", "direct.a", "-trimpath", dir.to_str().unwrap(), file];
        s.command("go").current_dir(&dir).env("GOTOOLCHAIN", "local").args(["tool", "compile"]).args(args).output().unwrap()
    };
    let (ahead, stock) = (run(&request("p.go")), direct("p.go"));
    assert!(ahead.status.success() && stock.status.success(), "{}{}", text(&ahead.stderr), text(&stock.stderr));
    // Only a successful compilation says that its outputs are closed.
    assert!(text(&ahead.stdout) == done && ahead.stderr.is_empty(), "{}", text(&ahead.stdout));
    assert_eq!(fs::read(dir.join("ahead.a")).unwrap(), fs::read(dir.join("direct.a")).unwrap());
    fs::remove_file(dir.join("ahead.a")).unwrap();
    let (ahead, stock) = (run(&request("bad.go")), direct("bad.go"));
    assert!(!ahead.status.success() && !stock.status.success() && text(&ahead.stdout).contains("undefined: missing") && !text(&ahead.stdout).contains(done), "{}", text(&ahead.stdout));
    assert!(text(&stock.stdout).contains(text(&ahead.stdout).trim()));
    // No request is the ordinary end of the driver.
    let none = run("");
    assert!(none.status.success() && none.stdout.is_empty() && none.stderr.is_empty());
    let whole = request("p.go");
    for cut in [1, mark.len(), whole.len() / 2, whole.len() - mark.len(), whole.len() - 1] {
        assert_eq!(run(&whole[..cut]).status.code(), Some(2), "{cut}");
    }
    assert!(!dir.join("ahead.a").exists());
}

/// Exercise a symbol pass followed by two ordinary requests in a single
/// process. A stale -gensymabis, -D, -I or package flag changes the bytes.
fn check_assembler(s: &Scratch, bin: &Path) {
    let asm = bin.join("forge-go-asm");
    let mut child = s.command(&asm).arg("--forge-asm-worker").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut expected = Vec::new();
    for (n, pkg) in ["internal/a", "internal/a", "internal/b"].into_iter().enumerate() {
        let dir = s.path(&format!("asm request {n}"));
        let include = dir.join("inc");
        fs::create_dir_all(&include).unwrap();
        fs::write(include.join("value.h"), format!("#define K {}\n", 40 + n)).unwrap();
        let file = dir.join("fixture.s");
        fs::write(&file, "#include \"value.h\"\nTEXT ·F(SB),4,$0-0\nMOVD $(K+ADD),R0\nRET\n").unwrap();
        let out = dir.join("out");
        let mut args = vec![
            "-p".into(),
            pkg.into(),
            "-trimpath".into(),
            format!("{}=>", dir.display()),
            "-I".into(),
            include.display().to_string(),
            "-D".into(),
            format!("ADD={n}"),
            "-std".into(),
        ];
        if n == 0 {
            args.push("-gensymabis".into());
        }
        args.extend(["-o".into(), out.display().to_string(), file.display().to_string()]);
        let stock = s.command("go").current_dir(&dir).env("GOTOOLCHAIN", "local").args(["tool", "asm"]).args(&args).output().unwrap();
        assert!(stock.status.success() && stock.stderr.is_empty(), "{}", text(&stock.stderr));
        let bytes = fs::read(&out).unwrap();
        assert!(!bytes.is_empty());
        fs::remove_file(&out).unwrap();
        let mut request = vec![dir.display().to_string(), "asm".into()];
        request.extend(args);
        writeln!(input, "{}", json!(request)).unwrap();
        expected.push((out, bytes));
    }
    drop(input);
    let response = child.wait_with_output().unwrap();
    assert!(response.status.success() && response.stderr.is_empty(), "{}", text(&response.stderr));
    assert_eq!(response.stdout, [0; 3]);
    for (path, want) in expected {
        assert_eq!(fs::read(path).unwrap(), want);
    }
}

// The installed compiler's short type switches and dynamic equality must
// preserve nil, incomparable values, type parameter order and NaNs.
const INTERFACES: &str = r#"package main

import (
	"fmt"
	"math"
)

type I interface{ marker() }
type P int
type C chan int
type M map[string]int
type F func()
type S []int
type N float64
type Pair struct{ x any }
type Direct struct{ p *P }

func (*P) marker()     {}
func (C) marker()      {}
func (M) marker()      {}
func (F) marker()      {}
func (S) marker()      {}
func (N) marker()      {}
func (Pair) marker()   {}
func (Direct) marker() {}

//go:noinline
func compare(a, b I) (result string) {
	defer func() {
		if p := recover(); p != nil {
			result = fmt.Sprint(p)
		}
	}()
	return fmt.Sprint(a == b, a != b)
}

//go:noinline
func classify(i any) string {
	switch v := i.(type) {
	case *P:
		return fmt.Sprint("pointer", v == nil)
	case M, F:
		return "uncomparable"
	case nil:
		return "nil"
	case I:
		switch v.(type) {
		case N:
			return "number"
		case C:
			return "channel"
		}
	}
	return "other"
}

//go:noinline
func dynamic[T any](i any) int {
	switch i.(type) {
	case *P:
		return 1
	case T:
		return 2
	case N:
		return 3
	case nil:
		return 4
	}
	return 0
}

func main() {
	p, q := new(P), new(P)
	one, two := make(C), make(C)
	set := []I{nil, p, q, (*P)(nil), one, two, C(nil), M(nil), M{"x": 1}, F(nil), F(func() {}), S{1}, N(math.NaN()), N(0), Pair{M{}}, Direct{p}}
	for _, a := range set {
		fmt.Println(classify(a), dynamic[N](a), dynamic[*P](a))
		for _, b := range set {
			fmt.Println(compare(a, b))
		}
	}
}
"#;

const GO_FILES: &[(&str, &str)] = &[
    ("go.mod", "module example.com/forgego\n\ngo 1.24\n"),
    ("internal/greet/greet.go", "package greet\n\nimport \"strings\"\n\nfunc Hello(name string) string { return \"hello, \" + strings.ToUpper(name) }\n"),
    (
        "internal/greet/greet_test.go",
        "package greet\n\nimport \"testing\"\n\nfunc TestHello(t *testing.T) {\n\tif got := Hello(\"go\"); got != \"hello, GO\" {\n\t\tt.Fatalf(\"got %q\", got)\n\t}\n}\n",
    ),
    ("internal/sum/sum_asm.go", "//go:build arm64 || amd64\n\npackage sum\n\n// Add is written in assembly.\nfunc Add(a, b int64) int64\n"),
    ("internal/sum/sum_other.go", "//go:build !arm64 && !amd64\n\npackage sum\n\nfunc Add(a, b int64) int64 { return a + b }\n"),
    (
        "internal/sum/sum_arm64.s",
        "#include \"textflag.h\"\n\nTEXT ·Add(SB), NOSPLIT, $0-24\n\tMOVD a+0(FP), R0\n\tMOVD b+8(FP), R1\n\tADD R1, R0, R0\n\tMOVD R0, ret+16(FP)\n\tRET\n",
    ),
    ("internal/sum/sum_amd64.s", "#include \"textflag.h\"\n\nTEXT ·Add(SB), NOSPLIT, $0-24\n\tMOVQ a+0(FP), AX\n\tADDQ b+8(FP), AX\n\tMOVQ AX, ret+16(FP)\n\tRET\n"),
    (
        "cmd/app/main.go",
        "package main\n\nimport (\n\t\"fmt\"\n\n\t\"example.com/forgego/internal/greet\"\n\t\"example.com/forgego/internal/sum\"\n)\n\nfunc main() {\n\ttotal := int64(0)\n\tfor i := int64(1); i <= 100; i++ {\n\t\ttotal = sum.Add(total, i)\n\t}\n\tfmt.Println(greet.Hello(\"forge\"), total)\n}\n",
    ),
];

/// The number after `name` in the line `prefix` of a report.
fn reported(stderr: &str, prefix: &str, name: &str) -> u64 {
    let line = stderr.lines().find_map(|line| line.strip_prefix(prefix)).unwrap_or_else(|| panic!("no {prefix:?} in:\n{stderr}"));
    line.split(", ")
        .find_map(|part| {
            let mut words = part.split_whitespace();
            match (words.next(), words.next()) {
                (Some(n), Some(word)) if word == name => n.parse().ok(),
                (Some(word), Some(n)) if word == name => n.parse().ok(),
                _ => None,
            }
        })
        .unwrap_or_else(|| panic!("no {name} in {line:?}"))
}

fn store_files(dir: &Path) -> usize {
    fs::read_dir(dir).into_iter().flatten().flatten().map(|e| if e.file_type().unwrap().is_dir() { store_files(&e.path()) } else { 1 }).sum()
}

// These are real signed Mach-O executables, including both UUID and
// build ID. Compare every byte with a fresh link by the selected toolchain.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn go_rewrites_a_pie_for_comments_and_immediates_but_relinks_a_layout_change() {
    let s = Scratch::new("go-pie");
    if !official_go(&s) {
        return;
    }
    let env = s.command("go").args(["env", "GOVERSION", "GOROOT"]).env("GOTOOLCHAIN", "local").output().unwrap();
    let info = text(&env.stdout);
    let mut lines = info.lines();
    if !matches!(lines.next(), Some("go1.27.4" | "go1.27.5")) {
        eprintln!("no supported Go PIE linker: skipped");
        return;
    }
    let root = Path::new(lines.next().unwrap()).join("pkg/tool").canonicalize().unwrap();
    let bin = root.parent().unwrap().parent().unwrap().join("bin");
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap()))).unwrap();
    let run = |driver: bool, hit: bool, expected: &[u8], trim: bool| {
        let mut cmd = s.command(if driver { FORGE } else { "go" });
        if driver {
            // Compare against a full link of the same stock Go objects.
            cmd.args(["go", "--forge-mode=cache", "--forge-explain"]);
        }
        let exe = s.path("app");
        let _ = fs::remove_file(&exe);
        let out = cmd
            .current_dir(&s.0)
            // Cargo sets a loader override, which deliberately disables link reuse.
            .env_remove("DYLD_FALLBACK_LIBRARY_PATH")
            .env("PATH", &path)
            .env("GOCACHE", s.path(if driver { "cache" } else { "reference" }))
            .envs([("GOMAXPROCS", "2"), ("GOFLAGS", "-p=1"), ("GOTOOLCHAIN", "local"), ("GOPROXY", "off"), ("CGO_ENABLED", "0"), ("GOWORK", "off")])
            .args(["build", "-p", "2"])
            .args(trim.then_some("-trimpath"))
            .args(["-mod=readonly", "-buildvcs=false", "-o", "app", "main.go"])
            .output()
            .unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success() && out.stdout.is_empty(), "{log}");
        if driver {
            assert!(log.contains(if hit { ", relink 1" } else { ", link 1" }), "{log}");
        }
        let ran = Command::new(&exe).output().unwrap();
        assert!(ran.status.success() && ran.stdout.is_empty());
        assert_eq!(ran.stderr, expected);
        fs::read(exe).unwrap()
    };
    let build = |driver: bool, hit: bool, expected: &[u8]| run(driver, hit, expected, true);
    let write = |word: &str, comment: &str| {
        fs::write(s.path("main.go"), format!("package main\nfunc main() {{ println(\"{word}\") }}\n// {comment}\n")).unwrap();
    };
    // The first link sees the transient archives. Its result can be
    // reused once every archive matches a verified staged dependency.
    write("first", "warm");
    build(true, false, b"first\n");
    write("first", "a");
    let initial = build(true, true, b"first\n");
    assert!(initial == build(false, false, b"first\n"));
    write("first", "b");
    let hit = build(true, true, b"first\n");
    assert!(hit != initial, "the action ID did not change");
    assert!(hit == build(false, false, b"first\n"), "the rewritten image differs from cmd/link");
    write("other", "b");
    let changed = build(true, false, b"other\n");
    assert!(changed != hit);
    assert!(changed == build(false, false, b"other\n"));
    let number = |n: u32| fs::write(s.path("main.go"), format!("package main\nfunc main() {{ println({n}) }}\n")).unwrap();
    number(7100);
    build(true, false, b"7100\n");
    for n in [7101, 7360, 9000] {
        number(n);
        let expected = format!("{n}\n");
        let edited = build(true, true, expected.as_bytes());
        assert!(edited == build(false, false, expected.as_bytes()), "MOVZ edit {n} differs from cmd/link");
    }
    number(12345678);
    let larger = build(true, false, b"12345678\n");
    assert!(larger == build(false, false, b"12345678\n"));
    // Change the high halfword of a constant built by MOVZ and MOVK.
    number(12345678 + 65536);
    let upper = build(true, true, b"12411214\n");
    assert!(upper == build(false, false, b"12411214\n"));

    // Passing a constant through an interface creates a static header
    // with an address relocation to the content-addressed string.
    let literal = |value: &str| {
        let src = format!("package main\n//go:noinline\nfunc show(x any) {{ println(x.(string)) }}\nfunc main() {{ show(\"{value}\"); println(7100) }}\n");
        fs::write(s.path("main.go"), src).unwrap();
    };
    for trim in [true, false] {
        literal("sA1000");
        run(true, false, b"sA1000\n7100\n", trim);
        // Even the first edit after a cold untrimmed build can reuse the link.
        literal("warm00");
        let edited = run(true, true, b"warm00\n7100\n", trim);
        assert!(edited == run(false, false, b"warm00\n7100\n", trim));
        // The runtime also defines "string". Both sharing and unsharing
        // a literal require a new layout, even with a constant length.
        for (value, hit) in [("sA1001", true), ("sA1002", true), ("string", false), ("sA1003", false), ("longer7", false), ("quote!", false)] {
            literal(value);
            let output = format!("{value}\n7100\n");
            let edited = run(true, hit, output.as_bytes(), trim);
            assert!(edited == run(false, false, output.as_bytes(), trim), "literal {value} differs from cmd/link");
        }
    }
    // Both representations of a full content key, and the conservative
    // upper bound. Each successful reuse must reproduce the whole PIE.
    for len in [8, 9, 15, 100, 101, 256, 257] {
        for (i, c) in ["a", "b"].iter().enumerate() {
            let value = format!("{}{}", "F".repeat(len - 1), c);
            literal(&value);
            let output = format!("{value}\n7100\n");
            let edited = build(true, i != 0 && len <= 256, output.as_bytes());
            assert!(edited == build(false, false, output.as_bytes()), "literal of length {len} differs from cmd/link");
        }
    }
    // Make Go both materialize a string header and compare against the
    // literal inline. The last byte is also a constant in separate code.
    // Switching from '9' to '0' can change MOVZ into a logical immediate.
    for prefix in ["packet-0", "packet-version"] {
        for (i, digit) in ['8', '9', '0', '1'].into_iter().enumerate() {
            let value = format!("{prefix}{digit}");
            let src = format!(r#"package main
const tag = "{value}"
//go:noinline
func show(x any) {{ v := x.(string); println(v, v == tag) }}
//go:noinline
func last() byte {{ return tag[len(tag)-1] }}
func main() {{ show(tag); println(last()) }}
"#);
            fs::write(s.path("main.go"), src).unwrap();
            let output = format!("{value} true\n{}\n", digit as u8);
            let edited = build(true, i != 0, output.as_bytes());
            assert!(edited == build(false, false, output.as_bytes()), "compared literal {value} differs from cmd/link");
        }
    }
    // A second reference with its own header becomes shared and then
    // independent again. Neither transition can reuse a previous layout.
    for value in ["layout001", "layout002", "layout003"] {
        let src = format!("package main\n//go:noinline\nfunc show(x any) {{ println(x.(string)) }}\nfunc main() {{ show(\"{value}\"); show(\"layout002\") }}\n");
        fs::write(s.path("main.go"), src).unwrap();
        let output = format!("{value}\nlayout002\n");
        assert!(build(true, false, output.as_bytes()) == build(false, false, output.as_bytes()));
    }
    // A user package can own the same full string key. Never redirect a
    // dependency to the edited bytes, or create a new alias on a fast link.
    fs::write(s.path("go.mod"), "module example.test/app\n\ngo 1.24\n").unwrap();
    fs::create_dir(s.path("dep")).unwrap();
    fs::write(s.path("dep/key.go"), "package dep\n//go:noinline\nfunc Key() string { return \"overlap01\" }\n").unwrap();
    for (value, hit) in [("overlap00", false), ("overlap10", true), ("overlap01", false), ("overlap12", false), ("overlap13", true)] {
        let src = format!(r#"package main
import "example.test/app/dep"
//go:noinline
func show(x any) {{ println(x.(string)) }}
func main() {{ show("{value}"); println(dep.Key()) }}
"#);
        fs::write(s.path("main.go"), src).unwrap();
        let output = format!("{value}\noverlap01\n");
        assert!(build(true, hit, output.as_bytes()) == build(false, false, output.as_bytes()));
    }
}

#[test]
fn official_go_takes_another_checkouts_packages_from_the_store() {
    let s = Scratch::new("official");
    if !official_go(&s) {
        return;
    }
    for checkout in ["a", "b"] {
        for (rel, content) in GO_FILES {
            let path = s.path(checkout).join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        }
    }
    let go = |checkout: &str, gocache: &str, args: &[&str]| {
        let mut cmd = s.command(FORGE);
        cmd.arg("go")
            .args(args)
            .env("FORGE_GO_MODE", "cache")
            .current_dir(s.path(checkout))
            .env("GOCACHE", s.path(gocache))
            .env("GOPATH", s.path("gopath"))
            .env("GOTOOLCHAIN", "local")
            .env("GOPROXY", "off")
            .env("GOWORK", "off")
            .env("GOFLAGS", "")
            .env("CGO_ENABLED", "0");
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "forge go {args:?} in {checkout}: {}{}", text(&out.stdout), text(&out.stderr));
        out
    };
    let build = |checkout: &str, gocache: &str| {
        let exe = s.path(&format!("app-{checkout}")).display().to_string();
        let out = go(checkout, gocache, &["--forge-explain", "build", "-trimpath", "-buildvcs=false", "-o", &exe, "./cmd/app"]);
        let run = Command::new(&exe).output().unwrap();
        (text(&out.stderr), text(&run.stdout))
    };
    // Checkout A, nothing cached: everything compiles, and goes to the store.
    let (cold, ran_a) = build("a", "gocache-a");
    assert_eq!(ran_a, "hello, FORGE 5050\n");
    assert!(reported(&cold, "forge go: stock tools: ", "compile") > 0, "{cold}");
    assert!(reported(&cold, "forge go: stock tools: ", "asm") > 0, "{cold}");
    assert!(reported(&cold, "forge go: cache: ", "puts") > 0, "{cold}");
    // Checkout B, another path and an empty GOCACHE: only the link runs.
    let (warm, ran_b) = build("b", "gocache-b");
    assert_eq!(ran_b, ran_a);
    assert_eq!(reported(&warm, "forge go: stock tools: ", "compile"), 0, "{warm}");
    assert_eq!(reported(&warm, "forge go: stock tools: ", "asm"), 0, "{warm}");
    assert_eq!(reported(&warm, "forge go: stock tools: ", "link"), 1, "{warm}");
    assert!(reported(&warm, "forge go: cache: ", "hits") > 0, "{warm}");
    assert_eq!(reported(&warm, "forge go: cache: ", "errors"), 0, "{warm}");
    // Tests, with the report on stderr only.
    let out = go("b", "gocache-b", &["--forge-explain", "test", "./..."]);
    let stdout = text(&out.stdout);
    assert!(stdout.contains("ok  \texample.com/forgego/internal/greet"), "{stdout}");
    assert!(!stdout.contains("forge go:"), "{stdout}");
    assert!(text(&out.stderr).contains("forge go: cache: "));
    // Off: the go command alone, which neither reads nor writes the store.
    let before = store_files(&s.path("store"));
    let exe = s.path("app-c").display().to_string();
    go("b", "gocache-c", &["--forge-mode=off", "build", "-trimpath", "-buildvcs=false", "-o", &exe, "./cmd/app"]);
    assert_eq!(text(&Command::new(&exe).output().unwrap().stdout), ran_a);
    assert_eq!(store_files(&s.path("store")), before);
    assert!(!s.path("gocache-c/forge-go-v1").exists());
    // `go env` sees Forge's helper.
    let out = go("b", "gocache-b", &["env", "GOCACHEPROG"]);
    assert_eq!(text(&out.stdout).trim(), format!("{FORGE} go --forge-internal-cacheprog"));
}

// ------------------------------------------------------------ Forge's code generation

#[test]
fn forge_mode_without_a_usable_toolchain_runs_go_alone() {
    let s = Scratch::new("forge-off");
    // The fake go answers `go env -json` with nothing: Forge's compiler is
    // off, the build goes on in cache mode, and no mark reaches go.
    for opts in [&[][..], &["--forge-mode=forge"]] {
        let args = ["build", "-gcflags=-m", "."];
        let out = s.fake(&[opts, &args].concat(), &[]);
        let log = text(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert!(log.contains("Forge's code generation is off for this command") && log.contains("falling back to cache mode"), "{log}");
        assert_eq!(s.args(), args);
        assert_eq!(s.logged("GOFLAGS"), "<unset>");
        assert!(s.logged("GOCACHEPROG").ends_with("go --forge-internal-cacheprog"));
    }
    for env in ["FORGE_GO", "FORGE_GO_MODE"] {
        let out = s.fake(&["--forge-explain", "build", "."], &[(env, "cache")]);
        assert!(text(&out.stderr).contains("mode cache:"), "{}", text(&out.stderr));
    }
    for cmd in ["version", "env", "help"] {
        let out = s.fake(&[cmd], &[]);
        assert!(out.status.success() && out.stderr.is_empty(), "{}", text(&out.stderr));
        assert_eq!(s.args(), [cmd]);
    }
    // A -toolexec of the user's on the command line: Forge never asks go.
    let out = s.fake(&["--forge-mode=forge", "--forge-explain", "build", "-toolexec=strace", "."], &[]);
    assert!(text(&out.stderr).contains("off for this command (-toolexec is on the command line)"), "{}", text(&out.stderr));
}

#[test]
fn dry_runs_and_help_leave_a_fresh_forge_home_untouched() {
    let s = Scratch::new("dry-run");
    if !official_go(&s) {
        return;
    }
    fs::write(s.path("go.mod"), "module example.com/dryrun\n\ngo 1.24\n").unwrap();
    fs::write(s.path("main.go"), "package main\nfunc main() {}\n").unwrap();
    for action in ["build", "test", "run", "install", "vet"] {
        for (flags, args) in [("", &["-n", "."][..]), ("-n", &["."]), ("", &["-h"]), ("", &["-help"]), ("", &["--help"])] {
            let out = s.command(FORGE)
                .current_dir(&s.0)
                .envs([("GOTOOLCHAIN", "local"), ("GOWORK", "off"), ("GOPROXY", "off"), ("CGO_ENABLED", "0"), ("GOFLAGS", flags)])
                .args(["go", action]).args(args).output().unwrap();
            let log = text(&out.stderr);
            if args.last() == Some(&".") {
                assert!(out.status.success() && log.contains("compile"), "{action} {flags} {args:?}: {log}");
            } else {
                assert!(log.contains("usage:") || text(&out.stdout).contains("usage:"), "{action} {args:?}: {log}");
            }
            // Even the parent of the compiler, its lock and its .failed file must be absent.
            assert!(!s.path("forge-home/go-overlays").exists(), "{action} {flags} {args:?}");
        }
    }
}

#[test]
fn an_explicit_dry_run_override_wins_over_the_go_env_file() {
    let s = Scratch::new("dry-run-env");
    let file = s.path("settings");
    fs::write(&file, "GOFLAGS=-n\n").unwrap();
    let env = [("GOENV", file.to_str().unwrap())];
    assert!(s.fake(&["build", "."], &env).status.success());
    assert_eq!(s.logged("GOCACHEPROG"), "<unset>");
    assert!(s.fake(&["build", "-n=false", "."], &env).status.success());
    assert!(s.logged("GOCACHEPROG").ends_with("go --forge-internal-cacheprog"));
}

#[test]
fn ambiguous_flags_pass_through_without_partial_rewrites() {
    let s = Scratch::new("ambiguous");
    for args in [
        &["build", "-gcflags=-m", "-unknown", "-gcflags=literal", "."][..],
        &["test", ".", "-custom", "-gcflags=literal"],
        &["test", "-custom=value", "literal", "-gcflags=literal"],
        &["run", "-gcflags=-m", "-exec"],
    ] {
        assert!(s.fake(args, &[]).status.success());
        assert_eq!(s.args(), args);
        assert_eq!(s.logged("GOCACHEPROG"), "<unset>");
        assert_eq!(s.logged("GOFLAGS"), "<unset>");
    }
}

#[test]
fn offline_build_falls_back_to_the_store_if_compiler_setup_fails() {
    let s = Scratch::new("offline-no-overlay");
    if !official_go(&s) {
        return;
    }
    fs::create_dir(s.path("forge-home")).unwrap();
    // A regular file prevents bootstrap even for a privileged test runner.
    fs::write(s.path("forge-home/go-overlays"), "occupied").unwrap();
    fs::write(s.path("main.go"), "package main\nfunc main(){println(42)}\n").unwrap();
    let out = s.command(FORGE)
        .current_dir(&s.0)
        .env("FORGE_GO_SDK", s.path("missing-sdk"))
        .env("GOCACHE", s.path("cache"))
        .envs([("GOTOOLCHAIN", "local"), ("GOWORK", "off"), ("GOPROXY", "off"), ("CGO_ENABLED", "0")])
        .args(["go", "--forge-explain", "build", "-buildvcs=false", "-o", "app", "main.go"])
        .output()
        .unwrap();
    let log = text(&out.stderr);
    assert!(out.status.success() && log.contains("fell back to cache mode") && !log.contains("codegen:"), "{log}");
    assert!(reported(&log, "forge go: cache: ", "puts") > 0, "{log}");
    assert_eq!(fs::read_to_string(s.path("forge-home/go-overlays")).unwrap(), "occupied");
    let run = Command::new(s.path("app")).output().unwrap();
    assert!(run.status.success() && run.stdout.is_empty());
    assert_eq!(run.stderr, b"42\n");
}

#[test]
fn a_failing_helper_sends_the_package_to_gos_compiler() {
    let s = Scratch::new("fallback");
    common::write_executable(
        &s.path("bin/forge-compile"),
        "#!/bin/sh\necho \"forge-compile $*\" >> \"$LOG\"\n[ -n \"$__FORGE_GO_CODEGEN\" ] && [ -n \"$FAKE_FAIL\" ] && echo 'helper: EOF' > \"$__FORGE_GO_FAILED\"\necho partial\n",
    );
    common::write_executable(&s.path("bin/compile"), "#!/bin/sh\necho \"stock $*\" >> \"$LOG\"\necho stock-output\n");
    let stats = s.path("stats");
    fs::create_dir(&stats).unwrap();
    let run = |args: &[&str], fail: bool| {
        let _ = fs::remove_file(s.path("log"));
        let mut cmd = s.command(FORGE);
        cmd.args(["go", "--forge-internal-toolexec"])
            .arg(s.path("bin/compile"))
            .args(args)
            .env("__FORGE_GO_STATS", &stats)
            .env("__FORGE_GO_COMPILE", s.path("bin/forge-compile"))
            .env("__FORGE_GO_MARK", "m1");
        if fail {
            cmd.env("FAKE_FAIL", "1");
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        (text(&out.stdout), s.log())
    };
    // Forge's compiler runs, without the mark.
    assert_eq!(run(&["-p", "k", "-forge=m1", "-o", "x.a"], false), ("partial\n".into(), vec!["forge-compile -p k -o x.a".to_string()]));
    // Its helper fails: what it printed is dropped and Go's compiler does the package.
    let (stdout, log) = run(&["-p", "k", "-forge=m1", "-o", "x.a"], true);
    assert_eq!(stdout, "stock-output\n");
    assert_eq!(log, ["forge-compile -p k -o x.a", "stock -p k -o x.a"]);
    // Compiles Go keeps, and marks of another command, go to Go's compiler alone.
    assert_eq!(run(&["-p", "k", "-race", "-forge=m1"], false).1, ["stock -p k -race"]);
    assert_eq!(run(&["-p", "k", "-forge=m2"], false).1, ["stock -p k"]);
    let compiles = fs::read_to_string(stats.join("compiles.log")).unwrap();
    assert_eq!(compiles, "forge\tk\nfallback\thelper failed: helper: EOF\tk\nstock\t-race\tk\nstock\ta mark of another command\tk\n");
}

/// Forge's wrapper with a stand-in for each compiler, which notes its
/// arguments in `LOG` and ends as `FORGE_COMPILER` and `GO_COMPILER` say.
struct Compilers {
    s: Scratch,
    stats: PathBuf,
}

impl Compilers {
    fn new(name: &str) -> Compilers {
        let s = Scratch::new(name);
        let script = |who: &str, end: &str| format!("#!/bin/sh\necho \"{who} $*\" >> \"$LOG\"\necho {who}-output\necho {who}-errors >&2\neval \"${end}\"\n");
        common::write_executable(&s.path("bin/forge-compile"), &script("forge", "FORGE_COMPILER"));
        common::write_executable(&s.path("bin/compile"), &script("stock", "GO_COMPILER"));
        let stats = s.path("stats");
        fs::create_dir(&stats).unwrap();
        Compilers { s, stats }
    }

    /// What `args` gives, with Forge's compiler for go1.27.4, and what ran.
    fn run(&self, args: &[&str], envs: &[(&str, &str)]) -> (Output, Vec<String>) {
        let _ = fs::remove_file(self.s.path("log"));
        (self.command(args, envs).output().unwrap(), self.s.log())
    }

    fn command(&self, args: &[&str], envs: &[(&str, &str)]) -> Command {
        let mut cmd = self.s.command(FORGE);
        cmd.args(["go", "--forge-internal-toolexec"])
            .arg(self.s.path("bin/compile"))
            .args(args)
            .env("__FORGE_GO_STATS", &self.stats)
            .env("__FORGE_GO_COMPILE", self.s.path("bin/forge-compile"))
            .env("__FORGE_GO_MARK", "m1")
            .env("__FORGE_GO_OVERLAY_VERSION", "go1.27.4")
            .envs(envs.iter().copied());
        cmd
    }

    /// The lines of the counts of compiles, which are then forgotten.
    fn counted(&self) -> String {
        let path = self.stats.join("compiles.log");
        let text = fs::read_to_string(&path).unwrap();
        fs::remove_file(path).unwrap();
        text
    }
}

#[test]
fn another_go_version_compiles_with_its_own_compiler() {
    let c = Compilers::new("version");
    // The version Forge's compiler was built for, or none: Forge's compiler.
    for args in [&["-p", "k", "-goversion", "go1.27.4", "-forge=m1"][..], &["-goversion=go1.27.4", "-p", "k", "-forge=m1"], &["-p", "k", "-forge=m1"]] {
        let (out, log) = c.run(args, &[]);
        assert!(out.status.success(), "{}", text(&out.stderr));
        assert_eq!(log, [format!("forge {}", args[..args.len() - 1].join(" "))]);
        assert_eq!(c.counted(), "forge\tk\n");
    }
    // Another one (GOTOOLCHAIN=auto, a go that a test starts): the compiler
    // that go command asked for, alone, without the mark. Forge's would refuse.
    let refuses = [("FORGE_COMPILER", "exit 2")];
    for args in [&["-p", "k", "-goversion", "go1.28.0", "-forge=m1"][..], &["-goversion=go1.28.0", "-p", "k", "-forge=m1"]] {
        let (out, log) = c.run(args, &refuses);
        assert_eq!((out.status.code(), text(&out.stdout).as_str()), (Some(0), "stock-output\n"), "{args:?}: {}", text(&out.stderr));
        assert_eq!(log, [format!("stock {}", args[..args.len() - 1].join(" "))]);
        assert_eq!(c.counted(), "stock\tanother Go version (go1.28.0)\tk\n");
    }
    // Forge does not know which version its compiler is for: not this one.
    let (out, log) = c.run(&["-p", "k", "-goversion", "go1.27.4", "-forge=m1"], &[("__FORGE_GO_OVERLAY_VERSION", "")]);
    assert!(out.status.success());
    assert_eq!(log, ["stock -p k -goversion go1.27.4"]);
}

#[test]
fn a_failing_compiler_sends_the_package_to_gos_compiler() {
    let c = Compilers::new("crash");
    let args = ["-p", "k", "-forge=m1", "-o", "x.a"];
    let both = ["forge -p k -o x.a", "stock -p k -o x.a"];
    let said = |out: &Output| (out.status.code(), text(&out.stdout), text(&out.stderr));
    let stock = |code: i32| (Some(code), "stock-output\n".to_string(), "stock-errors\n".to_string());
    // A crash, of Forge's compiler alone: Go's compiler has the last word.
    for (end, why) in [("exit 2", "exit status: 2"), ("kill -SEGV $$", "signal: 11"), ("kill -KILL $$", "signal: 9")] {
        let (out, log) = c.run(&args, &[("FORGE_COMPILER", end)]);
        assert_eq!(said(&out), stock(0), "{end}");
        assert_eq!(log, both, "{end}");
        let counted = c.counted();
        assert!(counted.starts_with(&format!("fallback\tForge's compiler failed ({why}")) && counted.ends_with(")\tk\n"), "{counted}");
    }
    // An error of the package's: Go's compiler reports it, once, with its exit code.
    let (out, log) = c.run(&args, &[("FORGE_COMPILER", "exit 2"), ("GO_COMPILER", "exit 3")]);
    assert_eq!(said(&out), stock(3));
    assert_eq!(log, both);
    assert_eq!(c.counted(), "stock\tcompile error\tk\n");
    // A compiler somebody stops stays stopped.
    let (out, log) = c.run(&args, &[("FORGE_COMPILER", "kill -TERM $$")]);
    assert_eq!((out.status.signal(), log.as_slice()), (Some(libc::SIGTERM), &["forge -p k -o x.a".to_string()][..]));
    c.counted();
    // One that does not start.
    let gone = c.s.path("bin/gone").display().to_string();
    let (out, log) = c.run(&args, &[("__FORGE_GO_COMPILE", &gone)]);
    assert_eq!(said(&out), stock(0));
    assert_eq!(log, ["stock -p k -o x.a"]);
    let counted = c.counted();
    assert!(counted.starts_with("fallback\tForge's compiler did not start: "), "{counted}");
}

/// A stopped build leaves nothing behind: not the directory the helper of a
/// compile would note its failure in, whoever the signal reaches.
#[test]
fn a_signal_during_a_compile_leaves_no_directory() {
    use std::os::unix::process::CommandExt as _;
    let c = Compilers::new("signals");
    let tmp = c.s.path("tmp");
    fs::create_dir(&tmp).unwrap();
    let left = || fs::read_dir(&tmp).unwrap().flatten().map(|e| e.file_name()).collect::<Vec<_>>();
    // To the whole group, as from a terminal, or to forge alone; as soon as
    // the compiler runs, or (None) at any time before and after.
    let mut cases = Vec::new();
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        cases.push((signal, true, None));
        cases.extend((0..12).map(|n| (signal, true, Some(n * 3))));
        cases.extend((0..12).map(|n| (signal, false, Some(n * 3))).filter(|_| signal != libc::SIGINT));
    }
    for (signal, group, delay) in cases {
        let _ = fs::remove_file(c.s.path("log"));
        let mut cmd = c.command(&["-p", "k", "-forge=m1"], &[("FORGE_COMPILER", "exec sleep 20")]);
        cmd.env("TMPDIR", &tmp).stdout(Stdio::null()).stderr(Stdio::null()).process_group(0);
        // Whoever runs the tests may ignore the signal (`nohup`, a job of a
        // shell in the background).
        // SAFETY: `signal` is async-signal-safe.
        let mut child = unsafe {
            cmd.pre_exec(move || {
                libc::signal(signal, libc::SIG_DFL);
                Ok(())
            })
        }
        .spawn()
        .unwrap();
        let case = format!("signal {signal}, group {group}, after {delay:?}");
        match delay {
            Some(ms) => std::thread::sleep(Duration::from_millis(ms)),
            None => {
                let start = Instant::now();
                while c.s.log().is_empty() {
                    assert!(start.elapsed() < Duration::from_secs(15), "the compiler never ran");
                    std::thread::sleep(Duration::from_millis(2));
                }
                assert_eq!(left().len(), 1, "{case}");
            }
        }
        let pid = child.id() as i32;
        // SAFETY: the child is not waited for yet, so its id is its own.
        assert_eq!(unsafe { libc::kill(if group { -pid } else { pid }, signal) }, 0);
        let start = Instant::now();
        let status = child.wait().unwrap();
        assert_eq!(status.signal(), Some(signal), "{case}: {status}");
        assert!(start.elapsed() < Duration::from_secs(10), "{case}: it waited for the compiler");
        assert!(left().is_empty(), "{case}: {:?}", left());
    }
}

const GO_CODEGEN_FILES: &[(&str, &str)] = &[
    ("go.mod", "module example.com/forgecodegen\n\ngo 1.24\n"),
    ("k/k.go", include_str!("go_codegen/k.go")),
    ("k/lanes.go", include_str!("go_codegen/lanes.go")),
    ("c/c.go", include_str!("go_codegen/calls.go")),
    ("cmd/calls/main.go", include_str!("go_codegen/callsdiff.go")),
    ("cmd/callerframe/main.go", include_str!("go_codegen/callerframe.go")),
    ("cmd/checked/main.go", include_str!("go_codegen/checked.go")),
    ("cmd/diff/main.go", include_str!("go_codegen/diff.go")),
    ("cmd/guard/main.go", include_str!("go_codegen/guard.go")),
    ("cmd/hot/main.go", include_str!("go_codegen/hot.go")),
    ("cmd/lanes/main.go", include_str!("go_codegen/lanesdiff.go")),
    ("cmd/liar/main.go", include_str!("go_codegen/liar.go")),
    ("cmd/native/main.go", include_str!("go_codegen/native.go")),
    ("cmd/stress/main.go", include_str!("go_codegen/stress.go")),
    ("cmd/whole/main.go", include_str!("go_codegen/wholediff.go")),
    ("w/w.go", include_str!("go_codegen/whole.go")),
    ("broken/broken.go", "package broken\n\nfunc Sum(x []uint32) uint32 { return x + undefined }\n"),
];

/// Whether `go tool objdump` shows the vector instructions of Forge's loops:
/// an arrangement of NEON's, or a load or a shuffle of SSE's and AVX2's.
fn has_vectors(disassembly: &str) -> bool {
    let arm64 = [".S4", ".B16", ".D2", ".H8", "FLDPQ", "VLD1"];
    // How Forge writes a zero float.
    let zero = |line: &str| line.contains("\tVMOVI $0, V");
    let amd64 = ["MOVUPS", "MOVUPD", "MOVDQU", "PSHUFD", "PBROADCAST", "VBROADCAST", ", Y"];
    // Go moves a float from one X register to another with MOVUPS.
    let moves = |line: &str| line.contains("\tMOVUPS X") && !line.contains('(');
    disassembly.lines().any(|line| arm64.iter().chain(&amd64).any(|v| line.contains(v)) && !moves(line) && !zero(line)) || has_avx2(disassembly)
}

/// Whether the code has the instruction that ends AVX2 code. It looks at the
/// bytes: before Go 1.27, the disassembler takes AVX2 for other instructions.
fn has_avx2(disassembly: &str) -> bool {
    let bytes: String = disassembly.lines().filter_map(|line| line.split('\t').filter(|f| !f.is_empty()).nth(2)).collect();
    bytes.contains("c5f877")
}

/// The number before `what` in the report's line that has it.
fn count_before(stderr: &str, what: &str) -> u64 {
    let line = stderr.lines().find(|line| line.contains(what)).unwrap_or_else(|| panic!("no {what:?} in:\n{stderr}"));
    let before = &line[..line.find(what).unwrap()];
    before.split([' ', ',', ':']).rev().find(|w| !w.is_empty()).and_then(|w| w.parse().ok()).unwrap_or_else(|| panic!("no count before {what:?} in {line:?}"))
}

/// The module of go_codegen/, the directories of its builds, and Forge's
/// compiler, which the first build made from the GOROOT.
struct Codegen {
    s: Scratch,
    goarch: String,
    home: PathBuf,
    gocache: PathBuf,
    /// The report of that build, of `diff.forge`.
    first: String,
}

/// Keep the compiler alive even when libtest runs tests serially. Nextest
/// starts a process per test, so also share the locked overlay directory
/// within a CI job. The module, executables and Forge store stay private.
fn codegen() -> Option<&'static Codegen> {
    static SHARED: OnceLock<Option<Codegen>> = OnceLock::new();
    extern "C" fn cleanup() {
        if let Some(Some(c)) = SHARED.get() {
            let _ = fs::remove_dir_all(&c.s.0);
        }
    }
    SHARED.get_or_init(|| {
        let c = Codegen::new(std::env::var_os("CI_NATIVE_CACHE").map(PathBuf::from))?;
        // SAFETY: the callback only reads a process-lifetime static. Rust
        // does not drop statics, so Scratch's usual cleanup would not run.
        assert_eq!(unsafe { libc::atexit(cleanup) }, 0);
        Some(c)
    }).as_ref()
}

impl Codegen {
    fn new(cache: Option<PathBuf>) -> Option<Codegen> {
        let s = Scratch::new("codegen");
        if !official_go(&s) {
            return None;
        }
        let out = s.command("go").args(["env", "GOARCH", "GOOS"]).env("GOTOOLCHAIN", "local").output().unwrap();
        let out = text(&out.stdout);
        let (goarch, goos) = out.trim().split_once('\n').unwrap_or_default();
        if !["arm64", "amd64"].contains(&goarch) || goos != if cfg!(target_os = "macos") { "darwin" } else { "linux" } {
            eprintln!("Forge compiles Go for arm64 and amd64, on macOS and Linux: skipped");
            return None;
        }
        for (rel, content) in GO_CODEGEN_FILES {
            let path = s.path("m").join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        }
        let root = cache.as_ref().unwrap_or(&s.0);
        let mut c = Codegen {
            goarch: goarch.into(),
            first: String::new(),
            home: root.join("forge-home"),
            gocache: root.join("gocache"),
            s,
        };
        c.first = c.build("default", "diff.forge", "./cmd/diff", &[], &[]);
        Some(c)
    }

    /// `program` in the module, offline.
    fn command(&self, program: &str) -> Command {
        let mut cmd = self.s.command(program);
        cmd.current_dir(self.s.path("m"))
            .env("FORGE_HOME", &self.home)
            .env("GOCACHE", &self.gocache)
            .env("GOMAXPROCS", "2")
            .env("GOPATH", self.s.path("gopath"))
            .env("GOTOOLCHAIN", "local")
            .env("GOPROXY", "off")
            .env("GOWORK", "off")
            .env("GOFLAGS", "")
            .env("CGO_ENABLED", "0");
        cmd
    }

    /// Builds `cmd` into `exe` with `forge go` in `mode`; its report.
    fn build(&self, mode: &str, exe: &str, cmd: &str, extra: &[&str], envs: &[(&str, &str)]) -> String {
        let mut go = self.command(FORGE);
        go.arg("go");
        if mode != "default" {
            go.arg(format!("--forge-mode={mode}"));
        }
        go.arg("--forge-explain");
        let (ours, theirs): (Vec<&str>, Vec<&str>) = extra.iter().partition(|arg| arg.starts_with("--forge-"));
        go.args(ours).args(["build", "-trimpath", "-buildvcs=false"]).args(theirs).arg("-o").arg(self.s.path(exe)).arg(cmd);
        let out = go.envs(envs.iter().copied()).output().unwrap();
        assert!(out.status.success(), "forge go build {extra:?} {envs:?} {cmd}: {}{}", text(&out.stdout), text(&out.stderr));
        text(&out.stderr)
    }

    fn objdump(&self, exe: &str, func: &str) -> String {
        let out = self.command("go").args(["tool", "objdump", "-s", &format!("k\\.{func}$")]).arg(self.s.path(exe)).output().unwrap();
        assert!(out.status.success() && !out.stdout.is_empty(), "objdump {func}: {}", text(&out.stderr));
        text(&out.stdout)
    }

    fn run(&self, exe: &str, args: &[&str], envs: &[(&str, &str)]) -> String {
        self.try_run(exe, args, envs).unwrap_or_else(|e| panic!("{exe}: {e}"))
    }

    fn try_run(&self, exe: &str, args: &[&str], envs: &[(&str, &str)]) -> Result<String, String> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if envs.contains(&("GOARCH", "amd64")) && std::env::var_os("CI_SKIP_ROSETTA").is_some() {
            return Err("Rosetta execution is covered by full CI".into());
        }
        let out = Command::new(self.s.path(exe)).args(args).envs(envs.iter().copied()).output().map_err(|e| e.to_string())?;
        if out.status.success() { Ok(text(&out.stdout)) } else { Err(format!("{}: {}{}", out.status, text(&out.stdout), text(&out.stderr))) }
    }
}

/// The first line two outputs differ in, for a message one can read.
fn assert_same(what: &str, got: &str, want: &str) {
    let differs = got.lines().zip(want.lines()).find(|(got, want)| got != want);
    assert!(got == want, "{what}: Forge's build computes something else: {differs:?} ({} and {} lines)", got.lines().count(), want.lines().count());
}

#[test]
fn output_names_and_program_arguments_are_not_driver_flags() {
    let Some(c) = codegen() else { return };
    let dir = c.s.path("driver-flags");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("go.mod"), "module example.com/driverflags\n\ngo 1.24\n").unwrap();
    for (i, (goflags, args)) in [
        ("", &["build", "-o", "-gcflags=artifact", "."][..]),
        ("", &["build", "-o", "-gcflags", "."]),
        ("", &["build", "-o", "app", "-gcflags=-m", "."]),
        ("-n", &["build", "-n=false", "-o", "active", "."]),
        ("", &["run", ".", "-n"]),
    ].into_iter().enumerate() {
        // Force a fresh compile of exactly one non-standard package in every case.
        let source = if args[0] == "run" {
            "package main\nimport \"os\"\nfunc main() { println(os.Args[1]) }\n".to_string()
        } else {
            format!("package main\nfunc main() {{ println({i}) }}\n")
        };
        fs::write(dir.join("main.go"), source).unwrap();
        let out = c.command(FORGE).current_dir(&dir).env("GOFLAGS", goflags).args(["go", "--forge-explain"]).args(args).output().unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success(), "{args:?}: {log}");
        assert_eq!(reported(&log, "forge go: codegen: ", "compiles"), 1, "{args:?}: {log}");
        if args[0] == "build" {
            let output = args[args.iter().position(|&a| a == "-o").unwrap() + 1];
            let exe = dir.join(output);
            assert!(exe.is_file(), "{args:?}: {log}");
            let run = Command::new(exe).output().unwrap();
            assert!(run.status.success());
            assert_eq!(text(&run.stderr), format!("{i}\n"));
        } else {
            assert!(log.lines().any(|line| line == "-n"), "{log}");
        }
    }
}

#[test]
fn official_go_runs_forges_verified_fast_paths() {
    // This test checks both the cold bootstrap receipt and warm reuse.
    let cold;
    let c = if std::env::var_os("CI_NATIVE_CACHE").is_some() {
        cold = Codegen::new(None);
        cold.as_ref()
    } else {
        codegen()
    };
    let Some(c) = c else { return };
    let build = |mode: &str, exe: &str, cmd: &str, extra: &[&str]| c.build(mode, exe, cmd, extra, &[]);
    // Go's compiler alone, then Forge's, built from this GOROOT on first use.
    let stock = build("cache", "diff.cache", "./cmd/diff", &[]);
    assert!(!stock.contains("codegen:"), "{stock}");
    let forge = &c.first;
    assert!(forge.contains("with Forge's code generation, built in "), "{forge}");
    // Every kernel is verified and emitted. Forge vectorizes sums, 32-bit dot
    // products and, on x86-64, the xor, or and and loops in a kernel of their
    // own. The 64-bit products (neither NEON nor SSE2 multiplies 64-bit lanes)
    // and the changed kernels it compiles as whole functions; x86-64 has
    // vectors in the one of a sum plus a constant.
    assert!(forge.contains(&emitted(&c.goarch, "v1", "diff", forge)), "{forge}");
    assert_eq!(count_before(forge, "stock fallbacks"), 0, "{forge}");
    // The same results, for every length, offset and kernel.
    let want = c.run("diff.cache", &[], &[]);
    assert!(want.lines().count() > 3000);
    // Dot and DotI32, which Forge's code runs unless its guards stop it, and
    // DotN, panic as Go's bounds checks do.
    let panics: Vec<&str> = want.lines().filter_map(|line| line.strip_prefix("recovered: runtime error: index out of range ")).collect();
    assert_eq!(panics, ["[50] with length 50", "[4095] with length 4095", "[50] with length 50"]);
    assert_same("diff", &c.run("diff.forge", &[], &[]), &want);
    // Forge's vector code is in the binary, in those only.
    let on_amd64 = ["XorU8", "OrU64", "AndU32", "SumPlusOne"];
    let (more, fewer) = if c.goarch == "amd64" { (&on_amd64[..], &[][..]) } else { (&[][..], &on_amd64[..]) };
    for func in ["SumU32", "SumU64", "SumI32", "SumU8", "SumWide", "Dot", "DotI32"].iter().chain(more) {
        assert!(has_vectors(&c.objdump("diff.forge", func)), "{func}: {}", c.objdump("diff.forge", func));
        assert!(!has_vectors(&c.objdump("diff.cache", func)), "{func}");
    }
    for func in ["DotU64", "DotN", "SumSide", "SumStore", "SumStride", "SumNext", "SumCall"].iter().chain(fewer) {
        assert!(!has_vectors(&c.objdump("diff.forge", func)), "{func}: {}", c.objdump("diff.forge", func));
    }
    // No loop keeps the processor for long: a whole function has Go's
    // prologue, which grows the stack, and asks the scheduler between two
    // parts of its loop; a kernel calls itself for each part of a long slice,
    // and asks there.
    let xor = if c.goarch == "amd64" { "k.XorU8(SB)" } else { "runtime.goschedguarded(SB)" };
    for (func, asks) in [("XorU8", xor), ("SumStore", "runtime.goschedguarded(SB)"), ("SumU32", "k.SumU32(SB)"), ("Dot", "k.Dot(SB)")] {
        let calls = |exe: &str| c.objdump(exe, func).lines().any(|line| line.contains("CALL ") && line.contains(asks));
        assert!(calls("diff.forge") && !calls("diff.cache"), "{func}: {}", c.objdump("diff.forge", func));
        assert!(c.objdump("diff.forge", func).contains("runtime.morestack"), "{func}");
    }
    // Each mode is served its own objects: warm, neither compiles, and
    // neither gets the other's code.
    let warm = build("cache", "diff.cache2", "./cmd/diff", &[]);
    assert_eq!(reported(&warm, "forge go: stock tools: ", "compile"), 0, "{warm}");
    assert!(!has_vectors(&c.objdump("diff.cache2", "SumU32")));
    let warm = build("forge", "diff.forge2", "./cmd/diff", &[]);
    assert!(warm.contains("mode forge: Go's compiler for go1.") && !warm.contains("built in"), "{warm}");
    assert_eq!(reported(&warm, "forge go: tools: ", "compile"), 0, "{warm}");
    assert!(has_vectors(&c.objdump("diff.forge2", "SumU32")));
    // So is each setting of Forge's code generation: `k` compiles again
    // without the vectorizer, and the build after takes the first one's.
    for (n, setting) in [("FORGE_VECTORIZE", "0"), ("FORGE_OPT_DISABLE", "loop_vectorize")].into_iter().enumerate() {
        let exe = format!("diff.setting{n}");
        let report = c.build("forge", &exe, "./cmd/diff", &[], &[setting]);
        assert!(reported(&report, "forge go: tools: ", "compile") > 0, "{setting:?}: {report}");
        assert!(!has_vectors(&c.objdump(&exe, "SumU32")), "{setting:?}: {report}");
    }
    let warm = build("forge", "diff.forge3", "./cmd/diff", &[]);
    assert_eq!(reported(&warm, "forge go: tools: ", "compile"), 0, "{warm}");
    assert!(has_vectors(&c.objdump("diff.forge3", "SumU32")));
    // The errors of a package are Go's compiler's, word for word.
    let broken = |mode: &str| {
        let out = c.command(FORGE).args(["go", mode, "build", "./broken"]).output().unwrap();
        (out.status.code(), text(&out.stdout), text(&out.stderr))
    };
    let errors = broken("--forge-mode=off");
    assert!(errors.0 == Some(1) && errors.2.contains("undefined: undefined"), "{errors:?}");
    assert_eq!(broken("--forge-mode=forge"), errors);
    // Unoptimized and instrumented builds are Go's alone.
    let debug = build("forge", "diff.debug", "./cmd/diff", &["-gcflags=all=-N -l"]);
    assert!(debug.contains("stock -N"), "{debug}");
    assert_eq!(count_before(&debug, "functions matched a shape"), 0, "{debug}");
    assert!(!has_vectors(&c.objdump("diff.debug", "SumU32")));
    assert_same("diff.debug", &c.run("diff.debug", &[], &[]), &want);
    if has_cc() {
        let out = c.command(FORGE).args(["go", "--forge-mode=forge", "--forge-explain", "build", "-race", "./k"]).env("CGO_ENABLED", "1").output().unwrap();
        assert!(out.status.success() && text(&out.stderr).contains("stock -race"), "{}", text(&out.stderr));
    }
}

fn has_cc() -> bool {
    Command::new("cc").arg("--version").output().is_ok_and(|out| out.status.success())
}

/// What the report says became of package `k` and of the program `cmd`. On
/// x86-64 a count of two conditions needs more registers than Go's calls have
/// left, and 64-bit compares came with SSE4.2 (v2): those loops are whole
/// functions (`general`) there. The xor, or and and loops are kernels there
/// and whole functions on arm64, and so are the 64-bit products with AVX2. Go
/// keeps the `min` and `max` of floats, which are not one instruction.
fn emitted(goarch: &str, level: &str, cmd: &str, report: &str) -> String {
    let kinds = match (goarch, level) {
        // Two functions of `main` in cmd/lanes are whole functions too.
        ("amd64", "v1") if cmd != "lanes" => "map 31, general 27, minmax 17, count 11, reduce 8, scalar 5, dot 2",
        // Go 1.24 fuses no float32, so it keeps three loops that would.
        (_, "v3") if report.contains("Go's compiler for go1.24") => "map 28, general 21, minmax 21, count 12, reduce 8, scalar 5, dot 4",
        ("arm64", _) => "map 32, general 26, minmax 21, count 13, reduce 5, scalar 5, dot 2",
        (_, "v1") => "map 31, general 29, minmax 17, count 11, reduce 8, scalar 5, dot 2",
        (_, "v2") => "map 31, general 25, minmax 21, count 12, reduce 8, scalar 5, dot 2",
        _ => "map 31, general 21, minmax 21, count 12, reduce 8, scalar 5, dot 4",
    };
    let sum: u32 = kinds.split([' ', ',']).filter_map(|n| n.parse::<u32>().ok()).sum();
    format!("{sum} verified and emitted ({kinds}), 0 skipped as cold")
}

/// Forge's code and Go's side by side, for every length to 4100, at every
/// offset, on slices that overlap, that end before a page without access, and
/// with the runtime at work: for this machine, and for amd64 where it runs
/// such programs.
#[test]
fn maps_counts_and_limits_are_gos_on_both_architectures() {
    let Some(c) = codegen() else { return };
    let mut targets = vec![("amd64", "v1"), ("amd64", "v2"), ("amd64", "v3")];
    if c.goarch == "arm64" {
        targets.insert(0, ("arm64", "v1"));
    }
    std::thread::scope(|scope| {
        for (goarch, level) in targets {
            scope.spawn(move || {
                let envs = [("GOARCH", goarch), ("GOAMD64", level), ("GOGC", "10"), ("ROSETTA_ADVERTISE_AVX", "1")];
                let exe = |mode: &str, cmd: &str| format!("{cmd}.{goarch}.{level}.{mode}");
                let mut report = String::new();
                for cmd in ["lanes", "guard", "stress"] {
                    c.build("cache", &exe("cache", cmd), &format!("./cmd/{cmd}"), &[], &envs[..2]);
                    let built = c.build("forge", &exe("forge", cmd), &format!("./cmd/{cmd}"), &[], &envs[..2]);
                    if cmd == "lanes" {
                        report = built;
                    }
                }
                // (The host's package may come out of the store, when another
                // test compiled it.)
                if count_before(&report, "functions matched a shape") > 40 {
                    assert!(report.contains(&emitted(goarch, level, "lanes", &report)), "{goarch} {level}: {report}");
                    assert_eq!(count_before(&report, "stock fallbacks"), 0, "{report}");
                    // Flip, CountFromLen and, where it is a kernel, Below; and
                    // MinFrom and MaxByteFromFirst.
                    let lengths = if goarch == "amd64" && level == "v1" { 2 } else { 3 };
                    for why in [format!("it computes with a length {lengths}"), "it starts with an element it does not reduce 2".into()] {
                        assert!(report.contains(&format!("long loops stay Go's: {why}")), "{goarch} {level}: {report}");
                    }
                }
                let lanes = exe("forge", "lanes");
                for func in ["CountU8", "CountRange", "MinI32", "MaxU8", "XorU64", "AddU32", "MulAdd", "SaxpyF64", "ClampF64"] {
                    let code = c.objdump(&lanes, func);
                    assert!(has_vectors(&code), "{goarch} {level} {func}: {code}");
                    assert!(!has_vectors(&c.objdump(&exe("cache", "lanes"), func)), "{goarch} {level} {func}");
                    // Kernels of one slice check no bounds, so but for Go's
                    // prologue, and the call of the kernel for each part of a
                    // long slice, nothing calls, or names g, R15 or the zero
                    // X15: if the disassembler knows AVX2.
                    let read = !has_avx2(&code) || code.contains(", Y");
                    if goarch == "amd64" && read && ["CountU8", "CountRange", "MinI32", "MaxU8", "XorU64", "ClampF64"].contains(&func) {
                        let itself = format!("k.{func}(SB)");
                        let gos = ["0x10(R14)", "PUSHQ BP", "POPQ BP", "runtime.morestack", itself.as_str()];
                        let reserved = ["CALL", "SYSCALL", "R14", "R15", "X15", "PUSH", "POP"];
                        let line = code.lines().skip(1).find(|line| reserved.iter().any(|name| line.contains(name)) && !gos.iter().any(|go| line.contains(go)));
                        assert_eq!(line, None, "{level} {func}: {code}");
                    }
                    assert_eq!(has_avx2(&code), goarch == "amd64" && level == "v3", "{level} {func}: {code}");
                }
                // Sums of floats keep Go's order; the rest has an order too,
                // or no vector instruction (only arm64 counts the bits of a
                // vector, and products of 64 bits pay off with AVX2).
                for func in ["SumF64", "Shifted", "SomeStores", "CountBits", "MulU64", "Reverse"] {
                    let code = c.objdump(&lanes, func);
                    let vectors = matches!((goarch, level, func), ("arm64", _, "CountBits") | ("amd64", "v3", "MulU64"));
                    assert_eq!(has_vectors(&code), vectors, "{goarch} {level} {func}: {code}");
                }
                // Rosetta, QEMU, or the processor itself: Go's program says
                // whether it can run here.
                let want = match c.try_run(&exe("cache", "lanes"), &[], &envs) {
                    Ok(want) => want,
                    Err(e) if goarch != c.goarch || level != "v1" => {
                        eprintln!("{goarch} {level}: built and disassembled, not run: {}", e.trim());
                        return;
                    }
                    Err(e) => panic!("{e}"),
                };
                assert!(want.lines().count() > 300_000, "{}", want.lines().count());
                assert_same(&format!("{goarch} {level}"), &c.run(&lanes, &[], &envs), &want);
                let guard = c.run(&exe("forge", "guard"), &[], &envs);
                assert!(guard.starts_with("guard pages untouched ") && guard == c.run(&exe("cache", "guard"), &[], &envs), "{goarch} {level}: {guard}");
                assert_eq!(c.run(&exe("forge", "stress"), &[], &envs), "stress ok true\n", "{goarch} {level}");
                // Forge's loops let others run by themselves, where Go's need
                // a signal. (On v3 the one of Mandel is Go's.)
                if level == "v1" {
                    let envs = [&envs[..], &[("GODEBUG", "asyncpreemptoff=1")]].concat();
                    assert_eq!(c.run(&exe("forge", "stress"), &[], &envs), "stress ok true\n", "{goarch} {level}");
                }
                // A stack that moved is gone, whatever still points to it.
                if goarch == c.goarch && level == "v1" {
                    let envs = [&envs[..], &[("GODEBUG", "efence=1")]].concat();
                    assert_eq!(c.run(&exe("forge", "stress"), &["stacks"], &envs), "stacks ok\n", "{goarch} {level}");
                }
            });
        }
    });
}

#[test]
fn checked_loads_keep_gos_panic_positions() {
    let Some(c) = codegen() else { return };
    c.build("cache", "checked.go-bin", "./cmd/checked", &[], &[]);
    let report = c.build("forge", "checked.forge", "./cmd/checked", &["--forge-go-only=Read*"], &[]);
    assert_eq!(count_before(&report, "verified and emitted"), 3, "{report}");
    assert_eq!(count_before(&report, "stock fallbacks"), 0, "{report}");
    let want = c.run("checked.go-bin", &[], &[]);
    assert!(want.contains("main.ReadSmall:") && want.contains("main.ReadFar:") && want.contains("main.ReadAfterStore:"), "{want}");
    assert_same("packed loads and nil panics", &c.run("checked.forge", &[], &[]), &want);
}

/// The caller writes these parameters and reads these results in its own
/// frame: a copy in a frame of Forge's would hold neither.
#[test]
fn parameters_and_results_stay_in_the_callers_frame() {
    let Some(c) = codegen() else { return };
    c.build("cache", "callerframe.go-bin", "./cmd/callerframe", &[], &[]);
    let report = c.build("forge", "callerframe.forge", "./cmd/callerframe", &["--forge-go-only=Frame*"], &[]);
    // The two with results in that frame are Go's.
    assert_eq!(count_before(&report, "verified and emitted"), 4, "{report}");
    assert!(report.contains("stack results 2") && report.contains(" 0 stock fallbacks"), "{report}");
    let want = c.run("callerframe.go-bin", &[], &[]);
    for env in [&[][..], &[("GOGC", "1"), ("GODEBUG", "clobberfree=1,gccheckmark=1")]] {
        assert_same("the caller's frame", &c.run("callerframe.forge", &[], env), &want);
    }
}

/// Functions compiled whole, on every input: for this machine, and for amd64
/// where it runs such programs. The rest of Go's is as fast as it was: what
/// Forge cannot compile stays Go's, and the report says why.
#[test]
fn whole_functions_are_gos_on_both_architectures() {
    let Some(c) = codegen() else { return };
    // The functions compiled, and why some are not.
    let mut targets = vec![
        ("amd64", "v1", 47, "a number made from a pointer is live where a loop yields 2"),
        ("amd64", "v2", 47, "13 numbers live where it leaves or goes on, for 11 registers 1"),
        ("amd64", "v3", 42, "a fused multiplication that depends on the compiler "),
    ];
    if c.goarch == "arm64" {
        targets.insert(0, ("arm64", "v1", 52, "a number made from a pointer is live where a loop yields 2"));
    }
    std::thread::scope(|scope| {
        for (goarch, level, count, why) in targets {
            scope.spawn(move || {
                let envs = [("GOARCH", goarch), ("GOAMD64", level), ("ROSETTA_ADVERTISE_AVX", "1")];
                let exe = |mode: &str| format!("whole.{goarch}.{level}.{mode}");
                c.build("cache", &exe("cache"), "./cmd/whole", &[], &envs[..2]);
                let report = c.build("forge", &exe("forge"), "./cmd/whole", &["--forge-go-only=w.*"], &envs[..2]);
                if count_before(&report, "functions matched a shape") > 40 {
                    assert!(report.contains(&format!("general {count}")) && report.contains(why), "{goarch} {level}: {report}");
                    assert_eq!(count_before(&report, "stock fallbacks"), 0, "{report}");
                }
                for func in ["CRC32", "Adler32", "FNV1a", "XXH64", "ChaChaBlock", "Histogram", "Twiddle", "KeccakF", "SHA256", "Machine", "Walk", "Sort", "Rows", "MixAt", "Mix", "Two"] {
                    let calls = |exe: &str| {
                        let out = c.command("go").args(["tool", "objdump", "-s", &format!("w\\.{func}$")]).arg(c.s.path(exe)).output().unwrap();
                        assert!(out.status.success(), "{}", text(&out.stderr));
                        let code = text(&out.stdout);
                        assert!(code.contains("w.go:"), "{func}: {code}");
                        (code.contains("runtime.goschedguarded(SB)"), code)
                    };
                    // Twiddle's loop, which a float or a branch does not end,
                    // asks the scheduler too; ChaCha's ten turns do not, and
                    // Mix and Two go over a slice by address: they are Go's.
                    let (asks, code) = calls(&exe("forge"));
                    assert_eq!(asks, !["ChaChaBlock", "Mix", "Two"].contains(&func), "{goarch} {level} {func}: {code}");
                    assert!(!calls(&exe("cache")).0, "{func}");
                }
                match c.try_run(&exe("cache"), &[], &envs) {
                    Ok(want) => {
                        assert!(want.lines().count() > 3000 && want.contains("panics: "), "{}", want.lines().count());
                        assert_same(&format!("{goarch} {level}"), &c.run(&exe("forge"), &[], &envs), &want);
                    }
                    Err(e) if goarch != c.goarch || level != "v1" => eprintln!("{goarch} {level}: built and disassembled, not run: {}", e.trim()),
                    Err(e) => panic!("{e}"),
                }
            });
        }
    });
}

/// Functions that call others, allocate, and write pointers: what they return
/// and who called whom is Go's, whatever the collector and the stack do at the
/// same time. For this machine, and for amd64 where it runs such programs.
#[test]
fn calls_and_write_barriers_are_gos_on_both_architectures() {
    let Some(c) = codegen() else { return };
    let mut targets = vec!["amd64"];
    if c.goarch == "arm64" {
        targets.insert(0, "arm64");
    }
    std::thread::scope(|scope| {
        for goarch in targets {
            scope.spawn(move || {
                let envs = [("GOARCH", goarch), ("ROSETTA_ADVERTISE_AVX", "1")];
                let exe = |mode: &str| format!("calls.{goarch}.{mode}");
                c.build("cache", &exe("cache"), "./cmd/calls", &[], &envs);
                c.build("forge", &exe("default"), "./cmd/calls", &[], &envs);
                let report = c.build("forge", &exe("forge"), "./cmd/calls", &["--forge-go-only=c.*"], &envs);
                // Compress clears a table of 16 KiB in one operation.
                for what in [" 51 verified and emitted (general 51)", "generic or dupok ", "16384 bytes at once 2"] {
                    assert!(report.contains(what), "{goarch}: no {what:?} in {report}");
                }
                assert_eq!(count_before(&report, "stock fallbacks"), 0, "{report}");
                // What each function calls is what it calls in Go's code, and
                // the scheduler where a loop asks whether another goroutine
                // waits.
                let calls = |mode: &str| {
                    let out = c.command("go").args(["tool", "objdump", "-s", "forgecodegen/c\\."]).arg(c.s.path(&exe(mode))).output().unwrap();
                    assert!(out.status.success(), "{}", text(&out.stderr));
                    let mut calls = std::collections::BTreeMap::<String, std::collections::BTreeSet<String>>::new();
                    let mut name = String::new();
                    for line in text(&out.stdout).lines() {
                        if let Some(func) = line.strip_prefix("TEXT ") {
                            name = func.split("(SB)").next().unwrap().rsplit('/').next().unwrap().into();
                            calls.entry(name.clone()).or_default();
                        } else if let Some((_, what)) = line.split_once("CALL ")
                            && !what.contains("runtime.morestack")
                            // Into the middle of runtime.duffcopy: Go's way to
                            // copy some bytes.
                            && !(what.contains("(PC)") || what.starts_with("0x") && !what.contains('('))
                        {
                            // (An indirect one is through some register.)
                            let what = if what.contains("(SB)") { what.trim() } else { "another" };
                            calls.get_mut(&name).unwrap().insert(what.into());
                        }
                    }
                    calls
                };
                let (gos, forges) = (calls("cache"), calls("forge"));
                assert!(gos.len() > 48 && gos.keys().eq(forges.keys()), "{goarch}: {gos:?}");
                let mut asks = 0;
                for (func, calls) in &forges {
                    let mut calls = calls.clone();
                    asks += usize::from(calls.remove("runtime.goschedguarded(SB)"));
                    // (A panic no input leads to is in Go's code alone.)
                    let more: Vec<_> = calls.difference(&gos[func]).collect();
                    let less: Vec<_> = gos[func].difference(&calls).filter(|call| !call.starts_with("runtime.panic")).collect();
                    assert!(more.is_empty() && less.is_empty(), "{goarch} {func}: more {more:?}, less {less:?}");
                }
                assert!(asks > 12, "{goarch}: {forges:?}");
                for func in ["c.Areas", "c.Totals"] {
                    assert!(forges[func].contains("runtime.goschedguarded(SB)"), "{goarch} {func}: {:?}", forges[func]);
                }
                for (func, call) in [("c.Turn", "runtime.gcWriteBarrier4(SB)"), ("c.Copy", "runtime.wbMove(SB)"), ("c.QuickSort", "example.com/forgecodegen/c.partition(SB)"), ("c.Apply", "another")] {
                    assert!(forges[func].contains(call), "{goarch} {func} without {call}: {:?}", forges[func]);
                }
                let want = match c.try_run(&exe("cache"), &[], &envs) {
                    Ok(want) => want,
                    Err(e) if goarch != c.goarch => {
                        eprintln!("{goarch}: built and disassembled, not run: {}", e.trim());
                        return;
                    }
                    Err(e) => panic!("{e}"),
                };
                assert!(want.contains(" panics: ") && want.contains("callers: "), "{want}");
                // The collector checks its marks against those of a world that
                // stands still, and writes over what it frees; or every object
                // and stack has pages of its own, gone with it.
                let marks = ("GODEBUG", "gccheckmark=1,clobberfree=1");
                let fences = ("GODEBUG", "efence=1");
                for mode in ["default", "forge"] {
                    let exe = exe(mode);
                    for debug in [marks, fences] {
                        let envs = [&envs[..], &[debug]].concat();
                        assert_same(&format!("{exe} {debug:?}"), &c.run(&exe, &[], &envs), &want);
                        assert_eq!(c.run(&exe, &["torture", "2s"], &envs), "torture ok true\n", "{exe} {debug:?}");
                        assert_eq!(c.run(&exe, &["stacks", "2s"], &envs), "stacks ok true\n", "{exe} {debug:?}");
                    }
                    // Loops whose counters wrap let others run by themselves.
                    let envs = [&envs[..], &[("GODEBUG", "asyncpreemptoff=1")]].concat();
                    if mode != "default" {
                        assert!(c.run(&exe, &["spin"], &envs).starts_with("spin ok 0 "), "{exe}");
                    }
                }
            });
        }
    });
}

/// Forge's compiler with a helper that dies, answers nonsense, or lies about
/// its code or guards still compiles: Go's code for every function from there
/// on, and a note that the helper failed.
#[test]
fn a_helper_that_lies_is_not_believed() {
    let Some(c) = codegen() else { return };
    let s = &c.s;
    let compiler = fs::read_dir(c.home.join("go-overlays")).unwrap().flatten().map(|e| e.path().join("compile")).find(|p| p.exists()).expect("the built compiler");
    common::write_executable(
        &s.path("bin/toolexec"),
        "#!/bin/sh\ntool=\"$1\"; shift\nprev=\nfor a in \"$@\"; do [ \"$a\" = -V=full ] && exec \"$tool\" \"$@\"; [ \"$prev\" = -p ] && pkg=\"$a\"; prev=\"$a\"; done\n\
         if [ \"${tool##*/}\" = compile ] && [ \"${pkg%/$PACKAGES}\" = example.com/forgecodegen ]; then\n\
           exec env __FORGE_GO_CODEGEN=\"$HELPER\" __FORGE_GO_FAILED=\"$FAILED\" __FORGE_GO_STATS=\"$STATS\" __FORGE_GO_ONLY='*' \"$COMPILER\" \"$@\"\nfi\nexec \"$tool\" \"$@\"\n",
    );
    common::write_executable(&s.path("bin/dead"), "#!/bin/sh\nexit 3\n");
    common::write_executable(&s.path("bin/echo"), "#!/bin/sh\nexec cat\n");
    let out = c.command("go").args(["build", "-buildvcs=false", "-o"]).arg(s.path("bin/liar")).arg("./cmd/liar").output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    c.build("cache", "diff.honest", "./cmd/diff", &[], &[]);
    c.build("cache", "lanes.honest", "./cmd/lanes", &[], &[]);
    c.build("cache", "whole.honest", "./cmd/whole", &[], &[]);
    c.build("cache", "calls.honest", "./cmd/calls", &[], &[]);
    let some = |exe: &str| c.run(exe, &["SaxpyF32", "Flip", "Below", "CountFromLen", "MinFrom", "MaxByteFromFirst"], &[]);
    let want = (c.run("diff.honest", &[], &[]), some("lanes.honest"), c.run("whole.honest", &[], &[]), c.run("calls.honest", &[], &[]));
    let (want, compiler) = (&want, &compiler);
    let cases = [
        ("dead", "", ""),
        ("echo", "go check: malformed answer", ""),
        ("liar-lengths", "go check: dot without a guard on a length", "dot"),
        ("liar-overlap", "go check: a map without a guard on an overlap", "map\t-\texample.com/forgecodegen/k.AddU32\n"),
        ("liar-bound", "go check: ", "count"),
        ("liar-stores", "go check: a store in a minmax", "map"),
        ("liar-fused", "", "map\t-\texample.com/forgecodegen/k.AddU32\n"),
        ("liar-frame", "go check: ", "general\t-\texample.com/forgecodegen/w.KeccakF\n"),
        ("liar-input", "go check: an input of operation InitMem", "general"),
        ("liar-result", "go check: a result in another register", "general\t-\texample.com/forgecodegen/w.Stats\n"),
        ("liar-exit", "go check: ", "general\t-\texample.com/forgecodegen/w.KeccakF\n"),
        ("liar-pointer", "go check: a number made from a pointer is live where a loop yields", "general\t-\texample.com/forgecodegen/w.Mix\n"),
        ("liar-parts", "", "-"),
        ("liar-lost", "", "general\t-\texample.com/forgecodegen/w.Search\n"),
        ("liar-slot", "go check: a pointer slot without a pointer", "general\t-\texample.com/forgecodegen/c.QuickSort\n"),
        ("liar-ghost", "go check: a stack map with a pointer slot that has none", "general\t-\texample.com/forgecodegen/c.QuickSort\n"),
        ("liar-callee", "go check: code without a call of ", "general\t-\texample.com/forgecodegen/c.MergeSort\n"),
        ("liar-nowhere", "go check: a call of something else", "general\t-\texample.com/forgecodegen/c.MergeSort\n"),
        ("liar-barrier", "go check: code without a call of ", "general\t-\texample.com/forgecodegen/c.Turn\n"),
        ("liar-unsaid", "go check: a ", "general\t-\texample.com/forgecodegen/c.Turn\n"),
        ("liar-symbol", "go check: another address", "general\t-\texample.com/forgecodegen/c.Turn\n"),
    ];
    std::thread::scope(|scope| {
        for (n, (helper, why, kind)) in cases.into_iter().enumerate() {
            let some = &some;
            scope.spawn(move || {
                let s = &c.s;
                if helper.starts_with("liar-") {
                    std::os::unix::fs::symlink(s.path("bin/liar"), s.path(&format!("bin/{helper}"))).unwrap();
                }
                let stats = s.path(&format!("stats-{helper}"));
                let failed = s.path(&format!("failed-{helper}"));
                // Those about calls are about the functions of package c.
                let calls = kind.contains("/c.");
                fs::create_dir_all(&stats).unwrap();
                fs::create_dir_all(s.path(helper)).unwrap();
                let mut cmd = c.command("go");
                cmd.args(["build", "-trimpath", "-buildvcs=false"])
                    .arg(format!("-gcflags=example.com/forgecodegen/...=-c={}", n + 1))
                    .arg(format!("-toolexec={}", s.path("bin/toolexec").display()))
                    .arg("-o")
                    .arg(s.path(helper))
                    .args(if calls { &["./cmd/calls"][..] } else { &["./cmd/diff", "./cmd/lanes", "./cmd/whole"] })
                    .env("PACKAGES", if calls { "c" } else { "[kw]" })
                    .env("HELPER", s.path(&format!("bin/{helper}")))
                    .env("FAILED", &failed)
                    .env("STATS", &stats)
                    .env("COMPILER", compiler)
                    .env("REAL", FORGE);
                let out = cmd.output().unwrap();
                assert!(out.status.success(), "{helper}: {}", text(&out.stderr));
                if calls {
                    assert_same(helper, &c.run(&format!("{helper}/calls"), &[], &[]), &want.3);
                } else {
                    assert_same(helper, &c.run(&format!("{helper}/diff"), &[], &[]), &want.0);
                    assert_same(helper, &some(&format!("{helper}/lanes")), &want.1);
                    assert_same(helper, &c.run(&format!("{helper}/whole"), &[], &[]), &want.2);
                }
                let log: String = fs::read_dir(&stats).unwrap().flatten().map(|e| fs::read_to_string(e.path()).unwrap()).collect();
                assert!(!log.contains(&format!("emitted\t{kind}")), "{helper}: {log}");
                // Not a failure: what Go's compiler finds in its own form of
                // the function keeps that one, or its long loops, Go's, and no
                // other.
                let length = "long loops stay Go's: it computes with a length";
                let first = "long loops stay Go's: it starts with an element it does not reduce";
                let fused = "1 fused multiplications for Go's 0";
                let noted: &[(&str, &str, &str)] = match helper {
                    "liar-fused" => &[("rejected\tmap", fused, "k.AddU32"), ("rejected\tgeneral", fused, "w.GCD")],
                    "liar-parts" => &[
                        ("note\tmap", length, "k.Flip"),
                        ("note\tcount", length, "k.CountFromLen"),
                        ("note\tminmax", first, "k.MinFrom"),
                        ("note\tminmax", first, "k.MaxByteFromFirst"),
                    ],
                    "liar-lost" => &[("rejected\tgeneral", "an exit without ", "w.Search")],
                    _ => &[],
                };
                if !noted.is_empty() {
                    assert!(!failed.exists() && log.contains("emitted\tcount"), "{helper}: {log}");
                    for (what, why, func) in noted {
                        let found = log.lines().any(|l| l.starts_with(&format!("{what}\t{why}")) && l.ends_with(&format!("/{func}")));
                        assert!(found, "{helper}: {what} {func}: {log}");
                    }
                    return;
                }
                let failed = fs::read_to_string(&failed).unwrap();
                assert!(!failed.trim().is_empty() && failed.starts_with(why), "{helper}: {failed}");
                assert!(log.lines().any(|l| l.starts_with(&format!("fallback\t-\thelper: {why}"))), "{log}");
                if kind.starts_with("general") {
                    return; // It stopped helping there, wherever that was.
                }
                let (exe, func) = match helper {
                    "liar-lengths" => ("diff", "Dot"),
                    "liar-overlap" => ("lanes", "AddU32"),
                    _ => ("lanes", "XorU32"),
                };
                assert!(!has_vectors(&c.objdump(&format!("{helper}/{exe}"), func)), "{helper}");
            });
        }
    });
}

/// Go's compiler reads each instruction of Forge's code again, on its own: its
/// checks, out of the overlay, on the instructions of `go_codegen/bytesok.go`.
/// It needs no compiler of Forge's.
#[test]
fn gos_checks_of_instructions_refuse_what_go_must_not_run() {
    let s = Scratch::new("bytesok");
    if !official_go(&s) {
        return;
    }
    let checks = include_str!("../src/forge_go/overlay/ssa_check.go").replace("\r\n", "\n");
    fs::create_dir_all(s.path("m")).unwrap();
    fs::write(s.path("m/go.mod"), "module example.com/bytesok\n\ngo 1.24\n").unwrap();
    fs::write(s.path("m/main.go"), include_str!("go_codegen/bytesok.go")).unwrap();
    fs::write(s.path("m/check.go"), checks.replace("\npackage ssa\n", "\npackage main\n")).unwrap();
    let out = s
        .command("go")
        .args(["run", "."])
        .current_dir(s.path("m"))
        .env("GOCACHE", s.path("gocache"))
        .env("GOPATH", s.path("gopath"))
        .env("GOTOOLCHAIN", "local")
        .env("GOPROXY", "off")
        .env("GOFLAGS", "")
        .env("CGO_ENABLED", "0")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}{}", text(&out.stdout), text(&out.stderr));
    assert!(text(&out.stdout).ends_with(" instructions\n"), "{}", text(&out.stdout));
}

/// With a profile, only the functions it finds hot get Forge's code; with
/// `--forge-go-only`, only the ones it names.
#[test]
fn a_profile_or_a_pattern_chooses_the_functions() {
    let Some(c) = codegen() else { return };
    c.build("cache", "hot.cache", "./cmd/hot", &[], &[]);
    let profile = c.s.path("cpu.pprof").display().to_string();
    let want = c.run("hot.cache", &[&profile], &[]);
    let all = c.build("forge", "hot.all", "./cmd/hot", &[], &[("FORGE_GO_PROFILE", "off")]);
    assert!(all.contains(", 0 skipped as cold, "), "{all}");
    let every = count_before(&all, "functions matched a shape");
    assert!(all.contains(&emitted(&c.goarch, "v1", "hot", &all)), "{all}");
    // On amd64 Go keeps ClampBuiltin because of the max in min(max(v, lo), hi).
    let (kept, rejected) = if c.goarch == "amd64" {
        (1, ", 1 rejected (map: loop body is not a supported map (operation Max64F) 1)")
    } else {
        (0, ", 0 rejected")
    };
    assert!(all.contains(rejected), "{all}");
    // An option, and FORGE_GO_PROFILE.
    let pgo = format!("-pgo={profile}");
    let cases = [
        ("profile", "", profile.as_str()),
        ("pgo", &pgo, ""),
        ("only", "--forge-go-only=Dot*,k.SumU8", ""),
        // The pattern has the last word.
        ("both", "--forge-go-only=SumU32", &profile),
        ("missing", "", "nowhere.pprof"),
    ];
    let build = |(name, option, profile): (&str, &str, &str)| {
        let exe = format!("hot.{name}");
        let options: Vec<&str> = Some(option).filter(|o| !o.is_empty()).into_iter().collect();
        let report = c.build("forge", &exe, "./cmd/hot", &options, &[("FORGE_GO_PROFILE", profile)]);
        assert_eq!(c.run(&exe, &[], &[]), want, "{name}");
        (report, ["SumU32", "Dot"].map(|func| has_vectors(&c.objdump(&exe, func))))
    };
    let builds = std::thread::scope(|scope| cases.map(|case| scope.spawn(move || build(case))).map(|build| build.join().unwrap()));
    let [hot, pgo, only, both, missing] = &builds;
    // SumU32 took the program's time. Dot ran once.
    // (A pattern chooses among those with too little work, too.)
    let little = all.split_once("too little work ").and_then(|(_, n)| n.split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok()).unwrap();
    for ((report, vectors), every) in [(hot, every), (pgo, every), (both, every + little)] {
        assert!(report.contains(" 1 verified and emitted (reduce 1), "), "{report}");
        assert_eq!(count_before(report, "functions matched a shape"), every, "{report}");
        assert_eq!(count_before(report, "skipped as cold"), every - 1 - kept, "{report}");
        assert!(report.contains(rejected), "{report}");
        assert_eq!(vectors, &[true, false], "{report}");
    }
    assert!(hot.0.contains(" hot functions of ") && hot.0.contains("(cold in the profile "), "{}", hot.0);
    assert!(pgo.0.contains("(cold in the profile "), "{}", pgo.0);
    assert!(only.0.contains("codegen: for the functions of --forge-go-only=Dot*,k.SumU8 only"), "{}", only.0);
    assert!(only.0.contains(" 6 verified and emitted (general 3, dot 2, reduce 1), "), "{}", only.0);
    assert_eq!(only.1, [false, true], "{}", only.0);
    // A profile nobody can read leaves nothing out, and is said.
    assert!(missing.0.contains("FORGE_GO_PROFILE=nowhere.pprof: ") && missing.0.contains(": no function is left out for it"), "{}", missing.0);
    assert_eq!(missing.1, [true, true], "{}", missing.0);
}

/// The library, and the C it calls in a crate of its own.
const NATIVE_MANIFEST: &str = "[package]\nname = \"native\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
    [lib]\npath = \"native.rs\"\ncrate-type = [\"staticlib\"]\n\
    [dependencies]\nkernels-sys = { path = \"kernels-sys\" }\n\
    [workspace]\n[profile.release]\npanic = \"abort\"\nlto = \"fat\"\n";
const KERNELS_MANIFEST: &str = "[package]\nname = \"kernels-sys\"\nversion = \"0.1.0\"\nedition = \"2024\"\nlinks = \"kernels\"\nbuild = \"build.rs\"\n[lib]\npath = \"lib.rs\"\n";
const KERNELS_LIB: &str = "unsafe extern \"C\" {\n    pub fn kernel_mix(h: u64, v: u64) -> u64;\n    pub fn kernel_axpy(a: f64, x: f64, y: f64) -> f64;\n}\n";

const KERNELS_BUILD: &str = r#"
use std::{env, fs, path::PathBuf, process::Command};
fn run(cmd: &mut Command) { assert!(cmd.status().unwrap().success()); }
fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let (object, lib) = (out.join("native.o"), out.join("libkernels.a"));
    run(Command::new("cc").args(["-O2", "-fPIC", "-fno-exceptions", "-ffp-contract=off", "-c", "native.c", "-o"]).arg(&object));
    assert!(fs::read(&object).unwrap().windows(8).any(|w| w == b"\xffFCCIR1\n"), "Forge did not compile native.c");
    run(Command::new("ar").arg("crs").arg(&lib).arg(&object));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=kernels");
}
"#;

/// The plugin and the Clang tests/c_lto.rs looks for too.
fn plugin_and_clang() -> Option<(PathBuf, PathBuf)> {
    let name = if cfg!(target_os = "macos") { "librustc_codegen_forge.dylib" } else { "librustc_codegen_forge.so" };
    let built = || std::env::current_exe().ok()?.ancestors().skip(1).map(|dir| dir.join(name)).find(|p| p.is_file());
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(built).filter(|p| p.is_file());
    let mut names = vec!["/usr/bin/cc".to_string(), "/usr/bin/clang".into()];
    names.extend((15..40).rev().map(|v| format!("/usr/bin/clang-{v}")));
    let clang = names.into_iter().map(PathBuf::from).find(|file| {
        let version = Command::new(file).arg("-v").output().map(|o| text(&o.stderr)).unwrap_or_default();
        version.split_once("clang version ").and_then(|t| t.1.split('.').next()?.parse::<u32>().ok()).is_some_and(|major| major >= 15)
    });
    if plugin.is_none() || clang.is_none() {
        eprintln!("no Forge plugin, or no Clang 15 or newer: skipped");
    }
    plugin.zip(clang)
}

/// A library of Rust around C, all of it compiled by Forge in one
/// whole-program step, behind cgo, in a program whose own loops Forge
/// compiles too: static and shared, under goroutines, callbacks into Go,
/// collections, and stacks that grow.
#[test]
fn go_calls_a_library_of_rust_and_c_through_cgo() {
    let Some((plugin, clang)) = plugin_and_clang() else { return };
    let Some(c) = codegen() else { return };
    let s = &c.s;
    let dir = s.path("native");
    for d in ["tools", "forge-cc", "cargo_home", "kernels-sys"] {
        fs::create_dir_all(dir.join(d)).unwrap();
    }
    for (name, content) in [
        ("Cargo.toml", NATIVE_MANIFEST),
        ("native.rs", include_str!("go_codegen/native.rs")),
        ("kernels-sys/Cargo.toml", KERNELS_MANIFEST),
        ("kernels-sys/build.rs", KERNELS_BUILD),
        ("kernels-sys/lib.rs", KERNELS_LIB),
        ("kernels-sys/native.c", include_str!("go_codegen/native.c")),
    ] {
        fs::write(dir.join(name), content).unwrap();
    }
    std::os::unix::fs::symlink(&clang, dir.join("tools/cc")).unwrap();
    common::write_executable(
        &dir.join("forge-cc/cc"),
        &format!("#!/bin/sh\nPATH=\"{}:/usr/bin:/bin\" exec \"{FORGE}\" cc --forge -- \"$@\"\n", dir.join("tools").display()),
    );
    // Seals and stamps need files older than the build.
    std::thread::sleep(Duration::from_millis(60));
    let cargo = Path::new(env!("CARGO"));
    let rustc = Some(cargo.with_file_name("rustc")).filter(|p| p.is_file()).unwrap_or("rustc".into());
    let library = |kind: &str| {
        let mut build = s.command(cargo);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy().into_owned();
            if ["CARGO", "RUSTC", "RUSTFLAGS", "CC", "CXX", "HOST_C", "TARGET_C", "CFLAGS"].iter().any(|p| text.starts_with(p)) {
                build.env_remove(name);
            }
        }
        if let Some(value) = std::env::var_os("RUSTUP_HOME") {
            build.env("RUSTUP_HOME", value);
        }
        let out = build
            .args(["rustc", "--release", "--offline", "--lib", "--crate-type", kind])
            .current_dir(&dir)
            .env("PATH", format!("{}:/usr/bin:/bin", dir.join("forge-cc").display()))
            .env("FORGE_BACKEND", &plugin)
            .env("RUSTC", &rustc)
            .env("CARGO_HOME", dir.join("cargo_home"))
            .env("CARGO_TARGET_DIR", dir.join(kind))
            .env("RUSTFLAGS", format!("-Clinker=/usr/bin/cc -Zcodegen-backend={}", plugin.display()))
            .env("FORGE_TIME", "1")
            .output()
            .unwrap();
        let said = text(&out.stderr);
        assert!(out.status.success(), "{said}");
        said
    };
    let program = |kind: &str, name: &str| {
        // A shared library takes the C into the whole program; a static one
        // leaves it in its archive, as Forge's C compiler made it.
        let said = library(kind);
        let whole = said.lines().find(|l| l.contains(": whole program of ")).unwrap_or_else(|| panic!("no whole-program step:\n{said}"));
        assert_eq!(whole.contains(", C: 2 fns from 1 crates, 0 Rust->C calls kept indirect"), kind == "cdylib", "{whole}");
        // Alone in a directory, so that the linker has no choice.
        let to = dir.join(format!("{kind}-alone"));
        fs::create_dir_all(&to).unwrap();
        fs::copy(dir.join(kind).join("release").join(name), to.join(name)).unwrap();
        let system = if cfg!(target_os = "macos") { "" } else { " -lpthread -ldl -lm" };
        let flags = format!("-L{0} -lnative{system} -Wl,-rpath,{0}", to.display());
        let envs = [("CGO_ENABLED", "1"), ("CGO_LDFLAGS", flags.as_str()), ("CC", "/usr/bin/cc")];
        let mut outputs = Vec::new();
        for mode in ["cache", "forge"] {
            let exe = format!("native.{kind}.{mode}");
            let report = c.build(mode, &exe, "./cmd/native", &[], &envs);
            assert!(mode == "cache" || count_before(&report, "stock fallbacks") == 0, "{report}");
            let path = ("DYLD_LIBRARY_PATH", to.to_str().unwrap());
            outputs.push(c.run(&exe, &[], &[("GOGC", "10"), ("GODEBUG", "cgocheck=1"), path]));
            assert_eq!(has_vectors(&c.objdump(&exe, "XorU64")), mode == "forge", "{kind}");
        }
        assert!(outputs[0].starts_with("recovered: runtime error: index out of range [40] with length 40\nnative ok ["), "{}", outputs[0]);
        assert_eq!(outputs[0], outputs[1], "{kind}");
    };
    let shared = if cfg!(target_os = "macos") { "libnative.dylib" } else { "libnative.so" };
    std::thread::scope(|scope| {
        scope.spawn(|| program("staticlib", "libnative.a"));
        scope.spawn(|| program("cdylib", shared));
    });
}
