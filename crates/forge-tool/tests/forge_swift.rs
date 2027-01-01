//! `forge swiftc`: swiftc, with Forge's build store and code generation for
//! its objects.
//!
//! The first tests stand scripts in for `swiftc` and its frontend: what
//! reaches them, how their end reaches the caller, and what the store keeps.
//! The others run the real swiftc 6 on macOS when one is installed
//! (`FORGE_SWIFT_BIN`, or `swiftc` on PATH), in temporary directories only,
//! and compare each program with the one swiftc makes alone.
#![cfg(unix)]

mod common;

use std::ffi::OsStr;
use std::fs;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Scratch {
    fn new(name: &str) -> Scratch {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("forge-swift-{}-{id}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for sub in ["home", "work", "tmp"] {
            fs::create_dir_all(dir.join(sub)).unwrap();
        }
        Scratch(dir.canonicalize().unwrap())
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    fn write(&self, rel: &str, text: &str) {
        fs::write(self.path("work").join(rel), text).unwrap();
    }

    /// `program` in `work`, without the test's Forge and Swift settings, with
    /// Forge's directories, `HOME` and `TMPDIR` in the scratch directory.
    fn command(&self, program: impl AsRef<OsStr>) -> Command {
        let mut cmd = Command::new(program);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if ["FORGE_", "__FORGE_", "SWIFT"].iter().any(|p| text.starts_with(p)) || ["CPATH", "C_INCLUDE_PATH", "SDKROOT",
                "TOOLCHAINS", "ADDITIONAL_SWIFT_DRIVER_FLAGS", "RC_DEBUG_OPTIONS", "RC_DEBUG_PREFIX_MAP", "RC_XBS", "RC_BASE_PROJECT_NAME"].contains(&&*text) {
                cmd.env_remove(&name);
            }
        }
        // Share SDK modules only. Driver inputs, outputs and the Forge
        // cache still belong to this scratch directory.
        #[cfg(target_os = "macos")]
        if let Some(root) = std::env::var_os("CI_NATIVE_CACHE") {
            cmd.env("CLANG_MODULE_CACHE_PATH", PathBuf::from(root).join("clang-modules"));
        }
        cmd.current_dir(self.path("work"))
            .env("FORGE_HOME", self.path("forge-home"))
            .env("FORGE_STORE", self.path("store"))
            .env("HOME", self.path("home"))
            .env("TMPDIR", self.path("tmp"))
            .env("LOG", self.path("log"));
        cmd
    }

    fn forge(&self, args: &[&str], envs: &[(&str, &str)]) -> Output {
        let _ = fs::remove_file(self.path("log"));
        self.command(FORGE).arg("swiftc").args(args).envs(envs.iter().copied()).output().unwrap()
    }

    /// `forge swiftc --forge-explain` of a command that must succeed, and what
    /// it said.
    fn explain(&self, args: &[&str]) -> String {
        let mut all = vec!["--forge-explain"];
        all.extend(args);
        let out = self.forge(&all, &[]);
        assert!(out.status.success(), "{args:?}: {:?}\n{}", out.status, text(&out.stderr));
        text(&out.stderr)
    }

    /// What a program of `work` prints, and how it ends.
    fn run(&self, program: &str) -> (String, Option<i32>, Option<i32>) {
        let out = self.command(self.path("work").join(program)).output().unwrap();
        (text(&out.stdout), out.status.code(), out.status.signal())
    }

    /// The runs of the stand-ins: the arguments of each.
    fn runs(&self) -> Vec<Vec<String>> {
        let log = fs::read_to_string(self.path("log")).unwrap_or_default();
        let mut runs: Vec<Vec<String>> = Vec::new();
        for line in log.lines() {
            match line.strip_prefix("arg:") {
                Some(arg) => runs.last_mut().unwrap().push(arg.to_string()),
                None => runs.push(Vec::new()),
            }
        }
        runs
    }

    /// What Forge left in the temporary directory.
    fn left(&self) -> Vec<String> {
        let names = fs::read_dir(self.path("tmp")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned());
        names.filter(|n| n.starts_with("forge-")).collect()
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

// --------------------------------------------------------- stand-ins

/// A stand-in for `swiftc`: notes its arguments in `LOG`, then exits with
/// `FAKE_EXIT`, or dies of SIGTERM.
const FAKE: &str = r#"#!/bin/sh
{
  printf 'run\n'
  for a in "$@"; do printf 'arg:%s\n' "$a"; done
} >> "$LOG"
case "$FAKE_EXIT" in
  term) kill -TERM $$; sleep 5 ;;
  *) exit "${FAKE_EXIT:-0}" ;;
esac
"#;

/// A stand-in for `swiftc` with a plan: for `-###` it prints a command of the
/// frontend next to it for each source.
const PLANNING: &str = r#"#!/bin/sh
root=$(cd "$(dirname "$0")/../.." && pwd)
case "$1" in
  --version) echo "Swift version 6.4 (fake)"; exit 0 ;;
  '-###')
    for a in "$@"; do
      case "$a" in *.swift) echo "$root/usr/bin/swift-frontend -frontend -c -primary-file $a -target arm64-apple-macosx14.0 -sdk $root/sdk -O -module-name m -o ${a%.swift}.o" ;; esac
    done
    exit 0 ;;
esac
{
  printf 'run\n'
  for a in "$@"; do printf 'arg:%s\n' "$a"; done
} >> "$LOG"
"#;

/// Its frontend: copies `FAKE_OBJECT` to where `-o` says, writes the
/// dependency file, and first runs `FAKE_DO`.
const FRONTEND: &str = r#"#!/bin/sh
printf 'run\narg:%s\n' "$2" >> "$LOG"
source=$4
while [ $# -gt 0 ]; do
  case "$1" in -o) out=$2 ;; -emit-dependencies-path) deps=$2 ;; esac
  shift
done
eval "$FAKE_DO"
[ -n "$FAKE_OBJECT" ] && cp "$FAKE_OBJECT" "$out"
printf '%s : %s%s\n' "$out" "$source" "$FAKE_DEPS" > "$deps"
echo "warning: of the frontend" >&2
"#;

fn with_fake(name: &str) -> (Scratch, String) {
    let s = Scratch::new(name);
    let swiftc = s.path("bin/swiftc");
    common::write_executable(&swiftc, FAKE);
    (s, swiftc.to_string_lossy().into_owned())
}

/// The stand-ins with a plan, a source `k.swift`, and an object for it.
/// `None` without a C compiler, which makes the object.
fn with_plan(name: &str) -> Option<(Scratch, String, String)> {
    let s = Scratch::new(name);
    let swiftc = s.path("tc/usr/bin/swiftc");
    common::write_executable(&swiftc, PLANNING);
    common::write_executable(&s.path("tc/usr/bin/swift-frontend"), FRONTEND);
    fs::create_dir_all(s.path("tc/sdk")).unwrap();
    fs::write(s.path("tc/sdk/SDKSettings.json"), "{}").unwrap();
    s.write("k.swift", "public let k = 1\n");
    fs::write(s.path("f.c"), "int f(void) { return 1; }\n").unwrap();
    let object = s.path("f.o");
    let made = Command::new("cc").arg("-c").arg(s.path("f.c")).arg("-o").arg(&object).status();
    if !made.is_ok_and(|status| status.success()) {
        eprintln!("no C compiler: skipped");
        return None;
    }
    Some((s, swiftc.to_string_lossy().into_owned(), object.to_string_lossy().into_owned()))
}

#[test]
fn other_commands_their_exit_codes_and_signals_pass_through() {
    let (s, swiftc) = with_fake("pass");
    let bin = ("FORGE_SWIFT_BIN", swiftc.as_str());
    for args in [
        &["--version"][..],
        &["-version"],
        &["-print-target-info"],
        &["--help"],
        &["-O", "-emit-module", "k.swift"],
        &["-O", "-emit-module-interface", "k.swift"],
        &["-O", "-emit-ir", "k.swift"],
        &["-O", "-emit-bc", "k.swift"],
        &["-O", "-emit-assembly", "k.swift"],
        &["-parse", "k.swift"],
        &["-typecheck", "-O", "k.swift"],
        &["k.swift"],
        &["-Onone", "-c", "k.swift"],
        &["-O0", "-c", "k.swift"],
        &["-O", "-c", "k.swift", "--unheard-of"],
        &["-O", "-c", "k.swift", "-o", "-"],
        &["-O", "-"],
        &["-O", "@args"],
        &[],
    ] {
        for mode in ["cache", "forge"] {
            let out = s.forge(args, &[bin, ("FORGE_SWIFT", mode), ("FAKE_EXIT", "3")]);
            assert_eq!(out.status.code(), Some(3), "{args:?} {}", text(&out.stderr));
            assert!(out.stderr.is_empty(), "{args:?} {}", text(&out.stderr));
            // What may compile an object has its toolchain looked for first.
            let no_object = ["-emit-module", "-emit-ir", "-emit-bc", "-emit-assembly", "-typecheck", "-Onone"].iter().any(|a| args.contains(a));
            let mut runs = s.runs();
            if runs.len() == 2 && args.contains(&"-O") && !no_object {
                assert_eq!(runs.remove(0), ["-print-target-info"]);
            }
            assert_eq!(runs, [args], "{mode}");
        }
    }
    let out = s.forge(&["--forge-frontend", &swiftc, "--version"], &[("FAKE_EXIT", "term")]);
    assert_eq!(out.status.signal(), Some(libc::SIGTERM));
    assert_eq!(s.runs(), [["--version"]]);
    // swiftc's plan fails: swiftc runs alone, and says why itself.
    let out = s.forge(&["-O", "-c", "k.swift"], &[bin, ("FAKE_EXIT", "4")]);
    assert_eq!(out.status.code(), Some(4));
    assert_eq!(s.runs().last().unwrap(), &["-O", "-c", "k.swift"]);
}

#[test]
fn off_leaves_swiftc_and_the_store_untouched() {
    let (s, swiftc) = with_fake("off");
    let args = ["-O", "-c", "k.swift", "-o", "x.o"];
    for (flags, envs) in [
        (&["--forge-mode=off"][..], &[][..]),
        (&[], &[("FORGE_SWIFT", "off")]),
        (&[], &[("FORGE_SWIFT_MODE", "off")]),
        (&[], &[("FORGE_SWIFT", "off"), ("FORGE_SWIFT_MODE", "cache")]),
        (&["--forge-mode=off"], &[("FORGE_SWIFT", "forge")]),
    ] {
        let mut all = vec!["--forge-explain", "--forge-frontend", swiftc.as_str()];
        all.extend(flags);
        all.extend(args);
        let out = s.forge(&all, envs);
        assert!(out.status.success(), "{}", text(&out.stderr));
        assert!(text(&out.stderr).contains("mode off"), "{}", text(&out.stderr));
        assert_eq!(s.runs(), [args]);
    }
    assert!(!s.path("store").exists() && !s.path("forge-home").exists());
}

#[test]
fn usage_errors_and_a_missing_swiftc() {
    let s = Scratch::new("usage");
    let out = s.forge(&["--forge-help"], &[]);
    assert!(out.status.success() && text(&out.stdout).contains("usage: forge swiftc"));
    let out = s.forge(&["--forge-mode=fast", "--version"], &[]);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).contains("--forge-mode=fast"));
    let missing = s.path("no/swiftc");
    for args in [&["--version"][..], &["-O", "-c", "k.swift"]] {
        let mut all = vec!["--forge-frontend", missing.to_str().unwrap()];
        all.extend(args);
        let out = s.forge(&all, &[]);
        assert_eq!(out.status.code(), Some(127), "{}", text(&out.stderr));
    }
}

#[test]
fn a_concurrent_edit_invalidates_every_object_in_the_frontend_batch() {
    let Some((s, swiftc, object)) = with_plan("batch-edit") else { return };
    let driver = r#"#!/bin/sh
root=$(cd "$(dirname "$0")/../.." && pwd)
case "$1" in
  --version) echo 'Swift version 6.4 (test)' ;;
  '-###')
    common="-target arm64-apple-macosx14.0 -sdk $root/sdk -O -module-name m"
    echo "$root/usr/bin/swift-frontend -frontend -c -primary-file k.swift b.swift $common -o k.o"
    echo "$root/usr/bin/swift-frontend -frontend -c k.swift -primary-file b.swift $common -o b.o" ;;
  *) exit 5 ;;
esac
"#;
    common::write_executable(Path::new(&swiftc), driver);
    let frontend = FRONTEND.replace("source=$4", "source='k.swift b.swift'");
    common::write_executable(&s.path("tc/usr/bin/swift-frontend"), &frontend);
    let run = |before: &str| {
        let args = ["--forge-mode=cache", "--forge-explain", "--forge-frontend", &swiftc, "-O", "-j2", "-c", "k.swift", "b.swift"];
        let out = s.forge(&args, &[("FAKE_OBJECT", &object), ("FAKE_DO", before)]);
        let said = text(&out.stderr);
        assert!(out.status.success(), "{said}");
        said
    };
    s.write("b.swift", "public let b = 42\n");
    let said = run(r#"case "$out" in */1.fresh.o) echo '// changed' >> b.swift ;; esac"#);
    assert_eq!(said.matches("not stored: a file changed while it compiled").count(), 2, "{said}");
    s.write("b.swift", "public let b = 42\n");
    let said = run("");
    assert_eq!(said.matches("ms, stored").count(), 2, "{said}");
    let said = run("");
    assert_eq!(said.matches("from the store").count(), 2, "{said}");
}

#[test]
fn the_store_keeps_only_what_the_frontend_wrote_for_the_files_it_read() {
    let Some((s, swiftc, object)) = with_plan("keyed") else { return };
    let source = fs::read_to_string(s.path("work/k.swift")).unwrap();
    let forge = |args: &[&str], envs: &[(&str, &str)]| {
        let mut all = vec!["--forge-explain", "--forge-frontend", swiftc.as_str(), "-O", "-c", "k.swift"];
        all.extend(args);
        let mut with = vec![("FORGE_SWIFT_MODE", "cache"), ("FAKE_OBJECT", object.as_str())];
        with.extend(envs);
        let out = s.forge(&all, &with);
        assert!(out.status.success(), "{}", text(&out.stderr));
        assert_eq!(s.left(), [""; 0]);
        (text(&out.stderr), s.runs())
    };
    let is_kept = |said: &str| said.contains("k.swift: compiled by swiftc in") && said.contains("ms, stored");

    // The file changes while the frontend compiles it.
    let (said, _) = forge(&[], &[("FAKE_DO", "echo '// edited' >> k.swift")]);
    assert!(said.contains("not stored: a file changed while it compiled"), "{said}");
    s.write("k.swift", &source);
    // The frontend reads a file of no key.
    fs::write(s.path("other.h"), "").unwrap();
    let deps = format!(" {}", s.path("other.h").display());
    let (said, _) = forge(&[], &[("FAKE_DEPS", &deps)]);
    assert!(said.contains("not stored: it reads") && said.contains("other.h"), "{said}");
    // It writes no object: swiftc runs alone. An older one is none of its.
    fs::write(s.path("work/k.o"), "older").unwrap();
    let (said, runs) = forge(&[], &[("FAKE_OBJECT", "")]);
    assert!(said.contains("wrote no object") && runs.last().unwrap() == &["-O", "-c", "k.swift"], "{said}");
    fs::write(s.path("not-an-object"), "text").unwrap();
    let (said, _) = forge(&[], &[("FAKE_OBJECT", s.path("not-an-object").to_str().unwrap())]);
    assert!(said.contains("wrote no object"), "{said}");

    let (said, runs) = forge(&[], &[]);
    assert!(is_kept(&said) && said.contains("warning: of the frontend") && runs == [["-c"]], "{said}");
    let (said, runs) = forge(&[], &[("FAKE_OBJECT", "")]);
    assert!(said.contains("k.swift: from the store (compiled by swiftc)") && said.contains("warning: of the frontend") && runs.is_empty(), "{said}");
    assert_eq!(fs::read(s.path("work/k.o")).unwrap(), fs::read(&object).unwrap());

    // Everything the key has makes another object. (The stand-in's plan has no
    // options but its own.)
    for env in [("SWIFT_X", "1"), ("SDKROOT", "/x")] {
        let (said, _) = forge(&[], &[env]);
        assert!(is_kept(&said), "{env:?} {said}");
    }
    fs::write(s.path("tc/sdk/SDKSettings.json"), "{\"Version\": 2}").unwrap();
    let (said, _) = forge(&[], &[]);
    assert!(is_kept(&said), "{said}");
    common::write_executable(&s.path("tc/usr/bin/swift-frontend"), &format!("{FRONTEND}# rebuilt\n"));
    let (said, _) = forge(&[], &[]);
    assert!(is_kept(&said), "{said}");
    s.write("k.swift", "public let k = 2\n");
    let (said, _) = forge(&[], &[]);
    assert!(is_kept(&said), "{said}");
    s.write("k.swift", &source);
    let (said, _) = forge(&[], &[]);
    assert!(said.contains("from the store"), "{said}");

    // What gives the compiler files no key has.
    for args in [&["-I", "inc"][..], &["-Iinc"], &["-F", "fw"], &["-Xcc", "-DX"]] {
        let (said, runs) = forge(args, &[]);
        assert!(said.contains("not stored: -"), "{said}");
        // Without the store, swiftc is all there is.
        assert_eq!(runs.len(), 1, "{said}");
    }
    let (said, _) = forge(&[], &[("CPATH", "/inc")]);
    assert!(said.contains("not stored: CPATH"), "{said}");

    // Forge fails for a reason that may not last: here the frontend writes no
    // LLVM IR. swiftc's object does not stand for Forge's.
    for _ in 0..2 {
        let (said, runs) = forge(&["--forge-mode=forge"], &[]);
        // (Forge's options come first: this one is swiftc's, which Forge does
        // not know.)
        assert!(said.contains("Forge does not know --forge-mode=forge") && runs.last().unwrap().contains(&"--forge-mode=forge".into()), "{said}");
    }
    let mut last = Vec::new();
    for _ in 0..2 {
        let args = ["--forge-explain", "--forge-mode=forge", "--forge-frontend", swiftc.as_str(), "-O", "-c", "k.swift"];
        let out = s.forge(&args, &[("FAKE_OBJECT", &object), ("FORGE_NATIVE_TIMEOUT", "0")]);
        assert!(out.status.success(), "{}", text(&out.stderr));
        last = s.runs();
        assert!(text(&out.stderr).contains("not stored: Forge may compile it the next time"), "{}", text(&out.stderr));
    }
    assert_eq!(last, [["-emit-ir"], ["-c"]]);
}

/// A signal that stops the build ends the command with the same signal, once
/// its temporary directory is gone, and one ignored stays ignored.
#[test]
fn signals_stop_the_build_and_leave_nothing_behind() {
    let Some((s, swiftc, object)) = with_plan("signals") else { return };
    let ready = s.path("ready");
    let wait = format!("touch '{}'; exec sleep 20", ready.display());
    let spawn = |ignore: Option<i32>, what: &str| {
        let _ = fs::remove_file(&ready);
        let mut cmd = s.command(FORGE);
        cmd.args(["swiftc", "--forge-mode=cache", "--forge-frontend", &swiftc, "-O", "-c", "k.swift"]).env("FAKE_OBJECT", &object).env("FAKE_DO", what);
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
        // The tests may run with one ignored (`nohup`).
        use std::os::unix::process::CommandExt;
        // SAFETY: `signal` is async-signal-safe.
        unsafe {
            cmd.pre_exec(move || {
                for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGQUIT] {
                    libc::signal(signal, if ignore == Some(signal) { libc::SIG_IGN } else { libc::SIG_DFL });
                }
                Ok(())
            })
        };
        let child = cmd.spawn().unwrap();
        let started = Instant::now();
        while !ready.exists() {
            assert!(started.elapsed() < Duration::from_secs(60), "the frontend does not run");
            std::thread::sleep(Duration::from_millis(5));
        }
        child
    };
    let kill = |child: &std::process::Child, signal: i32| {
        // SAFETY: the child is not waited for yet.
        assert_eq!(unsafe { libc::kill(child.id() as i32, signal) }, 0);
    };
    for signal in [libc::SIGTERM, libc::SIGHUP] {
        let mut child = spawn(None, &wait);
        assert_eq!(s.left().len(), 1);
        let started = Instant::now();
        kill(&child, signal);
        let status = child.wait().unwrap();
        assert_eq!(status.signal(), Some(signal), "{status:?}");
        assert!(started.elapsed() < Duration::from_secs(15), "the frontend was left running");
        assert_eq!(s.left(), [""; 0]);
    }
    // The terminal sends these to the frontend too: here only Forge gets them,
    // and stops after it.
    let short = format!("touch '{}'; sleep 1", ready.display());
    for signal in [libc::SIGINT, libc::SIGQUIT] {
        let mut child = spawn(None, &short);
        kill(&child, signal);
        let status = child.wait().unwrap();
        assert_eq!(status.signal(), Some(signal), "{status:?}");
        assert_eq!(s.left(), [""; 0]);
    }
    assert!(!s.path("work/k.o").exists());
    let mut child = spawn(Some(libc::SIGHUP), &short);
    kill(&child, libc::SIGHUP);
    assert!(child.wait().unwrap().success());
    assert!(s.path("work/k.o").exists() && s.left().is_empty());
}

// ------------------------------------------------------------ real swiftc

/// Tests for the Apple driver, SDK or Mach-O require a Mac.
fn swiftc() -> Option<PathBuf> {
    cfg!(target_os = "macos").then(host_swiftc).flatten()
}

/// The installed Swift 6, selected as the Forge frontend would be.
fn host_swiftc() -> Option<PathBuf> {
    let swiftc = std::env::var_os("FORGE_SWIFT_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("swiftc"));
    let out = Command::new(&swiftc).arg("--version").output().ok();
    let version = if cfg!(target_os = "macos") { "Apple Swift version 6." } else { "Swift version 6." };
    let found = out.filter(|out| out.status.success() && text(&out.stdout).contains(version));
    if found.is_none() {
        eprintln!("no swiftc 6: skipped");
    }
    found.map(|_| swiftc)
}

/// Compiles `sources` with swiftc alone and with Forge, as the same module,
/// runs both programs, and returns what Forge said and the program printed.
fn same_as_swiftc(s: &Scratch, swiftc: &Path, args: &[&str], sources: &[&str]) -> (String, String) {
    let mut all = args.to_vec();
    all.extend(["-module-name", "prog"]);
    all.extend(sources);
    let out = s.command(swiftc).args(&all).args(["-o", "stock"]).output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    // Supported optimized objects must use Forge without a mode switch.
    let mut forge = all;
    forge.extend(["-o", "forged"]);
    let said = s.explain(&forge);
    let (want, got) = (s.run("stock"), s.run("forged"));
    assert_eq!(got, want, "{args:?}\n{said}");
    (said, got.0)
}

const COMPUTE: &str = r#"
struct Vec3 { var x, y, z: Double
  static func + (a: Vec3, b: Vec3) -> Vec3 { Vec3(x: a.x + b.x, y: a.y + b.y, z: a.z + b.z) }
  static func * (a: Vec3, k: Double) -> Vec3 { Vec3(x: a.x * k, y: a.y * k, z: a.z * k) }
  @inline(never) func dot(_ o: Vec3) -> Double { x * o.x + y * o.y + z * o.z } }
protocol Shape { func area() -> Double; var name: String { get } }
struct Circle: Shape { let r: Double; func area() -> Double { r * r * 3.14159 }; var name: String { "circle" } }
struct Square: Shape { let s: Double; func area() -> Double { s * s }; var name: String { "square" } }
enum Tree { indirect case node(Tree, Int, Tree); case leaf
  @inline(never) func insert(_ v: Int) -> Tree { switch self { case .leaf: return .node(.leaf, v, .leaf)
    case let .node(l, x, r): return v < x ? .node(l.insert(v), x, r) : .node(l, x, r.insert(v)) } }
  func sum() -> Int { switch self { case .leaf: return 0; case let .node(l, x, r): return l.sum() &+ x &+ r.sum() } } }
@inline(never) func sieve(_ n: Int) -> Int { var p = [Bool](repeating: true, count: n + 1); p[0] = false; p[1] = false; var i = 2
  while i * i <= n { if p[i] { var j = i * i; while j <= n { p[j] = false; j += i } }; i += 1 }; return p.lazy.filter { $0 }.count }
@inline(never) func fnv(_ b: [UInt8]) -> UInt64 { var h: UInt64 = 0xcbf29ce484222325; for x in b { h = (h ^ UInt64(x)) &* 0x100000001b3 }; return h }
@inline(never) func widen(_ a: [Int32]) -> Int { var t = 0; for x in a { t &+= Int(x) }; return t }
@inline(never) func bytes(_ a: [UInt8]) -> Int { var t = 0; for x in a { t &+= Int(x) }; return t }
@inline(never) func products(_ a: [Int32], _ b: [Int16]) -> Int { var t = 0; for i in 0..<min(a.count, b.count) where a[i] > 3 { t &+= Int(a[i]) &* Int(b[i]) }; return t }
@inline(never) func largest<T: Comparable>(_ a: [T]) -> T? { var m = a.first; for x in a where x > m! { m = x }; return m }
@inline(never) func matmul(_ a: [Double], _ b: [Double], _ n: Int) -> [Double] { var c = [Double](repeating: 0, count: n * n)
  for i in 0..<n { for k in 0..<n { let x = a[i * n + k]; for j in 0..<n { c[i * n + j] += x * b[k * n + j] } } }; return c }
let ints = (0..<1000).map { Int32(truncatingIfNeeded: $0 &* 2654435761) >> 9 }
print(sieve(10000), fnv(Array("the quick brown fox".utf8)), widen(ints), bytes(ints.map { UInt8(truncatingIfNeeded: $0) }))
print(products(ints, ints.map { Int16(truncatingIfNeeded: $0) }), largest(ints)!, largest(["pear", "apple", "zoo"])!, largest([Double]()) as Any)
let m = matmul((0..<64).map(Double.init), (0..<64).map { Double($0 % 7) }, 8); print(m.reduce(0, +), m[9])
let v = Vec3(x: 1, y: 2, z: 3) + Vec3(x: 0.5, y: 0.25, z: 0.125) * 4; print(v, v.dot(v))
var shapes: [any Shape] = []; for i in 1...5 { shapes.append(i % 2 == 0 ? Circle(r: Double(i)) : Square(s: Double(i))) }
print(shapes.map { "\($0.name) \($0.area())" }.joined(separator: ", "))
var t = Tree.leaf; for i in 0..<200 { t = t.insert((i &* 7919) % 1009) }; print(t.sum())
var counts: [String: Int] = [:]; for w in "a b a c b a é".split(separator: " ") { counts[String(w), default: 0] += 1 }
print(counts.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }, ints.sorted().prefix(3), [3, 1, 2].sorted(by: >))
print(Int.max.multipliedReportingOverflow(by: 3), UInt8.max &+ 1, (-7) / 2, (-7) % 2, 1 << 40, Float(0.1) + 0.2, 1.0 / 3.0)
"#;

#[test]
fn compute_programs_print_what_swiftc_s_print() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("compute");
    s.write("main.swift", COMPUTE);
    for level in ["-O", "-Osize", "-Ounchecked"] {
        let (said, printed) = same_as_swiftc(&s, &swiftc, &[level], &["main.swift"]);
        assert!(said.contains("main.swift: compiled by Forge"), "{level} {said}");
        assert!(printed.starts_with("1229 "), "{printed}");
    }
    assert_eq!(s.left(), [""; 0]);
}

const OBJECTS: &str = r#"
enum Fail: Error, Equatable { case odd(Int), named(String), none }
struct Wide { var a, b, c, d, e: Int }
var alive = 0
class Node { var value: Int; var next: Node?; weak var back: Node?
  init(_ v: Int) { value = v; alive += 1 }
  deinit { alive -= 1 }
  @inline(never) func add(_ k: Int) -> Int { value += k; return value }
  func kind() -> String { "node" } }
final class Special: Node { override func kind() -> String { "special of " + super.kind() } }
struct Counter { var n = 0; @inline(never) mutating func bump(_ by: Int) -> Int { n += by; return n }
  @inline(never) func check(_ limit: Int) throws -> Int { if n > limit { throw Fail.odd(n) }; return limit - n } }
@inline(never) func half(_ x: Int) throws -> Int { if x % 2 != 0 { throw Fail.odd(x) }; return x / 2 }
@inline(never) func wide(_ x: Int) throws -> Wide { if x < 0 { throw Fail.named("negative \(x)") }; return Wide(a: x, b: 1, c: 2, d: 3, e: 4) }
@inline(never) func real(_ x: Double) throws(Fail) -> Double { if x == 0 { throw .none }; return 1 / x }
@inline(never) func both(_ x: Int) throws -> Int { defer { alive += 0 }; return try half(half(x)) + wide(x - 6).e }
@inline(never) func each(_ xs: [Int], _ f: (Int) throws -> Int) rethrows -> [Int] { var r: [Int] = []; for x in xs { r.append(try f(x)) }; return r }
func list(_ n: Int) -> Node { let head = Node(0); var last = head; for i in 1..<n { let x = i % 3 == 0 ? Special(i) : Node(i); last.next = x; x.back = last; last = x }; return head }
do { let l = list(10); var sum = 0; var p: Node? = l; while let q = p { sum += q.add(1); p = q.next }; print(sum, alive, l.next!.next!.next!.kind(), l.next!.back === l) }
print(alive)
for x in [8, 6, 7, 10, 4] { do { print("ok", try both(x)) } catch let e as Fail { print("caught", e, e == .odd(7)) } catch { print("other") } }
do { _ = try wide(-3) } catch { print(error) }
do { print(try real(4)); print(try real(0)) } catch { print("typed", error) }
print((try? half(3)) as Any, (try? half(4)) as Any, (try? each([2, 4], half)) as Any, (try? each([2, 5], half)) as Any, each([1, 2]) { $0 * 3 })
var c = Counter(); print(c.bump(3), c.bump(4), (try? c.check(5)) as Any, (try? c.check(9)) as Any)
let adders = (1...3).map { k in { (x: Int) -> Int in x + k } }; print(adders.map { $0(10) })
"#;

/// `self` in its own register, and errors in theirs: both ways out of every
/// throwing call, and as many objects freed as made.
#[test]
fn methods_objects_and_errors_behave_as_swiftc_s() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("objects");
    s.write("main.swift", OBJECTS);
    for level in ["-O", "-Osize"] {
        let (said, printed) = same_as_swiftc(&s, &swiftc, &[level], &["main.swift"]);
        assert!(said.contains("main.swift: compiled by Forge"), "{level} {said}");
        assert!(printed.contains("\n0\nok ") && printed.contains("caught odd(3) false") && printed.contains("typed none"), "{printed}");
    }
    // What nothing catches, and a trap: the same signal.
    s.write("uncaught.swift", "struct E: Error {}\n@main struct M { static func main() throws { print(\"in\"); if CommandLine.argc > 0 { throw E() } } }\n");
    let (said, _) = same_as_swiftc(&s, &swiftc, &["-O", "-parse-as-library"], &["uncaught.swift"]);
    assert!(said.contains("compiled by Forge"), "{said}");
    s.write("trap.swift", "@main struct M { static func main() { print([1, 2, 3][Int(CommandLine.argc) + 4]) } }\n");
    let (said, _) = same_as_swiftc(&s, &swiftc, &["-O", "-parse-as-library"], &["trap.swift"]);
    assert!(said.contains("compiled by Forge") && s.run("forged").2.is_some(), "{said}");
}

/// Code of Forge's calls swiftc's and the other way round, through every
/// register the convention has.
#[test]
fn files_of_one_module_mix_forge_s_and_swiftc_s_code() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("mixed");
    s.write(
        "lib.swift",
        r#"
public struct Four { public var a, b, c, d: Int }
public struct Reals { public var a, b, c, d: Double }
public struct Mixed { public var a: Int; public var x: Double; public var b: UInt8; public var y: Float }
public struct Big { public var v: (Int, Int, Int, Int, Int, Int) }
public enum Bad: Error { case code(Int) }
open class Base { public var n: Int; public init(_ n: Int) { self.n = n }
  open func four(_ k: Int) throws -> Four { if k < 0 { throw Bad.code(k) }; return Four(a: n, b: n &+ k, c: k, d: n &* k) } }
@inline(never) public func reals(_ x: Double, _ y: Float) throws -> Reals { if x < 0 { throw Bad.code(Int(x)) }; return Reals(a: x, b: Double(y), c: x * 2, d: x - Double(y)) }
@inline(never) public func mixed(_ m: Mixed) -> Mixed { Mixed(a: m.a &+ 1, x: m.x / 2, b: m.b &* 3, y: -m.y) }
@inline(never) public func big(_ b: Big, _ a: Int, _ c: Int, _ d: Int, _ e: Int, _ f: Int, _ g: Int, _ h: Int) -> Big { var r = b; r.v.0 = a &+ c &+ d; r.v.5 = e &- f &+ g &* h; return r }
@inline(never) public func call(_ f: (Int, Double) throws -> Mixed) rethrows -> Mixed { try f(5, 2.5) }
"#,
    );
    s.write(
        "main.swift",
        r#"
class Derived: Base { override func four(_ k: Int) throws -> Four { var f = try super.four(k); f.d = 7; return f } }
for b in [Base(3), Derived(4)] { for k in [2, -1] { do { print(try b.four(k)) } catch { print(error) } } }
for x in [1.5, -2.0] { do { print(try reals(x, 0.25)) } catch { print(error) } }
print(mixed(Mixed(a: 1, x: 3, b: 100, y: 0.5)), big(Big(v: (1, 2, 3, 4, 5, 6)), 1, 2, 3, 4, 5, 6, 7))
print(call { a, x in Mixed(a: a, x: x, b: 1, y: 2) }, (try? call { a, _ in throw Bad.code(a) }) as Any)
"#,
    );
    let (said, want) = same_as_swiftc(&s, &swiftc, &["-O"], &["main.swift", "lib.swift"]);
    assert_eq!(said.matches("compiled by Forge").count(), 2, "{said}");
    let module = ["-module-name", "prog", "-O", "-c", "main.swift", "lib.swift"];
    for (dir, forge) in [("by-swiftc", false), ("by-forge", true)] {
        fs::create_dir_all(s.path("work").join(dir)).unwrap();
        if forge {
            let mut args = vec!["--forge-mode=forge"];
            args.extend(module);
            s.explain(&args);
        } else {
            assert!(s.command(&swiftc).args(module).status().unwrap().success());
        }
        for object in ["main.o", "lib.o"] {
            fs::rename(s.path("work").join(object), s.path("work").join(dir).join(object)).unwrap();
        }
    }
    for objects in [["by-swiftc/main.o", "by-forge/lib.o"], ["by-forge/main.o", "by-swiftc/lib.o"], ["by-forge/main.o", "by-forge/lib.o"]] {
        assert!(s.command(&swiftc).args(objects).args(["-o", "mix"]).status().unwrap().success());
        assert_eq!(s.run("mix"), (want.clone(), Some(0), None), "{objects:?}");
    }
}

const KERNELS: &str = r#"
final class Words { var seen: [String: Int] = [:]; func add(_ s: String) { seen[s, default: 0] += s.utf8.count } }
@_cdecl("sw_mix") public func mix(_ a: Int32, _ b: Int32) -> Int32 { a &* 31 &+ (b ^ 5) }
@_cdecl("sw_sum") public func sum(_ p: UnsafePointer<Int32>, _ n: Int) -> Int { var t = 0; for i in 0..<n { t &+= Int(p[i]) }; return t }
@_cdecl("sw_scale") public func scale(_ p: UnsafeMutablePointer<Double>, _ n: Int, _ k: Double) { for i in 0..<n { p[i] *= k } }
@_cdecl("sw_words") public func words(_ n: Int) -> Int { let w = Words(); for i in 0..<n { w.add("w\(i % 5)") }; return w.seen.values.reduce(0, +) &+ w.seen.count }
@_cdecl("sw_apply") public func apply(_ f: @convention(c) (Int32) -> Int32, _ x: Int32) -> Int32 { f(x) &+ f(x &+ 1) }
"#;

const KERNELS_PRINT: &str = "160 499500 1.5 4.5 29 52\n";

/// Swift functions with C's convention, called from C and from Rust, and the
/// IR of the module in the object.
#[test]
fn c_and_rust_programs_call_forge_s_swift() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("interop");
    s.write("kernels.swift", KERNELS);
    let args = ["-O", "-parse-as-library", "-c", "kernels.swift", "-o", "kernels.o"];
    let mut all = vec!["--forge-mode=forge"];
    all.extend(args);
    let said = s.explain(&all);
    assert!(said.contains("kernels.swift: compiled by Forge") && said.contains("bytes of .forge.ir"), "{said}");
    let sections = |object: &str| text(&s.command("otool").args(["-l", object]).output().unwrap().stdout);
    let payload = sections("kernels.o");
    let at = payload.find("sectname __forge_ir").expect("no payload");
    assert!(payload[at..].lines().nth(1).unwrap().contains("segname __DWARF"), "{payload}");

    s.write(
        "main.c",
        r#"
#include <stdio.h>
int sw_mix(int, int); long sw_sum(const int *, long); void sw_scale(double *, long, double); long sw_words(long); int sw_apply(int (*)(int), int);
static int twice(int x) { return 2 * x + 1; }
int main(void) {
  int v[1000]; for (int i = 0; i < 1000; i++) v[i] = i;
  double d[3] = { 1, 2, 3 }; sw_scale(d, 3, 1.5);
  printf("%d %ld %.1f %.1f %ld %d\n", sw_mix(5, 0), sw_sum(v, 1000), d[0], d[2], sw_words(12), sw_apply(twice, 12));
  return 0;
}
"#,
    );
    // swiftc links, and gives C the Swift runtime.
    assert!(s.command("cc").args(["-O2", "-c", "main.c", "-o", "main.o"]).status().unwrap().success());
    assert!(s.command(&swiftc).args(["main.o", "kernels.o", "-o", "from-c"]).status().unwrap().success());
    assert_eq!(s.run("from-c"), (KERNELS_PRINT.to_string(), Some(0), None));

    s.write(
        "main.rs",
        r#"
use std::ffi::{c_int, c_long};
extern "C" {
    fn sw_mix(a: c_int, b: c_int) -> c_int;
    fn sw_sum(p: *const c_int, n: c_long) -> c_long;
    fn sw_scale(p: *mut f64, n: c_long, k: f64);
    fn sw_words(n: c_long) -> c_long;
    fn sw_apply(f: extern "C" fn(c_int) -> c_int, x: c_int) -> c_int;
}
extern "C" fn twice(x: c_int) -> c_int { 2 * x + 1 }
fn main() {
    let v: Vec<c_int> = (0..1000).collect();
    let mut d = [1.0f64, 2.0, 3.0];
    unsafe {
        sw_scale(d.as_mut_ptr(), 3, 1.5);
        println!("{} {} {:.1} {:.1} {} {}", sw_mix(5, 0), sw_sum(v.as_ptr(), 1000), d[0], d[2], sw_words(12), sw_apply(twice, 12));
    }
}
"#,
    );
    let sdk = text(&s.command("xcrun").arg("--show-sdk-path").output().unwrap().stdout);
    // (`HOME` is where rustup finds the toolchain.)
    let mut rustc = s.command(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()));
    rustc.env("HOME", std::env::var_os("HOME").unwrap_or_default()).args(["-O", "main.rs", "-o", "from-rust", "-Clink-arg=kernels.o"]);
    rustc.arg(format!("-Clink-arg=-L{}/usr/lib/swift", sdk.trim()));
    let out = rustc.output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(s.run("from-rust"), (KERNELS_PRINT.to_string(), Some(0), None));

    // A static library carries the IR, an executable does not, and neither
    // does an object asked to leave it out.
    let said = s.explain(&["--forge-mode=forge", "-O", "-emit-library", "-static", "kernels.swift", "-o", "libkernels.a"]);
    assert!(said.contains("bytes of .forge.ir"), "{said}");
    assert!(s.command(&swiftc).args(["main.o", "-L.", "-lkernels", "-o", "from-archive"]).status().unwrap().success());
    assert_eq!(s.run("from-archive").0, KERNELS_PRINT);
    let mut all = vec!["--forge-mode=forge", "--forge-no-embed-ir"];
    all.extend(args);
    let said = s.explain(&all);
    assert!(said.contains("no .forge.ir") && !sections("kernels.o").contains("__forge_ir"), "{said}");
    // swiftc's code has none: cache mode gives the very object swiftc
    // makes. (But for the hash swiftc keeps there of its own options, which
    // say where the object goes.)
    let object = || {
        use object::{Object as _, ObjectSection as _};
        let mut bytes = fs::read(s.path("work/kernels.o")).unwrap();
        let (at, size) = object::File::parse(&*bytes).unwrap().section_by_name("__swift_modhash").unwrap().file_range().unwrap();
        bytes[at as usize..(at + size) as usize].fill(0);
        bytes
    };
    s.explain(&[&["--forge-mode=cache"][..], &args].concat());
    let cached = object();
    assert!(s.command(&swiftc).args(args).status().unwrap().success());
    assert!(object() == cached, "not the object of swiftc");
}

#[test]
fn libraries_options_of_the_link_and_bridging_headers() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("links");
    s.write("kernels.swift", KERNELS);
    let said = s.explain(&["--forge-mode=forge", "-O", "-emit-library", "kernels.swift", "-o", "libkernels.dylib", "-Xlinker", "-install_name", "-Xlinker", "@rpath/libkernels.dylib"]);
    assert!(said.contains("kernels.swift: compiled by Forge") && said.contains("linked in"), "{said}");
    s.write("inner.h", "typedef struct { int x; double y; } Point;\n");
    s.write("bridge.h", "#pragma once\n#include <math.h>\n#include \"inner.h\"\nint sw_mix(int a, int b);\nstatic inline int area(Point p) { return p.x * (int)p.y; }\n");
    s.write("main.swift", "import Foundation\nprint(sw_mix(5, 0), area(Point(x: 3, y: 4.5)), String(format: \"%.3f\", cos(0.5)), NSString(string: \"abc\").length)\n");
    let args = ["-O", "-import-objc-header", "bridge.h", "-L.", "-lkernels", "-framework", "Foundation", "-Xlinker", "-rpath", "-Xlinker", "@executable_path"];
    let (said, printed) = same_as_swiftc(&s, &swiftc, &args, &["main.swift"]);
    assert!(said.contains("main.swift: compiled by Forge") && said.contains(", stored"), "{said}");
    assert_eq!(printed, "160 12 0.878 3\n");
    // The headers are in the key, the one between quotes in the other too.
    let (said, _) = same_as_swiftc(&s, &swiftc, &args, &["main.swift"]);
    assert!(said.contains("from the store (compiled by Forge)"), "{said}");
    s.write("inner.h", "typedef struct { int x; float y; } Point;\n");
    let (said, _) = same_as_swiftc(&s, &swiftc, &args, &["main.swift"]);
    assert!(said.contains("compiled by Forge in"), "{said}");
    // A link that fails: what swiftc says, and its exit code.
    let stock = s.command(&swiftc).args(["-O", "-import-objc-header", "bridge.h", "main.swift", "-o", "no"]).output().unwrap();
    let forge = s.forge(&["--forge-mode=forge", "-O", "-import-objc-header", "bridge.h", "main.swift", "-o", "no"], &[]);
    assert_eq!(forge.status.code(), stock.status.code());
    assert!(text(&forge.stderr).contains("_sw_mix") && !forge.status.success(), "{}", text(&forge.stderr));
    assert_eq!(s.left(), [""; 0]);
}

#[test]
fn the_store_gives_back_what_the_same_sources_made() {
    let Some(_) = swiftc() else { return };
    let s = Scratch::new("store");
    s.write("main.swift", "print(triple(14), helper)\n");
    s.write("lib.swift", "let helper = \"one\"\n@inline(never) func triple(_ x: Int) -> Int { let unused = 1; return x * 3 }\n");
    let build = |mode: &str, level: &str| {
        let started = Instant::now();
        let said = s.explain(&[mode, level, "main.swift", "lib.swift", "-o", "app"]);
        (said, started.elapsed())
    };
    for (mode, by) in [("--forge-mode=cache", "swiftc"), ("--forge-mode=forge", "Forge")] {
        s.write("lib.swift", "let helper = \"one\"\n@inline(never) func triple(_ x: Int) -> Int { let unused = 1; return x * 3 }\n");
        let (said, cold) = build(mode, "-O");
        assert_eq!(said.matches(&format!("compiled by {by} in")).count(), 2, "{said}");
        assert!(said.contains("warning: initialization of immutable value 'unused'"), "{said}");
        assert_eq!(s.run("app").0, "42 one\n");
        fs::remove_file(s.path("work/app")).unwrap();
        let (said, warm) = build(mode, "-O");
        assert_eq!(said.matches(&format!("from the store (compiled by {by})")).count(), 2, "{said}");
        assert!(said.contains("warning: initialization of immutable value 'unused'"), "{said}");
        assert_eq!(s.run("app").0, "42 one\n");
        eprintln!("{mode}: cold {cold:?}, warm {warm:?}");
        // Another level, and another source.
        let (said, _) = build(mode, "-Osize");
        assert!(!said.contains("from the store"), "{said}");
        s.write("lib.swift", "let helper = \"two\"\n@inline(never) func triple(_ x: Int) -> Int { return x * 3 + 1 }\n");
        let (said, _) = build(mode, "-O");
        // (Both files read every source of the module.)
        assert!(!said.contains("from the store") && !said.contains("warning"), "{said}");
        assert_eq!(s.run("app").0, "43 two\n");
    }
    // Whole-module objects, one for both sources.
    for hit in [false, true] {
        let said = s.explain(&["--forge-mode=forge", "-O", "-wmo", "-module-name", "all", "main.swift", "lib.swift", "-c", "-o", "all.o"]);
        assert_eq!(said.contains("module all: from the store (compiled by Forge)"), hit, "{said}");
    }
    // Several at once.
    let said = s.explain(&["--forge-mode=forge", "-Ounchecked", "-j4", "main.swift", "lib.swift", "-o", "app"]);
    assert_eq!(said.matches("compiled by Forge in").count(), 2, "{said}");
    assert_eq!(s.run("app").0, "43 two\n");
}

#[test]
fn swiftc_compiles_what_forge_does_not_and_says_its_own_errors() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("fallback");
    // A comparison of vectors wider than the registers, next to what Forge
    // has: an asynchronous function of swiftc's, called from one of Forge's.
    s.write("later.swift", "@inline(never) func below(_ a: SIMD64<UInt8>, _ b: SIMD64<UInt8>) -> Bool { any(a .< b) }\nfunc slow(_ x: Int) async -> Int { await Task.yield(); return below(.init(repeating: UInt8(x)), .init(repeating: 5)) ? 8 : 10 }\nfunc both() async -> Int { async let a = slow(4); async let b = slow(5); return await a + b }\n");
    s.write("main.swift", "print(plain(20), await both())\n");
    s.write("plain.swift", "@inline(never) func plain(_ x: Int) -> Int { x &* 2 &+ 1 }\n");
    let sources = ["main.swift", "later.swift", "plain.swift"];
    let (said, printed) = same_as_swiftc(&s, &swiftc, &["-O"], &sources);
    assert!(said.contains("later.swift: swiftc compiles it: unsupported: wide-vector"), "{said}");
    assert!(said.contains("later.swift: compiled by swiftc from optimized IR") && said.contains("plain.swift: compiled by Forge"), "{said}");
    assert_eq!(printed, "41 18\n");
    // The store keeps swiftc's object in its place.
    let (said, _) = same_as_swiftc(&s, &swiftc, &["-O"], &sources);
    assert!(said.contains("later.swift: from the store (compiled by swiftc)") && said.contains("plain.swift: from the store (compiled by Forge)"), "{said}");

    // Debug information, and its dSYM, stay swiftc's.
    let said = s.explain(&["--forge-mode=forge", "-O", "-g", "-c", "plain.swift"]);
    assert!(said.contains("swiftc compiles: the debug information") && said.contains("compiled by swiftc"), "{said}");
    let said = s.explain(&["--forge-mode=forge", "-O", "-g", "plain.swift", "-emit-library", "-o", "libplain.dylib"]);
    assert!(said.contains("swiftc runs alone"), "{said}");

    // Errors, once, with swiftc's exit code.
    s.write("bad.swift", "func f() -> Int { let x: Int = \"text\"; return y }\n");
    s.write("worse.swift", "func g( -> {\n");
    for args in [&["-O", "-c", "bad.swift"][..], &["-O", "-c", "bad.swift", "worse.swift"], &["-O", "missing.swift"], &["-O", "bad.swift", "-o", "x"]] {
        let stock = s.command(&swiftc).args(args).output().unwrap();
        for mode in ["--forge-mode=forge", "--forge-mode=cache"] {
            let mut all = vec![mode];
            all.extend(args);
            let forge = s.forge(&all, &[]);
            assert_eq!(forge.status.code(), stock.status.code(), "{args:?}");
            assert!(!stock.status.success() && text(&forge.stderr) == text(&stock.stderr), "{args:?}\n{}\n{}", text(&forge.stderr), text(&stock.stderr));
            assert_eq!(text(&forge.stdout), text(&stock.stdout));
        }
    }
    assert_eq!(s.left(), [""; 0]);
}

/// The programs and the package of `tests/swift`.
fn fixture(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/swift").join(rel)
}

/// Every function of the program is Forge's, and it does what swiftc's does.
fn asynchronous_program(name: &str, levels: &[&str], printed: &[&str]) {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new(name);
    let file = format!("{name}.swift");
    fs::copy(fixture(&file), s.path("work").join(&file)).unwrap();
    for level in levels {
        let (said, out) = same_as_swiftc(&s, &swiftc, &[level, "-parse-as-library"], &[&file]);
        assert!(said.contains(&format!("{file}: compiled by Forge")) && !said.contains("swiftc compiles"), "{said}");
        for line in printed {
            assert!(out.lines().any(|l| l == *line), "no line {line:?}: {out}");
        }
    }
}

/// Actors, task groups, streams, task-local values, cancellation, errors.
#[test]
fn asynchronous_programs_do_what_swiftc_s_do() {
    asynchronous_program("async", &["-O", "-Osize"], &["1275 bank 50 100", "typed late(3)", "610 cancelled true", "failure(prog.Oops.empty)", "end"]);
}

/// More arguments than registers, from functions with fewer and with more.
#[test]
fn asynchronous_functions_take_arguments_on_the_stack() {
    asynchronous_program("async_arguments", &["-O"], &["385", "caught zero(-12)"]);
}

/// A million calls deep, whether the call is the last thing a function does or
/// not, the stack stays where it was.
#[test]
fn asynchronous_calls_of_any_depth_use_no_stack() {
    asynchronous_program("async_depth", &["-O"], &["500000500000", "constant true", "true", "odd"]);
}

/// Code of Forge's suspends in swiftc's, and the other way round.
#[test]
fn asynchronous_files_mix_forge_s_and_swiftc_s_code() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("async-mixed");
    s.write(
        "lib.swift",
        "enum Late: Error { case by(Int) }\nactor Sum { var n = 0; func add(_ k: Int) async throws -> Int { if k < 0 { throw Late.by(k) }; await Task.yield(); n += k; return n } }\n\
         @inline(never) func many(_ a: Int, _ b: Double, _ c: Int, _ d: Int, _ e: Int, _ f: Int, _ g: Int, _ h: Int, _ i: Int, _ j: Int, _ k: String) async throws -> String { await Task.yield(); if a == 0 { throw Late.by(j) }; return \"\\(a &+ c &+ d &+ e &+ f &+ g &+ h &+ i &- j) \\(b) \\(k)\" }\n\
         @inline(never) func back(_ n: Int, _ f: @Sendable (Int) async throws -> Int) async rethrows -> Int { n == 0 ? 1 : try await f(n) }\n",
    );
    s.write(
        "main.swift",
        "let sum = Sum()\nfor k in [3, 4, -1] { do { print(try await sum.add(k)) } catch { print(error) } }\n\
         for a in [0, 1] { do { print(try await many(a, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, \"k\")) } catch { print(error) } }\n\
         @Sendable func down(_ n: Int) async throws -> Int { if n == 13 { throw Late.by(n) }; return try await back(n - 1, down) &* 3 }\n\
         print(try await down(12), (try? await down(20)) as Any)\n",
    );
    let (said, want) = same_as_swiftc(&s, &swiftc, &["-O"], &["main.swift", "lib.swift"]);
    assert_eq!(said.matches("compiled by Forge").count(), 2, "{said}");
    let module = ["-module-name", "prog", "-O", "-c", "main.swift", "lib.swift"];
    fs::create_dir(s.path("work/forge")).unwrap();
    let mut forge = vec!["--forge-mode=forge"];
    forge.extend(module);
    s.explain(&forge);
    for name in ["main.o", "lib.o"] {
        fs::rename(s.path("work").join(name), s.path("work/forge").join(name)).unwrap();
    }
    assert!(s.command(&swiftc).args(module).status().unwrap().success());
    for (main, lib) in [("forge/main.o", "lib.o"), ("main.o", "forge/lib.o")] {
        assert!(s.command(&swiftc).args([main, lib, "-o", "mixed"]).status().unwrap().success());
        assert_eq!(s.run("mixed"), (want.clone(), Some(0), None), "{main} {lib}");
    }
}

// ------------------------------------------- plans that stay the driver's

fn files_of(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
        if entry.is_dir() { files.extend(files_of(&entry)) } else { files.push(entry) }
    }
    files.sort();
    files
}

fn nine_sources(s: &Scratch) -> [&'static str; 9] {
    let sources = ["main.swift", "a.swift", "b.swift", "c.swift", "d.swift", "e.swift", "f.swift", "g.swift", "h h.swift"];
    s.write("main.swift", "print(f8(CommandLine.arguments.count))\n");
    for (n, name) in sources.iter().enumerate().skip(1) {
        let prev = if n == 1 { "x".to_string() } else { format!("f{}(x)", n - 1) };
        s.write(name, &format!("@inline(never) public func f{n}(_ x: Int) -> Int {{ {prev} &+ {n} }}\n"));
    }
    sources
}

fn build_versions(s: &Scratch, image: &str) -> (String, String) {
    let out = s.command("otool").args(["-l", image]).output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    let listing = text(&out.stdout);
    let load = listing.split_once("cmd LC_BUILD_VERSION").unwrap().1.split("Load command").next().unwrap();
    let version = |name| load.lines().find_map(|line| line.trim().strip_prefix(name)).unwrap().trim().to_owned();
    (version("minos "), version("sdk "))
}

#[test]
fn wmo_links_with_the_native_deployment_and_sdk_versions() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("wmo-sdk");
    let sources = nine_sources(&s);
    s.write("main.swift", r#"@_silgen_name("dyld_get_program_sdk_version")
func sdkVersion() -> UInt32
print(sdkVersion())
"#);
    let triple = if cfg!(target_arch = "aarch64") { "arm64-apple-macosx14.0" } else { "x86_64-apple-macosx14.0" };
    for target in [&[][..], &["-target", triple]] {
        for module in [&[][..], &["-emit-module", "-emit-module-path", "App.swiftmodule"]] {
            let args = [&["-O", "-wmo", "-module-name", "App", "-emit-executable"][..], target, module, &sources].concat();
            let native = s.command(&swiftc).args(&args).args(["-o", "native"]).output().unwrap();
            assert!(native.status.success(), "{}", text(&native.stderr));
            let expected = build_versions(&s, "native");
            let runtime = s.run("native");
            assert_eq!(runtime.1, Some(0));
            assert_ne!(runtime.0.trim(), "0");
            for hit in [false, true] {
                let said = s.explain(&[&["--forge-mode=forge"][..], &args, &["-o", "app"]].concat());
                assert!(said.contains("linked in") && !said.contains("runs alone"), "{said}");
                assert_eq!(said.contains("reused swiftc plan"), hit, "{said}");
                assert_eq!(said.contains("from the store"), hit, "{said}");
                assert_eq!(build_versions(&s, "app"), expected, "{args:?} {said}");
                assert_eq!(s.run("app"), runtime, "{args:?} {said}");
                fs::remove_file(s.path("work/app")).unwrap();
            }
        }
    }
}

#[test]
fn additional_driver_flags_change_the_program_diagnostics_and_target() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("driver-flags");
    s.write("main.swift", r#"#warning("driver flag check")
#if FEATURE
print(1)
#else
print(0)
#endif
"#);
    let target = if cfg!(target_arch = "aarch64") { "-target arm64-apple-macosx14.0" } else { "-target x86_64-apple-macosx14.0" };
    let args = ["-O", "-wmo", "-module-name", "App", "main.swift"];
    let forge = [&["--forge-explain", "--forge-mode=cache"][..], &args, &["-o", "app"]].concat();
    let first = s.forge(&forge, &[]);
    assert!(first.status.success() && text(&first.stderr).contains("discovered swiftc plan"), "{}", text(&first.stderr));
    assert_eq!(s.run("app").0, "0\n");
    for flags in ["-DFEATURE", "-warnings-as-errors", target] {
        let var = "ADDITIONAL_SWIFT_DRIVER_FLAGS";
        let native = s.command(&swiftc).args(args).args(["-o", "native"]).env(var, flags).output().unwrap();
        let out = s.forge(&forge, &[(var, flags)]);
        let said = text(&out.stderr);
        assert!(!said.contains("reused swiftc plan"), "{flags} {said}");
        assert_eq!(out.status.code(), native.status.code(), "{flags} {said}");
        if flags == "-warnings-as-errors" {
            assert!(!out.status.success() && said.contains("error: driver flag check"), "{said}");
        } else {
            assert!(out.status.success(), "{said}");
            assert_eq!(s.run("app"), s.run("native"), "{flags} {said}");
            assert_eq!(build_versions(&s, "app"), build_versions(&s, "native"), "{flags} {said}");
        }
    }
}

#[test]
fn clean_wmo_module_objects_are_reproducible() {
    let Some(_) = swiftc() else { return };
    for mode in ["--forge-mode=cache", "--forge-mode=forge"] {
        let s = Scratch::new("modhash");
        let sources = nine_sources(&s);
        let module = ["-emit-module", "-emit-module-path", "out/App.swiftmodule", "-emit-dependencies"];
        for more in [&[][..], &module] {
            let args = [&[mode, "-O", "-wmo", "-module-name", "App", "-c", "-o", "out/App.o"][..], more, &sources].concat();
            let build = || {
                fs::create_dir(s.path("work/out")).unwrap();
                let said = s.explain(&args);
                assert!(said.contains(", stored") && !said.contains("from the store"), "{said}");
                let object = fs::read(s.path("work/out/App.o")).unwrap();
                fs::remove_dir_all(s.path("work/out")).unwrap();
                fs::remove_dir_all(s.path("store")).unwrap();
                object
            };
            assert!(build() == build(), "{args:?} changed the object on a clean build");
        }
    }
}

#[test]
fn debug_objects_keep_their_clang_modules_for_dsymutil() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("debug-modules");
    let headers = s.path("headers");
    fs::create_dir(&headers).unwrap();
    let sources = ["main.swift", "a.swift", "b.swift", "c.swift", "d.swift"];
    s.write("main.swift", "import Foundation\nprint(f1(f2(f3(f4(\"Hi\")))))\n");
    for (i, name) in sources.iter().enumerate().skip(1) {
        s.write(name, &format!("import Foundation\nfunc f{i}(_ s: String) -> String {{ (s as NSString).appending(\"{i}\") }}\n"));
    }
    let entries = sources.map(|file| format!(r#""{file}":{{"object":"{}.o"}}"#, file.trim_end_matches(".swift")));
    s.write("map.json", &format!("{{{}}}", entries.join(",")));
    let args = [&["-O", "-g", "-module-name", "App", "-emit-executable", "-emit-module", "-emit-module-path", "App.swiftmodule",
        "-disable-batch-mode", "-output-file-map", "map.json", "-o", "app"][..], &sources].concat();
    let build = |mut command: Command| {
        let out = command.args(&args).env("CPATH", &headers).output().unwrap();
        let said = text(&out.stderr);
        assert!(out.status.success() && !said.lines().any(|line| line.contains("warning:") && line.contains(".pcm")), "{said}");
        let dwarf = fs::metadata(s.path("work/app.dSYM/Contents/Resources/DWARF/app")).unwrap().len();
        fs::remove_dir_all(s.path("work/app.dSYM")).unwrap();
        fs::remove_file(s.path("work/app")).unwrap();
        for file in sources {
            fs::remove_file(s.path("work").join(file).with_extension("o")).unwrap();
        }
        (dwarf, said)
    };
    let (native, _) = build(s.command(swiftc));
    for hit in [false, true] {
        let mut cmd = s.command(FORGE);
        cmd.args(["swiftc", "--forge-explain", "--forge-mode=cache"]);
        let (size, said) = build(cmd);
        let marker = if hit { "from the store" } else { ", stored" };
        assert_eq!(said.matches(marker).count(), sources.len(), "{said}");
        // DWARF contains paths that differ between the two caches.
        assert!(size.abs_diff(native) < native / 20, "DWARF: {size}, native: {native}\n{said}");
        assert_eq!(fs::read_dir(s.path("forge-home/cache/swift-modules")).unwrap().count(), 1);
    }
}

#[test]
fn nine_file_wmo_reuses_the_plan_across_edits_and_relinks_fresh_objects() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("wmo");
    let sources = nine_sources(&s);
    let launcher = s.path("bin/swiftc");
    common::write_executable(&launcher, &format!(r#"#!/bin/sh
if [ "$1" = '-###' ]; then echo plan >> "$HOME/queries"; fi
exec '{}' "$@"
"#, swiftc.display()));
    let queries = || fs::read_to_string(s.path("home/queries")).unwrap().lines().count();
    let flags = ["-O", "-wmo", "-j4", "-module-name", "App"];
    let args = [&["--forge-mode=forge", "--forge-frontend", launcher.to_str().unwrap()][..], &flags, &sources, &["-o", "app"]].concat();
    let native = || {
        assert!(s.command(&swiftc).args(flags).args(sources).args(["-o", "native"]).status().unwrap().success());
        s.run("native")
    };
    let want = native();
    for hit in [false, true] {
        let said = s.explain(&args);
        assert!(!said.contains("runs alone") && !said.contains("swiftc compiles"), "{said}");
        assert_eq!(said.contains("reused swiftc plan"), hit, "{said}");
        assert_eq!(said.contains("from the store (compiled by Forge)"), hit, "{said}");
        assert_eq!(said.contains("swiftc wrote the IR"), !hit, "{said}");
        assert_eq!(queries(), 1);
        assert_eq!(s.run("app"), want);
        fs::remove_file(s.path("work/app")).unwrap();
    }
    s.write("a.swift", "public func f1(_ x: Int) -> Int { x &+ 10 }\n");
    let edited = native();
    assert_ne!(edited, want);
    let said = s.explain(&args);
    assert!(said.contains("reused swiftc plan") && said.contains("compiled by Forge in"), "{said}");
    assert_eq!(queries(), 1);
    assert_eq!(s.run("app"), edited);
    // Force source, primary output and linker filelists, including spaces.
    s.write("sources.rsp", &sources.map(|f| format!("\"{f}\"\n")).concat());
    let args = ["--forge-mode=forge", "-O", "-wmo", "-driver-filelist-threshold", "0", "-emit-dependencies", "@sources.rsp", "-o", "listed"];
    let mut previous = String::new();
    for hit in [false, true] {
        let said = s.explain(&args);
        assert!(said.contains("compiled by Forge") && !said.contains("runs alone"), "{said}");
        assert_eq!(said.contains("reused swiftc plan"), hit, "{said}");
        assert_eq!(said.contains("from the store (compiled by Forge)"), hit, "{said}");
        assert_eq!(s.run("listed"), edited);
        let deps = fs::read_to_string(s.path("work/listed.d")).unwrap();
        let target = deps.split_once(" : ").unwrap().0;
        assert!(target.ends_with(".o") && !target.contains("<swift-object"), "{target}");
        assert_ne!(target, previous);
        previous = target.into();
        fs::remove_file(s.path("work/listed.d")).unwrap();
    }
    s.write("extra.swift", "public func extra() -> Int { 9 }\n");
    let listed = fs::read_to_string(s.path("work/sources.rsp")).unwrap();
    for list in [format!("{listed}extra.swift\n"), format!("extra.swift\n{listed}")] {
        s.write("sources.rsp", &list);
        let said = s.explain(&args);
        assert!(said.contains("discovered swiftc plan") && said.contains("compiled by Forge in"), "{said}");
        assert_eq!(s.run("listed"), edited);
    }
    let debug = s.explain(&["--forge-mode=forge", "-Onone", "-wmo", "@sources.rsp", "-o", "listed"]);
    assert!(!debug.contains("reused swiftc plan") && !debug.contains("from the store"), "{debug}");
    assert_eq!(s.run("listed"), edited);
    assert!(s.left().is_empty());
}

#[test]
fn wmo_maps_restore_the_exact_module_dependencies_and_diagnostics() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("wmo-outputs");
    let sources = nine_sources(&s);
    let dir = s.path("work/out");
    let reset = || {
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
    };
    let snapshot = || files_of(&dir).into_iter().map(|p| (p.clone(), fs::read(p).unwrap())).collect::<Vec<_>>();
    let flags = ["-O", "-wmo", "-module-name", "App", "-c", "-o", "out/App.o", "-emit-dependencies", "-serialize-diagnostics",
        "-emit-module", "-emit-module-path", "out/App.swiftmodule", "-swift-version", "6"];
    for more in [&[][..], &["-enable-library-evolution", "-emit-module-interface-path", "out/App.swiftinterface"]] {
        let args = [&flags[..], more, &sources].concat();
        reset();
        let native = s.command(&swiftc).args(&args).output().unwrap();
        assert!(native.status.success(), "{}", text(&native.stderr));
        let want = snapshot();
        for ext in ["d", "dia", "swiftmodule", "swiftdoc", "swiftsourceinfo", "abi.json"] {
            assert!(dir.join(format!("App.{ext}")).is_file(), "{ext}");
        }
        if !more.is_empty() {
            assert!(dir.join("App.swiftinterface").is_file() && dir.join("App.private.swiftinterface").is_file());
        }
        let mut first = Vec::new();
        for hit in [false, true] {
            reset();
            let said = s.explain(&[&["--forge-mode=forge"][..], &args].concat());
            assert_eq!(said.contains("from the store (compiled by Forge)"), hit, "{said}");
            assert_eq!(said.contains("swiftc wrote the IR"), !hit, "{said}");
            assert_eq!(said.contains("reused swiftc plan"), hit, "{said}");
            let got = snapshot();
            assert_eq!(got.len(), want.len(), "{said}");
            for ((path, bytes), (expected, native)) in got.iter().zip(&want) {
                assert_eq!(path, expected);
                if !path.ends_with("App.o") {
                    assert!(bytes == native, "{} differs from swiftc", path.display());
                }
            }
            if hit {
                assert!(first == got, "the restored output set changed");
            }
            first = got;
        }
    }
}

#[test]
fn a_named_wmo_plan_tracks_the_current_object_directory() {
    let Some(_) = swiftc() else { return };
    let s = Scratch::new("wmo-destination");
    let work = s.path("work");
    let source = "@_cdecl(\"answer\") public func answer() -> Int32 { value() &+ 2 }\n";
    s.write("Input.swift", source);
    s.write("Input.h", "static inline int value(void) { return 40; }\n");
    let build = |name: &str, module: &str| {
        let path = work.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let log = s.explain(&[
            "--forge-frontend",
            "/usr/bin/swiftc",
            "--forge-mode=forge",
            "-wmo",
            "-c",
            "-module-name",
            module,
            "-O",
            "-parse-as-library",
            "-import-objc-header",
            "Input.h",
            "Input.swift",
            "-o",
            path.to_str().unwrap(),
        ]);
        (log, fs::read(path).unwrap())
    };
    let (fresh, a) = build("a/App.o", "App");
    assert!(fresh.contains("discovered swiftc plan") && fresh.contains("stored"), "{fresh}");
    s.write("a/App.o", "old destination");
    let (hit, b) = build("b/App.o", "App");
    assert!(hit.contains("reused swiftc plan") && hit.contains("from the store"), "{hit}");
    assert_eq!(a, b);
    s.write("Input.h", "static inline int value(void) { return 41; }\n");
    let (edited, c) = build("c/App.o", "App");
    assert!(edited.contains("reused swiftc plan") && edited.contains("compiled by Forge in"), "{edited}");
    assert_ne!(b, c);
    assert_eq!(fs::read(work.join("a/App.o")).unwrap(), b"old destination");
    assert_eq!(fs::read(work.join("b/App.o")).unwrap(), b);
    for (name, module) in [("d/Other.o", "App"), ("e/App.o", "Other")] {
        let (log, _) = build(name, module);
        assert!(log.contains("discovered swiftc plan"), "{log}");
    }
}

#[test]
fn driver_plan_is_bound_to_the_request_and_build_and_rejects_corruption() {
    let Some((s, swiftc, object)) = with_plan("plan-key") else { return };
    let driver = PLANNING.replace("Swift version 6.4 (fake)", "Swift version 6.4 ($BUILD)")
        .replace("    for a in", "    echo query >> \"$HOME/queries\"\n    for a in");
    common::write_executable(Path::new(&swiftc), &driver);
    let build = |args: &[&str], env: &[(&str, &str)], hit: bool| {
        let queries = || fs::read_to_string(s.path("home/queries")).unwrap_or_default().lines().count();
        let n = queries();
        let out = s.forge(&[&["--forge-mode=cache", "--forge-explain", "--forge-frontend", &swiftc, "-O", "-c"][..], args].concat(),
            &[&[("FAKE_OBJECT", object.as_str())][..], env].concat());
        let said = text(&out.stderr);
        assert!(out.status.success(), "{said}");
        assert_eq!(said.contains("reused swiftc plan"), hit, "{args:?} {said}");
        assert_eq!(queries() - n, usize::from(!hit), "{args:?} {said}");
        said
    };
    let args = ["k.swift"];
    build(&args, &[], false);
    build(&args, &[], true);
    let manifest = files_of(&s.path("store/v2/units")).pop().unwrap();
    let contents = fs::read_to_string(&manifest).unwrap();
    let wrong = contents.replace("SWIFT_OBJECT_BY\tswiftc", "SWIFT_OBJECT_BY\tForge");
    assert_ne!(contents, wrong);
    fs::write(manifest, wrong).unwrap();
    let said = build(&args, &[], true);
    assert!(said.contains("compiled by swiftc in") && !said.contains("from the store"), "{said}");
    let files = files_of(&s.path("store/v2/direct"));
    assert_eq!(files.len(), 1);
    let record = fs::read_to_string(&files[0]).unwrap();
    fs::write(&files[0], record.replace("swift-frontend", "missing")).unwrap();
    build(&args, &[], false);
    build(&args, &[], true);
    fs::write(&files[0], "{truncated").unwrap();
    build(&args, &[], false);
    for more in ["-Osize", "-DDEBUG", "-enable-library-evolution"] {
        build(&[more, "k.swift"], &[], false);
    }
    for (option, value) in [("-sdk", "other"), ("-target", "arm64-apple-macosx13.0"), ("-module-name", "other"), ("-L", "lib")] {
        build(&[option, value, "k.swift"], &[], false);
    }
    for var in ["TOOLCHAINS", "RC_DEBUG_OPTIONS", "RC_DEBUG_PREFIX_MAP", "RC_XBS", "RC_BASE_PROJECT_NAME"] {
        let value = if var == "TOOLCHAINS" { "swift" } else { "1" };
        for _ in 0..2 {
            build(&args, &[(var, value)], false);
        }
    }
    for var in ["SDKROOT", "DEVELOPER_DIR", "MACOSX_DEPLOYMENT_TARGET", "SWIFT_FLAGS"] {
        build(&args, &[(var, "other")], false);
    }
    s.write("renamed.swift", "public let k = 1\n");
    build(&["renamed.swift"], &[], false);
    s.write("k.swift", "import Swift\npublic let k = 2\n");
    build(&args, &[], false);
    fs::write(s.path("tc/sdk/SDKSettings.json"), "{\"Version\":2}").unwrap();
    build(&args, &[], false);
    let said = build(&args, &[("BUILD", "different")], false);
    assert!(said.contains("compiled by swiftc in"), "{said}");
    build(&args, &[("BUILD", "different")], true);
    common::write_executable(Path::new(&swiftc), &format!("{driver}# new compiler\n"));
    build(&args, &[("BUILD", "different")], false);
}

#[test]
fn simultaneous_plan_writers_publish_a_complete_record() {
    let Some((s, swiftc, object)) = with_plan("race") else { return };
    let launch = || s.command(FORGE).args(["swiftc", "--forge-mode=cache", "--forge-explain", "--forge-frontend", &swiftc, "-O", "-c", "k.swift"])
        .env("FAKE_OBJECT", &object).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let children: Vec<_> = (0..6).map(|_| launch()).collect();
    for child in children {
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success() && !text(&out.stderr).contains("runs alone"), "{}", text(&out.stderr));
    }
    let out = launch().wait_with_output().unwrap();
    let said = text(&out.stderr);
    assert!(out.status.success() && said.contains("reused swiftc plan") && said.contains("from the store (compiled by swiftc)"), "{said}");
    assert_eq!(files_of(&s.path("store/v2/direct")).len(), 1);
    assert_eq!(fs::read(s.path("work/k.o")).unwrap(), fs::read(object).unwrap());
    assert!(s.left().is_empty());
}

#[test]
fn incremental_noop_and_edit_leave_dirty_file_selection_to_swift() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("incremental");
    s.write("main.swift", "print(value())\n");
    s.write("map.json", r#"{
        "main.swift":{"object":"out/main.o","dependencies":"out/main.d","swift-dependencies":"out/main.swiftdeps"},
        "value.swift":{"object":"out/value.o","dependencies":"out/value.d","swift-dependencies":"out/value.swiftdeps"},
        "":{"swift-dependencies":"out/all.swiftdeps"}
    }"#);
    let args = ["-O", "-incremental", "-enable-batch-mode", "-j2", "-driver-filelist-threshold", "0", "-emit-dependencies", "-output-file-map", "map.json",
        "-module-name", "Inc", "-c", "main.swift", "value.swift"];
    let exercise = |forge: bool| {
        let _ = fs::remove_dir_all(s.path("work/out"));
        fs::create_dir(s.path("work/out")).unwrap();
        let write = |n| s.write("value.swift", &format!("@inline(never) func value() -> Int {{ {n} }}\n"));
        let compile = || {
            if forge {
                let said = s.explain(&[&["--forge-mode=forge"][..], &args].concat());
                assert!(said.contains("swiftc runs, with Forge's frontend") && !said.contains("swiftc plan") && !said.contains("swiftc compiles"), "{said}");
            } else {
                assert!(s.command(&swiftc).args(args).status().unwrap().success());
            }
            ["main.o", "value.o"].map(|file| fs::metadata(s.path("work/out").join(file)).unwrap().modified().unwrap())
        };
        let run = || {
            assert!(s.command(&swiftc).args(["out/main.o", "out/value.o", "-o", "app"]).status().unwrap().success());
            s.run("app")
        };
        write(42);
        let first = compile();
        let before = run();
        assert_eq!(first, compile(), "a no-op rewrote objects");
        write(43);
        let last = compile();
        (before, run(), [first[0] != last[0], first[1] != last[1]])
    };
    let native = exercise(false);
    assert_eq!(native.0.0, "42\n");
    assert_eq!(native.1.0, "43\n");
    assert_eq!(native.2, [false, true]);
    assert_eq!(exercise(true), native);
}

/// Modules, dependency files, output file maps, batches, several threads: the
/// driver writes what it does with its own frontend, to the byte, but the
/// objects, which are Forge's. Then all of it comes from the store.
#[test]
fn what_a_build_system_asks_of_swiftc() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("driver");
    let sources = ["main.swift", "shapes.swift", "a b.swift"];
    s.write("main.swift", "print(area(of: [.square(3), .circle(2)]), await later(4))\n");
    s.write("shapes.swift", "public enum Shape { case square(Double), circle(Double) }\npublic func area(of all: [Shape]) -> Double { all.map { switch $0 { case .square(let a): a * a; case .circle(let r): r * r * 3 } }.reduce(0, +) }\n");
    s.write("a b.swift", "public func later(_ n: Int) async -> Int { await Task.yield(); let unused = 1; return n * 2 }\n");
    let entry = |name: &str| {
        let stem = name.trim_end_matches(".swift");
        format!(r#""{name}": {{"object": "out/{stem}.o", "dependencies": "out/{stem}.d", "swift-dependencies": "out/{stem}.swiftdeps", "diagnostics": "out/{stem}.dia"}}"#)
    };
    s.write("map.json", &format!("{{{}, \"\": {{\"swift-dependencies\": \"out/all.swiftdeps\", \"dependencies\": \"out/all.d\"}}}}", sources.map(entry).join(", ")));
    let common = ["-module-name", "prog", "-O", "-emit-module", "-emit-module-path", "out/prog.swiftmodule", "-output-file-map", "map.json", "-emit-dependencies", "-serialize-diagnostics", "-c"];
    for more in [&["-wmo", "-num-threads", "2"][..], &["-incremental", "-enable-batch-mode", "-j2"], &["-j1", "-disable-batch-mode", "-parseable-output"]] {
        let mut args: Vec<&str> = [&common[..], more, &sources].concat();
        let build = |forge: Option<&str>| {
            let _ = fs::remove_dir_all(s.path("work/out"));
            fs::create_dir(s.path("work/out")).unwrap();
            let out = match forge {
                None => s.command(&swiftc).args(&args).output().unwrap(),
                Some(mode) => s.forge(&[&["--forge-explain", mode][..], &args].concat(), &[]),
            };
            assert!(out.status.success(), "{args:?} {}", text(&out.stderr));
            let files: Vec<(PathBuf, Vec<u8>)> = files_of(&s.path("work/out")).into_iter().map(|f| (f.clone(), fs::read(f).unwrap())).collect();
            (files, text(&out.stderr))
        };
        let (stock, _) = build(None);
        let mut forged = Vec::new();
        for what in ["compiled by Forge in", "from the store"] {
            let (files, said) = build(Some("--forge-mode=forge"));
            assert!(said.contains("swiftc runs, with Forge's frontend: ") && said.contains(what), "{more:?} {said}");
            assert!(!said.contains("swiftc compiles") && !said.contains("not stored"), "{more:?} {said}");
            assert!(said.contains("initialization of immutable value 'unused'"), "{said}");
            assert_eq!(files.iter().map(|f| &f.0).collect::<Vec<_>>(), stock.iter().map(|f| &f.0).collect::<Vec<_>>(), "{more:?}");
            for ((path, got), (_, want)) in files.iter().zip(&stock) {
                let kind = path.extension().and_then(OsStr::to_str).unwrap();
                // (The driver's own record of an incremental build has times.)
                if ["swiftmodule", "swiftdoc", "d", "dia"].contains(&kind) {
                    assert!(got == want, "{more:?}: {} differs", path.display());
                }
            }
            let objects: Vec<_> = files.into_iter().filter(|f| f.0.extension() == Some(OsStr::new("o"))).collect();
            if what == "from the store" {
                assert!(objects == forged, "the store gave other objects");
            }
            forged = objects;
        }
        assert_eq!(forged.len(), 3);
        // The objects make a program.
        args = vec!["out/main.o", "out/shapes.o", "out/a b.o", "-o", "app"];
        assert!(s.command(&swiftc).args(args).status().unwrap().success());
        assert_eq!(s.run("app"), ("21.0 8\n".into(), Some(0), None));
    }
    assert_eq!(s.left(), [""; 0]);
}

/// The frontend's errors are what the driver gives, and leave nothing in the store.
#[test]
fn errors_in_a_plan_that_stays_the_driver_s() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("driver-errors");
    s.write("bad.swift", "public func f() -> Int { let x: Int = \"text\"; return y }\n");
    for more in [&["-wmo", "-num-threads", "2"][..], &["-emit-module", "-emit-module-path", "m.swiftmodule"]] {
        let args = [&["-O", "-module-name", "m", "-c", "bad.swift"][..], more].concat();
        let stock = s.command(&swiftc).args(&args).output().unwrap();
        for mode in ["--forge-mode=forge", "--forge-mode=cache"] {
            let forge = s.forge(&[&[mode][..], &args].concat(), &[]);
            assert_eq!(forge.status.code(), stock.status.code());
            assert!(!stock.status.success() && text(&forge.stderr) == text(&stock.stderr), "{}\n{}", text(&forge.stderr), text(&stock.stderr));
        }
    }
    assert!(!s.path("work/bad.o").exists());
    assert_eq!(s.left(), [""; 0]);
}

// ---------------------------------------------------------------- SwiftPM

/// Any other command of swift's, and a build that is not optimized: swift's
/// own arguments, output and end.
#[test]
fn other_swift_commands_pass_through() {
    let (s, _) = with_fake("swift");
    let swift = s.path("bin/swift");
    common::write_executable(&swift, FAKE);
    let bin = ("FORGE_SWIFT_BIN", s.path("bin/swiftc").to_string_lossy().into_owned());
    for args in [
        &["--version"][..],
        &["package", "describe", "-c", "release"],
        &["package", "clean"],
        &["build"],
        &["build", "-c", "debug"],
        &["build", "-c", "release", "--toolchain", "/t"],
        &["test", "--filter", "release"],
        &["run", "app", "-c", "release"],
        &["repl"],
        &["script.swift", "-c", "release"],
        &[],
    ] {
        for end in ["3", "term"] {
            let _ = fs::remove_file(s.path("log"));
            let out = s.command(FORGE).arg("swift").args(args).envs([("FAKE_EXIT", end), ("FORGE_SWIFT", "forge"), (bin.0, &bin.1)]).output().unwrap();
            let ended = if end == "term" { out.status.signal() == Some(libc::SIGTERM) } else { out.status.code() == Some(3) };
            assert!(ended && out.stderr.is_empty(), "{args:?} {:?} {}", out.status, text(&out.stderr));
            assert_eq!(s.runs(), [args]);
        }
    }
    // What names another compiler is not Forge's to change.
    let off = s.command(FORGE).args(["swift", "--forge-mode=off", "--forge-explain", "--forge-frontend", swift.to_str().unwrap(), "build", "-c", "release"]).output().unwrap();
    assert!(off.status.success() && text(&off.stderr).contains("swift runs alone: mode off"), "{}", text(&off.stderr));
    let exec = s.command(FORGE).args(["swift", "--forge-explain", "build", "-c", "release"]).envs([("SWIFT_EXEC", "/else"), (bin.0, &bin.1)]).output().unwrap();
    if cfg!(target_os = "macos") {
        assert!(exec.status.success() && text(&exec.stderr).contains("SWIFT_EXEC names the compiler"), "{}", text(&exec.stderr));
    }
    assert!(!s.path("store").exists() && !s.path("forge-home").exists());
    let help = s.command(FORGE).args(["swift", "--forge-help"]).output().unwrap();
    assert!(help.status.success() && text(&help.stdout).contains("usage: forge swift "));
}

/// A script named `swift` or `swiftc`, first on PATH, that runs forge: the next
/// one on PATH is run, once, and with none left nothing is.
#[test]
fn scripts_that_run_forge_do_not_run_for_ever() {
    let s = Scratch::new("loop");
    for (name, args) in [("swift", &["build", "-c", "release"][..]), ("swift", &["--version"]), ("swiftc", &["-O", "-c", "k.swift"]), ("swiftc", &["--version"])] {
        for more in ["", " --more", " $(/usr/bin/true)"] {
            for dir in ["first", "second", "compiler"] {
                fs::create_dir_all(s.path(dir)).unwrap();
                // (It would end after 30 passes.)
                let script = format!(
                    "#!/bin/sh\necho pass >> \"$LOG.passes\"\n[ $(/usr/bin/wc -l < \"$LOG.passes\") -gt 30 ] && exit 99\nexec \"{FORGE}\" {name} \"$@\"{more}\n"
                );
                common::write_executable(&s.path(dir).join(name), if dir == "compiler" { FAKE } else { &script });
            }
            let run = |dirs: &[&str], envs: &[(&str, &str)]| {
                let _ = fs::remove_file(s.path("log"));
                let _ = fs::remove_file(s.path("log.passes"));
                let path = std::env::join_paths(dirs.iter().map(|dir| s.path(dir))).unwrap();
                let first = s.path(dirs[0]).join(name);
                let out = s.command(first).args(args).env("PATH", path).env("FAKE_EXIT", "3").envs(envs.iter().copied()).output().unwrap();
                (out.status.code(), text(&out.stderr), s.runs())
            };
            let (code, said, runs) = run(&["first", "second", "compiler"], &[]);
            assert_eq!(code, Some(3), "{name} {args:?}{more}: {said}");
            assert!(runs.last().unwrap().starts_with(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()), "{runs:?}");
            let named = s.path("first").join("swiftc");
            let (code, said, _) = run(&["first", "compiler"], &[("FORGE_SWIFT_BIN", named.to_str().unwrap())]);
            assert_eq!(code, Some(3), "{name} {args:?}{more}: {said}");
            let (code, said, runs) = run(&["first", "second"], &[]);
            assert_eq!(code, Some(127), "{name} {args:?}{more}: {said}");
            assert!(said.contains(&format!("runs `forge {name}` again")) && said.contains("--forge-frontend") && runs.is_empty(), "{said}");
        }
    }
}

/// The launcher supplies CPATH only to its children. Collect after the
/// frontend exits, while the parent driver still owns the module paths.
#[test]
fn launcher_modules_survive_collection_until_the_driver_exits() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("gc-launcher");
    fs::create_dir_all(s.path("inc/Hidden")).unwrap();
    fs::write(s.path("inc/Hidden/module.modulemap"), "module Hidden { header \"hidden.h\" export * }\n").unwrap();
    fs::write(s.path("inc/Hidden/hidden.h"), "static inline int hidden(void) { return 42; }\n").unwrap();
    s.write("main.swift", "import Hidden\nprint(hidden())\n");
    let launcher = s.path("bin/launcher");
    common::write_executable(&launcher, r#"#!/bin/sh
set -e
export CPATH="$HEADERS"
"$DRIVER" "$@"
case " $* " in
    *" -driver-use-frontend-path "*)
        cache="$FORGE_HOME/cache/swift-modules"
        pcm=$(find "$cache" -name '*.pcm' -print -quit)
        test -n "$pcm"
        "$FORGE" store gc --max-size 0
        test -f "$pcm";;
esac
"#);
    let build = |subcommand: &str, driver: &Path, args: &[&str]| {
        let out = s.command(FORGE).arg(subcommand).arg("--forge-frontend").arg(&launcher)
            .args(args).env("DRIVER", driver).env("HEADERS", s.path("inc")).env("FORGE", FORGE)
            .output().unwrap();
        let log = text(&out.stdout) + &text(&out.stderr);
        assert!(out.status.success() && log.contains("skipped busy swift-modules cache"), "{args:?}: {log}");
    };
    build("swiftc", &swiftc, &["-O", "-emit-executable", "-emit-module", "-module-name", "main", "main.swift", "-o", "app"]);
    assert_eq!(s.run("app").0, "42\n");
    if swiftpm(&s) {
        s.write("Package.swift", "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"P\", targets: [.executableTarget(name: \"app\")])\n");
        fs::create_dir_all(s.path("work/Sources/app")).unwrap();
        s.write("Sources/app/main.swift", "print(42)\n");
        build("swift", &swiftc.with_file_name("swift"), &["build", "-c", "release", "--build-system", "native"]);
    }
    let out = s.command(FORGE).args(["store", "gc", "--max-size", "0"]).output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(fs::read_dir(s.path("forge-home/cache/swift-modules")).unwrap().count(), 0);
}

/// A module that only a directory of `CPATH` has, which the launcher of swift
/// sets as Xcode's do: the compiler finds it under forge too, and an edit of
/// its header is seen.
#[test]
fn modules_that_the_launcher_of_swift_has_found() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("launcher");
    fs::create_dir_all(s.path("inc/Hidden")).unwrap();
    fs::write(s.path("inc/Hidden/module.modulemap"), "module Hidden { header \"hidden.h\" export * }\n").unwrap();
    let header = |n: u32| fs::write(s.path("inc/Hidden/hidden.h"), format!("static inline int hidden(void) {{ return {n}; }}\n")).unwrap();
    for (name, program) in [("swiftc", swiftc.clone()), ("swift", swiftc.with_file_name("swift"))] {
        let script = format!("#!/bin/sh\nCPATH='{}' exec '{}' \"$@\"\n", s.path("inc").display(), program.display());
        fs::create_dir_all(s.path("bin")).unwrap();
        common::write_executable(&s.path("bin").join(name), &script);
    }
    let launcher = s.path("bin/swiftc").to_string_lossy().into_owned();
    let main = "import Hidden\nprint(hidden())\n";
    s.write("main.swift", main);
    for mode in ["--forge-mode=cache", "--forge-mode=forge"] {
        for more in [&[][..], &["-emit-module", "-emit-module-path", "main.swiftmodule", "-emit-executable"]] {
            let mut seen = String::new();
            for n in [1, 1, 2] {
                header(n);
                let args = [&["--forge-explain", mode, "--forge-frontend", &launcher, "-O", "-module-name", "main", "main.swift", "-o", "app"][..], more].concat();
                let out = s.forge(&args, &[]);
                assert!(out.status.success(), "{args:?} {}", text(&out.stderr));
                assert_eq!(s.run("app").0, format!("{n}\n"), "{args:?} {}", text(&out.stderr));
                seen += &text(&out.stderr);
            }
            assert!(more.is_empty() || seen.matches("from the store").count() <= 1, "{seen}");
        }
    }
    if !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "pkg", None);
    fs::create_dir_all(pkg.dir.join("Sources/app")).unwrap();
    fs::write(pkg.dir.join("Package.swift"), "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"P\", platforms: [.macOS(.v14)], targets: [.executableTarget(name: \"app\")])\n").unwrap();
    fs::write(pkg.dir.join("Sources/app/main.swift"), main).unwrap();
    header(3);
    let swift = s.path("bin/swift");
    let (said, printed) = pkg.forge(&["--forge-frontend", swift.to_str().unwrap(), "run", "-c", "release", "--build-system", "native", "app"]);
    assert!(said.contains("app: compiled by Forge in") && printed == "3\n", "{said}{printed}");
}

/// A package in `work/<name>`, and `swift` next to the swiftc of this Mac.
struct Package<'a> {
    s: &'a Scratch,
    dir: PathBuf,
}

impl Package<'_> {
    fn new<'a>(s: &'a Scratch, name: &str, from: Option<&Path>) -> Package<'a> {
        fn copy(from: &Path, to: &Path) {
            fs::create_dir_all(to).unwrap();
            for entry in fs::read_dir(from).unwrap().map(|e| e.unwrap()) {
                let to = to.join(entry.file_name());
                if entry.path().is_dir() { copy(&entry.path(), &to) } else { fs::copy(entry.path(), &to).map(drop).unwrap() }
            }
        }
        let dir = s.path("work").join(name);
        fs::create_dir_all(&dir).unwrap();
        if let Some(from) = from {
            copy(from, &dir);
        }
        Package { s, dir }
    }

    fn swift(&self, program: &str, args: &[&str]) -> Output {
        let mut cmd = self.s.command(program);
        cmd.current_dir(&self.dir).args(args);
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{args:?}: {:?}\n{}\n{}", out.status, text(&out.stdout), text(&out.stderr));
        out
    }

    /// `forge swift --forge-explain`, and what it said.
    fn forge(&self, args: &[&str]) -> (String, String) {
        let out = self.swift(FORGE, &[&["swift", "--forge-explain"], args].concat());
        let said = text(&out.stderr);
        (said.lines().filter(|l| l.starts_with("forge swift: ")).map(|l| format!("{l}\n")).collect(), text(&out.stdout))
    }

    fn product(&self, system: &str, name: &str) -> PathBuf {
        let bin = text(&self.swift("swift", &["build", "-c", "release", "--build-system", system, "--show-bin-path"]).stdout);
        Path::new(bin.trim()).join(name)
    }

    fn run(&self, system: &str, name: &str) -> (String, Option<i32>, Option<i32>) {
        self.s.run(self.product(system, name).to_str().unwrap())
    }
}

/// Whether this toolchain's SwiftPM supports `--build-system swiftbuild`.
fn supports_swiftbuild(s: &Scratch) -> bool {
    let out = s.command("swift").args(["build", "--help"]).output();
    out.is_ok_and(|out| out.status.success() && text(&out.stdout).contains("swiftbuild"))
}

fn default_build_system(s: &Scratch) -> &'static str {
    if supports_swiftbuild(s) { "swiftbuild" } else { "native" }
}

/// Whether this Mac's swift builds packages at all: not in a sandbox, where
/// SwiftPM's own sandbox cannot start.
fn swiftpm(s: &Scratch) -> bool {
    let package = Package::new(s, "probe", None);
    fs::create_dir_all(package.dir.join("Sources/probe")).unwrap();
    fs::write(package.dir.join("Package.swift"), "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"probe\", targets: [.target(name: \"probe\")])\n").unwrap();
    fs::write(package.dir.join("Sources/probe/p.swift"), "").unwrap();
    let out = s.command("swift").current_dir(&package.dir).args(["package", "describe"]).output();
    let works = out.is_ok_and(|out| out.status.success());
    if !works {
        eprintln!("SwiftPM reads no package here: skipped");
    }
    works
}

#[test]
fn swiftpm_run_preserves_the_exit_status_of_a_program_that_handles_signals() {
    use std::os::unix::process::CommandExt;

    let s = Scratch::new("run-signals");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    s.write("Package.swift", "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"P\", targets: [.executableTarget(name: \"app\")])\n");
    fs::create_dir_all(s.path("work/Sources/app")).unwrap();
    s.write("Sources/app/main.swift", r#"
import Darwin
let sig = CommandLine.arguments.last == "int" ? SIGINT : SIGTERM
signal(sig) { _ in _exit(0) }
kill(0, sig)
exit(1)
"#);
    for (signal, options) in [("int", &[][..]), ("term", &["--forge-explain"][..])] {
        // Deliver the signal to the foreground group, as a terminal would.
        let out = s.command(FORGE).process_group(0).arg("swift").args(options)
            .args(["run", "-c", "release", "app", signal])
            .output().unwrap();
        let log = text(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{signal}: {:?}\n{log}", out.status);
        assert!(!log.contains("swift runs alone"), "{log}");
    }
}

/// The caller signals the original PID or its whole group. Keep the program
/// alive on stdin so collection and signal delivery both happen after exec.
#[test]
fn swiftpm_run_keeps_its_pid_and_lease_until_exit_or_sigkill() {
    use std::io::{BufRead, BufReader, Read};
    use std::os::unix::process::CommandExt;

    let s = Scratch::new("run-lease");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    s.write("Package.swift", "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"P\", targets: [.executableTarget(name: \"app\")])\n");
    fs::create_dir_all(s.path("work/Sources/app")).unwrap();
    s.write("Sources/app/main.swift", r#"
import Darwin
signal(SIGINT) { _ in _exit(7) }
signal(SIGQUIT) { _ in _exit(7) }
func count(_ sig: Int32) {
    var byte: UInt8 = 1
    _ = write(STDOUT_FILENO, &byte, 1)
}
signal(SIGTERM, count)
signal(SIGHUP, count)
alarm(15)
print(getpid())
fflush(nil)
_ = readLine()
"#);
    fs::create_dir(s.path("inc")).unwrap();
    let gc = || {
        let out = s.command(FORGE).args(["store", "gc", "--max-size", "0"]).output().unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        text(&out.stdout)
    };
    for signal in [libc::SIGINT, libc::SIGQUIT, libc::SIGTERM, libc::SIGHUP, libc::SIGKILL] {
        // Populate the shared cache even when SwiftPM builds explicit modules.
        let out = s.command(FORGE).env("CPATH", s.path("inc"))
            .args(["swiftc", "-O", "-emit-executable", "-emit-module", "-module-name", "main", "Sources/app/main.swift", "-o", "plain"])
            .output().unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        let pcm = files_of(&s.path("forge-home/cache/swift-modules")).into_iter().find(|p| p.extension().is_some_and(|e| e == "pcm")).unwrap();
        let group = matches!(signal, libc::SIGTERM | libc::SIGHUP);
        let mut cmd = s.command(FORGE);
        cmd.process_group(0).arg("swift");
        if matches!(signal, libc::SIGTERM | libc::SIGQUIT) {
            cmd.arg("--forge-explain");
        }
        let mut child = cmd.args(["run", "-c", "release", "app"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let input = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut ready = String::new();
        stdout.read_line(&mut ready).unwrap();
        let pid = child.id() as i32;
        assert_eq!(ready.trim(), pid.to_string());
        let log = gc();
        assert!(log.contains("skipped busy swift-modules cache") && pcm.is_file(), "{log}");
        let target = if group { -pid } else { pid };
        // SAFETY: the unreaped child leads a group of its own.
        assert_eq!(unsafe { libc::kill(target, signal) }, 0);
        if group {
            let mut first = [0];
            stdout.read_exact(&mut first).unwrap();
            assert_eq!(first, [1]);
            // Stay alive for another collection after handling the signal.
            assert!(gc().contains("skipped busy swift-modules cache"));
            drop(input);
        }
        let status = child.wait().unwrap();
        match signal {
            libc::SIGINT | libc::SIGQUIT => assert_eq!(status.code(), Some(7)),
            libc::SIGTERM | libc::SIGHUP => {
                assert!(status.success(), "{status}");
                assert!(stdout.fill_buf().unwrap().is_empty(), "signal {signal} delivered twice");
            }
            _ => assert_eq!(status.signal(), Some(libc::SIGKILL)),
        }
        let log = gc();
        assert!(!pcm.exists(), "{log}");
    }
}

/// A library with actors, task groups and C, and a program that uses it: what
/// SwiftPM's default build system makes of it with Forge, what a build from an
/// empty `.build` takes from the store, and what an edit makes again.
#[test]
fn swiftpm_builds_a_package_with_forge() {
    let s = Scratch::new("package");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let system = default_build_system(&s);
    let release = ["build", "-c", "release"];
    let stock = Package::new(&s, "stock", Some(&fixture("package")));
    let pkg = Package::new(&s, "a package", Some(&fixture("package")));
    stock.swift("swift", &release);
    let want = stock.run(system, "app");
    assert!(want.0.starts_with("[20, 0, 10]\nerror: missing(\"zz\")\n") && want.1 == Some(0), "{want:?}");

    let (said, _) = pkg.forge(&release);
    for module in ["Core", "app"] {
        assert!(said.contains(&format!("{module}: compiled by Forge in ")), "{said}");
    }
    assert!(!said.contains("swiftc compiles") && !said.contains("not stored"), "{said}");
    assert_eq!(pkg.run(system, "app"), want);
    // SwiftPM sees a package that is built.
    let (said, _) = pkg.forge(&release);
    assert_eq!(said, "forge swift: SwiftPM compiled no module\n");

    let binary = fs::read(pkg.product(system, "app")).unwrap();
    fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
    let (said, _) = pkg.forge(&release);
    for module in ["Core", "app"] {
        assert!(said.contains(&format!("{module}: from the store (")) && !said.contains("compiled by Forge in"), "{said}");
    }
    assert_eq!(pkg.run(system, "app"), want);
    if system == "swiftbuild" {
        assert!(fs::read(pkg.product(system, "app")).unwrap() == binary, "the same objects make the same program");
    }

    // An edit of the program leaves the library as it is.
    let main = pkg.dir.join("Sources/app/main.swift");
    fs::write(&main, format!("{}print(\"edited\")\n", fs::read_to_string(&main).unwrap())).unwrap();
    let (said, printed) = pkg.forge(&["run", "-c", "release", "app"]);
    assert!(said.contains("app: compiled by Forge in ") && !said.contains("Core:"), "{said}");
    assert_eq!(printed, want.0.clone() + "edited\n");

    // Debug information that is asked for is swiftc's.
    let (said, _) = pkg.forge(&["build", "-c", "release", "-Xswiftc", "-g"]);
    assert!(said.contains("Core: swiftc compiles: the debug information swiftc writes (-g)"), "{said}");
    assert_eq!(pkg.run(system, "app").0, want.0 + "edited\n");
    assert_eq!(s.left(), [""; 0]);
}

/// Headers that Clang reads on its own (`-include`) are in no module: an edit of
/// what one of them includes is seen, with the store full of the version before.
#[test]
fn swiftpm_sees_edits_of_headers_no_module_has() {
    let s = Scratch::new("package-include");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "pkg", None);
    let shim = pkg.dir.join("shim/Shim.h");
    let manifest = format!(
        "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"P\", platforms: [.macOS(.v14)], targets: [.target(name: \"CMap\"), .executableTarget(name: \"app\", dependencies: [\"CMap\"], swiftSettings: [.unsafeFlags([\"-Xcc\", \"-include\", \"-Xcc\", \"{}\"])])])\n",
        shim.display()
    );
    let write = |rel: &str, text: &str| {
        fs::create_dir_all(pkg.dir.join(rel).parent().unwrap()).unwrap();
        fs::write(pkg.dir.join(rel), text).unwrap();
    };
    write("Package.swift", &manifest);
    write("Sources/CMap/include/cmap.h", "extern inline int shim_value(void);\n");
    write("Sources/CMap/c.c", "");
    write("Sources/app/main.swift", "import CMap\nprint(shim_value())\n");
    write("shim/Shim.h", "#include \"inner.h\"\n");
    let inner = |n: u32| write("shim/inner.h", &format!("__attribute__((always_inline)) inline int shim_value(void) {{ return {n}; }}\n"));
    let system = default_build_system(&s);
    let mut all = String::new();
    for n in [1, 2, 1] {
        inner(n);
        if system != "swiftbuild" {
            let _ = fs::remove_dir_all(pkg.dir.join(".build"));
        }
        let (said, _) = pkg.forge(&["--forge-mode=cache", "build", "-c", "release"]);
        assert_eq!(pkg.run(system, "app").0, format!("{n}\n"), "{said}");
        all += &said;
    }
    assert_eq!(all.matches("app: not stored: -Xcc -include can give the compiler files that are not in the key").count(), 3, "{all}");
}

/// The store has every version of a C header's inline function, and gives the
/// one that is there: next to the module map, below it, or above it.
#[test]
fn swiftpm_sees_edits_of_inline_functions_in_c() {
    let s = Scratch::new("package-header");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "pkg", Some(&fixture("package")));
    let include = pkg.dir.join("Sources/CStuff/include");
    let header = fs::read_to_string(include.join("cstuff.h")).unwrap();
    let plain = "return x * 2;";
    assert!(header.contains(plain));
    let system = default_build_system(&s);
    let build = |text: &str, twice: &str, by: &str, expect_stored: bool| {
        fs::write(include.join("cstuff.h"), text).unwrap();
        if system != "swiftbuild" {
            let _ = fs::remove_dir_all(pkg.dir.join(".build"));
        }
        let (said, _) = pkg.forge(&["--forge-mode=cache", "build", "-c", "release"]);
        assert!(said.contains(&format!("Core: {by}")), "{said}");
        assert_eq!(!said.contains("not stored"), expect_stored, "{said}");
        let printed = pkg.run(system, "app").0;
        assert!(printed.contains(&format!(" {twice}\n")), "{twice}: {printed}{said}");
    };
    build(&header, "42", "compiled by swiftc", true);
    build(&header.replace(plain, "return x * 3;"), "63", "compiled by swiftc", true);
    build(&header, "42", "from the store", true);
    // With a module map of the package's own, and the function in other files.
    fs::write(include.join("module.modulemap"), "module CStuff { header \"cstuff.h\" export * }\n").unwrap();
    fs::create_dir(include.join("sub")).unwrap();
    for (rel, factor) in [("sub/deep.h", 4), ("../above.h", 6)] {
        let text = header.replace(plain, "return factor(x);").replace("#include <stdint.h>\n", &format!("#include <stdint.h>\n#include \"{rel}\"\n"));
        // Without explicit Clang modules (native SwiftPM), headers outside the
        // target include root are conservatively kept out of the store.
        let stored = system == "swiftbuild" || !rel.starts_with("..");
        for factor in [factor, factor + 1] {
            fs::write(include.join(rel), format!("static inline int factor(int x) {{ return x * {factor}; }}\n")).unwrap();
            build(&text, &(21 * factor).to_string(), "compiled by swiftc", stored);
        }
    }
}

/// A `-D` of Swift's and one of C's change what the store gives.
#[test]
fn swiftpm_sees_other_defines() {
    let s = Scratch::new("package-defines");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "pkg", Some(&fixture("package")));
    let edit = |rel: &str, from: &str, to: &str| {
        let text = fs::read_to_string(pkg.dir.join(rel)).unwrap();
        assert!(text.contains(from));
        fs::write(pkg.dir.join(rel), text.replace(from, to)).unwrap();
    };
    edit("Sources/CStuff/include/cstuff.h", "return x * 2;", "return x * FACTOR;");
    edit("Sources/CStuff/include/cstuff.h", "#include <stdint.h>", "#include <stdint.h>\n#ifndef FACTOR\n#define FACTOR 2\n#endif");
    edit("Sources/Core/Store.swift", "cstuff_twice(x) }", "\n#if LOUD\n-cstuff_twice(x)\n#else\ncstuff_twice(x)\n#endif\n}");
    let system = default_build_system(&s);
    for (flags, twice, stored) in [
        (&[][..], "42", false),
        (&["-Xcc", "-DFACTOR=5"], "105", false),
        (&["-Xcc", "-DFACTOR=6"], "126", false),
        (&["-Xswiftc", "-DLOUD"], "-42", false),
        (&["-Xcc", "-DFACTOR=5"], "105", true),
        (&[], "42", true),
    ] {
        if system != "swiftbuild" {
            let _ = fs::remove_dir_all(pkg.dir.join(".build"));
        }
        let (said, _) = pkg.forge(&[&["--forge-mode=cache", "build", "-c", "release"], flags].concat());
        assert!(said.contains(if stored { "Core: from the store" } else { "Core: compiled by swiftc" }) && !said.contains("not stored"), "{flags:?} {said}");
        let printed = pkg.run(system, "app").0;
        assert!(printed.contains(&format!(" {twice}\n")), "{flags:?}: {printed}{said}");
    }
}

/// XCTest and Swift Testing run against Forge's code.
#[test]
fn swiftpm_tests_a_package_with_forge() {
    let s = Scratch::new("package-tests");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "pkg", Some(&fixture("package")));
    let (said, printed) = pkg.forge(&["test", "-c", "release", "-Xswiftc", "-enable-testing"]);
    for module in ["Core", "CoreTests", "CoreSwiftTests"] {
        assert!(said.contains(&format!("{module}: compiled by Forge in ")), "{said}");
    }
    assert!(!said.contains("swiftc compiles"), "{said}");
    assert!(
        printed.contains("Test run with 3 tests in 1 suite passed") || printed.contains("Test run with 3 tests passed"),
        "{printed}"
    );
    // A test that fails ends the command as swift does.
    let test = pkg.dir.join("Tests/CoreTests/CoreTests.swift");
    fs::write(&test, fs::read_to_string(&test).unwrap().replace("m.trace, 6", "m.trace, 7")).unwrap();
    let mut cmd = s.command(FORGE);
    cmd.current_dir(&pkg.dir).env("FORGE_SWIFT", "forge");
    let out = cmd.args(["swift", "test", "-c", "release", "-Xswiftc", "-enable-testing", "--filter", "CoreTests"]).output().unwrap();
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!((text(&out.stdout) + &text(&out.stderr)).contains("with 1 failure"), "{}{}", text(&out.stdout), text(&out.stderr));
}

const MIX: &[(&str, &str)] = &[
    ("Package.swift", "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"Mix\", platforms: [.macOS(.v14)], products: [.library(name: \"Mix\", type: .static, targets: [\"Mix\"])], targets: [.target(name: \"Mix\")])\n"),
    ("Sources/Mix/mix.swift", "@_cdecl(\"sw_mix\") public func mix(_ a: Int, _ b: Int) -> Int { a &* 31 &+ (b ^ 5) }\n"),
    ("Sources/Mix/more.swift", "@_cdecl(\"sw_more\") public func more(_ a: Int) -> Int { Array(0..<a).map { \"\\($0)\".count }.reduce(0, +) }\n"),
];

/// The other build system (`native`), whose static libraries keep Forge's IR:
/// the link-time optimization of C, and of Rust, inlines the Swift in them.
#[test]
fn programs_in_c_and_rust_inline_a_swift_package() {
    let s = Scratch::new("package-lto");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "mix", None);
    for (rel, source) in MIX {
        fs::create_dir_all(pkg.dir.join(rel).parent().unwrap()).unwrap();
        fs::write(pkg.dir.join(rel), source).unwrap();
    }
    let (said, _) = pkg.forge(&["build", "-c", "release", "--build-system", "native"]);
    assert!(said.contains("Mix: compiled by Forge in ") && !said.contains("swiftc compiles"), "{said}");
    let library = pkg.product("native", "libMix.a");
    let sdk = text(&s.command("xcrun").arg("--show-sdk-path").output().unwrap().stdout);
    let swift = format!("{}/usr/lib/swift", sdk.trim());
    let caller = |program: &str| {
        let code = text(&s.command("otool").args(["-tV", program]).output().unwrap().stdout);
        let body = code.split("_caller:\n").nth(1).expect("no caller");
        body.lines().take_while(|line| !line.ends_with(':')).map(|line| format!("{line}\n")).collect::<String>()
    };

    s.write("main.c", "#include <stdio.h>\nlong sw_mix(long a, long b);\nlong sw_more(long a);\n__attribute__((noinline)) long caller(long a) { return sw_mix(a, 7) + 1; }\nint main(void) { printf(\"%ld %ld\\n\", caller(5), sw_more(12)); }\n");
    let mut cmd = s.command(FORGE);
    cmd.args(["cc", "--forge-mode=forge", "--forge-explain", "-O2", "-flto", "main.c"]).arg(&library);
    let out = cmd.args([&format!("-L{swift}"), "-Wl,-rpath,/usr/lib/swift", "-o", "in_c"]).output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(s.run("in_c"), ("158 14\n".into(), Some(0), None));
    assert!(!caller("in_c").contains("_sw_mix"), "{}\n{}", caller("in_c"), text(&out.stderr));

    let Some(plugin) = plugin() else { return };
    let build = format!(
        "fn main() {{\n  println!(\"cargo:rustc-link-search=native={}\");\n  println!(\"cargo:rustc-link-lib=static=Mix\");\n  println!(\"cargo:rustc-link-search=native={swift}\");\n}}\n",
        library.parent().unwrap().display()
    );
    let files = [
        ("Cargo.toml", "[package]\nname = \"one\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\n[dependencies]\nsys = { path = \"sys\" }\n[profile.release]\nlto = true\n"),
        ("src/main.rs", "#[no_mangle] #[inline(never)] pub extern \"C\" fn caller(a: i64) -> i64 { unsafe { sys::sw_mix(a, 7) + 1 } }\nfn main() { unsafe { println!(\"{} {}\", caller(5), sys::sw_more(12)) } }\n"),
        ("sys/Cargo.toml", "[package]\nname = \"sys\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("sys/src/lib.rs", "extern \"C\" { pub fn sw_mix(a: i64, b: i64) -> i64; pub fn sw_more(a: i64) -> i64; }\n"),
        ("sys/build.rs", &build),
    ];
    write_crate(&s, &files);
    forge_build(&s, &plugin, &[]);
    assert_eq!(s.run("one/target/release/one"), ("158 14\n".into(), Some(0), None));
    assert!(!caller("one/target/release/one").contains("_sw_mix"), "{}", caller("one/target/release/one"));
}

/// The Forge plugin: `FORGE_BACKEND`, or the one built next to `forge`.
fn plugin() -> Option<PathBuf> {
    let name = if cfg!(target_os = "macos") { "librustc_codegen_forge.dylib" } else { "librustc_codegen_forge.so" };
    let named = std::env::var_os("FORGE_BACKEND").map(PathBuf::from);
    let found = named.or_else(|| Path::new(FORGE).parent().map(|dir| dir.join(name))).filter(|p| p.is_file());
    if found.is_none() {
        eprintln!("no Forge plugin: skipped");
    }
    found
}

/// `forge build --release` of the crate at `work/one`, from scratch.
fn forge_build(s: &Scratch, plugin: &Path, envs: &[(&str, &str)]) -> String {
    let _ = fs::remove_dir_all(s.path("work/one/target"));
    let mut cmd = s.command(FORGE);
    for name in ["HOME", "CARGO_HOME", "RUSTUP_HOME"] {
        if let Some(value) = std::env::var_os(name) {
            cmd.env(name, value);
        }
    }
    let out = cmd.args(["build", "--release", "--offline"]).current_dir(s.path("work/one")).env("FORGE_BACKEND", plugin).envs(envs.iter().copied()).output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    text(&out.stderr)
}

fn write_crate(s: &Scratch, files: &[(&str, &str)]) {
    for (rel, text) in files {
        let path = s.path("work/one").join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }
}

/// The settings of `forge swiftc` change nothing of a Rust build: its units
/// come from the store whatever they say.
#[test]
fn rust_builds_do_not_see_swift_s_settings() {
    let Some(plugin) = plugin() else { return };
    let s = Scratch::new("rust");
    let files = [
        ("Cargo.toml", "[package]\nname = \"one\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\n[profile.release]\nlto = true\n"),
        ("src/lib.rs", "pub fn f(x: u32) -> u32 { x.rotate_left(3) ^ 7 }\n"),
        ("src/main.rs", "fn main() { println!(\"{}\", one::f(5)); }\n"),
    ];
    write_crate(&s, &files);
    let said = forge_build(&s, &plugin, &[]);
    assert!(said.contains("0 units from the store, 2 compiled"), "{said}");
    for envs in [&[("FORGE_SWIFT", "forge"), ("FORGE_SWIFT_BIN", "/no/swiftc")][..], &[("FORGE_SWIFT", "off")], &[("FORGE_SWIFT_MODE", "cache")], &[]] {
        let said = forge_build(&s, &plugin, envs);
        assert!(said.contains("2 units from the store (") && said.contains(", 0 compiled"), "{envs:?} {said}");
    }
}

/// The whole-program step of a Rust build takes the Swift of a static library
/// that Forge compiled: a call of it inlines. What has metadata of its own (a
/// class, here) the linker links, and two modules make one object without the
/// linker's complaint.
#[test]
fn rust_s_whole_program_step_inlines_swift() {
    let (Some(_), Some(plugin)) = (swiftc(), plugin()) else { return };
    let s = Scratch::new("lto");
    s.write("kernels.swift", "@_cdecl(\"sw_mix\") public func mix(_ a: Int, _ b: Int) -> Int { a &* 31 &+ (b ^ 5) }\n@_cdecl(\"sw_show\") public func show(_ n: Int) { print(\"swift\", [n, 2].map { $0 * 3 }) }\n");
    s.write("more.swift", "@_cdecl(\"sw_more\") public func more(_ a: Int) -> Int { Array(0..<a).map { \"\\($0)\".count }.reduce(0, +) }\n");
    s.write("types.swift", "final class Words { var seen: [String: Int] = [:] }\n@_cdecl(\"sw_words\") public func words(_ n: Int) -> Int { let w = Words(); for i in 0..<n { w.seen[\"w\\(i % 5)\", default: 0] += i }; return w.seen.values.reduce(0, +) &+ w.seen.count }\n");
    let objects = ["kernels", "more", "types"].map(|name| {
        let (source, object) = (format!("{name}.swift"), format!("{name}.o"));
        let said = s.explain(&["--forge-mode=forge", "-O", "-parse-as-library", "-module-name", name, "-c", &source, "-o", &object]);
        assert!(said.contains("compiled by Forge"), "{said}");
        object
    });
    assert!(s.command("ar").arg("crs").arg("libsw.a").args(&objects).status().unwrap().success());
    let sdk = text(&s.command("xcrun").arg("--show-sdk-path").output().unwrap().stdout);
    let build = format!(
        "fn main() {{\n  println!(\"cargo:rustc-link-search=native={}\");\n  println!(\"cargo:rustc-link-lib=static=sw\");\n  println!(\"cargo:rustc-link-search=native={}/usr/lib/swift\");\n}}\n",
        s.path("work").display(),
        sdk.trim()
    );
    let files = [
        ("Cargo.toml", "[package]\nname = \"one\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\n[dependencies]\nsys = { path = \"sys\" }\n[profile.release]\nlto = true\n"),
        ("src/main.rs", "#[no_mangle] #[inline(never)] pub extern \"C\" fn rust_caller(a: i64) -> i64 { unsafe { sys::sw_mix(a, 7) + 1 } }\nfn main() { unsafe { println!(\"{} {} {}\", rust_caller(5), sys::sw_more(12), sys::sw_words(12)); sys::sw_show(4); } }\n"),
        ("sys/Cargo.toml", "[package]\nname = \"sys\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("sys/src/lib.rs", "extern \"C\" { pub fn sw_mix(a: i64, b: i64) -> i64; pub fn sw_more(a: i64) -> i64; pub fn sw_words(n: i64) -> i64; pub fn sw_show(n: i64); }\n"),
        ("sys/build.rs", &build),
    ];
    write_crate(&s, &files);
    for (envs, inlined) in [(&[][..], true), (&[("FORGE_LTO_NATIVE", "0")], false)] {
        let said = forge_build(&s, &plugin, envs);
        assert!(!said.contains("warning"), "{said}");
        assert_eq!(s.run("one/target/release/one"), ("158 14 71\nswift [12, 6]\n".into(), Some(0), None));
        let code = text(&s.command("otool").args(["-tV", "one/target/release/one"]).output().unwrap().stdout);
        let caller = code.split("_rust_caller:\n").nth(1).expect("no rust_caller").split(":\n").next().unwrap();
        assert_eq!(!caller.contains("_sw_mix"), inlined, "{caller}");
    }
}

/// The Linux driver produces the link response only after compiling. The
/// SDK-less cache still has to see every dependency outside the toolchain.
#[test]
fn sdkless_linux_objects_and_autolink_follow_the_current_build() {
    let Some((s, swiftc, object)) = with_plan("linux") else { return };
    let frontend = FRONTEND.replace(r#"cp "$FAKE_OBJECT" "$out""#, r#"[ "$out" = - ] && cat "$FAKE_OBJECT""#);
    common::write_executable(&s.path("tc/usr/bin/swift-frontend"), &frontend);
    let driver = r#"#!/bin/sh
root=$(cd "$(dirname "$0")" && pwd)
case "$1" in
  --version) echo 'Swift version 6.4 (test)' ;;
  '-###')
    out=k.o
    case " $* " in *" -c "*) ;; *) out=$TMPDIR/old.o ;; esac
    echo "$root/swift-frontend -frontend -c -primary-file k.swift -target x86_64-unknown-linux-gnu -O -module-name k -o $out"
    if [ "$out" != k.o ]; then
        echo "$root/swift-autolink-extract $out -o $TMPDIR/k.autolink"
        echo "$root/clang $out @$TMPDIR/k.autolink -o app"
    fi ;;
  *) echo driver-fallback >&2 ;;
esac
"#;
    common::write_executable(Path::new(&swiftc), driver);
    common::write_executable(
        &s.path("tc/usr/bin/swift-autolink-extract"),
        r#"#!/bin/sh
[ "$#" = 3 ] && [ -f "$1" ] && [ "$2" = -o ] || exit 2
case "$LIB" in broken) exit 1 ;; absent) exit 0 ;; esac
printf '%s %s\n' "$1" "$LIB" > "$3"
"#,
    );
    common::write_executable(
        &s.path("tc/usr/bin/clang"),
        r#"#!/bin/sh
[ -f "$1" ] && [ "$(cat "${2#@}")" = "$1 $LIB" ] || exit 3
echo "$LIB" > "$4"
"#,
    );
    let run = |flag: &str, extra: &[(&str, &str)]| {
        let args = ["--forge-mode=cache", "--forge-explain", "--forge-frontend", &swiftc, "-O", flag, "k.swift"];
        let mut env = vec![("FAKE_OBJECT", object.as_str())];
        env.extend_from_slice(extra);
        let out = s.forge(&args, &env);
        let said = text(&out.stderr);
        assert!(out.status.success(), "{said}");
        assert_eq!(s.left(), [""; 0]);
        said
    };
    fs::write(s.path("other.h"), "42").unwrap();
    let outside = format!(" {}", s.path("other.h").display());
    let said = run("-c", &[("FAKE_DEPS", &outside)]);
    assert!(said.contains("not stored: it reads") && said.contains("other.h"), "{said}");
    let said = run("-c", &[]);
    assert!(said.contains("compiled by swiftc") && said.contains("ms, stored"), "{said}");
    fs::remove_file(s.path("work/k.o")).unwrap();
    let said = run("-c", &[]);
    assert!(said.contains("from the store (compiled by swiftc)"), "{said}");
    assert_eq!(fs::read(s.path("work/k.o")).unwrap(), fs::read(&object).unwrap());
    for library in ["one", "two"] {
        let said = run("-emit-executable", &[("LIB", library)]);
        assert!(!said.contains("driver-fallback"), "{said}");
        if library == "two" {
            assert!(said.contains("from the store (compiled by swiftc)"), "{said}");
        }
        assert_eq!(fs::read_to_string(s.path("work/app")).unwrap().trim(), library);
    }
    s.write("k.swift", "public let k = 2\n");
    let said = run("-emit-executable", &[("LIB", "new")]);
    assert!(said.contains("ms, stored"), "{said}");
    assert_eq!(fs::read_to_string(s.path("work/app")).unwrap(), "new\n");
    for library in ["broken", "absent"] {
        let said = run("-emit-executable", &[("LIB", library)]);
        assert!(said.contains("autolink extraction failed") && said.contains("driver-fallback"), "{said}");
        assert_eq!(fs::read_to_string(s.path("work/app")).unwrap(), "new\n");
    }
    common::write_executable(Path::new(&swiftc), &driver.replace("x86_64-unknown-linux-gnu", "arm64-apple-macosx14.0"));
    let said = run("-c", &[]);
    assert!(said.contains("no SDK") && said.contains("driver-fallback"), "{said}");
}

/// Exercise a system Swift installation without Apple SDK variables. The
/// compiler may be missing on builders that only run the synthetic tests.
#[cfg(target_os = "linux")]
#[test]
fn linux_swiftpm_rebuilds_after_clean_and_tracks_c_imports() {
    let s = Scratch::new("linux-package");
    let Ok(version) = s.command("swift").arg("--version").output() else { return };
    if !version.status.success() || !text(&version.stdout).contains("Swift version 6.4.") || !swiftpm(&s) {
        return;
    }
    for system in ["swiftbuild", "native"] {
        let pkg = Package::new(&s, system, Some(&fixture("package")));
        let build = ["build", "-c", "release", "-j", "4", "--build-system", system];
        let command = |forge: bool| {
            let mut cmd = s.command(if forge { FORGE } else { "swift" });
            if forge {
                cmd.args(["swift", "--forge-mode=cache", "--forge-explain"]);
            }
            let out = cmd.current_dir(&pkg.dir).args(build).output().unwrap();
            assert!(out.status.success(), "{}\n{}", text(&out.stdout), text(&out.stderr));
            (text(&out.stderr), s.run(pkg.dir.join(".build/release/app").to_str().unwrap()))
        };
        let (_, want) = command(false);
        assert_eq!(want.1, Some(0));
        let clean = || fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
        clean();
        let (built, got) = command(true);
        assert_eq!(got, want);
        assert!(built.contains("Core: compiled by swiftc") && built.contains("), stored"), "{built}");
        clean();
        let (hit, got) = command(true);
        assert_eq!(got, want);
        assert!(hit.contains("Core: from the store"), "{hit}");
        let header = pkg.dir.join("Sources/CStuff/include/cstuff.h");
        let code = fs::read_to_string(&header).unwrap();
        fs::write(header, code.replace("return x * 2;", "return x * 3;")).unwrap();
        clean();
        let (edited, got) = command(true);
        assert!(!edited.contains("Core: from the store"), "{edited}");
        clean();
        assert_eq!(got, command(false).1);
        assert_ne!(got, want);
    }
}

#[test]
fn native_debug_objects_are_reusable_and_separate_from_release() {
    if cfg!(target_os = "linux") {
        if !Command::new("swiftc").arg("--version").output().is_ok_and(|o| o.status.success()) {
            return;
        }
    } else if swiftc().is_none() {
        return;
    }
    let s = Scratch::new("native-debug");
    s.write("main.swift", "print(value())\n");
    s.write("lib.swift", "func value() -> Int { 42 }\n");
    for flags in [&["-O"][..], &["-Onone"], &["-O", "-Onone"], &[], &["-Onone", "-Xcc", "-DVALUE=42"]] {
        let args = [flags, &["-module-name", "App", "-j2", "main.swift", "lib.swift", "-o", "app"]].concat();
        let stock = s.command("swiftc").args(&args).output().unwrap();
        assert!(stock.status.success(), "{args:?} {}", text(&stock.stderr));
        let want = s.run("app");
        assert_eq!(want, ("42\n".into(), Some(0), None));
        for pass in 0..2 {
            fs::remove_file(s.path("work/app")).unwrap();
            let said = s.explain(&[&["--forge-mode=cache"][..], &args].concat());
            // The driver can spell the default and an explicit -Onone
            // identically. Either way a second build must restore both.
            if pass == 1 {
                assert_eq!(said.matches("from the store").count(), 2, "{args:?}: {said}");
            } else if flags == ["-O"] || flags == ["-Onone"] || flags.contains(&"-Xcc") {
                assert_eq!(said.matches("compiled by swiftc in").count(), 2, "{args:?}: {said}");
            }
            assert_eq!(s.run("app"), want);
        }
    }
    s.write("lib.swift", "func value() -> Int { 43 }\n");
    let said = s.explain(&["-Onone", "-module-name", "App", "-j2", "main.swift", "lib.swift", "-o", "app"]);
    assert!(!said.contains("compiled by Forge") && !said.contains("from the store"), "{said}");
    assert_eq!(s.run("app"), ("43\n".into(), Some(0), None));
}

#[cfg(target_os = "macos")]
#[test]
fn apple_package_dispatch_keeps_the_launcher_environment_and_program_arguments() {
    if swiftc().is_none() {
        return;
    }
    let s = Scratch::new("xcrun-package");
    let pkg = Package::new(&s, "probe", None);
    fs::create_dir_all(pkg.dir.join("Sources/probe")).unwrap();
    s.write(
        "probe/Package.swift",
        "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"probe\", targets: [.executableTarget(name: \"probe\")])\n",
    );
    s.write(
        "probe/Sources/probe/main.swift",
        r#"
import Foundation
for key in ["SDKROOT", "CPATH", "LIBRARY_PATH", "TOOLCHAINS", "SWIFT_EXEC"] {
    print(key, ProcessInfo.processInfo.environment[key] ?? "missing")
}
print(CommandLine.arguments)
"#,
    );
    let args = ["run", "-j", "2", "probe", "--forge-explain", "two words", "--", "-c", "release"];
    let stock = pkg.swift("/usr/bin/swift", &args);
    let (said, output) = pkg.forge(&[&["--forge-frontend", "/usr/bin/swift"][..], &args].concat());
    assert_eq!(output, text(&stock.stdout));
    assert!(said.contains("xcrun swift-run through the compiler mirror"), "{said}");
    let out = s
        .command(FORGE)
        .current_dir(&pkg.dir)
        .env_remove("FORGE_SWIFT")
        .args(["swift", "--forge-explain", "--forge-frontend", "/usr/bin/swift"])
        .args(args)
        .output()
        .unwrap();
    assert_eq!(out.status, stock.status);
    assert_eq!(out.stdout, stock.stdout);
    assert!(text(&out.stderr).contains("xcrun swift-run through the compiler mirror"), "{}", text(&out.stderr));
    let (said, output) = pkg.forge(&["--forge-mode=off", "--forge-frontend", "/usr/bin/swift", "run", "--skip-build", "probe"]);
    assert!(!said.contains("xcrun") && output.contains("probe"), "{said} {output}");
}

#[cfg(target_os = "macos")]
#[test]
fn apple_swiftpm_keeps_the_selected_runtime_search_paths() {
    let s = Scratch::new("xcode-rpaths");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    fs::create_dir(s.path("other home")).unwrap();
    std::os::unix::fs::symlink(s.path("other home"), s.path("forge-home")).unwrap();
    let pkg = Package::new(&s, "Runtime Paths", Some(&fixture("package")));
    let mut differences = Vec::new();
    let mut cases = vec![("native", "--forge-mode=forge")];
    if supports_swiftbuild(&s) {
        cases.extend([("swiftbuild", "--forge-mode=forge"), ("swiftbuild", "--forge-mode=cache")]);
    } else {
        cases.push(("native", "--forge-mode=cache"));
    }
    for (system, mode) in cases {
        let flags = ["build", "--build-system", system, "-c", "release", "-j", "2", "-Xlinker", "-rpath", "-Xlinker", "@executable_path/custom libraries"];
        let app = pkg.product(system, "app");
        let paths = || {
            let out = s.command("/usr/bin/otool").arg("-l").arg(&app).output().unwrap();
            assert!(out.status.success(), "{}", text(&out.stderr));
            let out = text(&out.stdout);
            out.lines().filter_map(|line| Some(line.trim().strip_prefix("path ")?.rsplit_once(" (offset ")?.0.to_owned())).collect::<Vec<_>>()
        };
        pkg.swift("/usr/bin/swift", &flags);
        let expected = paths();
        let wanted = s.run(app.to_str().unwrap());
        assert_eq!(wanted.1, Some(0));
        assert!(expected.iter().any(|path| path == "@executable_path/custom libraries"), "{expected:?}");
        fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
        let result = pkg.swift(FORGE, &[&["swift", mode, "--forge-explain"][..], &flags].concat());
        assert!(text(&result.stderr).contains("xcrun swift-build through the compiler mirror"), "{}", text(&result.stderr));
        for stream in [&result.stdout, &result.stderr] {
            assert!(!text(stream).contains("duplicate -rpath"), "{}", text(stream));
        }
        let cache = s.path("forge-home/cache/swift-tools");
        assert!(cache.is_dir(), "no compiler mirror for {system}");
        fs::remove_dir_all(cache).unwrap();
        let actual = paths();
        assert_eq!(s.run(app.to_str().unwrap()), wanted);
        if expected != actual {
            differences.push((system, mode, expected, actual));
        }
        fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
    }
    assert!(differences.is_empty(), "{differences:#?}");
}

#[cfg(target_os = "macos")]
#[test]
fn apple_swiftpm_probes_preserve_output_and_driver_selection() {
    let s = Scratch::new("xcode-probes");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let tool = s.command("/usr/bin/xcrun").args(["--find", "swiftc"]).output().unwrap();
    let real = PathBuf::from(text(&tool.stdout).trim());
    if !real.ends_with("XcodeDefault.xctoolchain/usr/bin/swiftc") {
        return;
    }
    let pkg = Package::new(&s, "Query", Some(&fixture("package")));
    let build = ["build", "--build-system", "native", "-c", "release", "-j", "2"];
    pkg.swift("/usr/bin/swift", &build);
    let want = s.run(pkg.dir.join(".build/release/app").to_str().unwrap());
    fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
    let root = s.path("forge-home/cache/swift-tools");
    pkg.forge(&[&["--forge-mode=off"][..], &build].concat());
    assert!(!root.exists());
    fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
    let (built, _) = pkg.forge(&build);
    assert_eq!(s.run(pkg.dir.join(".build/release/app").to_str().unwrap()), want);
    assert!(built.contains("Core: compiled by Forge"), "{built}");
    let query = fs::read_dir(root).expect("no SwiftPM compiler mirror").next().unwrap().unwrap().path().join("usr/bin/swiftc");
    assert!(fs::symlink_metadata(&query).unwrap().is_file());
    assert_eq!(query.with_file_name("forge-swiftc").canonicalize().unwrap(), Path::new(FORGE).canonicalize().unwrap());
    let check = |args: &[&str], env: &[(&str, &str)]| {
        let run = |program: &Path| s.command(program).args(args).envs(env.iter().copied()).output().unwrap();
        let wanted = run(&real);
        for _ in 0..2 {
            let got = run(&query);
            assert_eq!(got.status, wanted.status, "{args:?} {env:?}");
            assert_eq!(text(&got.stdout), text(&wanted.stdout), "{args:?} {env:?}");
            assert_eq!(text(&got.stderr), text(&wanted.stderr), "{args:?} {env:?}");
        }
    };
    for arg in ["-print-target-info", "-h", "--version", "-version", "-bad-option"] {
        check(&[arg], &[]);
    }
    check(&["-print-target-info"], &[("SDKROOT", "/")]);
    check(&["-print-target-info"], &[("MACOSX_DEPLOYMENT_TARGET", "14.0")]);
    check(&["-h"], &[("ADDITIONAL_SWIFT_DRIVER_FLAGS", "-bad-option")]);
    check(&["-print-target-info", "-target", "x86_64-apple-macosx14.0"], &[]);
}

#[cfg(target_os = "macos")]
#[test]
fn xcode_plans_keep_the_selected_driver_and_its_diagnostics() {
    if swiftc().is_none() {
        return;
    }
    let s = Scratch::new("xcode-plan");
    s.write("main.swift", "#warning(\"plan test\")\n#if FEATURE\nprint(7)\n#else\nprint(9)\n#endif\n");
    let bin = ("FORGE_SWIFT_BIN", "/usr/bin/swiftc");
    for flags in [&["-O"][..], &["-Onone", "-wmo", "-DFEATURE"], &["-Osize", "-Xcc", "-DVALUE=42"]] {
        let args = [flags, &["-module-name", "Probe", "main.swift", "-o", "app"]].concat();
        let stock = s.command(bin.1).args(&args).output().unwrap();
        assert!(stock.status.success());
        let want = s.run("app");
        fs::remove_file(s.path("work/app")).unwrap();
        let forged = s.forge(&[&["--forge-explain"][..], &args].concat(), &[bin]);
        let said = text(&forged.stderr);
        assert!(forged.status.success() && said.contains("Xcode swift-driver"), "{args:?}: {said}");
        assert_eq!(said.contains("started compilation with an empty store"), flags == ["-O"], "{said}");
        assert_eq!(s.run("app"), want);
        let compiler = said.lines().filter(|l| !l.starts_with("forge swiftc: ")).collect::<Vec<_>>().join("\n");
        assert_eq!(compiler, text(&stock.stderr).trim_end());
    }
    let out = s.forge(&["--forge-explain", "-O", "main.swift", "-o", "app"], &[bin, ("ADDITIONAL_SWIFT_DRIVER_FLAGS", "-DFEATURE")]);
    let said = text(&out.stderr);
    assert!(out.status.success() && !said.contains("Xcode swift-driver"), "{said}");
    assert_eq!(s.run("app").0, "7\n");
}

/// A generic key path resolves a type reference through its environment.
/// The preceding reflected box has an odd-sized type reference.
#[test]
fn generic_swift_key_paths_resolve_through_an_opened_existential() {
    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("generic-environment");
    s.write(
        "main.swift",
        r#"
struct Box<Payload> { var data: Payload }
struct Info { var visible: Bool }
protocol Item { var info: Info { get } }
struct Index: Item { var info: Info }
struct Focus: Item { var info: Info }
@inline(never) func grouped<T: Item>(_ item: T) -> Bool {
    [item].allSatisfy(\.info.visible)
}
print(Box(data: Index(info: Info(visible: true))))
let values: [any Item] = [Index(info: Info(visible: true)), Focus(info: Info(visible: false))]
for value in values {
    print(grouped(value))
}
"#,
    );
    let environment = |exe| {
        let out = s.command("nm").args(["-n", exe]).output().unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        let symbols = text(&out.stdout);
        let line = symbols.lines().find(|line| line.contains("generic environment "))?;
        u64::from_str_radix(line.split_whitespace().next()?, 16).ok()
    };
    for mode in ["-O", "-Osize", "-Ounchecked"] {
        let (said, output) = same_as_swiftc(&s, &swiftc, &[mode], &["main.swift"]);
        assert!(said.contains("compiled by Forge") && output.ends_with("true\nfalse\n"), "{said} {output}");
        if environment("stock").is_some_and(|p| p % 16 == 0) {
            assert_eq!(environment("forged").map(|p| p % 16), Some(0), "{mode}");
        }
    }
}

#[test]
fn foundation_reads_every_byte_of_string_literals() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("string-storage");
    s.write(
        "main.swift",
        r##"
import Foundation
let text = #"{"name":"Été","score":7}"#
let data = Data(text.utf8)
print(text, data.count, Array(data))
print(Array(Data("seventeen letters".utf8)))
print(Array(Data("🦊🐱🫐🌊🏔️".utf8)))
"##,
    );
    for mode in ["-O", "-Osize", "-Ounchecked"] {
        let (said, output) = same_as_swiftc(&s, &swiftc, &[mode], &["main.swift"]);
        assert!(said.contains("compiled by Forge") && output.contains("26 [123, 34, 110"), "{said} {output}");
    }
}

#[test]
fn an_unoptimized_swift_body_stays_unoptimized_in_a_release_object() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("opt-none");
    s.write(
        "main.swift",
        r#"
@_optimize(none) @inline(never) func checked(_ x: Int) -> Int {
    (x &* 7) &- (x &* 6)
}
@inline(never) func plus(_ x: Int) -> Int { x &+ 1 }
for x in [Int.min, -1, 0, 41, Int.max] { print(plus(checked(x))) }
"#,
    );
    let (said, output) = same_as_swiftc(&s, &swiftc, &["-O"], &["main.swift"]);
    assert!(said.contains("compiled by Forge") && said.contains("optnone, no .forge.ir"), "{said}");
    assert!(output.contains("\n0\n1\n42\n"), "{output}");
    let (hit, _) = same_as_swiftc(&s, &swiftc, &["-O"], &["main.swift"]);
    assert!(hit.contains("from the store (compiled by Forge)"), "{hit}");
}

#[test]
fn swift_bitcode_is_reused_and_linked_in_the_requested_lto_mode() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("bitcode");
    s.write("lib.swift", "@inline(never) func doubled(_ x: Int) -> Int { x &* 2 }\n");
    s.write("main.swift", "print(doubled(21))\n");
    for lto in ["-lto=llvm-full", "-lto=llvm-thin"] {
        let run = || same_as_swiftc(&s, &swiftc, &["-O", "-j4", lto], &["lib.swift", "main.swift"]);
        let (cold, result) = run();
        assert_eq!(result, "42\n");
        assert_eq!(cold.matches("compiled by swiftc in").count(), 2, "{cold}");
        let (hit, _) = run();
        assert_eq!(hit.matches("from the store (compiled by swiftc)").count(), 2, "{hit}");
    }
    s.write("lib.swift", "@inline(never) func doubled(_ x: Int) -> Int { x &* 3 }\n");
    let (edit, result) = same_as_swiftc(&s, &swiftc, &["-O", "-j4", "-lto=llvm-full"], &["lib.swift", "main.swift"]);
    assert_eq!(result, "63\n");
    assert!(!edit.contains("from the store"), "{edit}");
}

#[test]
fn cxx_headers_in_the_swift_module_search_path_are_inputs_to_the_store() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("cxx");
    fs::create_dir(s.path("work/Numbers")).unwrap();
    s.write("Numbers/module.modulemap", "module Numbers { requires cplusplus header \"Number.hpp\" export * }\n");
    s.write("Numbers/Number.hpp", "struct Number { int n; int answer() const { return n * 2; } };\n");
    s.write("main.swift", "import Numbers\nprint(Number(n: 21).answer())\n");
    let run = |extra: &[&str]| {
        let options = [&["-O", "-I", "Numbers", "-cxx-interoperability-mode=default"][..], extra].concat();
        same_as_swiftc(&s, &swiftc, &options, &["main.swift"])
    };
    for options in [&[][..], &["-lto=llvm-full"]] {
        let (cold, result) = run(options);
        assert_eq!(result, "42\n");
        assert!(cold.contains("compiled by swiftc in") && cold.contains(", stored"), "{cold}");
        let (hit, _) = run(options);
        assert!(hit.contains("from the store (compiled by swiftc)"), "{hit}");
    }
    s.write("Numbers/Number.hpp", "struct Number { int n; int answer() const { return n * 3 + 0; } };\n");
    let (edit, result) = run(&[]);
    assert_eq!(result, "63\n");
    assert!(!edit.contains("from the store"), "{edit}");
}

#[test]
fn optional_class_fields_release_shared_children_once_in_the_same_order() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("deinit");
    s.write(
        "main.swift",
        r#"
final class Node {
    nonisolated(unsafe) static var digest: UInt64 = 0
    nonisolated(unsafe) static var count = 0
    let value: UInt64
    let left: Node?
    let right: Node?
    init(_ n: UInt64, _ a: Node? = nil, _ b: Node? = nil) {
        value = n
        left = a
        right = b
    }
    deinit {
        Node.count += 1
        Node.digest = Node.digest &* 131 &+ value
    }
}

@inline(never)
func build(_ mask: Int) -> Node {
    let shared = Node(17)
    let a = Node(23, mask & 1 == 0 ? nil : shared, mask & 2 == 0 ? nil : shared)
    let b = Node(29, mask & 4 == 0 ? nil : shared, mask & 8 == 0 ? nil : shared)
    return Node(31, a, b)
}
for mask in 0..<4096 {
    let n = build(mask)
    withExtendedLifetime(n) {}
}
print(Node.count, Node.digest)
"#,
    );
    let (said, output) = same_as_swiftc(&s, &swiftc, &["-O"], &["main.swift"]);
    assert!(said.contains("compiled by Forge") && output.starts_with("16384 "), "{said}: {output}");
}

#[test]
fn batches_of_primary_files_preserve_objects_and_per_file_warnings() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("batch");
    let names = (0..12).map(|i| format!("file{i}.swift")).collect::<Vec<_>>();
    for (i, name) in names.iter().enumerate() {
        s.write(name, &format!("@inline(never) func value{i}() -> Int {{ {i} }}\n"));
    }
    s.write("main.swift", "print(value1() + value6() + value11())\n");
    let files = names.iter().map(String::as_str).chain(["main.swift"]).collect::<Vec<_>>();
    for level in ["-Onone", "-O"] {
        let run = || same_as_swiftc(&s, &swiftc, &[level, "-j4"], &files);
        let (cold, output) = run();
        assert_eq!(output, "18\n");
        assert!(cold.contains("batched 13 primary files in 4 frontend jobs"), "{cold}");
        let (hit, _) = run();
        assert_eq!(hit.matches("from the store").count(), 13, "{hit}");
    }
    s.write("file6.swift", "#warning(\"check file six\")\nfunc value6() -> Int { 42 }\n");
    let options = [&["-O", "-j4", "-module-name", "prog"][..], &files, &["-o", "result"]].concat();
    let expected = s.command(&swiftc).args(&options).output().unwrap();
    assert!(expected.status.success() && text(&expected.stderr).contains("check file six"));
    for _ in 0..2 {
        let got = s.forge(&options, &[]);
        assert!(got.status.success(), "{}", text(&got.stderr));
        assert_eq!(text(&got.stderr), text(&expected.stderr));
        assert_eq!(s.run("result").0, "54\n");
    }
}

#[test]
fn xcode_debug_links_are_single_driver_invocations_with_usable_dsym_files() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("debug-link");
    s.write("main.swift", "@inline(never) func add(_ n: Int) -> Int { n + 4 }\nprint(add(38))\n");
    for flags in [&["-g", "-Onone"][..], &["-O", "-g"], &["-O", "-wmo", "-g"]] {
        let (said, output) = same_as_swiftc(&s, &swiftc, flags, &["main.swift"]);
        assert_eq!(output, "42\n");
        assert!(said.contains("swiftc runs alone: Xcode debug link"), "{said}");
        for name in ["forged", "stock"] {
            let path = s.path(&format!("work/{name}.dSYM/Contents/Resources/DWARF/{name}"));
            assert!(path.is_file());
            let dump = s.command("/usr/bin/xcrun").args(["dwarfdump", "--debug-line"]).arg(&path).output().unwrap();
            assert!(dump.status.success() && text(&dump.stdout).contains("main.swift"), "{}", text(&dump.stderr));
            fs::remove_dir_all(s.path(&format!("work/{name}.dSYM"))).unwrap();
        }
    }
}

#[test]
fn mixed_swift_modules_compile_only_the_refused_ir_with_the_native_backend() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("mixed-ir");
    s.write("main.swift", "print(sum(20), below(UInt8(CommandLine.arguments.count)))\n");
    s.write("wide.swift", "@inline(never) public func below(_ x: UInt8) -> Bool { any(SIMD64<UInt8>(repeating: x) .< SIMD64<UInt8>(repeating: 3)) }\n");
    s.write("plain.swift", "@inline(never) public func sum(_ n: Int) -> Int { n &+ 22 }\n");
    let run = || same_as_swiftc(&s, &swiftc, &["-O", "-wmo", "-num-threads", "2"], &["main.swift", "wide.swift", "plain.swift"]);
    let (said, output) = run();
    assert_eq!(output, "42 true\n");
    assert!(said.contains("compiled by Forge") && said.contains("swiftc compiled 1 object from optimized IR"), "{said}");
    assert!(!said.contains("compiled by swiftc in"), "{said}");
    let (said, output) = run();
    assert_eq!(output, "42 true\n");
    assert!(said.contains("from the store (3 objects, compiled by Forge and swiftc)"), "{said}");
    let args = ["--forge-mode=forge", "-O", "-wmo", "-num-threads", "2", "-module-name", "prog", "-c", "main.swift", "wide.swift", "plain.swift"];
    let said = s.explain(&args);
    assert!(said.contains("swiftc compiled 1 object from optimized IR"), "{said}");
    let said = s.explain(&args);
    assert!(said.contains("from the store (3 objects, compiled by Forge and swiftc)"), "{said}");
}

/// The native engine leaves module lookup implicit, including the search
/// directories for C targets and for the selected Apple platform.
#[cfg(target_os = "macos")]
#[test]
fn native_swiftpm_reuses_release_objects_but_tracks_implicit_c_imports() {
    let s = Scratch::new("native-package");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "NativePackage", Some(&fixture("package")));
    let build = ["build", "--build-system", "native", "-c", "release", "-j", "2", "-Xswiftc", "-num-threads", "-Xswiftc", "2"];
    let clean = || fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
    let run = || s.run(pkg.dir.join(".build/release/app").to_str().unwrap());
    pkg.swift("swift", &build);
    let want = run();
    assert_eq!(want.1, Some(0));
    clean();
    let (built, _) = pkg.forge(&build);
    assert_eq!(run(), want);
    assert!(built.contains("Core: compiled by Forge") && !built.contains("not stored"), "{built}");
    clean();
    let (hit, _) = pkg.forge(&build);
    assert_eq!(run(), want);
    for name in ["Core", "app"] {
        assert!(hit.contains(&format!("{name}: from the store")), "{hit}");
    }
    let header = pkg.dir.join("Sources/CStuff/include/cstuff.h");
    let source = fs::read_to_string(&header).unwrap();
    fs::write(header, source.replace("return x * 2;", "return x * 3;")).unwrap();
    clean();
    let (edited, _) = pkg.forge(&build);
    let got = run();
    assert!(!edited.contains("Core: from the store"), "{edited}");
    clean();
    pkg.swift("swift", &build);
    assert_eq!(got, run());
    assert_ne!(got, want);
}

/// The dependency file has no header of a `[system]` module. The store takes
/// those next to its map, and keeps nothing when others can be read.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn swiftpm_sees_edits_of_the_headers_of_a_system_module() {
    let s = Scratch::new("system-module");
    if host_swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let has_swiftbuild = supports_swiftbuild(&s);
    for (name, system, shim, header) in [
        ("shim", "native", None, "Sources/CFoo/shim.h"),
        ("outer", "native", Some("#include \"../../outer.h\"\n"), "outer.h"),
        ("link", "native", Some("#include \"../config.h\"\n"), "Sources/values.h"),
        ("link-cr", "native", Some("#define PAD 1\r#include \"../config.h\"\r"), "Sources/values.h"),
        ("link-crlf", "native", Some("#define PAD 1\r\n#include \"../config.h\"\r\n"), "Sources/values.h"),
        ("link-lfcr", "native", Some("#define PAD 1\n\r#include \"../config.h\"\n\r"), "Sources/values.h"),
        ("explicit", "swiftbuild", None, "Sources/CFoo/shim.h"),
    ] {
        if system == "swiftbuild" && !has_swiftbuild {
            continue;
        }
        let pkg = Package::new(&s, name, None);
        let write = |rel: &str, text: &str| {
            fs::create_dir_all(pkg.dir.join(rel).parent().unwrap()).unwrap();
            fs::write(pkg.dir.join(rel), text).unwrap();
        };
        write(
            "Package.swift",
            "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"P\", targets: [.systemLibrary(name: \"CFoo\"), .executableTarget(name: \"app\", dependencies: [\"CFoo\"])])\n",
        );
        write("Sources/CFoo/module.modulemap", "module CFoo [system] {\n  header \"shim.h\"\n  export *\n}\n");
        write("Sources/app/main.swift", "import CFoo\nprint(foo())\n");
        if let Some(shim) = shim {
            write("Sources/CFoo/shim.h", shim);
        }
        if name.starts_with("link") {
            write("Sources/CFoo/config-debug.h", "#include \"values.h\"\n");
            std::os::unix::fs::symlink("CFoo/config-debug.h", pkg.dir.join("Sources/config.h")).unwrap();
        }
        let build = |n: u32| {
            write(header, &format!("static inline int foo(void) {{ return {n}; }}\n"));
            let _ = fs::remove_dir_all(pkg.dir.join(".build"));
            let (said, _) = pkg.forge(&["build", "-c", "release", "-j", "2", "--build-system", system]);
            assert_eq!(pkg.run(system, "app").0, format!("{n}\n"), "{name}: {said}");
            said
        };
        build(1);
        let again = build(1);
        assert_eq!(again.contains("app: from the store"), shim.is_none(), "{name}: {again}");
        assert_eq!(again.contains("not stored: a system module can read"), shim.is_some(), "{name}: {again}");
        let edited = build(2);
        assert!(!edited.contains("app: from the store"), "{name}: {edited}");
        build(1);
    }
}

/// The identity and the time of a file: a new one in its place has others.
fn placed(path: &Path) -> (u64, std::time::SystemTime) {
    use std::os::unix::fs::MetadataExt as _;
    let meta = fs::metadata(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    (meta.ino(), meta.modified().unwrap())
}

/// swiftc leaves an object, a module and its documentation in place when it
/// would write the same bytes, and writes its other files again.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn swiftc_leaves_the_same_files_in_place() {
    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("in-place");
    let names = ["a.o", "A.swiftmodule", "A.swiftdoc", "A.swiftsourceinfo", "a.d"];
    let args = ["-parse-as-library", "-module-name", "A", "-emit-module", "-emit-module-path", "A.swiftmodule", "-emit-dependencies", "-c", "a.swift", "-o", "a.o"];
    let kept = |source: &str, build: &dyn Fn()| {
        let before = names.map(|name| placed(&s.path("work").join(name)));
        std::thread::sleep(Duration::from_millis(20));
        s.write("a.swift", source);
        build();
        names.into_iter().zip(before).filter(|(name, before)| placed(&s.path("work").join(name)) == *before).map(|(name, _)| name).collect::<Vec<_>>()
    };
    const FIRST: &str = "public func f(_ x: Int) -> Int { x &* 3 }\n";
    for level in ["-O", "-Onone"] {
        let mut want = Vec::new();
        for mode in [None, Some("--forge-mode=cache"), Some("--forge-mode=forge")] {
            let build = || match mode {
                None => assert!(s.command(&swiftc).arg(level).args(args).status().unwrap().success()),
                Some(mode) => drop(s.explain(&[&[mode, level][..], &args].concat())),
            };
            s.write("a.swift", FIRST);
            for name in names {
                let _ = fs::remove_file(s.path("work").join(name));
            }
            build();
            let same = kept(FIRST, &build);
            let comment = kept(&format!("{FIRST}// What follows changes nothing.\n"), &build);
            let edit = kept("public func f(_ x: Int) -> Int { x &* 5 }\n", &build);
            assert!(same.contains(&"a.o") && comment.contains(&"a.o") && !edit.contains(&"a.o"), "{level} {mode:?}: {same:?} {comment:?} {edit:?}");
            let got = vec![same, comment, edit];
            if mode.is_none() {
                want = got;
            } else {
                assert_eq!(got, want, "{level} {mode:?}");
            }
        }
    }
}

/// An edit that changes no object neither compiles the targets that import the
/// module nor links the program.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn swiftpm_does_not_link_the_same_objects_again() {
    let s = Scratch::new("no-link");
    if host_swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "Same", Some(&fixture("package")));
    let build = || pkg.forge(&["build", "--build-system", "native", "-c", "release", "-j", "2", "-Xswiftc", "-num-threads", "-Xswiftc", "2"]).0;
    let app = pkg.dir.join(".build/release/app");
    let source = pkg.dir.join("Sources/Core/Matrix.swift");
    let text = fs::read_to_string(&source).unwrap();
    build();
    let (first, want) = (placed(&app), s.run(app.to_str().unwrap()));
    // (The first build found no module where it looks for them, the next do.)
    let comment = format!("{text}// The end.\n");
    for (edit, how) in [(&comment, "Core: compiled by Forge"), (&text, "Core: compiled by Forge"), (&comment, "Core: from the store")] {
        std::thread::sleep(Duration::from_millis(20));
        fs::write(&source, edit).unwrap();
        let said = build();
        assert!(said.contains(how) && !said.contains("app: "), "{said}");
        assert_eq!(placed(&app), first, "{said}");
    }
    let main = pkg.dir.join("Sources/app/main.swift");
    fs::write(&main, fs::read_to_string(&main).unwrap() + "print(\"more\")\n").unwrap();
    build();
    assert_ne!(placed(&app), first);
    assert_eq!(s.run(app.to_str().unwrap()).0, want.0 + "more\n");
}

/// Files of a module whose IR an edit leaves as it was keep their objects, and
/// the module is the one a build without the store makes.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn an_edit_compiles_only_the_files_whose_ir_changes() {
    let s = Scratch::new("same-ir");
    if host_swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "Same", None);
    fs::create_dir_all(pkg.dir.join("Sources/Core")).unwrap();
    let manifest = "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"Same\", targets: [.target(name: \"Core\")])\n";
    fs::write(pkg.dir.join("Package.swift"), manifest).unwrap();
    let write = |file: &str, by: u32| fs::write(pkg.dir.join(format!("Sources/Core/{file}.swift")), format!("public func {file}(_ x: Int) -> Int {{ x &* {by} }}\n")).unwrap();
    let files = ["a", "b", "c"];
    files.iter().for_each(|file| write(file, 3));
    let build = |options: &[&str]| {
        let args = ["build", "--build-system", "native", "-c", "release", "-j", "2", "-Xswiftc", "-num-threads", "-Xswiftc", "2"];
        let said = pkg.forge(&[options, &args].concat()).0;
        let said = said.lines().find(|l| l.contains(": Core: ")).unwrap().to_owned();
        (said, files.map(|file| fs::read(pkg.dir.join(format!(".build/release/Core.build/{file}.swift.o"))).unwrap()))
    };
    let new = |said: &str| said.contains("compiled by Forge in") && said.contains("(3 objects, ") && !said.contains("of a stored one");
    let (said, first) = build(&[]);
    assert!(new(&said), "{said}");
    write("a", 5);
    let (said, second) = build(&[]);
    assert!(said.contains("(3 objects, 2 with the IR of a stored one, 1 functions"), "{said}");
    assert!(first[0] != second[0] && first[1..] == second[1..]);
    // Without the IR for a link, no object is the same.
    let clean = || fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
    clean();
    let (said, _) = build(&["--forge-no-embed-ir"]);
    assert!(new(&said) && said.contains("no .forge.ir"), "{said}");
    // An empty store gives the same module.
    fs::remove_dir_all(s.path("store")).unwrap();
    clean();
    let (said, again) = build(&[]);
    assert!(new(&said) && again == second, "{said}");
    // A damaged object is made again.
    let blobs = Command::new("find").arg(s.path("store/v2/blobs")).args(["-type", "f"]).output().unwrap();
    for blob in text(&blobs.stdout).lines() {
        fs::set_permissions(blob, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
        let mut bytes = fs::read(blob).unwrap();
        let Some(byte) = bytes.first_mut() else { continue };
        *byte ^= 1;
        fs::write(blob, bytes).unwrap();
    }
    write("a", 3);
    let (said, again) = build(&[]);
    assert!(new(&said) && again == first, "{said}");
}

/// The native engine enables cross-import overlays in test targets.
#[cfg(target_os = "macos")]
#[test]
fn native_swiftpm_compiles_test_targets_with_cross_import_overlays() {
    let s = Scratch::new("native-tests");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "NativeTests", Some(&fixture("package")));
    let args = ["test", "--build-system", "native", "-j", "2", "-c", "release", "-Xswiftc", "-enable-testing", "-Xswiftc", "-num-threads", "-Xswiftc", "2"];
    let index = || {
        let mut units = Vec::new();
        for version in fs::read_dir(pkg.dir.join(".build/release/index/store")).unwrap() {
            let path = version.unwrap().path().join("units");
            if path.is_dir() {
                for file in fs::read_dir(path).unwrap() {
                    let name = file.unwrap().file_name().into_string().unwrap();
                    if name.contains(".swift.o-") || name.contains(".ll-") {
                        units.push(name);
                    }
                }
            }
        }
        units.sort();
        units
    };
    let native = pkg.swift("swift", &args);
    let expected = index();
    assert!(expected.iter().any(|name| name.starts_with("CoreTests.swift.o-")), "{expected:?}");
    fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
    let (built, result) = pkg.forge(&args);
    for marker in ["testDepth]", "testMatrix]", "testStore]", "Test run with 3 tests"] {
        assert!(text(&native.stdout).contains(marker), "{}", text(&native.stdout));
        assert!(result.contains(marker), "{result}");
    }
    assert!(built.contains("CoreTests: compiled by Forge"), "{built}");
    assert_eq!(index(), expected);
    assert!(!built.contains("does not know"), "{built}");
}

/// Check storage sharing against the selected linker. Interior NULs must
/// remain in one allocation when the linker coalesces C string literals.
#[cfg(target_os = "macos")]
#[test]
fn swift_literals_share_storage_across_objects_without_truncating_data() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("literal-objects");
    s.write(
        "left.swift",
        r#"
@inline(never) func key() -> String { "sharedUnicodeKey_é_水_123456789" }
@inline(never) func bytes() -> String { "sharedUnicodeKey_é_水_123456789\0after\0" }
"#,
    );
    s.write(
        "main.swift",
        r#"
import Foundation
let a = key()
let b = "sharedUnicodeKey_é_水_123456789"
let values = [b: 42]
let rawA = unsafeBitCast(a, to: (UInt64, UInt64).self)
let rawB = unsafeBitCast(b, to: (UInt64, UInt64).self)
print(a == b, rawA == rawB, values[a]!)
print(Array(Data(bytes().utf8)))
"#,
    );
    for args in [&["-O"][..], &["-O", "-wmo", "-num-threads", "2"], &["-Osize"]] {
        let (said, output) = same_as_swiftc(&s, &swiftc, args, &["left.swift", "main.swift"]);
        assert!(said.contains("compiled by Forge") && output.contains("42\n") && output.contains("0, 97, 102, 116, 101, 114, 0]"), "{said} {output}");
    }
}

/// Two open classes in different modules have distinct vtable entries,
/// even if both private methods were inlined into their only caller.
#[cfg(target_os = "linux")]
#[test]
fn linux_swift_keeps_aliases_for_private_methods_of_open_classes() {
    let s = Scratch::new("linux-class-alias");
    let Ok(version) = s.command("swiftc").arg("--version").output() else { return };
    if !version.status.success() || !text(&version.stdout).contains("Swift version 6.4.") {
        return;
    }
    s.write("main.swift", "import Alpha\nimport Beta\nfinal class Foo: A {}\nfinal class Bar: B {}\nprint(Foo().evaluate(20) + Bar().evaluate(19))\n");
    for forge in [false, true] {
        for (module, class, delta) in [("Alpha", "A", 1), ("Beta", "B", 2)] {
            let input = format!("{class}.swift");
            let object = format!("{module}.o");
            s.write(
                &input,
                &format!(
                    "open class {class} {{\n    private func local(_ x: Int) -> Int {{ x &+ {delta} }}\n    public func evaluate(_ x: Int) -> Int {{ local(x) }}\n    public init() {{}}\n}}\n"
                ),
            );
            let args = ["-O", "-wmo", "-parse-as-library", "-module-name", module, &input, "-emit-module", "-emit-object", "-o", &object];
            if forge {
                let said = s.explain(&[&["--forge-mode=forge"][..], &args].concat());
                assert!(said.contains("compiled by Forge"), "{said}");
            } else {
                let out = s.command("swiftc").args(args).output().unwrap();
                assert!(out.status.success(), "{}", text(&out.stderr));
            }
        }
        let link = s.command("swiftc").args(["-O", "-module-name", "Main", "-I.", "main.swift", "Alpha.o", "Beta.o", "-o", "app"]).output().unwrap();
        assert!(link.status.success(), "{}", text(&link.stderr));
        assert_eq!(s.run("app"), ("42\n".into(), Some(0), None));
        for file in ["Alpha.o", "Beta.o", "Alpha.swiftmodule", "Beta.swiftmodule", "app"] {
            fs::remove_file(s.path("work").join(file)).unwrap();
        }
    }
}

/// Swift reflection and conformance records use relative pointers. They
/// stay in read-only pages even in a position-independent executable.
#[cfg(target_os = "linux")]
#[test]
fn linux_swift_reflection_records_have_the_native_page_permissions() {
    use object::{Object as _, ObjectSection as _, SectionFlags, elf};
    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("linux-reflection");
    s.write(
        "main.swift",
        r#"
protocol Item { var code: Int { get } }
struct Message: Item { let code: Int }
@inline(never) func show(_ item: any Item) {
    print(Mirror(reflecting: item).children.first!.label!, item.code)
}
show(Message(code: 42))
"#,
    );
    let (said, output) = same_as_swiftc(&s, &swiftc, &["-O", "-Xlinker", "--gc-sections"], &["main.swift"]);
    assert!(said.contains("compiled by Forge") && output == "code 42\n", "{said} {output}");
    let flags = |name| {
        let bytes = fs::read(s.path("work").join(name)).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        let mut flags = std::collections::BTreeMap::new();
        for section in file.sections() {
            let name = section.name().unwrap();
            if name.starts_with("swift5_") && section.size() > 0 {
                let SectionFlags::Elf { sh_flags } = section.flags() else { panic!("no flags") };
                flags.insert(name.to_owned(), sh_flags & u64::from(elf::SHF_ALLOC | elf::SHF_WRITE | elf::SHF_EXECINSTR));
            }
        }
        flags
    };
    let want = flags("stock");
    assert!(want.contains_key("swift5_typeref") && want.contains_key("swift5_fieldmd"), "{want:?}");
    assert_eq!(flags("forged"), want);
}

/// In a partitioned WMO build an ELF protected reference can be
/// undefined in one object and defined in another.
#[cfg(target_os = "linux")]
#[test]
fn linux_swift_keeps_protected_references_between_objects() {
    use object::read::elf::ElfFile64;
    use object::{LittleEndian, Object as _, ObjectSymbol as _, elf};
    let s = Scratch::new("linux-protected");
    let Ok(version) = s.command("swiftc").arg("--version").output() else { return };
    if !version.status.success() || !text(&version.stdout).contains("Swift version 6.4.") {
        return;
    }
    s.write(
        "One.swift",
        r#"
public protocol P { var value: Int { get } }
extension P { @inline(never) public func next() -> Int { value &+ 1 } }
public struct One: P {
    public let value: Int
    public init(v: Int) { self.value = v }
}
"#,
    );
    s.write(
        "Two.swift",
        r#"
@inline(never) public func step(_ x: any P) -> Int { x.next() }
@inline(never) public func use(_ x: Int) -> Int { step(One(v: x)) }
"#,
    );
    s.write("main.swift", "print(use(CommandLine.arguments.count &+ 40))\n");
    let args = ["-O", "-wmo", "-num-threads", "2", "-module-name", "Multi", "One.swift", "Two.swift", "main.swift", "-emit-object"];
    let check = || {
        let objects = ["One.o", "Two.o", "main.o"];
        let mut protected = Vec::new();
        for object in objects {
            let bytes = fs::read(s.path("work").join(object)).unwrap();
            let file = ElfFile64::<LittleEndian>::parse(&*bytes).unwrap();
            for symbol in file.symbols() {
                if symbol.elf_symbol().st_other & 3 == elf::STV_PROTECTED {
                    protected.push((symbol.name().unwrap().to_owned(), symbol.is_undefined(), symbol.is_weak()));
                }
            }
        }
        protected.sort();
        assert!(protected.iter().any(|(_, reference, _)| *reference), "{protected:?}");
        let out = s.command("swiftc").args(objects).args(["-o", "app"]).output().unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        assert_eq!(s.run("app"), ("42\n".into(), Some(0), None));
        for object in objects {
            fs::remove_file(s.path("work").join(object)).unwrap();
        }
        protected
    };
    let stock = s.command("swiftc").args(args).output().unwrap();
    assert!(stock.status.success(), "{}", text(&stock.stderr));
    let expected = check();
    let said = s.explain(&[&["--forge-mode=forge"][..], &args].concat());
    assert_eq!(check(), expected);
    assert!(said.contains("(3 objects,") && !said.contains("swiftc compiled"), "{said}");
}

/// A Linux async job needs the native tail calling convention. The native
/// backend can consume its optimized IR without recompiling other files.
#[cfg(target_os = "linux")]
#[test]
fn linux_swift_finishes_pending_async_partitions_from_ir() {
    let s = Scratch::new("linux-async");
    let Ok(version) = s.command("swiftc").arg("--version").output() else { return };
    if !version.status.success() || !text(&version.stdout).contains("Swift version 6.4.") {
        return;
    }
    s.write("plain.swift", "@inline(never) public func answer(_ x: Int) -> Int { x &+ 22 }\n");
    s.write(
        "Task.swift",
        r#"
@main struct App {
    static func main() async {
        let n = await withTaskGroup(of: Int.self, returning: Int.self) { g in
            for i in 0..<32 { g.addTask { answer(i) } }
            var sum = 0
            for await i in g { sum += i }
            return sum
        }
        print(n)
    }
}
"#,
    );
    let args = ["-O", "-parse-as-library", "-wmo", "-num-threads", "2"];
    let inputs = ["plain.swift", "Task.swift"];
    let run = || same_as_swiftc(&s, Path::new("swiftc"), &["-O", "-parse-as-library"], &inputs);
    let (said, output) = run();
    assert_eq!(output, "1200\n");
    assert!(said.contains("plain.swift: compiled by Forge") && said.contains("Task.swift: compiled by swiftc from optimized IR"), "{said}");
    assert!(!said.contains("compiled by swiftc in"), "{said}");
    let (said, output) = run();
    assert_eq!(output, "1200\n");
    assert!(said.contains("Task.swift: from the store (compiled by swiftc)") && said.contains("plain.swift: from the store (compiled by Forge)"), "{said}");

    let (said, output) = same_as_swiftc(&s, Path::new("swiftc"), &args, &inputs);
    assert_eq!(output, "1200\n");
    assert!(said.contains("compiled by Forge") && said.contains("swiftc compiled 1 object from optimized IR"), "{said}");
    assert!(!said.contains("compiled by swiftc in"), "{said}");
}

/// Darwin keeps LLVM private names in the object, not the linked symbol table.
/// A computed key path uses both a private function and private data.
#[cfg(target_os = "macos")]
#[test]
fn private_swift_key_paths_stay_out_of_the_linked_symbol_table() {
    let Some(swiftc) = swiftc() else { return };
    let s = Scratch::new("key-paths");
    s.write(
        "main.swift",
        r#"
public struct Box {
    public var value: Int
    public var next: Int { value &+ 1 }
}
@inline(never) public func path(_ first: Bool) -> KeyPath<Box, Int> {
    first ? \Box.next : \Box.value
}
let sample = Box(value: 41)
print(sample[keyPath: path(CommandLine.arguments.count == 1)], sample[keyPath: path(false)])
"#,
    );
    let (said, output) = same_as_swiftc(&s, &swiftc, &["-O"], &["main.swift"]);
    assert!(said.contains("compiled by Forge") && output == "42 41\n", "{said} {output}");
    let names = |path| {
        let out = s.command("/usr/bin/nm").arg(path).output().unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        text(&out.stdout)
            .lines()
            .filter_map(|s| s.split_whitespace().last())
            .filter(|s| s.starts_with("_keypath") || s.starts_with("l_keypath"))
            .map(str::to_string)
            .collect::<Vec<_>>()
    };
    assert_eq!(names("forged"), names("stock"));
}

#[cfg(target_os = "macos")]
#[test]
fn apple_swiftpm_prepares_only_a_fresh_sdk_stat_cache() {
    let s = Scratch::new("xcode-sdk-cache");
    if swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "SDK and spaces", Some(&fixture("package")));
    let root = pkg.dir.join("fresh out");
    let list = || {
        fs::read_dir(root.join("out/SDKStatCaches.noindex"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.file_name())
            .filter(|name| Path::new(name).extension().is_some_and(|ext| ext == "sdkstatcache"))
            .collect::<Vec<_>>()
    };
    for level in ["debug", "release"] {
        let flags = ["build", "-c", level, "-j", "2", "--scratch-path", "fresh out"];
        let app = root.join(level).join("app");
        pkg.swift("/usr/bin/swift", &flags);
        let caches = list();
        if caches.len() != 1 {
            eprintln!("No unique SDK stat cache with this SwiftPM: skipped");
            return;
        }
        let expected = s.run(app.to_str().unwrap());
        fs::remove_dir_all(&root).unwrap();
        let (off, _) = pkg.forge(&[&["--forge-mode=off", "--forge-frontend", "/usr/bin/swift"][..], &flags].concat());
        assert!(!off.contains("preparing the SDK stat cache"), "{off}");
        assert_eq!(list(), caches);
        assert_eq!(s.run(app.to_str().unwrap()), expected);
        fs::remove_dir_all(&root).unwrap();

        let mut mirrored = None;
        for mode in ["--forge-mode=cache", "--forge-mode=forge"] {
            let args = [&[mode, "--forge-frontend", "/usr/bin/swift"][..], &flags].concat();
            let (cold, _) = pkg.forge(&args);
            let actual = list();
            assert_eq!(actual.len(), 1);
            assert_eq!(s.run(app.to_str().unwrap()), expected);
            assert!(cold.contains("preparing the SDK stat cache"), "{cold}");
            let (warm, _) = pkg.forge(&args);
            assert!(!warm.contains("preparing the SDK stat cache"), "{warm}");
            assert_eq!(s.run(app.to_str().unwrap()), expected);
            assert_eq!(list(), actual);
            fs::remove_dir_all(&root).unwrap();
            if let Some(known) = &mirrored {
                assert_eq!(&actual, known);
            } else {
                // Swift Build keys its internal cache name by the toolchain.
                // Ask Swift itself for the name with the same selection.
                let mirror = fs::read_dir(s.path("forge-home/cache/swift-tools")).unwrap().next().unwrap().unwrap().path();
                pkg.swift("/usr/bin/swift", &[&flags[..], &["--toolchain", mirror.to_str().unwrap()]].concat());
                assert_eq!(list(), actual);
                mirrored = Some(actual);
                assert_eq!(s.run(app.to_str().unwrap()), expected);
                fs::remove_dir_all(&root).unwrap();
            }
        }
    }
}

/// A C timestamp can change while every byte of the input stays the same.
#[test]
fn the_timestamp_in_a_swift_bridging_header_is_not_cached() {
    use std::time::{Duration, UNIX_EPOCH};
    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("bridge-stamp");
    s.write("main.swift", "print(String(cString: buildStamp()))\n");
    for (definition, name, flags) in [
        ("", "__TIMESTAMP__", &[][..]),
        ("", "STAMP", &["-Xcc", "-DSTAMP=__TIMESTAMP__"][..]),
        ("#define JOIN(a,b) a ## b", "JOIN(__TIME,STAMP__)", &[][..]),
        ("#define JOIN(a,b) a /* two\nlines */ ## b", "JOIN(__TIME,STAMP__)", &[][..]),
        ("", "JOIN(__TIME,STAMP__)", &["-Xcc", "-DJOIN(a,b)=a##b"][..]),
    ] {
        s.write("Stamp.h", &format!("{definition}\nstatic inline const char *buildStamp(void) {{ return {name}; }}\n"));
        let args = [&["-O", "-import-objc-header", "Stamp.h"][..], flags].concat();
        let run = |seconds| {
            let when = UNIX_EPOCH + Duration::from_secs(seconds);
            fs::File::open(s.path("work/Stamp.h")).unwrap().set_modified(when).unwrap();
            let output = s.command(&swiftc).args(&args).args(["main.swift", "-o", "native"]).output().unwrap();
            assert!(output.status.success(), "{}", text(&output.stderr));
            let expected = s.run("native");
            for mode in ["--forge-mode=cache", "--forge-mode=forge"] {
                let cmd = [&[mode][..], &args, &["main.swift", "-o", "candidate"]].concat();
                let said = s.explain(&cmd);
                assert_eq!(s.run("candidate"), expected, "{mode} {name}\n{said}");
            }
            expected.0
        };
        assert_ne!(run(1_705_000_000), run(1_735_000_000));
    }
}

/// A missing local header matters even if Clang finds one in its SDK.
/// The body of that newly present file changes the executable.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn the_appearance_of_a_local_header_can_shadow_a_builtin() {
    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("shadow");
    s.write("main.swift", "print(Int(readShadow()))\n");
    let args = ["-O", "-import-objc-header", "Input.h", "main.swift", "-o", "output"];
    for include in ["#/**/include", "/* note */#include", "\u{feff}#include", "#pragma once\r#include", "#inc\\\n\rlude"] {
        s.write(
            "Input.h",
            &format!("{include} \"iso646.h\"\n#ifndef VALUE\n#define VALUE 42\n#endif\nstatic inline int readShadow(void) {{ return VALUE; }}\n"),
        );
        for value in [42, 43] {
            if value == 43 {
                s.write("iso646.h", "#define VALUE 43\n");
            }
            let stock = s.command(&swiftc).args(args).output().unwrap();
            assert!(stock.status.success(), "{}", text(&stock.stderr));
            let expected = s.run("output");
            assert_eq!(expected, (format!("{value}\n"), Some(0), None));
            for mode in ["--forge-mode=cache", "--forge-mode=forge"] {
                let cmd = [&[mode][..], &args].concat();
                let said = s.explain(&cmd);
                assert_eq!(s.run("output"), expected, "{mode} {include:?}\n{said}");
            }
        }
        fs::remove_file(s.path("work/iso646.h")).unwrap();
    }
}

#[test]
fn non_unicode_swift_arguments_reach_the_selected_driver_unchanged() {
    use std::os::unix::ffi::OsStrExt;

    let s = Scratch::new("bytes");
    let probe = s.path("echo-arguments");
    common::write_executable(&probe, "#!/bin/sh\nprintf '%s\\n' \"$@\"\nexit 19\n");
    for tool in ["swift", "swiftc"] {
        let out = s
            .command(FORGE)
            .args([tool, "--forge-mode=forge", "--forge-frontend"])
            .arg(&probe)
            .args(["--", "main.swift", "\u{fffd}"])
            .arg(OsStr::from_bytes(b"raw-\xff"))
            .arg("end")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(19), "{}", text(&out.stderr));
        assert_eq!(out.stdout, b"main.swift\n\xef\xbf\xbd\nraw-\xff\nend\n");
        assert!(out.stderr.is_empty());
    }
}

#[test]
fn initial_separator_belongs_to_the_swift_driver() {
    let s = Scratch::new("separator");
    for tool in ["swift", "swiftc"] {
        common::write_executable(&s.path(tool), "#!/bin/sh\nprintf '%s\\n' \"$@\"\n");
        for prefix in [vec![], vec!["--forge-mode=off", "--"]] {
            let out = s
                .command(FORGE)
                .env("FORGE_SWIFT_BIN", s.path("swiftc"))
                .env("FORGE_SWIFT", "off")
                .arg(tool)
                .args(prefix)
                .args(["--", "-odd.swift"])
                .output()
                .unwrap();
            assert!(out.status.success(), "{}", text(&out.stderr));
            assert_eq!(out.stdout, b"--\n-odd.swift\n");
            assert!(out.stderr.is_empty());
        }
    }
}

/// A one-file WMO link has no supplementary map. The driver still
/// chooses a different scratch directory for the primary object on each run.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn driver_scratch_objects_survive_a_fresh_link_directory_without_a_map() {
    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("temporary-objects");
    let source = |value| s.write("main.swift", &format!("print(\"run\", {value})\n"));
    let args = ["-O", "-wmo", "-num-threads", "1", "-module-name", "App", "main.swift", "-o", "app"];
    for mode in ["--forge-mode=cache", "--forge-mode=forge"] {
        let mut flags = vec![mode];
        flags.extend(args);
        for value in [41, 42] {
            source(value);
            let stock = s.command(&swiftc).args(args).output().unwrap();
            assert!(stock.status.success(), "{}", text(&stock.stderr));
            let expected = s.run("app");
            assert_eq!(expected.0, format!("run {value}\n"));
            for hit in [false, true] {
                fs::remove_file(s.path("work/app")).unwrap();
                let said = s.explain(&flags);
                assert_eq!(s.run("app"), expected);
                assert_eq!(said.contains("from the store (1 object,"), hit, "{mode}: {said}");
                assert!(hit || said.contains(", stored"), "{mode}: {said}");
            }
        }
    }
}

#[test]
fn verbose_swiftc_prints_the_original_frontend() {
    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("verbose-swiftc");
    s.write("main.swift", "print(42)\n");
    let args = ["-O", "-v", "-c", "main.swift", "-o", "main.o"];
    let native = s.command(&swiftc).args(args).output().unwrap();
    assert!(native.status.success(), "{}", text(&native.stderr));
    for mode in ["--forge-mode=cache", "--forge-mode=forge"] {
        fs::remove_file(s.path("work/main.o")).unwrap();
        let out = s.forge(&[&[mode][..], &args].concat(), &[]);
        assert!(out.status.success() && s.path("work/main.o").is_file(), "{mode}: {}", text(&out.stderr));
        assert_eq!(text(&out.stdout), text(&native.stdout), "{mode}");
        assert_eq!(text(&out.stderr), text(&native.stderr), "{mode}");
    }
}

#[test]
fn verbose_swiftpm_prints_the_original_frontend() {
    let s = Scratch::new("verbose-package");
    if host_swiftc().is_none() || !swiftpm(&s) {
        return;
    }
    let pkg = Package::new(&s, "probe", None);
    let args = ["build", "--build-system", "native", "-c", "release", "-j", "2", "--verbose"];
    let transcript = |out: Output| format!("{}\n{}", text(&out.stdout), text(&out.stderr));
    let native = transcript(pkg.swift("swift", &args));
    assert!(native.contains("swift-frontend") && !native.contains("-driver-use-frontend-path"), "{native}");
    fs::remove_dir_all(pkg.dir.join(".build")).unwrap();
    let actual = transcript(pkg.swift(FORGE, &[&["swift"][..], &args].concat()));
    assert!(actual.contains("swift-frontend"), "{actual}");
    assert!(!actual.contains("-driver-use-frontend-path") && !actual.contains("forge-swift/"), "altered compiler command in SwiftPM output");
}

#[test]
fn response_options_keep_the_selected_driver() {
    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("response-options");
    s.write("main.swift", "print(42)\n");
    s.write("flags.rsp", "-v\n");
    s.write("nested.rsp", "@flags.rsp\n");
    for flags in ["@flags.rsp", "@nested.rsp"] {
        let args = ["-O", flags, "-c", "main.swift", "-o", "main.o"];
        let native = s.command(&swiftc).args(args).output().unwrap();
        assert!(native.status.success(), "{}", text(&native.stderr));
        let out = s.forge(&args, &[]);
        assert!(out.status.success(), "{}", text(&out.stderr));
        assert_eq!(text(&out.stdout), text(&native.stdout), "{flags}");
        assert_eq!(text(&out.stderr), text(&native.stderr), "{flags}");
    }
}

fn run_with_pipe(cmd: &mut Command, peer: &mut Command, collect: bool) -> Output {
    use std::os::unix::process::CommandExt;

    let mut pipe = peer.spawn().unwrap();
    let mut child = cmd.process_group(0).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut timed_out = false;
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            // SAFETY: the still-running child leads a private process group.
            unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
            timed_out = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let out = child.wait_with_output().unwrap();
    if collect && out.status.success() {
        let until = Instant::now() + Duration::from_secs(1);
        while Instant::now() < until && pipe.try_wait().unwrap().is_none() {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    let _ = pipe.kill();
    let status = pipe.wait().unwrap();
    assert!(!timed_out, "{cmd:?} did not finish with a single peer");
    if collect {
        assert!(status.success(), "{cmd:?} did not deliver the object to its reader");
    }
    out
}

fn one_shot_pipe(path: &str, data: &str, input: &str) {
    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("one-response");
    s.write("main.swift", "print(42)\n");
    assert!(s.command("mkfifo").arg(path).status().unwrap().success());
    let run = |cmd: &mut Command| {
        let mut writer = s.command("sh");
        writer.args(["-c", r#"printf "%s" "$1" > "$2""#, "write", data, path]);
        let out = run_with_pipe(cmd.args(["-O", input, "-c", "-o", "main.o"]), &mut writer, false);
        let result = if out.status.success() {
            assert!(s.command(&swiftc).args(["main.o", "-o", "app"]).status().unwrap().success());
            fs::remove_file(s.path("work/main.o")).unwrap();
            Some(s.run("app"))
        } else {
            None
        };
        (out.status, out.stdout, out.stderr, result)
    };
    let native = run(&mut s.command(&swiftc));
    assert_eq!(run(s.command(FORGE).arg("swiftc")), native);
}

#[test]
fn response_pipe_is_read_only_by_the_driver() {
    one_shot_pipe("input.rsp", "main.swift\n", "@input.rsp");
}

#[test]
fn swift_source_pipe_is_read_only_by_the_driver() {
    one_shot_pipe("stream.swift", "print(42)\n", "stream.swift");
}

#[test]
fn swift_object_pipe_stays_a_pipe_for_explicit_implicit_and_mapped_outputs() {
    use std::os::unix::fs::FileTypeExt;

    let Some(swiftc) = host_swiftc() else { return };
    let s = Scratch::new("object-pipe");
    s.write("main.swift", "print(42)\n");
    s.write("map.json", r#"{"main.swift":{"object":"main.o"}}"#);
    for extra in [&["-o", "main.o"][..], &[], &["-wmo", "-o", "main.o"], &["-output-file-map", "map.json"]] {
        let args = [&["-O", "-c", "main.swift"][..], extra].concat();
        for mode in ["native", "--forge-mode=cache", "--forge-mode=forge"] {
            let cmd = || {
                let mut cmd = if mode == "native" { s.command(&swiftc) } else { s.command(FORGE) };
                if mode != "native" {
                    cmd.args(["swiftc", mode]);
                }
                cmd.args(&args);
                cmd
            };
            // Populate the store and any saved plan before changing the destination.
            assert!(cmd().status().unwrap().success());
            fs::remove_file(s.path("work/main.o")).unwrap();
            assert!(s.command("mkfifo").arg("main.o").status().unwrap().success());
            // The Swift frontend checks the old contents before opening the writer.
            let peer = &mut s.command("sh");
            peer.args(["-c", "echo old > main.o && exec cat main.o > streamed.o"]);
            let out = run_with_pipe(&mut cmd(), peer, true);
            assert!(out.status.success(), "{args:?} {mode}: {}", text(&out.stderr));
            assert!(fs::metadata(s.path("work/main.o")).unwrap().file_type().is_fifo());
            fs::remove_file(s.path("work/main.o")).unwrap();
            assert!(s.command(&swiftc).args(["streamed.o", "-o", "app"]).status().unwrap().success());
            assert_eq!(s.run("app"), ("42\n".into(), Some(0), None));
            fs::remove_file(s.path("work/streamed.o")).unwrap();
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn xcode_records_the_first_swift_link_in_parallel_and_reopens_each_object() {
    if swiftc().is_none() {
        return;
    }
    for enabled in [false, true] {
        let s = Scratch::new("xcode-first-link");
        let tool = s.command("/usr/bin/xcrun").args(["--find", "swiftc"]).output().unwrap();
        if !tool.status.success() || !text(&tool.stdout).trim().ends_with("XcodeDefault.xctoolchain/usr/bin/swiftc") {
            return;
        }
        let env = [("FORGE_SWIFT_BIN", "/usr/bin/swiftc"), ("FORGE_CC_LINK_PLAN", if enabled { "1" } else { "0" })];
        s.write("main.swift", "@_silgen_name(\"score\") func score() -> Int32\nprint(score())\n");
        for (cold, value) in [(true, 41), (false, 42)] {
            s.write("score.c", &format!("int score(void) {{ return {value}; }}\n"));
            assert!(s.command("/usr/bin/clang").args(["-c", "score.c", "-o", "score.o"]).status().unwrap().success());
            let args = ["-O", "main.swift", "score.o", "-o", "app"];
            assert!(s.command("/usr/bin/swiftc").args(args).status().unwrap().success());
            let expected = s.run("app");
            assert_eq!(expected, (format!("{value}\n"), Some(0), None));
            fs::remove_file(s.path("work/app")).unwrap();
            let out = s.forge(&[&["--forge-mode=forge", "--forge-explain"][..], &args].concat(), &env);
            let log = text(&out.stderr);
            assert!(out.status.success(), "{log}");
            assert_eq!(s.run("app"), expected);
            assert_eq!(log.contains("preparing the link plan while Clang links"), enabled && cold, "{log}");
            assert_eq!(log.contains("reused link plan"), enabled && !cold, "{log}");
            assert_eq!(log.contains("from the store (compiled by Forge)"), !cold, "{log}");
        }
    }
}
