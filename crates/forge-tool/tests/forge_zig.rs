//! `forge zig`: zig, with Forge's code generation and build store for its
//! objects.
//!
//! The first tests stand a script in for `zig`: what reaches it, and how its
//! end reaches the caller. The last ones run zig 0.16 or 0.17 when one is
//! installed (`FORGE_ZIG_BIN`, or `zig` on PATH), offline, in temporary
//! directories only.
#![cfg(unix)]

mod common;

use std::ffi::OsStr;
use std::fs;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

/// A stand-in for `zig`: notes its arguments in `LOG` (one run after the
/// other), then exits with `FAKE_ZIG_EXIT`, or dies of SIGTERM.
const FAKE_ZIG: &str = r#"#!/bin/sh
{
  printf 'run\n'
  for a in "$@"; do printf 'arg:%s\n' "$a"; done
} >> "$LOG"
case "$FAKE_ZIG_EXIT" in
  term) kill -TERM $$; sleep 5 ;;
  *) exit "${FAKE_ZIG_EXIT:-0}" ;;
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
        let dir = std::env::temp_dir().join(format!("forge-zig-{}-{id}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("home")).unwrap();
        fs::create_dir_all(dir.join("work")).unwrap();
        Scratch(dir.canonicalize().unwrap())
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    /// `program` in `work`, without the test's Forge and Zig settings, with
    /// Forge's and zig's directories and `HOME` in the scratch directory.
    fn command(&self, program: impl AsRef<OsStr>) -> Command {
        let mut cmd = Command::new(program);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy();
            if text.starts_with("FORGE_") || text.starts_with("__FORGE_") || text.starts_with("ZIG_") {
                cmd.env_remove(&name);
            }
        }
        let global = std::env::var_os("CI_NATIVE_CACHE")
            .map(|dir| PathBuf::from(dir).join("zig-global"))
            .unwrap_or_else(|| self.path("zig-global"));
        cmd.current_dir(self.path("work"))
            .env("FORGE_HOME", self.path("forge-home"))
            .env("FORGE_STORE", self.path("store"))
            .env("HOME", self.path("home"))
            .env("ZIG_GLOBAL_CACHE_DIR", global)
            .env("ZIG_LOCAL_CACHE_DIR", self.path("zig-local"))
            .env("LOG", self.path("log"));
        cmd
    }

    fn forge(&self, args: &[&str], envs: &[(&str, &str)]) -> Output {
        let _ = fs::remove_file(self.path("log"));
        self.command(FORGE).arg("zig").args(args).envs(envs.iter().copied()).output().unwrap()
    }

    /// The runs of the fake zig: the arguments of each.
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
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn with_fake_zig(name: &str) -> (Scratch, String) {
    let s = Scratch::new(name);
    let zig = s.path("bin/zig");
    common::write_executable(&zig, FAKE_ZIG);
    (s, zig.to_string_lossy().into_owned())
}

#[test]
fn only_the_build_runner_uses_the_pinned_zig() {
    let (s, _) = with_fake_zig("dispatch");
    let pinned = s.path("pinned");
    common::write_executable(&pinned, "#!/bin/sh\nexit 42\n");
    for (dir, code) in [("forge-home/zig-build/x", 42), ("forge-home/cache/native-wrappers/x", 0)] {
        let dir = s.path(dir);
        fs::create_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink(FORGE, dir.join("zig")).unwrap();
        std::os::unix::fs::symlink(&pinned, dir.join("real-zig")).unwrap();
        let out = s.command(dir.join("zig")).arg("version").env("PATH", s.path("bin")).output().unwrap();
        assert_eq!(out.status.code(), Some(code), "{}", text(&out.stderr));
    }
    assert_eq!(s.runs(), [["version"]]);
}

#[test]
fn other_zig_commands_their_exit_codes_and_signals_pass_through() {
    let (s, zig) = with_fake_zig("pass");
    let out = s.forge(&["fmt", "--check", "a.zig", "--forge-explain"], &[("FORGE_ZIG_BIN", &zig), ("FAKE_ZIG_EXIT", "3")]);
    assert_eq!(out.status.code(), Some(3), "{}", text(&out.stderr));
    assert_eq!(s.runs(), [["fmt", "--check", "a.zig", "--forge-explain"]]);

    let out = s.forge(&["--forge-frontend", &zig, "version"], &[("FAKE_ZIG_EXIT", "term")]);
    assert_eq!(out.status.signal(), Some(libc::SIGTERM));
    assert_eq!(s.runs(), [["version"]]);
}

#[test]
fn off_leaves_zig_untouched() {
    let (s, zig) = with_fake_zig("off");
    let args = ["build-obj", "-OReleaseFast", "k.zig", "-femit-bin=x.o"];
    for (flags, envs) in [(&["--forge-mode=off"][..], &[][..]), (&[], &[("FORGE_ZIG", "off")])] {
        let mut all = vec!["--forge-explain", "--forge-frontend", zig.as_str()];
        all.extend(flags);
        all.extend(args);
        let out = s.forge(&all, envs);
        assert!(out.status.success(), "{}", text(&out.stderr));
        assert!(text(&out.stderr).contains("mode off"), "{}", text(&out.stderr));
        assert_eq!(s.runs(), [args]);
    }
}

#[test]
fn zig_compiles_alone_when_forge_cannot() {
    let (s, zig) = with_fake_zig("alone");
    fs::write(s.path("work/k.zig"), "export fn f() u32 { return 1; }\n").unwrap();
    // The fake writes no IR: zig compiles alone, with the arguments as given.
    let args = ["build-obj", "-OReleaseFast", "k.zig", "-femit-bin=x.o"];
    let mut all = vec!["--forge-explain"];
    all.extend(args);
    let out = s.forge(&all, &[("FORGE_ZIG_BIN", &zig)]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let runs = s.runs();
    assert_eq!(runs.last().unwrap(), &args);
    assert!(runs.iter().any(|run| run.iter().any(|a| a.starts_with("-femit-llvm-ir="))), "{runs:?}");
    assert!(text(&out.stderr).contains("zig compiles it"), "{}", text(&out.stderr));

    // What Forge does not know goes to zig at once.
    let args = ["build-obj", "-OReleaseFast", "k.zig", "--unheard-of"];
    let out = s.forge(&args, &[("FORGE_ZIG_BIN", &zig)]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(s.runs(), [args]);
}

/// A stand-in for `zig` that answers `env` and `--show-builtin`, so the store
/// keeps what it makes. It notes its other runs in `LOG`, then writes
/// `FAKE_OBJECT` to `k.o` (not when asked for no object) and edits `k.zig`
/// when `FAKE_EDIT` is set.
const KEYED_FAKE_ZIG: &str = r#"#!/bin/sh
case "$1" in
  env) printf '.{\n    .zig_exe = "%s",\n    .lib_dir = "/fake/lib",\n    .version = "0.16.0",\n}\n' "$0"; exit 0 ;;
esac
for a in "$@"; do
  [ "$a" = --show-builtin ] && { printf 'pub const object_format: std.Target.ObjectFormat = .elf;\n'; exit 0; }
done
{
  printf 'run\n'
  for a in "$@"; do printf 'arg:%s\n' "$a"; done
} >> "$LOG"
case " $* " in *" -fno-emit-bin "*) exit 0 ;; esac
[ -n "$FAKE_OBJECT" ] && printf '%s' "$FAKE_OBJECT" > k.o
[ -n "$FAKE_EDIT" ] && printf '// edited\n' >> k.zig
exit 0
"#;

#[test]
fn the_store_keeps_only_what_zig_wrote_for_the_files_it_read() {
    let s = Scratch::new("keyed");
    let zig = s.path("bin/zig");
    common::write_executable(&zig, KEYED_FAKE_ZIG);
    let zig = zig.to_string_lossy().into_owned();
    let source = "export fn f() u32 {\n    return 1;\n}\n";
    fs::write(s.path("work/k.zig"), source).unwrap();
    fs::write(s.path("work/k.o"), "older").unwrap();
    let object = || fs::read_to_string(s.path("work/k.o")).unwrap();
    // A Debug build: zig compiles it, and the store keeps the object.
    let forge = |object: &str, more: &[(&str, &str)]| {
        let mut envs = vec![("FORGE_ZIG_BIN", zig.as_str()), ("FAKE_OBJECT", object)];
        envs.extend(more);
        let out = s.forge(&["--forge-explain", "build-obj", "k.zig"], &envs);
        assert!(out.status.success(), "{}", text(&out.stderr));
        (text(&out.stderr), s.runs().len())
    };

    // zig writes no k.o: the older one is not what it made.
    let (said, runs) = forge("", &[]);
    assert!(said.contains("k.o: compiled by zig, not stored: zig did not write k.o") && runs == 1, "{said}");
    let (said, runs) = forge("", &[]);
    assert!(!said.contains("from the store") && runs == 1 && object() == "older", "{said}");

    // k.zig changes while zig compiles: its object is not the one of the
    // file the key read.
    let (said, _) = forge("of the edit", &[("FAKE_EDIT", "1")]);
    assert!(said.contains("not stored: a file of the module changed"), "{said}");
    fs::write(s.path("work/k.zig"), source).unwrap();
    let (said, runs) = forge("fresh", &[]);
    assert!(said.contains("compiled by zig, stored") && runs == 1 && object() == "fresh", "{said}");
    let (said, runs) = forge("", &[]);
    assert!(said.contains("k.o: from the store (compiled by zig)") && runs == 0 && object() == "fresh", "{said}");

    // Another zig at the same path, of the same version.
    common::write_executable(&s.path("bin/zig"), &format!("{KEYED_FAKE_ZIG}# rebuilt\n"));
    let (said, runs) = forge("by the new zig", &[]);
    assert!(said.contains("compiled by zig, stored") && runs == 1 && object() == "by the new zig", "{said}");

    // Forge fails for a reason that may not last (here zig writes no IR):
    // zig's object does not stand for Forge's.
    let release = |object: &str| {
        let out = s.forge(&["--forge-explain", "build-obj", "-OReleaseFast", "k.zig"], &[("FORGE_ZIG_BIN", &zig), ("FAKE_OBJECT", object)]);
        assert!(out.status.success(), "{}", text(&out.stderr));
        (text(&out.stderr), s.runs())
    };
    let (said, runs) = release("zig's");
    assert!(said.contains("not stored: Forge may compile it the next time"), "{said}");
    assert_eq!((runs.len(), object()), (2, "zig's".to_string()), "{said}");
    let (said, runs) = release("zig's again");
    assert!(!said.contains("from the store") && runs.len() == 2 && object() == "zig's again", "{said}");
}

#[test]
fn usage_errors_and_a_missing_zig() {
    let s = Scratch::new("usage");
    let out = s.forge(&["--help"], &[]);
    assert!(out.status.success() && text(&out.stdout).contains("usage: forge zig"));
    let out = s.forge(&["--forge-mode=fast", "version"], &[]);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).contains("--forge-mode=fast"));
    let missing = s.path("no/zig");
    let out = s.forge(&["--forge-frontend", missing.to_str().unwrap(), "version"], &[]);
    assert_eq!(out.status.code(), Some(127), "{}", text(&out.stderr));
}

// ------------------------------------------------------------ real zig

/// A supported zig when one is installed: `FORGE_ZIG_BIN`, or `zig` on PATH.
fn real_zig() -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let mut zig = std::env::var_os("FORGE_ZIG_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("zig"));
    // The tests change directory and also inspect the SDK next to the
    // executable. Only Command, not canonicalize, searches PATH.
    if zig.components().count() == 1 {
        zig = std::env::split_paths(&std::env::var_os("PATH")?)
            .map(|dir| dir.join(&zig))
            .find(|path| path.metadata().is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0))?;
    }
    let zig = std::path::absolute(zig).ok()?;
    let out = Command::new(&zig).arg("version").output().ok()?;
    let version = text(&out.stdout);
    let known = out.status.success() && ["0.16.", "0.17."].iter().any(|v| version.starts_with(v));
    if !known {
        eprintln!("note: no zig 0.16 or 0.17 (FORGE_ZIG_BIN, or zig on PATH): skipped");
    }
    known.then_some(zig)
}

/// Zig compiles for the processor of the machine. The vectors LLVM makes of
/// its library for one with AVX-512 are among those Forge leaves to zig.
const CPU: &[&str] = if cfg!(target_arch = "x86_64") { &["-mcpu=baseline"] } else { &[] };

/// The same for a build script. On Linux its programs also need the C library,
/// without which they start with assembly. Debug programs have two parts Forge
/// leaves to zig on x86-64: the assembly for Valgrind, and the handlers of
/// `-fsanitize-c`, which print the `long double`.
fn for_host(build: &str) -> String {
    let host = if cfg!(target_arch = "x86_64") { "b.resolveTargetQuery(.{ .cpu_model = .baseline })" } else { "b.graph.host" };
    let libc = if cfg!(target_os = "linux") { ", .link_libc = true, .valgrind = false, .sanitize_c = .off" } else { "" };
    build.replace("b.graph.host", &format!("{host}{libc}"))
}

/// What `forge zig build` says, without the program that runs the build
/// script on Linux: zig links it without the C library.
fn without_configurer(said: &str) -> String {
    said.lines().filter(|line| !cfg!(target_os = "linux") || !line.contains(" configurer: ")).map(|line| format!("{line}\n")).collect()
}

const LIB: &str = r#"const std = @import("std");
const util = @import("util.zig");

export fn zf_sum(p: [*]const u32, n: usize) u64 {
    var total: u64 = 0;
    for (p[0..n]) |x| total += util.weight(x);
    return total;
}

export fn zf_fnv(p: [*]const u8, n: usize) u64 {
    return std.hash.Fnv1a_64.hash(p[0..n]);
}

export fn zf_sorted_median(p: [*]u32, n: usize) u32 {
    std.mem.sort(u32, p[0..n], {}, std.sort.asc(u32));
    return p[n / 2];
}
"#;

const UTIL: &str = "pub fn weight(x: u32) u64 {\n    return @as(u64, x) * 3 + 1;\n}\n";

const MAIN_C: &str = r#"#include <stdint.h>
#include <stdio.h>
#include <string.h>
uint64_t zf_sum(const uint32_t *p, size_t n);
uint64_t zf_fnv(const uint8_t *p, size_t n);
uint32_t zf_sorted_median(uint32_t *p, size_t n);
int main(void) {
    uint32_t v[7] = {9, 4, 7, 1, 8, 2, 6};
    const char *s = "zig and forge";
    printf("%llu %016llx ", (unsigned long long)zf_sum(v, 7), (unsigned long long)zf_fnv((const uint8_t *)s, strlen(s)));
    printf("%u\n", zf_sorted_median(v, 7));
    return 0;
}
"#;

/// A program of libc alone.
const APP: &str = r#"const std = @import("std");

fn collatz(limit: u64) u64 {
    var best: u64 = 0;
    var n: u64 = 1;
    while (n < limit) : (n += 1) {
        var x = n;
        var steps: u64 = 0;
        while (x != 1) : (steps += 1) x = if (x & 1 == 0) x / 2 else 3 * x + 1;
        best = @max(best, steps);
    }
    return best;
}

pub fn main(init: std.process.Init.Minimal) u8 {
    const limit: u64 = @as(u64, 1000) * init.args.vector.len;
    var words = [_][]const u8{ "pear", "apple", "fig", "kiwi", "banana" };
    std.mem.sort([]const u8, &words, {}, struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.less);
    _ = std.c.printf("collatz %llu first %s hash %llx\n", collatz(limit), words[0].ptr, std.hash.Wyhash.hash(7, words[4]));
    return @intCast(collatz(100) % 200);
}
"#;

/// A program that prints with `std.Io`, whose code asks for return addresses
/// (the first frame of a stack trace), and for its own. It panics with five
/// arguments.
const HELLO: &str = r#"const std = @import("std");

export var sink: usize = 0;

noinline fn where() usize {
    return @returnAddress();
}

noinline fn caller_a() usize {
    const address = where();
    sink +%= 1;
    return address;
}

noinline fn caller_b() usize {
    sink +%= 2;
    const address = where();
    sink +%= 3;
    return address;
}

noinline fn deep(n: u32) usize {
    if (n == 0) return where();
    const address = deep(n - 1);
    sink +%= address;
    return address;
}

fn within(address: usize, function: *const anyopaque) bool {
    return address > @intFromPtr(function) and address < @intFromPtr(function) + 256;
}

noinline fn at(items: []const u32, i: usize) u32 {
    return items[i];
}

pub fn main(init: std.process.Init.Minimal) void {
    const a = caller_a();
    const b = caller_b();
    std.debug.print("callers {} {} {}\n", .{ within(a, &caller_a), within(b, &caller_b), within(deep(3), &deep) });
    std.debug.print("hello {d} {s} {x}\n", .{ 42, "world", 0xbeef });
    const items = [_]u32{ 10, 20, 30, 40, 50 };
    std.debug.print("item {d}\n", .{at(&items, init.args.vector.len)});
}
"#;

/// Assembly outside of any function: Forge leaves the module to zig.
const ASSEMBLY: &str = "comptime {\n    asm (\".p2align 2\");\n}\nexport fn one() u32 {\n    return 1;\n}\n";

fn has(path: &Path, bytes: &[u8]) -> bool {
    fs::read(path).unwrap().windows(bytes.len()).any(|w| w == bytes)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn zig_restores_the_linked_image_and_invalidates_it_on_an_embedded_edit() {
    use std::os::unix::fs::PermissionsExt;
    let Some(zig) = real_zig() else { return };
    let s = Scratch::new("zig-image");
    let env = s.command(&zig).arg("env").output().unwrap();
    let info = text(&env.stdout);
    if !info.contains(".version = \"0.16.0\"") && !info.contains(".version = \"0.17.1\"") {
        eprintln!("no supported Zig image linker: skipped");
        return;
    }
    let lib = info.lines().find_map(|line| line.trim().strip_prefix(".lib_dir = \"")?.split_once('"').map(|(dir, _)| dir)).unwrap();
    let direct = Path::new(lib).parent().unwrap().join("zig");
    if !direct.is_file() {
        eprintln!("no standalone Zig distribution: skipped");
        return;
    }
    let asset = s.path("work/asset");
    fs::write(s.path("work/main.zig"), r#"pub export fn main() c_int { return @embedFile("asset")[0]; }"#).unwrap();
    let build = |event: &str, expected: i32| {
        let exe = s.path("work/product");
        let _ = fs::remove_file(&exe);
        let out = s
            .command(FORGE)
            // Cargo sets a loader override, which deliberately disables link reuse.
            .env_remove("DYLD_FALLBACK_LIBRARY_PATH")
            .env("FORGE_ZIG_BIN", &direct)
            .env_remove("SDKROOT")
            .env_remove("DEVELOPER_DIR")
            .env_remove("MACOSX_DEPLOYMENT_TARGET")
            .args(["zig", "--forge-mode=forge", "--forge-explain", "build-exe", "-j2", "-OReleaseFast", "main.zig", "-lc", "-femit-bin=product"])
            .output()
            .unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success() && out.stdout.is_empty(), "{log}");
        assert!(log.contains(event), "{log}");
        let ran = Command::new(&exe).output().unwrap();
        assert_eq!(ran.status.code(), Some(expected));
        assert!(ran.stdout.is_empty() && ran.stderr.is_empty());
        (fs::read(&exe).unwrap(), fs::metadata(&exe).unwrap().permissions().mode())
    };
    fs::write(&asset, [23]).unwrap();
    let first = build("linked by zig", 23);
    assert!(first == build("reused Zig link from the store (identical object)", 23));
    let before = fs::metadata(&asset).unwrap().modified().unwrap();
    fs::write(&asset, [41]).unwrap();
    fs::File::options().write(true).open(&asset).unwrap().set_modified(before).unwrap();
    let changed = build("linked by zig", 41);
    assert!(changed.0 != first.0);
    assert!(changed == build("reused Zig link from the store (identical object)", 41));

    let write = |n: u32| fs::write(s.path("work/main.zig"), format!("pub export fn main() c_int {{ return {n}; }}")).unwrap();
    write(53);
    build("linked by zig", 53);
    write(54);
    let edited = build("relinked arm64 immediates", 54);
    assert!(edited == build("reused Zig link from the store (identical object)", 54));
    let check = Command::new("/usr/bin/codesign").args(["--verify", "--strict"]).arg(s.path("work/product")).output().unwrap();
    assert!(check.status.success(), "{}", text(&check.stderr));
}

#[test]
fn raw_zig_assets_are_cached_and_edits_invalidate_them_with_real_zig() {
    let Some(zig) = real_zig() else { return };
    let s = Scratch::new("embed");
    let source = "const data = @embedFile(\"asset.zig\");\nexport fn byte() u32 { return data[0]; }\n";
    fs::write(s.path("work/read.zig"), source).unwrap();
    let compile = || {
        let out = s.forge(&["--forge-explain", "build-obj", "-OReleaseFast", "read.zig"], &[("FORGE_ZIG_BIN", &zig.to_string_lossy())]);
        let said = text(&out.stderr);
        assert!(out.status.success(), "{said}");
        let path = s.path("work/read.o");
        let object = fs::read(&path).unwrap();
        fs::remove_file(path).unwrap();
        (said, object)
    };
    fs::write(s.path("work/asset.zig"), [42, 0xff]).unwrap();
    let (said, first) = compile();
    assert!(said.contains("compiled by Forge") && said.contains(", stored"), "{said}");
    let (said, hit) = compile();
    assert!(said.contains("from the store") && hit == first, "{said}");
    fs::write(s.path("work/asset.zig"), [43, 0xff]).unwrap();
    let (said, edited) = compile();
    assert!(said.contains("compiled by Forge") && said.contains(", stored") && edited != first, "{said}");
}

#[test]
fn restored_source_timestamp_does_not_poison_a_new_object_key() {
    let Some(zig) = real_zig() else { return };
    let zig = zig.to_string_lossy();
    for mode in ["--forge-mode=forge", "--forge-mode=cache"] {
        let s = Scratch::new("source-time");
        let dependency = s.path("work/number.zig");
        fs::write(s.path("work/main.zig"), r#"pub export fn main() c_int { return @import("number.zig").value; }"#).unwrap();
        let old = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_600_000_000);
        for (expected, time, hit) in [(23, old, false), (41, old, false), (41, std::time::SystemTime::now(), true)] {
            fs::write(&dependency, format!("pub const value: c_int = {expected};\n")).unwrap();
            fs::File::options().write(true).open(&dependency).unwrap().set_modified(time).unwrap();
            let args = [mode, "--forge-explain", "build-obj", "-OReleaseFast", "main.zig", "-lc"];
            let out = s.forge(&args, &[("FORGE_ZIG_BIN", &zig)]);
            let said = text(&out.stderr);
            assert!(out.status.success() && said.contains("from the store") == hit, "{said}");
            let cc = s.command("cc").args(["main.o", "-o", "result"]).output().unwrap();
            assert!(cc.status.success(), "{}", text(&cc.stderr));
            let result = s.command("./result").output().unwrap();
            assert_eq!(result.status.code(), Some(expected), "{mode}: {said}");
            fs::remove_file(s.path("work/main.o")).unwrap();
        }
    }
}

#[test]
fn zig_objects_executables_and_libraries_with_real_zig() {
    let Some(zig) = real_zig() else { return };
    let zig = zig.to_string_lossy().into_owned();
    let s = Scratch::new("real");
    let work = |rel: &str| s.path("work").join(rel);
    fs::write(work("lib.zig"), LIB).unwrap();
    fs::write(work("util.zig"), UTIL).unwrap();
    fs::write(work("main.c"), MAIN_C).unwrap();
    fs::write(work("app.zig"), APP).unwrap();
    fs::write(work("hello.zig"), HELLO).unwrap();
    fs::write(work("assembly.zig"), ASSEMBLY).unwrap();
    let env = [("FORGE_ZIG_BIN", zig.as_str())];
    let forge = |args: &[&str]| {
        let mut all = vec!["--forge-explain"];
        all.extend(args);
        let out = s.forge(&all, &env);
        assert!(out.status.success(), "forge zig {args:?}: {}", text(&out.stderr));
        text(&out.stderr)
    };
    let run = |program: &str, args: &[&str]| {
        let out = s.command(program).args(args).output().unwrap();
        assert!(out.status.success(), "{program}: {}", text(&out.stderr));
        text(&out.stdout)
    };
    let section: &[u8] = if cfg!(target_os = "macos") { b"__forge_ir" } else { b".forge.ir" };

    // An object of `export fn`s, compiled by Forge, in a C program.
    let said = forge(&["build-obj", "-OReleaseFast", "lib.zig"]);
    assert!(said.contains("lib.o: compiled by Forge") && said.contains("stored"), "{said}");
    assert!(has(&work("lib.o"), section));
    let first = fs::read(work("lib.o")).unwrap();
    let said = forge(&["build-obj", "-OReleaseFast", "lib.zig"]);
    assert!(said.contains("lib.o: from the store (compiled by Forge)"), "{said}");
    assert_eq!(fs::read(work("lib.o")).unwrap(), first);
    run(&zig, &["cc", "-O2", "main.c", "lib.o", "-o", "c-forge"]);
    let with_forge = run(work("c-forge").to_str().unwrap(), &[]);
    assert!(with_forge.starts_with("118 ") && with_forge.ends_with(" 6\n"), "{with_forge}");
    run(&zig, &["build-obj", "-OReleaseFast", "lib.zig", "-femit-bin=stock.o"]);
    run(&zig, &["cc", "-O2", "main.c", "stock.o", "-o", "c-stock"]);
    assert_eq!(with_forge, run(work("c-stock").to_str().unwrap(), &[]));

    // An imported file is in the key; the IR can stay out of the object.
    fs::write(work("util.zig"), UTIL.replace("* 3 + 1", "* 5 + 1")).unwrap();
    let said = forge(&["--forge-no-embed-ir", "build-obj", "-OReleaseSmall", "lib.zig", "-femit-bin=small.o"]);
    assert!(said.contains("small.o: compiled by Forge") && said.contains("no .forge.ir"), "{said}");
    assert!(!has(&work("small.o"), section));
    run(&zig, &["cc", "-O2", "main.c", "small.o", "-o", "c-small"]);
    assert!(run(work("c-small").to_str().unwrap(), &[]).starts_with("192 "));

    // An executable: Forge's object, linked by zig, runs as zig's does.
    let app = [&["build-exe", "-OReleaseFast", "app.zig", "-lc", "-femit-bin=app-forge"], CPU].concat();
    let said = forge(&app);
    assert!(said.contains("app: compiled by Forge") && said.contains("app: linked by zig"), "{said}");
    let out = s.command(work("app-forge")).args(["x", "y"]).output().unwrap();
    run(&zig, &["build-exe", "-OReleaseFast", "app.zig", "-lc", "-femit-bin=app-stock"]);
    let stock = s.command(work("app-stock")).args(["x", "y"]).output().unwrap();
    assert_eq!((out.status.code(), text(&out.stdout)), (stock.status.code(), text(&stock.stdout)));
    assert!(text(&out.stdout).starts_with("collatz ") && text(&out.stdout).contains(" first apple hash "), "{}", text(&out.stdout));
    let said = forge(&app);
    assert!(said.contains("app: from the store (compiled by Forge)"), "{said}");

    // Libraries: static with the IR, dynamic without.
    let said = forge(&["build-lib", "-OReleaseFast", "lib.zig"]);
    assert!(said.contains("lib: compiled by Forge") && !said.contains("no .forge.ir"), "{said}");
    let said = forge(&["build-lib", "-OReleaseFast", "-dynamic", "lib.zig"]);
    assert!(said.contains("lib: compiled by Forge") && said.contains("no .forge.ir"), "{said}");

    // What Forge does not compile, zig does, and the store remembers why.
    let said = forge(&["build-obj", "-OReleaseFast", "assembly.zig"]);
    assert!(said.contains("assembly.o: zig compiles it: ") && work("assembly.o").is_file(), "{said}");
    let said = forge(&["build-obj", "-OReleaseFast", "assembly.zig"]);
    assert!(said.contains("assembly.o: from the store (compiled by zig)"), "{said}");
    let said = forge(&["build-lib", "-OReleaseFast", "assembly.zig"]);
    assert!(said.contains("assembly: zig compiles it: "), "{said}");
    let said = forge(&["build-lib", "-OReleaseFast", "assembly.zig"]);
    assert!(said.contains("assembly: zig compiles it, as the last time"), "{said}");

    // Debug builds are zig's, and the store keeps their objects.
    let said = forge(&["build-obj", "lib.zig", "-femit-bin=debug.o"]);
    assert!(said.contains("a Debug build") && said.contains("debug.o: compiled by zig, stored"), "{said}");
    let said = forge(&["--forge-mode=cache", "build-obj", "lib.zig", "-femit-bin=debug.o"]);
    assert!(said.contains("debug.o: from the store (compiled by zig)"), "{said}");

    // zig's errors, once, and its exit code.
    fs::write(work("bad.zig"), "export fn f() u32 { return undefined_name; }\n").unwrap();
    let out = s.forge(&["build-obj", "-OReleaseFast", "bad.zig"], &env);
    let stock = s.command(&zig).args(["build-obj", "-OReleaseFast", "bad.zig"]).output().unwrap();
    assert_eq!(out.status.code(), stock.status.code());
    assert_eq!(text(&out.stderr).matches("use of undeclared identifier").count(), 1, "{}", text(&out.stderr));

    let out = s.forge(&["version"], &env);
    assert_eq!(out.stdout, s.command(&zig).arg("version").output().unwrap().stdout);
}

/// A program that prints with `std.Io` is Forge's in each mode, finds the
/// addresses it returns to, and panics as zig's does.
#[test]
fn programs_that_print_find_their_callers_with_real_zig() {
    let Some(zig) = real_zig() else { return };
    let zig = zig.to_string_lossy().into_owned();
    let s = Scratch::new("hello");
    fs::write(s.path("work/hello.zig"), HELLO).unwrap();
    // Without libc, zig's program starts with assembly on Linux.
    let libc = if cfg!(target_os = "linux") { &["-lc"][..] } else { &[] };
    for mode in ["ReleaseFast", "ReleaseSafe", "ReleaseSmall"] {
        let optimize = format!("-O{mode}");
        let args = [&["--forge-explain", "build-exe", &optimize, "hello.zig"], libc, CPU].concat();
        let out = s.forge(&args, &[("FORGE_ZIG_BIN", &zig)]);
        let said = text(&out.stderr);
        assert!(out.status.success() && said.contains("hello: compiled by Forge") && said.contains("hello: linked by zig"), "{said}");
        let run = |more: &[&str]| s.command(s.path("work/hello")).args(more).output().unwrap();
        let printed = "callers true true true\nhello 42 world beef\n";
        let out = run(&["x", "y"]);
        assert_eq!((out.status.code(), text(&out.stderr)), (Some(0), format!("{printed}item 40\n")), "{mode}");
        if mode == "ReleaseSafe" {
            let out = run(&["x"; 4]);
            let said = text(&out.stderr);
            assert_eq!(out.status.signal(), Some(libc::SIGABRT), "{said}");
            assert!(said.starts_with(&format!("{printed}thread ")) && said.contains("panic: index out of bounds: index 5, len 5"), "{said}");
        }
    }
}

const HELPER: &str = "export fn helper_value() u32 {\n    return 21;\n}\n";

/// A program that calls a function of another object.
const CALLS_HELPER: &str = r#"const std = @import("std");

extern fn helper_value() u32;

pub fn main(init: std.process.Init.Minimal) u8 {
    _ = init;
    return @intCast(helper_value() * 2);
}
"#;

/// zig names what it makes after its first input: an object or an archive
/// before the root source file leaves the name to the root all the same.
#[test]
fn link_inputs_before_the_root_keep_its_name_with_real_zig() {
    let Some(zig) = real_zig() else { return };
    let zig = zig.to_string_lossy().into_owned();
    let s = Scratch::new("name");
    let work = |rel: &str| s.path("work").join(rel);
    fs::write(work("helper.zig"), HELPER).unwrap();
    fs::write(work("main.zig"), CALLS_HELPER).unwrap();
    fs::write(work("lib.zig"), LIB).unwrap();
    fs::write(work("util.zig"), UTIL).unwrap();
    let env = [("FORGE_ZIG_BIN", zig.as_str())];
    let forge = |args: &[&str]| {
        let mut all = vec!["--forge-explain"];
        all.extend(args);
        let out = s.forge(&all, &env);
        assert!(out.status.success(), "forge zig {args:?}: {}", text(&out.stderr));
        text(&out.stderr)
    };
    let zig_run = |args: &[&str]| {
        let out = s.command(&zig).args(args).output().unwrap();
        assert!(out.status.success(), "zig {args:?}: {}", text(&out.stderr));
    };
    zig_run(&["build-obj", "-OReleaseFast", "helper.zig"]);
    zig_run(&["build-lib", "-OReleaseFast", "helper.zig", "--name", "dep"]);

    let said = forge(&["build-exe", "-OReleaseFast", "helper.o", "main.zig", "-lc"]);
    assert!(said.contains("main: compiled by Forge") && said.contains("main: linked by zig"), "{said}");
    assert!(work("main").is_file() && !work("helper").exists(), "{said}");
    assert_eq!(s.command(work("main")).output().unwrap().status.code(), Some(42));

    let said = forge(&["build-lib", "-OReleaseFast", "libdep.a", "lib.zig"]);
    assert!(said.contains("lib: compiled by Forge") && said.contains("lib: linked by zig"), "{said}");
    assert!(work("liblib.a").is_file() && !work("liblibdep.a").exists(), "{said}");
}

/// `-ofmt=c` makes `k.c`: an older `k.o` is not what zig made of it.
#[test]
fn another_object_format_never_takes_an_older_object_with_real_zig() {
    let Some(zig) = real_zig() else { return };
    let zig = zig.to_string_lossy().into_owned();
    let s = Scratch::new("ofmt");
    let work = |rel: &str| s.path("work").join(rel);
    fs::write(work("k.zig"), "export fn k_add(a: u32, b: u32) u32 {\n    return a +% b;\n}\n").unwrap();
    let env = [("FORGE_ZIG_BIN", zig.as_str())];
    let forge = |args: &[&str]| {
        let mut all = vec!["--forge-explain"];
        all.extend(args);
        let out = s.forge(&all, &env);
        assert!(out.status.success(), "forge zig {args:?}: {}", text(&out.stderr));
        text(&out.stderr)
    };
    let said = forge(&["build-obj", "-OReleaseFast", "k.zig"]);
    assert!(said.contains("k.o: compiled by Forge"), "{said}");
    let object = fs::read(work("k.o")).unwrap();
    let said = forge(&["build-obj", "-OReleaseFast", "-ofmt=c", "k.zig"]);
    assert!(fs::read_to_string(work("k.c")).unwrap().contains("k_add"), "{said}");
    fs::remove_file(work("k.c")).unwrap();
    let said = forge(&["build-obj", "-OReleaseFast", "-ofmt=c", "k.zig"]);
    assert!(!said.contains("from the store"), "{said}");
    assert!(fs::read_to_string(work("k.c")).unwrap().contains("k_add"), "{said}");
    assert_eq!(fs::read(work("k.o")).unwrap(), object);
}

/// The pre-optimization printer in Zig 0.17.1 emits a second separator
/// before branch weights. Keep the following source location intact.
#[test]
fn zig_branch_weights_with_an_empty_separator() {
    let source = r#"define void @branch(i1 %cond) {
entry:
  br i1 %cond, label %yes, label %no, , !prof !4, !dbg !5
yes:
  ret void
no:
  ret void
}"#;
    let module = forge_llvm_ir::parse_module(source).unwrap();
    assert_eq!(module.functions[0].blocks[0].insts[0].dbg, Some(5));
    for malformed in [", , !dbg !5", ", , , !prof !4", ", ,"] {
        assert!(forge_llvm_ir::parse_module(&source.replace(", , !prof !4, !dbg !5", malformed)).is_err());
    }
}

#[test]
fn zig_cpu_feature_sets_span_three_arm64_registers() {
    let source = r#"target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-apple-macosx15.0.0"
define i64 @difference(ptr %a, ptr %b) {
  %x = load <6 x i64>, ptr %a, align 8
  %y = load <6 x i64>, ptr %b, align 8
  %not = xor <6 x i64> %y, <i64 -1, i64 -1, i64 -1, i64 -1, i64 -1, i64 -1>
  %z = and <6 x i64> %x, %not
  %last = extractelement <6 x i64> %z, i64 5
  ret i64 %last
}"#;
    let module = forge_llvm_ir::parse_module(source).unwrap();
    let lowered = forge_llvm_ir::lower_module(&module, &Default::default()).unwrap();
    forge::ir::verify::verify_module(&lowered.module).unwrap();
    let volatile = source.replace("load <", "load volatile <");
    let module = forge_llvm_ir::parse_module(&volatile).unwrap();
    assert!(forge_llvm_ir::lower_module(&module, &Default::default()).is_err());
}

/// A program of two modules, options and a C source, a static library of the
/// second module, and a program that links the library.
const BUILD_ZIG: &str = r#"const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const options = b.addOptions();
    options.addOption(u32, "rounds", 3);
    const core = b.addModule("core", .{ .root_source_file = b.path("src/core.zig"), .target = target, .optimize = optimize });
    core.addOptions("config", options);

    const tool = b.addExecutable(.{ .name = "tool", .root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    }) });
    tool.root_module.addCSourceFile(.{ .file = b.path("mix.c"), .flags = &.{"-DMIX=5"} });
    b.installArtifact(tool);

    const stats = b.addLibrary(.{ .name = "stats", .linkage = .static, .root_module = b.createModule(.{
        .root_source_file = b.path("src/stats.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "core", .module = core }},
    }) });
    b.installArtifact(stats);
    const user = b.addExecutable(.{ .name = "user", .root_module = b.createModule(.{
        .root_source_file = b.path("src/user.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    }) });
    user.root_module.linkLibrary(stats);
    b.installArtifact(user);

    const run = b.addRunArtifact(tool);
    // (The arguments after `--`: zig 0.16, then 0.17.)
    if (@hasField(std.Build, "args")) {
        if (b.args) |args| run.addArgs(args);
    } else run.addPassthruArgs();
    b.step("run", "Run the tool").dependOn(&run.step);
}
"#;

const PROJECT: &[(&str, &str)] = &[
    ("build.zig", BUILD_ZIG),
    ("mix.c", "unsigned mix(unsigned v) { return v * MIX + 1; }\n"),
    (
        "src/core.zig",
        "const config = @import(\"config\");\npub const text = @import(\"text.zig\");\npub fn grow(v: u32) u32 {\n    var r = v;\n    for (0..config.rounds) |_| r = r *% 3 +% 1;\n    return r;\n}\n",
    ),
    ("src/text.zig", "pub const name = \"first\";\n"),
    (
        "src/main.zig",
        "const std = @import(\"std\");\nconst core = @import(\"core\");\nextern fn mix(v: u32) u32;\npub fn main(init: std.process.Init.Minimal) u8 {\n    const n: u32 = @intCast(init.args.vector.len);\n    _ = std.c.printf(\"%s %u %u\\n\", core.text.name.ptr, core.grow(n), mix(n));\n    return if (n > 3) 9 else 0;\n}\n",
    ),
    ("src/stats.zig", "const core = @import(\"core\");\nexport fn stats_grow(v: u32) u32 {\n    return core.grow(v) +% @as(u32, @intCast(core.text.name.len));\n}\n"),
    (
        "src/user.zig",
        "const std = @import(\"std\");\nextern fn stats_grow(v: u32) u32;\npub fn main() void {\n    _ = std.c.printf(\"%u\\n\", stats_grow(4));\n}\n",
    ),
];

#[test]
fn zig_build_can_use_debug_line_tables_for_host_executables() {
    let Some(zig) = real_zig() else { return };
    let zig = zig.to_string_lossy().into_owned();
    let s = Scratch::new("debug-lines");
    let build = r#"const std = @import("std");

pub fn build(b: *std.Build) void {
    const tool = b.addExecutable(.{ .name = @import("settings.zig").name, .root_module = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = b.graph.host,
    }) });
    b.installArtifact(tool);
}
"#;
    let main = r#"var n: f128 = 40.75;
pub fn main() u8 {
    const p: *volatile f128 = &n;
    return @intFromFloat(@round(p.*));
}
"#;
    fs::write(s.path("work/build.zig"), for_host(build)).unwrap();
    let settings = s.path("work/settings.zig");
    fs::write(&settings, "pub const name = \"host\";\n").unwrap();
    let source = s.path("work/main.zig");
    fs::write(&source, main).unwrap();
    let env = [("FORGE_ZIG_BIN", zig.as_str()), ("FORGE_ZIG_DEBUG_LINES", "1")];
    let check = |name: &str, expected: i32, action: &str| {
        let out = s
            .command(FORGE)
            .args(["zig", "--forge-explain", "build", "-j2"])
            .envs(env)
            .env_remove("DYLD_FALLBACK_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .env_remove("SDKROOT")
            .env_remove("DEVELOPER_DIR")
            .env_remove("MACOSX_DEPLOYMENT_TARGET")
            .output()
            .unwrap();
        let said = text(&out.stderr);
        assert!(out.status.success() && said.contains(action) && !without_configurer(&said).contains("zig compiles"), "{said}");
        assert_eq!(s.command(s.path(&format!("work/zig-out/bin/{name}"))).output().unwrap().status.code(), Some(expected));
        said
    };
    let cold = check("host", 41, "host: compiled by Forge");
    let warm = check("host", 41, "host: from the store (compiled by Forge)");
    let maker = cfg!(target_os = "macos") && Command::new(&zig).arg("version").output().unwrap().stdout == b"0.17.1\n";
    if maker {
        assert!(cold.contains("configurer: compiled by Forge"), "{cold}");
        assert!(!warm.contains("configurer:"), "{warm}");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if Path::new(&zig).canonicalize().unwrap().parent().unwrap().join("lib/compiler/Maker.zig").is_file() {
            assert!(cold.contains("maker: compiled by Forge"), "{cold}");
            assert!(warm.contains("maker: from the store (compiled by Forge)"), "{warm}");
        }
    }
    let time = source.metadata().unwrap().modified().unwrap();
    fs::write(&source, main.replace("40.75", "10.75")).unwrap();
    fs::File::options().write(true).open(&source).unwrap().set_modified(time).unwrap();
    check("host", 11, "host: compiled by Forge");
    // maker must know every source read by the front end, including imports
    // of the build script that the link of the finished object cannot see.
    fs::write(settings, "pub const name = \"renamed\";\n").unwrap();
    let edited = check("renamed", 11, "renamed: compiled by Forge");
    if maker {
        assert!(edited.contains("configurer: compiled by Forge"), "{edited}");
    }
}

#[test]
fn zig_build_runs_filtered_test_executables_and_invalidates_the_test_key() {
    let Some(zig) = real_zig() else { return };
    if Command::new(&zig).arg("version").output().unwrap().stdout != b"0.17.1\n" {
        return;
    }
    let zig = zig.to_string_lossy().into_owned();
    let s = Scratch::new("test-mode");
    let build = r#"const std = @import("std");

pub fn build(b: *std.Build) void {
    const module = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = b.graph.host,
        .optimize = .fast,
    });
    const suite = b.addTest(.{ .name = "suite", .root_module = module, .filters = &.{b.option([]const u8, "filter", "Test filter") orelse "selected"} });
    const run = b.addRunArtifact(suite);
    b.step("test", "Run the suite").dependOn(&run.step);
    b.installArtifact(b.addExecutable(.{ .name = "suite", .root_module = module }));
}
"#;
    let main = r#"const std = @import("std");
pub fn main() u8 {
    return 7;
}
test "selected" {
    try std.testing.expect(@import("builtin").is_test);
}
test "other" {
    return error.DeliberateTestFailure;
}
"#;
    fs::write(s.path("work/build.zig"), for_host(build)).unwrap();
    fs::write(s.path("work/main.zig"), main).unwrap();
    let vars = [("FORGE_ZIG_BIN", zig.as_str()), ("FORGE_ZIG_DEBUG_LINES", "1")];
    let run = |step: &str, filter: &str, success: bool, action: &str| {
        let out = s.forge(&["--forge-explain", "build", "-j2", step, filter], &vars);
        let said = text(&out.stderr);
        assert_eq!(out.status.success(), success, "{said}");
        let ours = without_configurer(&said);
        assert!(said.contains(action) && !ours.contains("zig compiles") && !ours.contains("trying optimized"), "{said}");
        said
    };
    run("install", "-Dfilter=selected", true, "suite: compiled by Forge");
    assert_eq!(s.command(s.path("work/zig-out/bin/suite")).output().unwrap().status.code(), Some(7));
    run("test", "-Dfilter=selected", true, "suite: compiled by Forge");
    run("test", "-Dfilter=selected", true, "suite: from the store (compiled by Forge)");
    let failed = run("test", "-Dfilter=other", false, "suite: compiled by Forge");
    assert!(failed.contains("other"), "{failed}");
}

/// `forge zig build`: the runner's compilations are Forge's, the store knows
/// them without zig's cache, and errors, steps and exit codes are zig's.
#[test]
fn zig_build_with_real_zig() {
    let Some(zig) = real_zig() else { return };
    let zig = zig.to_string_lossy().into_owned();
    let s = Scratch::new("build");
    let work = |rel: &str| s.path("work").join(rel);
    fs::create_dir_all(work("src")).unwrap();
    for (name, contents) in PROJECT {
        fs::write(work(name), contents).unwrap();
    }
    let env = [("FORGE_ZIG_BIN", zig.as_str())];
    let forge = |args: &[&str]| {
        let mut all = vec!["--forge-explain", "build"];
        all.extend(args);
        let out = s.forge(&all, &env);
        (out.status.code(), text(&out.stdout), text(&out.stderr))
    };
    let run = |program: &str, args: &[&str]| {
        let out = s.command(work(program)).args(args).output().unwrap();
        (out.status.code(), text(&out.stdout))
    };
    let clean = || {
        let _ = fs::remove_dir_all(s.path("zig-local/forge"));
        let _ = fs::remove_dir_all(s.path("zig-local/o"));
        let _ = fs::remove_dir_all(s.path("zig-local/h"));
        let _ = fs::remove_dir_all(work("zig-out"));
    };
    let section: &[u8] = if cfg!(target_os = "macos") { b"__forge_ir" } else { b".forge.ir" };
    let first = (Some(0), "first 40 6\n".to_string());
    let grown = (Some(0), "126\n".to_string());

    let (code, _, said) = forge(&["-Doptimize=ReleaseSafe"]);
    assert_eq!(code, Some(0), "{said}");
    for name in ["tool", "stats", "user"] {
        assert!(said.contains(&format!("{name}: compiled by Forge")) && said.contains(&format!("{name}: linked by zig")), "{name}: {said}");
    }
    assert_eq!((run("zig-out/bin/tool", &[]), run("zig-out/bin/user", &[])), (first.clone(), grown.clone()));
    assert!(has(&work("zig-out/lib/libstats.a"), section));

    // Without what zig cached of the project, the same objects come from the
    // store. (Their directories have the digests of their contents. zig's
    // linker also writes their modification times in a program.)
    let objects = || {
        let dirs = fs::read_dir(s.path("zig-local/forge")).unwrap().map(|dir| dir.unwrap().file_name());
        let mut dirs: Vec<_> = dirs.collect();
        dirs.sort();
        dirs
    };
    let compiled = objects();
    assert_eq!(compiled.len(), 3);
    clean();
    let (code, _, said) = forge(&["-Doptimize=ReleaseSafe"]);
    assert_eq!(code, Some(0), "{said}");
    assert_eq!(said.matches("from the store (compiled by Forge)").count(), 3, "{said}");
    assert!(!said.contains("compiled by Forge in"), "{said}");
    assert_eq!(run("zig-out/bin/tool", &[]), first);
    assert_eq!(objects(), compiled);

    // Another mode and an edited file of a module are other objects; the
    // program that does not import it stays.
    let (code, _, said) = forge(&["-Doptimize=ReleaseFast", "--forge-unknown"]);
    assert!(code != Some(0) && !said.contains("compiled by Forge"), "{said}");
    fs::write(work("src/text.zig"), "pub const name = \"second\";\n").unwrap();
    let (code, _, said) = forge(&["-Doptimize=ReleaseSafe"]);
    assert_eq!(code, Some(0), "{said}");
    assert!(said.contains("tool: compiled by Forge") && said.contains("stats: compiled by Forge") && !said.contains("user: compiled by Forge"), "{said}");
    assert_eq!((run("zig-out/bin/tool", &[]).1, run("zig-out/bin/user", &[]).1), ("second 40 6\n".into(), "127\n".into()));

    // A step that runs a program: its output and its failure.
    let (code, out, said) = forge(&["run", "-Doptimize=ReleaseSafe", "--", "a"]);
    assert_eq!((code, out.as_str()), (Some(0), "second 67 11\n"), "{said}");
    let (code, _, said) = forge(&["run", "-Doptimize=ReleaseSafe", "--", "a", "b", "c"]);
    let stock = s.command(&zig).args(["build", "run", "-Doptimize=ReleaseSafe", "--", "a", "b", "c"]).output().unwrap();
    assert!(code == stock.status.code() && code != Some(0) && said.contains("code 9"), "{said}");

    // Debug is zig's. An error in a module is reported once.
    let (code, _, said) = forge(&[]);
    assert_eq!(code, Some(0), "{said}");
    assert!(said.contains("tool: zig compiles it: a Debug build") && !said.contains("compiled by Forge"), "{said}");
    assert_eq!(run("zig-out/bin/tool", &[]).1, "second 40 6\n");
    fs::write(work("src/user.zig"), "pub fn main() void {\n    undefined_name();\n}\n").unwrap();
    let (code, _, said) = forge(&["-Doptimize=ReleaseFast"]);
    let stock = s.command(&zig).args(["build", "-Doptimize=ReleaseFast"]).output().unwrap();
    assert!(code == stock.status.code() && code != Some(0), "{said}");
    let error = "use of undeclared identifier 'undefined_name'";
    assert_eq!(said.matches(error).count(), text(&stock.stderr).matches(error).count(), "{said}");
}

/// What `forge zig build` leaves to zig from the start.
#[test]
fn zig_build_runs_alone_when_forge_cannot_take_part() {
    let (s, zig) = with_fake_zig("build-alone");
    for (args, envs, why) in [
        (&["build", "--watch"][..], &[][..], "--watch is zig's"),
        (&["build", "--webui=[::1]:8000", "-Doptimize=ReleaseFast"], &[], "--webui=[::1]:8000 is zig's"),
        (&["build"], &[("FORGE_ZIG", "cache")], "the store alone adds nothing"),
        (&["build"], &[("ZIG_BUILD_RUNNER", "/r.zig")], "ZIG_BUILD_RUNNER names another"),
        // (The fake zig does not answer `env`.)
        (&["build", "run", "--", "--watch"], &[], "zig build runs alone: "),
    ] {
        let mut envs = envs.to_vec();
        envs.extend([("FORGE_ZIG_BIN", zig.as_str()), ("FAKE_ZIG_EXIT", "2")]);
        let out = s.forge(&[&["--forge-explain"], args].concat(), &envs);
        assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
        assert!(text(&out.stderr).contains(why), "{}", text(&out.stderr));
        assert_eq!(s.runs().last().unwrap(), &args);
    }
    // Off: zig, and nothing said or asked.
    let out = s.forge(&["--forge-mode=off", "build", "-Dx=1"], &[("FORGE_ZIG_BIN", &zig), ("FAKE_ZIG_EXIT", "7")]);
    assert_eq!((out.status.code(), s.runs()), (Some(7), vec![vec!["build".to_string(), "-Dx=1".into()]]));
}

#[test]
fn shared_queries_track_flags_environment_and_failed_probes() {
    let s = Scratch::new("queries");
    let zig = s.path("bin/zig");
    let script = KEYED_FAKE_ZIG.replace(
        "case \"$1\" in",
        r#"
case " $* " in
    " env ") echo env >> probes; [ "$FAIL" != env ] || exit 7;;
    *" --show-builtin "*) echo builtin >> probes; [ "$FAIL" != signal ] || kill -TERM $$;;
esac
case "$1" in"#,
    );
    common::write_executable(&zig, &script);
    fs::write(s.path("work/k.zig"), "").unwrap();
    let run = |flags: &[&str], vars: &[(&str, &str)], probes: usize| {
        let out = s.command(FORGE).args(["zig", "--forge-mode=cache", "build-obj"])
            .args(flags).arg("k.zig").env("FORGE_ZIG_BIN", &zig).env("FAKE_OBJECT", "fresh")
            .envs(vars.iter().copied()).output().unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        let log = fs::read_to_string(s.path("work/probes")).unwrap();
        for name in ["env", "builtin"] {
            assert_eq!(log.lines().filter(|l| *l == name).count(), probes, "{flags:?} {vars:?}: {log}");
        }
    };
    let fixed = &["-target", "aarch64-linux", "-mcpu=baseline"];
    run(fixed, &[("FAIL", "env")], 1);
    run(fixed, &[("FAIL", "signal")], 2);
    run(fixed, &[], 3);
    run(fixed, &[], 3);
    run(&["-target", "x86_64-linux", "-mcpu=baseline"], &[], 4);
    run(&["-target", "aarch64-linux", "-mcpu=baseline", "-OReleaseSafe"], &[], 5);
    for (i, name) in ["ZIG_GLOBAL_CACHE_DIR", "ZIG_LOCAL_CACHE_DIR", "MACOSX_DEPLOYMENT_TARGET", "SDKROOT"].iter().enumerate() {
        run(fixed, &[(name, "other")], 6 + i);
    }
    // A custom library tree already disables object reuse altogether.
    run(fixed, &[("ZIG_LIB_DIR", "/custom")], 9);
    common::write_executable(&zig, &format!("{script}\n# new binary\n"));
    run(fixed, &[], 10);
}

#[test]
fn launcher_switches_compilers_without_reusing_or_misfiling_objects() {
    let s = Scratch::new("launcher");
    let shim = s.path("bin/zig");
    common::write_executable(
        &shim,
        r#"#!/bin/sh
read -r name version < .tool-versions
exec "$(dirname "$0")/$version/zig" "$@"
"#,
    );
    for version in ["0.16.0", "0.17.1"] {
        let script = KEYED_FAKE_ZIG
            .replace("0.16.0", version)
            .replace("  env)", "  env) echo env >> probes;")
            .replace("&& { printf", "&& { echo builtin >> probes; printf")
            .replace("$FAKE_OBJECT", version);
        common::write_executable(&s.path(&format!("bin/{version}/zig")), &script);
    }
    // First change just the selected compiler. Then compile an edit under
    // 0.17 and make sure it did not enter the store under 0.16's key.
    let builds = [
        ("0.16.0", ""),
        ("0.17.1", ""),
        ("0.17.1", "// edit"),
        ("0.16.0", "// edit"),
        ("0.16.0", ""),
    ];
    for (version, source) in builds {
        fs::write(s.path("work/k.zig"), source).unwrap();
        fs::write(s.path("work/.tool-versions"), format!("zig {version}\n")).unwrap();
        let out = s
            .command(FORGE)
            .args([
                "zig",
                "--forge-explain",
                "--forge-mode=cache",
                "build-obj",
                "-target",
                "aarch64-linux",
                "-mcpu=baseline",
                "k.zig",
            ])
            .env("FORGE_ZIG_BIN", &shim)
            .output()
            .unwrap();
        let said = text(&out.stderr);
        assert!(out.status.success(), "{said}");
        assert!(said.contains("not stored: Zig launcher"), "{said}");
        assert_eq!(fs::read_to_string(s.path("work/k.o")).unwrap(), version);
    }
    let log = fs::read_to_string(s.path("work/probes")).unwrap();
    assert_eq!(log.lines().filter(|l| *l == "env").count(), builds.len(), "{log}");
    assert_eq!(log.lines().filter(|l| *l == "builtin").count(), builds.len(), "{log}");
    assert!(!s.path("store").exists());
    assert!(!s.path("forge-home/cache/zig-queries").exists());
}

#[test]
fn native_queries_follow_the_host_even_with_a_shared_home() {
    let s = Scratch::new("native");
    let zig = s.path("bin/zig");
    common::write_executable(
        &zig,
        &KEYED_FAKE_ZIG.replace("&& { printf", r#"&& { echo "// $FAKE_HOST"; printf"#),
    );
    fs::write(s.path("work/k.zig"), "").unwrap();
    for flags in [
        &[][..],
        &["-mcpu=baseline"],
        &["-target", "native", "-mcpu=baseline"],
        &["-target", "native-linux", "-mcpu=baseline"],
        &["-target", "aarch64-native", "-mcpu=baseline"],
        &["-target", "aarch64-linux"],
        &["-target", "aarch64-linux", "-mcpu=native"],
        &["-target", "aarch64-linux", "-mcpu", "native"],
    ] {
        for host in [
            "cpu-a os-a libc-a",
            "cpu-b os-a libc-a",
            "cpu-b os-b libc-a",
            "cpu-b os-b libc-b",
        ] {
            let out = s
                .command(FORGE)
                .args(["zig", "--forge-explain", "--forge-mode=cache", "build-obj"])
                .args(flags)
                .arg("k.zig")
                .env("FORGE_ZIG_BIN", &zig)
                .env("FAKE_HOST", host)
                .env("FAKE_OBJECT", host)
                .output()
                .unwrap();
            let said = text(&out.stderr);
            assert!(
                out.status.success() && said.contains("compiled by zig, stored"),
                "{flags:?}: {said}"
            );
            assert_eq!(fs::read_to_string(s.path("work/k.o")).unwrap(), host);
        }
    }
    assert!(!s.path("forge-home/cache/zig-queries").exists());
}

#[test]
fn launcher_environment_survives_build_and_a_compiler_switch() {
    let s = Scratch::new("launcher-lib");
    let shim = s.path("bin/zig");
    common::write_executable(&shim, r#"#!/bin/sh
export ZIG_LIB_DIR="$PWD/lib"
if [ "$1" = build ]; then echo "$2" > launched; fi
read -r selected < selection
exec "$(dirname "$0")/$selected" "$@"
"#);
    fs::create_dir_all(s.path("work/lib/compiler")).unwrap();
    fs::write(s.path("work/lib/compiler/build_runner.zig"),
        r#"const zig_exe = nextArg(args, &arg_idx) orelse fatal("missing zig compiler path", .{});"#).unwrap();
    let compiler = r#"#!/bin/sh
case "$1" in
    env)
        echo second > selection
        printf '.{\n .zig_exe = "%s",\n .lib_dir = "lib",\n .version = "0.16.0",\n .ZIG_LIB_DIR = "%s",\n}\n' "$0" "$ZIG_LIB_DIR"
        exit 0;;
esac
case " $* " in
    *" --show-builtin "*) echo 'pub const object_format: std.Target.ObjectFormat = .elf;';;
    *) printf '%s:%s' "${0##*/}" "$ZIG_LIB_DIR" > k.o;;
esac
"#;
    for name in ["first", "second"] {
        common::write_executable(&s.path(&format!("bin/{name}")), compiler);
    }
    fs::write(s.path("work/k.zig"), "").unwrap();
    for args in [&["--forge-mode=cache", "build-obj", "k.zig"][..], &["build"]] {
        fs::write(s.path("work/selection"), "first\n").unwrap();
        let out = s.command(FORGE).args(["zig", "--forge-explain"]).args(args)
            .env("FORGE_ZIG_BIN", &shim).output().unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success() && log.contains("Zig launcher"), "{args:?}: {log}");
        assert_eq!(fs::read_to_string(s.path("work/k.o")).unwrap(), format!("second:{}", s.path("work/lib").display()));
        fs::remove_file(s.path("work/k.o")).unwrap();
    }
    assert!(!s.path("store").exists());

    // Even when the environments match, leave the runner to the launcher.
    fs::write(s.path("work/selection"), "first\n").unwrap();
    let out = s.command(FORGE).args(["zig", "build", "test"])
        .env("FORGE_ZIG_BIN", &shim).env("ZIG_LIB_DIR", s.path("work/lib"))
        .output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(fs::read_to_string(s.path("work/launched")).unwrap(), "test\n");
}

#[test]
fn launcher_switch_after_env_cannot_poison_the_store() {
    let s = Scratch::new("switch-in-flight");
    let shim = s.path("bin/zig");
    common::write_executable(&shim, r#"#!/bin/sh
read -r selected < selection
exec "$(dirname "$0")/$selected" "$@"
"#);
    for name in ["first", "second"] {
        let script = KEYED_FAKE_ZIG
            .replace("  env)", "  env) echo second > selection;")
            .replace("$FAKE_OBJECT", name);
        common::write_executable(&s.path(&format!("bin/{name}")), &script);
    }
    fs::write(s.path("work/k.zig"), "").unwrap();
    for selected in ["first", "second", "first"] {
        fs::write(s.path("work/selection"), format!("{selected}\n")).unwrap();
        let out = s.command(FORGE)
            .args(["zig", "--forge-mode=cache", "--forge-explain", "build-obj", "k.zig"])
            .env("FORGE_ZIG_BIN", &shim)
            .output().unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert!(log.contains("not stored: Zig launcher"), "{log}");
        assert_eq!(fs::read_to_string(s.path("work/k.o")).unwrap(), "second");
    }
    assert!(!s.path("store").exists());
}
