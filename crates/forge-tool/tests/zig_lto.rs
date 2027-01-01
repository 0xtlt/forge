//! Zig and Rust in one whole-program step: a program with a Zig library of its
//! own, made by its build script with `forge zig build-lib`, and a `-sys` crate
//! that bundles an object of `forge zig build-obj`.
//!
//! Needs zig 0.16 or 0.17 (`FORGE_ZIG_BIN`, or `zig` on PATH), and the plugin of
//! this tree: the one `FORGE_BACKEND` names, or the one in the target directory.
#![cfg(unix)]

use std::fs;
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
const PLUGIN: &str = if cfg!(target_os = "macos") { "librustc_codegen_forge.dylib" } else { "librustc_codegen_forge.so" };

fn plugin() -> Option<PathBuf> {
    let named = std::env::var_os("FORGE_BACKEND").map(PathBuf::from);
    let built = || std::env::current_exe().ok()?.ancestors().skip(2).take(1).map(|dir| dir.join(PLUGIN)).next();
    let found = named.or_else(built).filter(|p| p.is_file());
    if found.is_none() {
        eprintln!("no Forge plugin: skipped");
    }
    found
}

fn zig() -> Option<PathBuf> {
    let zig = std::env::var_os("FORGE_ZIG_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("zig"));
    let version = Command::new(&zig).arg("version").output().ok().map(|out| text(&out.stdout)).unwrap_or_default();
    let known = ["0.16.", "0.17."].iter().any(|v| version.starts_with(v));
    if !known {
        eprintln!("no zig 0.16 or 0.17: skipped");
    }
    known.then_some(zig)
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The library of the program itself. (A pixel is 8 bytes: zig 0.16 reads
/// smaller structures wrong on AArch64, with and without Forge.)
const KERNEL_ZIG: &str = r#"const std = @import("std");

pub const Pixel = extern struct { r: u16, g: u16, b: u16, a: u16 };

var calls: u32 = 0;

export fn zig_mix(h: u64, x: u64) u64 {
    return std.math.rotl(u64, (h ^ x) *% 0x9E3779B97F4A7C15, 27) +% 0x52dce729;
}

export fn zig_luma(p: Pixel) u16 {
    const sum = @as(u32, p.r) * 77 + @as(u32, p.g) * 150 + @as(u32, p.b) * 29;
    return @intCast(sum >> 8);
}

export fn zig_count() u32 {
    calls += 1;
    return calls;
}

export fn zig_parse(ptr: [*]const u8, len: usize) i64 {
    return std.fmt.parseInt(i32, ptr[0..len], 10) catch -1 << 40;
}

export fn zig_never_called() u32 {
    return 7919;
}
"#;

/// The object of the `-sys` crate: an index is checked in ReleaseSafe.
const TABLE_ZIG: &str = r#"const table = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };

export fn zig_table(i: usize) u32 {
    const items: []const u32 = &table;
    return items[i];
}

export fn zig_saturate(a: i32, b: i32) i32 {
    return a +| b;
}
"#;

const BUILD: &str = r#"
use std::{env, path::PathBuf, process::Command};
fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let zig = env::var("TEST_ZIG").unwrap();
    let mut words = zig.split('|');
    let mut zig = Command::new(words.next().unwrap());
    zig.args(words).args(["COMMAND", "-fPIC", &format!("-O{}", env::var("TEST_ZIG_MODE").unwrap())]);
    // Zig compiles for the processor of the machine, and Forge leaves some
    // vectors for one with AVX-512 to it.
    if cfg!(target_arch = "x86_64") {
        zig.arg("-mcpu=baseline");
    }
    // Without the C library, which the Rust program has, the stack traces of
    // ReleaseSafe find the program by a weak symbol Forge leaves to Zig.
    if cfg!(target_os = "linux") {
        zig.arg("-lc");
    }
    // The safety checks bring functions with large frames, which on x86-64
    // Linux probe the stack by a function of compiler-rt.
    if "COMMAND" == "build-lib" && cfg!(target_os = "linux") {
        zig.arg("-fcompiler-rt");
    }
    zig.args(["--name", "NAME", "NAME.zig"]).arg(format!("-femit-bin={}", out.join("FILE").display()));
    assert!(zig.status().unwrap().success());
    if "COMMAND" == "build-obj" {
        let _ = std::fs::remove_file(out.join("libNAME.a"));
        assert!(Command::new("ar").current_dir(&out).args(["crs", "libNAME.a", "FILE"]).status().unwrap().success());
    } else if cfg!(target_os = "macos") {
        // Apple's linker wants objects at multiples of 8 bytes, which zig 0.16
        // does not see to.
        assert!(Command::new("ranlib").arg(out.join("FILE")).status().unwrap().success());
    }
    println!("cargo:rerun-if-changed=NAME.zig");
    println!("cargo:rerun-if-env-changed=TEST_ZIG");
    println!("cargo:rerun-if-env-changed=TEST_ZIG_MODE");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=NAME");
}
"#;

const SYS_LIB: &str = r#"
extern "C" {
    pub fn zig_table(i: usize) -> u32;
    pub fn zig_saturate(a: i32, b: i32) -> i32;
}
"#;

const MAIN: &str = r#"
use table_sys::*;
#[repr(C)] #[derive(Clone, Copy)]
pub struct Pixel { r: u16, g: u16, b: u16, a: u16 }
extern "C" {
    fn zig_mix(h: u64, x: u64) -> u64;
    fn zig_luma(p: Pixel) -> u16;
    fn zig_count() -> u32;
    fn zig_parse(ptr: *const u8, len: usize) -> i64;
}
#[no_mangle] #[inline(never)]
pub extern "C" fn rust_hash(n: u64) -> u64 { (0..n).fold(1, |h, i| unsafe { zig_mix(h, i) }) }
#[no_mangle] #[inline(never)]
pub fn rust_gray(pixels: &[Pixel], out: &mut [u16]) { for (p, o) in pixels.iter().zip(out) { *o = unsafe { zig_luma(*p) }; } }
#[no_mangle] #[inline(never)]
pub fn rust_saturate(a: &mut [i32], b: &[i32]) { for (a, b) in a.iter_mut().zip(b) { *a = unsafe { zig_saturate(*a, *b) }; } }
#[no_mangle] #[inline(never)]
pub extern "C" fn rust_table(i: usize) -> u32 { unsafe { zig_table(i) + zig_table(i / 2) } }
fn main() {
    let args = std::env::args().count();
    let pixels: Vec<Pixel> = (0..1000u32).map(|i| { let v = i.wrapping_mul(0x9E3779B1); Pixel { r: v as u16, g: (v >> 8) as u16, b: (v >> 16) as u16, a: i as u16 } }).collect();
    let mut gray = vec![0; 1000];
    rust_gray(&pixels, &mut gray);
    let mut sums: Vec<i32> = (0..1000i32).map(|i| i.wrapping_mul(0x01234567)).collect();
    let more: Vec<i32> = (0..1000i32).map(|i| i.wrapping_mul(0x00765431)).collect();
    rust_saturate(&mut sums, &more);
    println!("{:x} {:?} {:?} {}", rust_hash(1000), gray, sums, pixels[9].a);
    let parse = |s: &str| unsafe { zig_parse(s.as_ptr(), s.len()) };
    unsafe { zig_count() };
    println!("{} {} {} {}", unsafe { zig_count() }, parse("-1234"), parse("12x"), parse("2147483648"));
    println!("{}", rust_table(args * 3));
}
"#;

struct Project {
    dir: PathBuf,
    plugin: PathBuf,
    zig: PathBuf,
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Project {
    fn new(name: &str) -> Option<Project> {
        let (plugin, zig) = (plugin()?, zig()?);
        let dir = std::env::temp_dir().join(format!("forge-zig-lto-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for d in ["home", "cargo_home", "table-sys/src", "demo/src"] {
            fs::create_dir_all(dir.join(d)).unwrap();
        }
        let dir = dir.canonicalize().unwrap();
        let write = |name: &str, text: &str| fs::write(dir.join(name), text).unwrap();
        let build = |command: &str, name: &str, file: &str| BUILD.replace("COMMAND", command).replace("NAME", name).replace("FILE", file);
        write("Cargo.toml", "[workspace]\nresolver = \"2\"\nmembers = [\"table-sys\", \"demo\"]\n[profile.release]\npanic = \"abort\"\nlto = \"fat\"\n");
        let manifest = |name: &str, more: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{more}");
        write("table-sys/Cargo.toml", &manifest("table-sys", "links = \"table\"\n"));
        write("table-sys/build.rs", &build("build-obj", "table", "table.o"));
        write("table-sys/table.zig", TABLE_ZIG);
        write("table-sys/src/lib.rs", SYS_LIB);
        write("demo/Cargo.toml", &manifest("demo", "[dependencies]\ntable-sys = { path = \"../table-sys\" }\n"));
        write("demo/build.rs", &build("build-lib", "kernel", "libkernel.a"));
        write("demo/kernel.zig", KERNEL_ZIG);
        write("demo/src/main.rs", MAIN);
        Some(Project { dir, plugin, zig })
    }

    /// Builds the program with `program` (`forge`, or Cargo alone) in
    /// `target`, its Zig by `zig`; what the build says.
    fn build(&self, program: &str, target: &str, zig: &str, mode: &str, envs: &[(&str, &str)]) -> String {
        std::thread::sleep(std::time::Duration::from_millis(60));
        let cargo = Path::new(env!("CARGO"));
        let rustc = Some(cargo.with_file_name("rustc")).filter(|p| p.is_file()).unwrap_or("rustc".into());
        let mut cmd = Command::new(program);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy().into_owned();
            if ["FORGE_", "__FORGE_", "ZIG_", "CARGO", "RUSTC", "RUSTFLAGS"].iter().any(|p| text.starts_with(p)) {
                cmd.env_remove(name);
            }
        }
        let out = cmd
            .args(["build", "--release", "--offline", "-j2", "-p", "demo"])
            .current_dir(&self.dir)
            .env("FORGE_HOME", self.dir.join("home"))
            .env("FORGE_BACKEND", &self.plugin)
            .env("FORGE_ZIG_BIN", &self.zig)
            .env("ZIG_GLOBAL_CACHE_DIR", self.dir.join("zig-global"))
            .env("ZIG_LOCAL_CACHE_DIR", self.dir.join("zig-local"))
            .env("FORGE_CARGO", cargo)
            .env("FORGE_RUSTC", &rustc)
            .env("RUSTC", &rustc)
            .env("CARGO_HOME", self.dir.join("cargo_home"))
            .env("CARGO_TARGET_DIR", self.dir.join(target))
            .env("FORGE_TIME", "1")
            .env("TEST_ZIG", zig)
            .env("TEST_ZIG_MODE", mode)
            .envs(envs.iter().copied())
            .output()
            .unwrap();
        let said = text(&out.stderr);
        assert!(out.status.success(), "{said}");
        said
    }

    fn forge(&self, mode: &str, envs: &[(&str, &str)]) -> String {
        self.build(FORGE, "target", &format!("{FORGE}|zig"), mode, envs)
    }

    fn run(&self, target: &str, args: &[&str]) -> Output {
        Command::new(self.dir.join(target).join("release/demo")).args(args).output().unwrap()
    }

    /// The instructions of `function` in the program.
    fn code(&self, function: &str) -> String {
        let out = Command::new("objdump").arg("-d").arg(self.dir.join("target/release/demo")).output().unwrap();
        let text = text(&out.stdout);
        let (plain, under) = (format!("<{function}>:"), format!("<_{function}>:"));
        let mut lines = text.lines().skip_while(|l| !l.ends_with(&plain) && !l.ends_with(&under));
        let first = lines.next().unwrap_or_else(|| panic!("no {function}"));
        let rest: Vec<&str> = lines.take_while(|l| !l.ends_with(">:")).collect();
        assert!(!rest.is_empty(), "{first}");
        rest.join("\n")
    }

    /// The functions of Zig the program has a symbol for.
    fn zig_symbols(&self) -> Vec<String> {
        let out = Command::new("nm").arg(self.dir.join("target/release/demo")).output().unwrap();
        let text = text(&out.stdout);
        let names = text.lines().filter_map(|l| l.split_whitespace().last()).map(|name| name.trim_start_matches('_'));
        let mut names: Vec<String> = names.filter(|name| name.starts_with("zig_")).map(str::to_string).collect();
        names.sort();
        names
    }
}

const HOT: [&str; 4] = ["rust_hash", "rust_gray", "rust_saturate", "rust_table"];

fn whole_program(said: &str) -> &str {
    said.lines().find(|l| l.contains(": whole program ")).unwrap_or_else(|| panic!("no whole-program step:\n{said}"))
}

/// Zig's functions, of the program's own library and of a crate's, are in the
/// loops of Rust that call them, and the program does what it does with rustc,
/// LLVM and zig alone.
#[test]
fn zig_is_inlined_into_rust() {
    let Some(p) = Project::new("inlined") else { return };
    let stock = p.zig.to_str().unwrap().to_string();
    p.build(env!("CARGO"), "stock", &stock, "ReleaseFast", &[]);
    let expected = p.run("stock", &[]);
    assert!(expected.status.success() && text(&expected.stdout).ends_with("\n2 -1234 -1099511627776 -1099511627776\n2\n"), "{expected:?}");

    let said = p.forge("ReleaseFast", &[]);
    assert!(whole_program(&said).contains("from 2 crates, 0 Rust->C calls kept indirect"), "{said}");
    for function in HOT {
        let code = p.code(function);
        assert!(!code.contains("zig_") && !code.contains("\tbl\t") && !code.contains("\tcall"), "{function}:\n{code}");
    }
    assert!(!p.zig_symbols().iter().any(|name| name == "zig_never_called"), "{:?}", p.zig_symbols());
    assert_eq!(p.run("target", &[]), expected);

    // Without it, the same program from the objects of the archives.
    let said = p.forge("ReleaseFast", &[("FORGE_LTO_C", "0")]);
    assert!(!whole_program(&said).contains("C: "), "{said}");
    assert!(p.code("rust_hash").contains("zig_mix") && p.code("rust_table").contains("zig_table"));
    assert_eq!(p.run("target", &[]), expected);

    // zig's own objects have no IR: the module an earlier build wrote for the
    // program is gone, and the whole program is the one above.
    let said = p.build(FORGE, "target", &stock, "ReleaseFast", &[]);
    assert!(whole_program(&said).contains("from the store"), "{said}");
    assert!(p.code("rust_hash").contains("zig_mix"));
    assert_eq!(p.run("target", &[]), expected);
}

/// A safety check of Zig's inlined into Rust fails as it does in Zig.
#[test]
fn safety_checks_work_in_rust() {
    let Some(p) = Project::new("safe") else { return };
    let said = p.forge("ReleaseSafe", &[]);
    // On Linux, what prints the message sets a signal handler, which returns
    // by a naked function: zig compiles such a library itself.
    if !cfg!(target_os = "linux") {
        assert!(whole_program(&said).contains("from 2 crates, 0 Rust->C calls kept indirect"), "{said}");
        assert!(!p.code("rust_table").contains("zig_table"), "{}", p.code("rust_table"));
    }
    let out = p.run("target", &["x"]);
    assert!(out.status.success() && text(&out.stdout).ends_with("\n3\n"), "{out:?}");
    let out = p.run("target", &["x", "y"]);
    assert_eq!(out.status.signal(), Some(libc::SIGABRT), "{out:?}");
    assert!(text(&out.stderr).contains("panic: index out of bounds: index 9, len 8"), "{}", text(&out.stderr));
}
