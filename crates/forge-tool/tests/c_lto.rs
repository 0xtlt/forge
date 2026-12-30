//! C, C++ and Rust in one whole-program step: a program, a C library and a
//! static library around a `-sys` crate whose C `FORGE_CC=forge` compiles, and
//! a program with C++ from `FORGE_CXX=forge`.
//!
//! Needs a Clang that Forge reads the LLVM IR of, and the plugin of this
//! tree: the one `FORGE_BACKEND` names, or the one in the target directory.
#![cfg(unix)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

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

fn clang() -> Option<PathBuf> {
    let mut names = vec!["/usr/bin/cc".to_string(), "/usr/bin/clang".into()];
    names.extend((15..40).rev().map(|v| format!("/usr/bin/clang-{v}")));
    let found = names.into_iter().map(PathBuf::from).find(|file| {
        let out = Command::new(file).arg("-v").output();
        let text = out.map(|o| String::from_utf8_lossy(&o.stderr).into_owned()).unwrap_or_default();
        let major = text.split_once("clang version ").and_then(|t| t.1.split('.').next()?.parse::<u32>().ok());
        major.is_some_and(|m| m >= 15)
    });
    if found.is_none() {
        eprintln!("no Clang 15 or newer: skipped");
    }
    found
}

const TINY_C: &str = r#"
#include <stdint.h>
typedef struct { int32_t x, y, z; } P3;
typedef struct { uint8_t r, g, b; } Rgb;
typedef struct { float x, y; } V2;
static int calls;
int tiny_shared = 40;
int tiny_mix(int a, int b) { return a * 31 + (b ^ 7); }
int32_t tiny_dot(P3 p, P3 q) { return p.x * q.x + p.y * q.y + p.z * q.z; }
P3 tiny_scale(P3 p, int32_t k) { P3 r = { p.x * k, p.y * k, p.z * k }; calls++; return r; }
uint8_t tiny_luma(Rgb c) { return (uint8_t)((c.r * 3 + c.g * 6 + c.b) / 10); }
V2 tiny_add(V2 a, V2 b) { V2 r = { a.x + b.x, a.y + b.y }; return r; }
int tiny_calls(void) { return calls; }
int tiny_apply(int (*f)(int), int v) { return f(v) + f(v + 1); }
"#;

/// Never asked for: the linker leaves such a member of an archive out, and
/// its constructor does not run. Rust has a constant equal to its table.
const OTHER_C: &str = r#"
#include <stdio.h>
__attribute__((visibility("hidden"))) const unsigned other_table[3] = { 7919, 0, 104729 };
int other_unused(void) { return 5; }
__attribute__((constructor)) static void ctor(void) { puts("other.c was loaded"); }
"#;

/// Left to the C compiler for its assembly: an ordinary object that uses what
/// the merged one defines.
const NATIVE_C: &str = r#"
extern int tiny_shared;
int tiny_mix(int, int);
#ifdef __x86_64__
#define COPY "movl %1, %0"
#else
#define COPY "mov %w0, %w1"
#endif
int native_sum(void) { int x; __asm__(COPY : "=r"(x) : "r"(tiny_mix(1, 2))); tiny_shared += 2; return x + tiny_shared; }
"#;

/// Built with `-fexceptions`: a panic of the callback goes through.
const THROUGH_C: &str = r#"
int through_small(int (*f)(int), int v) { return f(v) + 1; }
__attribute__((noinline)) int through_large(int (*f)(int), int v) { int s = 0; for (int i = 0; i <= v; i++) s += f(i); return s; }
"#;

const SYS_BUILD: &str = r#"
use std::{env, fs, path::PathBuf, process::Command};
fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let lib = out.join("libtiny.a");
    let _ = fs::remove_file(&lib);
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib);
    for name in ["tiny", "other", "native", "through"] {
        println!("cargo:rerun-if-changed={name}.c");
        let object = out.join(format!("{name}.o"));
        let exceptions = if name == "through" { "-fexceptions" } else { "-fno-exceptions" };
        let status = Command::new("cc").args(["-O2", "-fPIC", exceptions, "-c", &format!("{name}.c"), "-o"]).arg(&object).status().unwrap();
        assert!(status.success());
        let forge = fs::read(&object).unwrap().windows(8).any(|w| w == b"\xffFCCIR1\n");
        assert_eq!(forge, name != "native", "{name}.c");
        ar.arg(object);
    }
    assert!(ar.status().unwrap().success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=tiny");
}
"#;

const SYS_LIB: &str = r#"
#[repr(C)] #[derive(Clone, Copy)] pub struct P3 { pub x: i32, pub y: i32, pub z: i32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct Rgb { pub r: u8, pub g: u8, pub b: u8 }
#[repr(C)] #[derive(Clone, Copy)] pub struct V2 { pub x: f32, pub y: f32 }
extern "C" {
    pub fn tiny_mix(a: i32, b: i32) -> i32;
    pub fn tiny_dot(p: P3, q: P3) -> i32;
    pub fn tiny_scale(p: P3, k: i32) -> P3;
    pub fn tiny_luma(c: Rgb) -> u8;
    pub fn tiny_add(a: V2, b: V2) -> V2;
    pub fn tiny_calls() -> i32;
    pub fn tiny_apply(f: extern "C" fn(i32) -> i32, v: i32) -> i32;
    pub fn native_sum() -> i32;
}
"#;

const CALLERS: &str = r#"
use tiny_sys::*;
#[no_mangle] #[inline(never)]
pub extern "C" fn rust_caller(a: i32, b: i32) -> i32 { unsafe { tiny_mix(a, b) + 1 } }
#[no_mangle] #[inline(never)]
pub extern "C" fn rust_structs(x: i32, k: i32) -> i32 {
    let p = P3 { x: 1, y: x, z: -3 };
    unsafe {
        let q = tiny_scale(p, k);
        tiny_dot(p, q) + tiny_luma(Rgb { r: k as u8, g: 200, b: 9 }) as i32 + tiny_add(V2 { x: k as f32, y: 2.0 }, V2 { x: 0.5, y: 0.25 }).y as i32
    }
}
extern "C" fn twice(v: i32) -> i32 { 2 * v }
#[no_mangle] #[inline(never)]
pub extern "C" fn rust_callback(v: i32) -> i32 { unsafe { tiny_apply(twice, v) } }
#[no_mangle] #[inline(never)]
pub extern "C" fn rust_table(n: i32) -> i32 { const TABLE: &[u32; 3] = &[7919, 0, 104729]; TABLE[n as usize % 3] as i32 }
#[no_mangle]
pub extern "C" fn rust_total(n: i32) -> i32 {
    unsafe { rust_table(n) + rust_caller(n, 5) + 100 * rust_structs(n + 1, 7) + 100_000 * (rust_callback(n) + tiny_calls()) + 10_000_000 * native_sum() }
}
"#;

/// `rust_total(1)`: 0, 34, 223, 6 + 1, and 36 + 42.
const TOTAL: &str = "780722334\n";

/// Panics in callbacks of C, under the C functions and above them.
const UNWINDS: &str = r#"
use std::panic::catch_unwind;
#[allow(unused)] use tiny_sys::P3;
extern "C-unwind" {
    fn through_small(f: extern "C-unwind" fn(i32) -> i32, v: i32) -> i32;
    fn through_large(f: extern "C-unwind" fn(i32) -> i32, v: i32) -> i32;
}
struct Guard(&'static str);
impl Drop for Guard { fn drop(&mut self) { println!("dropped {}", self.0); } }
extern "C-unwind" fn callback(v: i32) -> i32 {
    let _guard = Guard("callback");
    if v == 2 { panic!("two") }
    v * 10
}
#[inline(never)]
fn small(v: i32) -> i32 { let _guard = Guard("small"); unsafe { through_small(callback, v) } }
#[inline(never)]
fn large(v: i32) -> i32 { let _guard = Guard("large"); unsafe { through_large(callback, v) } }
fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let two = std::env::args().count() as i32 + 1;
    println!("{:?} {:?}", catch_unwind(|| small(1)).ok(), catch_unwind(|| large(1)).ok());
    println!("{:?}", catch_unwind(|| small(two)).ok());
    println!("{:?}", catch_unwind(|| large(two)).ok());
    println!("{:?}", catch_unwind(|| unsafe { through_small(callback, two) }).ok());
    println!("{:?}", catch_unwind(|| unsafe { through_large(callback, two) }).ok());
}
"#;

const UNWOUND: &str = "dropped callback\ndropped small\ndropped callback\ndropped callback\ndropped large\nSome(11) Some(10)\n\
    dropped callback\ndropped small\nNone\n\
    dropped callback\ndropped callback\ndropped callback\ndropped large\nNone\n\
    dropped callback\nNone\n\
    dropped callback\ndropped callback\ndropped callback\nNone\n";

struct Project {
    dir: PathBuf,
    plugin: PathBuf,
    clang: PathBuf,
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Project {
    fn new(name: &str) -> Option<Project> {
        let (plugin, clang) = (plugin()?, clang()?);
        let dir = std::env::temp_dir().join(format!("forge-c-lto-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for d in ["home", "cargo_home", "tools", "forge-cc", "tiny-sys/src", "demo/src", "unwinds/src", "shared/src", "archive/src"] {
            fs::create_dir_all(dir.join(d)).unwrap();
        }
        let dir = dir.canonicalize().unwrap();
        let write = |name: &str, text: &str| fs::write(dir.join(name), text).unwrap();
        // The linker says which member of which archive it loads. (The
        // system's `cc`, as for rustc: an older Clang does not know every
        // option rustc gives a linker on Linux. GNU ld names the members of
        // archives when it is told to trace twice.)
        let trace = if cfg!(target_os = "macos") { "-Wl,-why_load" } else { "-Wl,--trace,--trace" };
        let script = format!("#!/bin/sh\n/usr/bin/cc \"$@\" {trace} >\"{}\" 2>&1\n", dir.join("trace").display());
        common::write_executable(&dir.join("tools/linker"), &script);
        std::os::unix::fs::symlink(&clang, dir.join("tools/cc")).unwrap();
        let name = clang.file_name().unwrap().to_str().unwrap();
        let cxx = clang.with_file_name(if name == "cc" { "c++".to_string() } else { name.replacen("clang", "clang++", 1) });
        std::os::unix::fs::symlink(cxx, dir.join("tools/c++")).unwrap();
        // `cc` for the builds of plain Cargo.
        let script = format!("#!/bin/sh\nPATH=\"{}:/usr/bin:/bin\" exec \"{FORGE}\" cc --forge -- \"$@\"\n", dir.join("tools").display());
        common::write_executable(&dir.join("forge-cc/cc"), &script);

        write("Cargo.toml", "[workspace]\nresolver = \"2\"\nmembers = [\"tiny-sys\", \"demo\", \"unwinds\", \"shared\", \"archive\"]\n[profile.release]\npanic = \"abort\"\nlto = \"fat\"\n");
        let manifest = |name: &str, more: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{more}");
        write("tiny-sys/Cargo.toml", &manifest("tiny-sys", "links = \"tiny\"\n"));
        write("tiny-sys/build.rs", SYS_BUILD);
        write("tiny-sys/src/lib.rs", SYS_LIB);
        write("tiny-sys/tiny.c", TINY_C);
        write("tiny-sys/other.c", OTHER_C);
        write("tiny-sys/native.c", NATIVE_C);
        write("tiny-sys/through.c", THROUGH_C);
        let dep = "[dependencies]\ntiny-sys = { path = \"../tiny-sys\" }\n";
        write("demo/Cargo.toml", &manifest("demo", dep));
        write("demo/src/main.rs", &format!("{CALLERS}fn main() {{ println!(\"{{}}\", rust_total(std::env::args().count() as i32)); }}\n"));
        write("unwinds/Cargo.toml", &manifest("unwinds", dep));
        write("unwinds/src/main.rs", UNWINDS);
        for (name, kind) in [("shared", "cdylib"), ("archive", "staticlib")] {
            write(&format!("{name}/Cargo.toml"), &manifest(name, &format!("{dep}[lib]\ncrate-type = [\"{kind}\"]\n")));
            write(&format!("{name}/src/lib.rs"), CALLERS);
        }
        write("main.c", "#include <stdio.h>\nint rust_total(int);\nint main(void) { printf(\"%d\\n\", rust_total(1)); return 0; }\n");
        Some(Project { dir, plugin, clang })
    }

    /// Builds `package` with `forge build`; what the build says, and what the
    /// linker loaded.
    fn forge(&self, package: &str, envs: &[(&str, &str)]) -> (String, String) {
        self.build(Path::new(FORGE), "tools", "target", package, &[&[("FORGE_CC", "forge")], envs].concat())
    }

    /// The same with plain Cargo and the plugin as its code generator. The
    /// profile's `lto` reaches rustc this way, which is what asks for the
    /// whole-program step of a `cdylib` and a `staticlib`.
    fn cargo(&self, package: &str) -> (String, String) {
        self.build(Path::new(env!("CARGO")), "forge-cc", "cargo-target", package, &[])
    }

    fn build(&self, program: &Path, tools: &str, target: &str, package: &str, envs: &[(&str, &str)]) -> (String, String) {
        // Seals and stamps need files older than the build.
        std::thread::sleep(Duration::from_millis(60));
        let _ = fs::remove_file(self.dir.join("trace"));
        let cargo = Path::new(env!("CARGO"));
        let rustc = Some(cargo.with_file_name("rustc")).filter(|p| p.is_file()).unwrap_or("rustc".into());
        let mut cmd = Command::new(program);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy().into_owned();
            if ["FORGE_", "__FORGE_", "CARGO", "RUSTC", "RUSTFLAGS", "CC", "CXX", "HOST_C", "TARGET_C", "CFLAGS"].iter().any(|p| text.starts_with(p)) {
                cmd.env_remove(name);
            }
        }
        let mut flags = format!("-Clinker={}", self.dir.join("tools/linker").display());
        if program != Path::new(FORGE) {
            flags += &format!(" -Zcodegen-backend={}", self.plugin.display());
        }
        let dirs = [self.dir.join(tools), "/usr/bin".into(), "/bin".into()];
        let out = cmd
            .args(["build", "--release", "--offline", "-p", package])
            .current_dir(&self.dir)
            .env("PATH", std::env::join_paths(dirs).unwrap())
            .env("FORGE_HOME", self.dir.join("home"))
            .env("FORGE_BACKEND", &self.plugin)
            .env("FORGE_CARGO", cargo)
            .env("FORGE_RUSTC", &rustc)
            .env("RUSTC", &rustc)
            .env("CARGO_HOME", self.dir.join("cargo_home"))
            .env("CARGO_TARGET_DIR", self.dir.join(target))
            .env("RUSTFLAGS", flags)
            .env("FORGE_TIME", "1")
            .envs(envs.iter().copied())
            .output()
            .unwrap();
        let (text, trace) = (String::from_utf8_lossy(&out.stderr).into_owned(), self.read("trace"));
        assert!(out.status.success(), "{text}\n{trace}");
        (text, trace)
    }

    fn read(&self, name: &str) -> String {
        fs::read(self.dir.join(name)).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default()
    }

    fn tool(&self, name: &str, args: &[&str]) -> String {
        let out = Command::new(name).args(args).current_dir(&self.dir).output().unwrap();
        assert!(out.status.success(), "{name} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    /// Adds the crates `<name>-sys`, with C++ `files` compiled with `flags`, and
    /// `<name>-demo`, a program that links it.
    fn cxx_crates(&self, name: &str, files: &[(&str, &str)], flags: &[&str], main: &str) {
        let write = |file: &str, text: &str| {
            fs::create_dir_all(self.dir.join(file).parent().unwrap()).unwrap();
            fs::write(self.dir.join(file), text).unwrap();
        };
        let manifest = |part: &str, more: &str| format!("[package]\nname = \"{name}-{part}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{more}");
        let workspace = format!("[workspace]\nresolver = \"2\"\nmembers = [\"{name}-sys\", \"{name}-demo\"]\n[profile.release]\npanic = \"abort\"\nlto = \"fat\"\n");
        write("Cargo.toml", &workspace);
        write(&format!("{name}-sys/Cargo.toml"), &manifest("sys", "links = \"cxxparts\"\nbuild = \"build.rs\"\n"));
        let sources: Vec<&str> = files.iter().filter_map(|(f, _)| f.strip_suffix(".cpp")).collect();
        write(&format!("{name}-sys/build.rs"), &CXX_BUILD.replace("SOURCES", &format!("{sources:?}")).replace("FLAGS", &format!("{flags:?}")));
        write(&format!("{name}-sys/src/lib.rs"), "");
        for (file, text) in files {
            write(&format!("{name}-sys/{file}"), text);
        }
        write(&format!("{name}-demo/Cargo.toml"), &manifest("demo", &format!("[dependencies]\n{name}-sys = {{ path = \"../{name}-sys\" }}\n")));
        write(&format!("{name}-demo/src/main.rs"), &format!("extern crate {name}_sys;\n{main}"));
    }

    /// What `program` prints when run with `arg`, and how it ends.
    fn ends(&self, program: &str, arg: &str) -> (String, End) {
        use std::os::unix::process::ExitStatusExt as _;
        let out = Command::new(self.dir.join(program)).arg(arg).output().unwrap();
        let end = match (out.status.code(), out.status.signal()) {
            (Some(0), _) => End::Returns,
            (Some(7), _) => End::Terminates,
            (_, Some(6)) => End::Aborts,
            _ => panic!("{program} {arg}: {out:?}"),
        };
        (String::from_utf8_lossy(&out.stdout).into_owned(), end)
    }

    /// The instructions of `function` in `file`.
    fn code(&self, file: &str, function: &str) -> String {
        let text = self.tool("objdump", &["-d", file]);
        let (plain, under) = (format!("<{function}>:"), format!("<_{function}>:"));
        let mut lines = text.lines().skip_while(|l| !l.ends_with(&plain) && !l.ends_with(&under));
        let first = lines.next().unwrap_or_else(|| panic!("no {function} in {file}"));
        let rest: Vec<&str> = lines.take_while(|l| !l.ends_with(">:")).collect();
        assert!(!rest.is_empty(), "{first}");
        rest.join("\n")
    }

    /// How many times `file` defines `symbol`, in every member of an archive.
    fn definitions(&self, file: &str, symbol: &str) -> usize {
        let under = format!("_{symbol}");
        // (Apple's `nm` cannot read the members of std that hold bitcode, says
        // so with its status, and lists the others.)
        let out = Command::new("nm").arg(self.dir.join(file)).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let defines = |l: &&str| {
            let mut words = l.split_whitespace().rev();
            let (name, kind) = (words.next().unwrap_or(""), words.next().unwrap_or(""));
            (name == symbol || name == under) && kind.len() == 1 && kind != "U"
        };
        text.lines().filter(defines).count()
    }
}

/// The line of the whole-program step.
fn whole_program(text: &str) -> &str {
    text.lines().find(|l| l.contains(": whole program of ")).unwrap_or_else(|| panic!("no whole-program step:\n{text}"))
}

/// The functions the whole-program step took from its cache and all of them,
/// for each phase it caches.
fn body_cache(text: &str) -> [(usize, usize); 3] {
    let line = text.lines().find_map(|l| l.split_once(": whole-program cache ")).unwrap_or_else(|| panic!("no body cache:\n{text}")).1;
    let mut counts = line.split(' ').filter_map(|w| w.split_once('/')).map(|(hits, all)| (hits.parse().unwrap(), all.parse().unwrap()));
    std::array::from_fn(|_| counts.next().unwrap_or_else(|| panic!("{line}")))
}

const MERGED: &str = "C: 7 fns from 1 crates, 0 Rust->C calls kept indirect";

/// The Rust functions hold the C they call.
fn assert_inlined(p: &Project, file: &str) {
    for function in ["rust_caller", "rust_structs", "rust_callback"] {
        let code = p.code(file, function);
        let names = ["tiny_mix", "tiny_dot", "tiny_scale", "tiny_luma", "tiny_add", "tiny_apply"].iter().any(|c| code.contains(c));
        // (`tiny.c` has a variable named `calls`, which objdump shows next to
        // its address on x86-64.)
        assert!(!names && !code.contains("\tbl") && !code.contains("\tcall"), "{function}:\n{code}");
    }
}

/// The object of the C compiler is loaded, and finds in the program what it
/// uses of the merged one, so no definition comes twice.
fn assert_not_loaded(trace: &str) {
    assert!(trace.contains("native.o"), "{trace}");
    assert!(!trace.contains("tiny.o") && !trace.contains("other.o"), "{trace}");
}

#[test]
fn c_is_inlined_into_a_program_and_no_merged_member_is_loaded() {
    let Some(p) = Project::new("program") else { return };
    let demo = "target/release/demo";
    let (text, trace) = p.forge("demo", &[]);
    assert!(whole_program(&text).contains(MERGED), "{text}");
    assert_eq!(p.tool(&format!("./{demo}"), &[]), TOTAL);
    assert_inlined(&p, demo);
    assert_not_loaded(&trace);
    assert_eq!((p.definitions(demo, "tiny_shared"), p.definitions(demo, "other_unused")), (1, 0));

    // Without it: the same program from the objects of the archive.
    let (text, trace) = p.forge("demo", &[("FORGE_LTO_C", "0")]);
    assert!(!whole_program(&text).contains("C: "), "{text}");
    assert!(!text.contains("tiny_sys: wrote"), "only the program is made again: {text}");
    assert_eq!(p.tool(&format!("./{demo}"), &[]), TOTAL);
    assert!(p.code(demo, "rust_caller").contains("tiny_mix"));
    assert!(trace.contains("tiny.o") && trace.contains("native.o") && !trace.contains("other.o"), "{trace}");

    // And back, with the bodies the program reaches read one by one, as in a
    // large program.
    p.forge("demo", &[("FORGE_LTO_PRUNE", "1")]);
    assert_inlined(&p, demo);
    assert_eq!(p.tool(&format!("./{demo}"), &[]), TOTAL);
}

/// A panic leaves through C built for it: what it passes is dropped, and
/// `catch_unwind` gets it, whether the C is in the program's module or not.
#[test]
fn a_panic_unwinds_through_c_with_exceptions() {
    let Some(p) = Project::new("unwinds") else { return };
    let unwind = ("CARGO_PROFILE_RELEASE_PANIC", "unwind");
    for (c, setting) in [("C: 2 fns from 1 crates, 0 Rust->C calls kept indirect", "1"), ("", "0")] {
        let (text, trace) = p.forge("unwinds", &[unwind, ("FORGE_LTO_C", setting)]);
        assert!(whole_program(&text).contains(c), "{text}");
        assert_eq!(trace.contains("through.o"), c.is_empty(), "{trace}");
        assert_eq!(p.tool("./target/release/unwinds", &[]), UNWOUND, "FORGE_LTO_C={setting}");
    }
    p.forge("unwinds", &[unwind, ("FORGE_LTO_PRUNE", "1")]);
    assert_eq!(p.tool("./target/release/unwinds", &[]), UNWOUND);
}

#[test]
fn a_shared_library_takes_the_c_and_a_static_one_leaves_it_in_its_archive() {
    let Some(p) = Project::new("libraries") else { return };
    let clang = p.clang.to_str().unwrap();
    let (text, trace) = p.cargo("shared");
    assert!(whole_program(&text).contains(MERGED), "{text}");
    assert_inlined(&p, if cfg!(target_os = "macos") { "cargo-target/release/libshared.dylib" } else { "cargo-target/release/libshared.so" });
    assert_not_loaded(&trace);
    let rpath = format!("-Wl,-rpath,{}", p.dir.join("cargo-target/release").display());
    p.tool(clang, &["main.c", "-Lcargo-target/release", "-lshared", &rpath, "-o", "with-shared"]);
    assert_eq!(p.tool("./with-shared", &[]), TOTAL);

    // All the members are in the archive: it has one definition of each
    // function, whatever the final link loads.
    let (text, _) = p.cargo("archive");
    assert!(!whole_program(&text).contains("C: "), "{text}");
    let archive = "cargo-target/release/libarchive.a";
    for symbol in ["tiny_mix", "tiny_shared", "other_unused", "native_sum"] {
        assert_eq!(p.definitions(archive, symbol), 1, "{symbol}");
    }
    let system: &[&str] = if cfg!(target_os = "macos") { &["-liconv"] } else { &["-lpthread", "-ldl", "-lm"] };
    p.tool(clang, &[&["main.c", archive, "-o", "with-archive"], system].concat());
    assert_eq!(p.tool("./with-archive", &[]), TOTAL);
}

// ---- C with another convention ----

/// Structures on the stack, from Rust to C and from C to Rust. Each function
/// makes 123 of what it gets.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const PLACES_C: &str = r#"
typedef float v4 __attribute__((vector_size(16)));
typedef struct { float a; } F1;
typedef struct { float a, b; } F2;
typedef struct __attribute__((packed)) { v4 a; } P1;
typedef struct __attribute__((packed)) { v4 a, b; } P2;
#define FULL double r0, double r1, double r2, double r3, double r4, double r5, double r6, double r7
#define LAST(s) ((const float *)&s)[sizeof s / 4 - 1]
#define BOTH(T) \
    float c_##T(FULL, float x, T s, float y) { return x * 100 + LAST(s) * 10 + y; } \
    float rust_##T(FULL, float x, T s, float y); \
    float c_calls_##T(const T *s, float x) { return rust_##T(0, 0, 0, 0, 0, 0, 0, 0, x, *s, 3); }
#define EXPANDED(T) BOTH(T)
EXPANDED(STRUCTURE)
"#;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const PLACES_BUILD: &str = r#"
use std::{env, fs, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-env-changed=PLACES_FLAG");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let lib = out.join("libplaces.a");
    let _ = fs::remove_file(&lib);
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib);
    for name in ["F1", "F2", "P1", "P2"] {
        let object = out.join(format!("{name}.o"));
        let flags = env::var("PLACES_FLAG").ok();
        let mut cc = Command::new("cc");
        cc.args(["-O2", "-c", "places.c"]).arg(format!("-DSTRUCTURE={name}")).args(flags).arg("-o").arg(&object);
        assert!(cc.status().unwrap().success());
        let forge = fs::read(&object).unwrap().windows(8).any(|w| w == b"\xffFCCIR1\n");
        println!("cargo:warning={name} by {}", if forge { "Forge" } else { "Clang" });
        ar.arg(object);
    }
    assert!(ar.status().unwrap().success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=places");
}
"#;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const PLACES_MAIN: &str = r#"
#![allow(improper_ctypes, improper_ctypes_definitions)]
use std::arch::aarch64::{float32x4_t, vdupq_n_f32, vgetq_lane_f32};
#[repr(C)] #[derive(Clone, Copy)] pub struct F1 { a: f32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct F2 { a: f32, b: f32 }
#[repr(C, packed)] #[derive(Clone, Copy)] pub struct P1 { a: float32x4_t }
#[repr(C, packed)] #[derive(Clone, Copy)] pub struct P2 { a: float32x4_t, b: float32x4_t }
fn lane(v: float32x4_t) -> f32 { unsafe { vgetq_lane_f32::<3>(v) } }
macro_rules! both { ($($c:ident $rust:ident $c_calls:ident $T:ident($s:ident) $make:expr, $last:expr;)*) => {
    extern "C" { $(
        fn $c(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64, g: f64, h: f64, x: f32, s: $T, y: f32) -> f32;
        fn $c_calls(s: *const $T, x: f32) -> f32;
    )* }
    $(#[no_mangle] pub extern "C" fn $rust(_: f64, _: f64, _: f64, _: f64, _: f64, _: f64, _: f64, _: f64, x: f32, $s: $T, y: f32) -> f32 { x * 100. + $last * 10. + y })*
    fn main() {
        let one = std::env::args().count() as f32;
        let (two, all) = (one + 1., unsafe { vdupq_n_f32(one + 1.) });
        $({
            let make: fn(f32, float32x4_t) -> $T = $make;
            let s = make(two, all);
            println!("{} {:?} {:?}", stringify!($T), unsafe { $c(0., 0., 0., 0., 0., 0., 0., 0., one, s, 3.) }, unsafe { $c_calls(&s, one) });
        })*
    }
} }
both! {
    c_F1 rust_F1 c_calls_F1 F1(s) |a, _| F1 { a }, s.a;
    c_F2 rust_F2 c_calls_F2 F2(s) |b, _| F2 { a: 0., b }, s.b;
    c_P1 rust_P1 c_calls_P1 P1(s) |_, a| P1 { a }, lane(s.a);
    c_P2 rust_P2 c_calls_P2 P2(s) |_, b| P2 { a: b, b }, lane(s.b);
}
"#;

/// Rust always has Apple's convention, and C has another one with
/// `-mabi=aapcs`: it starts these structures elsewhere on the stack. In a whole
/// program both sides of a call change together, so the values are right.
/// Without it, C compiled by Forge is as wrong as C compiled by Clang, which
/// `docs/cli.md` says: this is not a promise, and no other combination may join.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn c_with_another_convention_is_right_in_a_whole_program() {
    let Some(p) = Project::new("places") else { return };
    let write = |file: &str, text: &str| {
        fs::create_dir_all(p.dir.join(file).parent().unwrap()).unwrap();
        fs::write(p.dir.join(file), text).unwrap();
    };
    write("Cargo.toml", "[workspace]\nmembers = [\"places\"]\nresolver = \"2\"\n[profile.release]\npanic = \"abort\"\n");
    write("places/Cargo.toml", "[package]\nname = \"places\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
    write("places/build.rs", PLACES_BUILD);
    write("places/places.c", PLACES_C);
    write("places/src/main.rs", PLACES_MAIN);
    let run = || p.tool("./target/release/places", &[]);
    let right = "F1 123.0 123.0\nF2 123.0 123.0\nP1 123.0 123.0\nP2 123.0 123.0\n";
    let by_forge = |text: &str| ["F1", "F2", "P1", "P2"].iter().all(|s| text.contains(&format!("{s} by Forge")));
    let (aapcs, objects) = (("PLACES_FLAG", "-mabi=aapcs"), ("FORGE_LTO_NATIVE", "0"));

    // (The profile does not ask for link-time optimization: this is what
    // `forge build --release` does.)
    let (text, _) = p.forge("places", &[aapcs]);
    assert_eq!(run(), right, "{text}");
    assert!(by_forge(&text) && whole_program(&text).contains("C: 8 fns from 1 crates, 0 Rust->C calls kept indirect"), "{text}");

    // The convention of the system: right in every way.
    for envs in [&[][..], &[objects], &[("FORGE_CC", "cache")]] {
        let (text, _) = p.forge("places", envs);
        assert_eq!(run(), right, "{envs:?}\n{text}");
    }

    let wrong = || -> Vec<(String, bool, bool)> {
        let fields = |l: &str| l.split(' ').map(str::to_string).collect::<Vec<_>>();
        run().lines().map(fields).map(|f| (f[0].clone(), f[1] != "123.0", f[2] != "123.0")).collect()
    };
    p.forge("places", &[aapcs, ("FORGE_CC", "cache")]);
    let by_clang = wrong();
    let (text, _) = p.forge("places", &[aapcs, objects]);
    assert!(by_forge(&text), "{text}");
    assert_eq!(wrong(), by_clang);
    assert!(by_clang.iter().all(|(_, c, rust)| *c && *rust), "Clang agrees with Rust now, docs/cli.md says it does not: {by_clang:?}");
}

// ---- C++ ----

/// What the C++ files share: each object has its own copy of most of it.
const SHARED_H: &str = r#"
template <class T> struct Cell {
    T v;
    Cell(T x) : v(x) { ++live(); }
    ~Cell() { --live(); }
    static int start() { return 100; }
    static int &live() { static int n = start() + seed(); return n; }
    static int seed();
};
template <class T> int Cell<T>::seed() { return sizeof(T); }
struct Shape { virtual int area() const { return 1; } virtual ~Shape() {} };
struct Square : Shape { int side; Square(int); ~Square() override; int area() const override { return side * side; } };
inline int counter = 5;
template <class T> __attribute__((noinline)) T largest(T a, T b) { return a < b ? b : a; }
int area_of(const Shape &shape);
"#;

/// The constructors of `Square` are one function with two names, and its
/// virtual table is `beta.cpp`'s.
const ALPHA: &str = r#"
#include "shared.h"
static int twice(int a) { return 2 * a; }
extern "C" int cxx_small(int a) { return twice(a) + 1; }
extern "C" int cxx_alpha(int a) {
    Cell<int> cell(a);
    Square square(a + 1);
    counter += a;
    return area_of(square) * 1000 + largest(a, 3) * 100 + Cell<int>::live() + cell.v;
}
"#;

const BETA: &str = r#"
#include "shared.h"
static int twice(int a) { return 20 * a; }
static int started = 0;
static struct Start { Start() { started = Cell<int>::live(); } } start;
Square::Square(int s) : side(s) {}
Square::~Square() { counter++; }
int area_of(const Shape &shape) { return shape.area() + twice(1); }
extern "C" int cxx_beta(int a) { return started * 10 + largest(a, 4) + counter; }
"#;

/// Left to Clang for its assembly. It has copies of its own.
const GAMMA: &str = r#"
#include "shared.h"
#ifdef __x86_64__
#define COPY "movl %1, %0"
#else
#define COPY "mov %w0, %w1"
#endif
extern "C" int cxx_gamma(int a) {
    __asm__(COPY : "=r"(a) : "r"(a));
    Cell<int> one(a), two(a);
    counter += 1000;
    return Cell<int>::live() * 10 + largest(a, 9) + Square(3).area();
}
"#;

const DELTA: &str = r#"
#include <cstdio>
#include "shared.h"
static struct Loud { Loud() { std::puts("delta.cpp was loaded"); } } loud;
extern "C" int cxx_delta(int a) { return largest(a, 1); }
"#;

const CXX_BUILD: &str = r#"
use std::{env, fs, path::PathBuf, process::Command};
fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let lib = out.join("libcxxparts.a");
    let _ = fs::remove_file(&lib);
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib);
    println!("cargo:rerun-if-changed=.");
    for name in SOURCES {
        let object = out.join(format!("{name}.o"));
        let args = ["-O2", "-fPIC", "-c", &format!("{name}.cpp"), "-o"];
        assert!(Command::new("c++").args(FLAGS).args(args).arg(&object).status().unwrap().success());
        let forge = fs::read(&object).unwrap().windows(8).any(|w| w == b"\xffFCCIR2\n");
        println!("cargo:warning={name} by {}", if forge { "Forge" } else { "Clang" });
        ar.arg(object);
    }
    assert!(ar.status().unwrap().success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=cxxparts");
    println!("cargo:rustc-link-lib={}", if cfg!(target_os = "macos") { "c++" } else { "stdc++" });
}
"#;

const CXX_MAIN: &str = r#"
extern "C" { fn cxx_small(a: i32) -> i32; fn cxx_alpha(a: i32) -> i32; fn cxx_beta(a: i32) -> i32; fn cxx_gamma(a: i32) -> i32; }
#[no_mangle] #[inline(never)]
pub extern "C" fn rust_small(a: i32) -> i32 { unsafe { cxx_small(a) * 3 } }
fn main() {
    let n = std::env::args().count() as i32;
    for i in n..n + 3 {
        println!("{} {} {} {}", rust_small(i), unsafe { cxx_alpha(i) }, unsafe { cxx_beta(i) }, unsafe { cxx_gamma(i) });
    }
}
"#;

/// Templates, inline variables, a guarded one and a virtual table that three
/// objects and the merged module share, with constructors that have two names.
#[test]
fn cxx_shares_its_definitions_with_the_objects_of_the_compiler() {
    let Some(p) = Project::new("cxx") else { return };
    let files = [("shared.h", SHARED_H), ("alpha.cpp", ALPHA), ("beta.cpp", BETA), ("gamma.cpp", GAMMA), ("delta.cpp", DELTA)];
    p.cxx_crates("cxx", &files, &["-std=c++17", "-fno-exceptions"], CXX_MAIN);
    let demo = "target/release/cxx-demo";
    let run = || p.tool(&format!("./{demo}"), &[]);

    // The C++ compiler's program says what is right.
    p.forge("cxx-demo", &[("FORGE_CXX", "cache")]);
    let expected = run();
    assert!(expected.lines().count() == 3 && !expected.contains("loaded"), "{expected}");
    let shared = ["_Z7largestIiET_S0_S0_", "counter", "_ZZN4CellIiE4liveEvE1n", "_ZGVZN4CellIiE4liveEvE1n"];

    let merged = [("FORGE_CXX", "forge")];
    for envs in [&merged[..], &[merged[0], ("FORGE_LTO_PRUNE", "1")]] {
        let (text, trace) = p.forge("cxx-demo", envs);
        assert!(whole_program(&text).contains(" from 1 crates, 0 Rust->C calls kept indirect"), "{text}");
        assert_eq!(run(), expected, "{envs:?}");
        assert!(trace.contains("gamma.o") && ["alpha.o", "beta.o", "delta.o"].iter().all(|o| !trace.contains(o)), "{trace}");
        assert!(!p.code(demo, "rust_small").contains("cxx_small"));
        for symbol in shared {
            assert!(p.definitions(demo, symbol) <= 1, "{symbol}");
        }
    }

    // Objects of both compilers in an ordinary link. (The Rust code of the
    // first build comes from the store.)
    let (text, trace) = p.forge("cxx-demo", &[merged[0], ("FORGE_LTO_NATIVE", "0")]);
    assert!(!text.contains(", C: "), "{text}");
    assert!(["alpha.o", "beta.o", "gamma.o"].iter().all(|o| trace.contains(o)) && !trace.contains("delta.o"), "{trace}");
    assert_eq!(run(), expected);
}

/// What stands between a panic, or a C++ exception, and the one that gets it.
const FRAMES: &str = r#"
#include <cstdio>
#include <cstdlib>
#include <exception>
#include "guard.h"
typedef int Callback(int);
extern "C" int cxx_through(Callback *f, int v) { Guard guard("through"); return f(v) + 1; }
extern "C" int cxx_noexcept(Callback *f, int v) noexcept { Guard guard("noexcept"); return f(v) + 1; }
extern "C" int cxx_keeps(Callback *f, int v) { try { return f(v) + 1; } catch (...) { say("kept"); return -1; } }
extern "C" int cxx_rethrows(Callback *f, int v) { try { return f(v) + 1; } catch (...) { say("rethrown"); throw; } }
extern "C" int cxx_catches(Callback *f, int v) { try { Guard guard("catches"); return f(v) + 1; } catch (int n) { return 100 + n; } }
static struct Start { Start() { std::set_terminate([] { say("std::terminate"); std::_Exit(7); }); } } start;
"#;

/// Exceptions that stay in C++, and functions small enough to inline.
const VALUES: &str = r#"
#include <cstdio>
#include <exception>
#include "guard.h"
struct Odd : std::exception { int n; Odd(int v) : n(v) {} };
static int half(int v) { Guard guard("half"); if (v & 1) throw Odd(v); return v / 2; }
extern "C" int cxx_inside(int v) { try { return half(v); } catch (const std::exception &e) { return 1000 + static_cast<const Odd &>(e).n; } }
extern "C" int cxx_throws(int v) { if (v > 0) throw v; return v; }
template <class T> struct Cell { T v; explicit Cell(T x) : v(x) {} ~Cell() { v = 0; } T twice() const { return v * 2; } };
extern "C" int cxx_small(int v) { Cell<int> cell(v); return cell.twice() + 1; }
static volatile int total = 0;
extern "C" __attribute__((noinline)) int cxx_quiet(int v) noexcept { total = total + v; return total; }
extern "C" __attribute__((noinline)) int cxx_loud(int v) { if (v == 12345) throw v; total = total + v; return total; }
"#;

const GUARD_H: &str = r#"
static inline void say(const char *what) { std::puts(what); std::fflush(stdout); }
struct Guard { const char *name; explicit Guard(const char *n) : name(n) {} ~Guard() { std::printf("~%s\n", name); std::fflush(stdout); } };
"#;

const EXCEPTIONS_MAIN: &str = r#"
use std::panic::{catch_unwind, AssertUnwindSafe};
type Callback = extern "C-unwind" fn(i32) -> i32;
extern "C-unwind" {
    fn cxx_through(f: Callback, v: i32) -> i32;
    fn cxx_noexcept(f: Callback, v: i32) -> i32;
    fn cxx_keeps(f: Callback, v: i32) -> i32;
    fn cxx_rethrows(f: Callback, v: i32) -> i32;
    fn cxx_catches(f: Callback, v: i32) -> i32;
    fn cxx_throws(v: i32) -> i32;
    fn cxx_inside(v: i32) -> i32;
    fn cxx_small(v: i32) -> i32;
    fn cxx_quiet(v: i32) -> i32;
    fn cxx_loud(v: i32) -> i32;
}
struct Guard(&'static str);
impl Drop for Guard { fn drop(&mut self) { println!("dropped {}", self.0); } }
extern "C-unwind" fn panics(v: i32) -> i32 { let _guard = Guard("panics"); if v == 2 { panic!("two") } v * 10 }
extern "C-unwind" fn throws(v: i32) -> i32 { let _guard = Guard("throws"); unsafe { cxx_throws(v) } }
#[no_mangle] #[inline(never)] pub fn rust_small(v: i32) -> i32 { unsafe { cxx_small(v) * 3 } }
#[no_mangle] #[inline(never)] pub fn rust_inside(v: i32) -> i32 { unsafe { cxx_inside(v) + cxx_inside(v + 1) } }
#[no_mangle] #[inline(never)] pub fn rust_quiet(v: i32) -> i32 { let _guard = Guard("quiet"); unsafe { cxx_quiet(v) } }
#[no_mangle] #[inline(never)] pub fn rust_loud(v: i32) -> i32 { let _guard = Guard("loud"); unsafe { cxx_loud(v) } }
fn report(f: impl FnOnce() -> i32) {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => println!("returned {v}"),
        Err(e) => println!("caught {:?}", e.downcast_ref::<&str>()),
    }
}
fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let case = std::env::args().nth(1).unwrap();
    let call = |f: unsafe extern "C-unwind" fn(Callback, i32) -> i32| (1..3).for_each(|v| report(|| { let _guard = Guard("caller"); unsafe { f(panics, v) } }));
    match &*case {
        "through" => call(cxx_through),
        "noexcept" => call(cxx_noexcept),
        "keeps" => call(cxx_keeps),
        "rethrows" => call(cxx_rethrows),
        "catches" => call(cxx_catches),
        "across" => (0..2).for_each(|v| report(|| unsafe { cxx_catches(throws, v) })),
        "escapes" => (0..2).for_each(|v| report(|| unsafe { cxx_throws(v) })),
        "inside" => report(|| rust_inside(4) + rust_small(5) + rust_quiet(1) + rust_loud(2)),
        _ => unreachable!(),
    }
}
"#;

/// How a program of [`EXCEPTIONS_MAIN`] ends.
#[derive(Debug, PartialEq, Clone, Copy)]
enum End {
    Returns,
    Terminates,
    Aborts,
}

/// A panic crosses C++ as it crosses the objects of the C++ compiler, and C++
/// throws and catches as it does there, whether the two languages are in one
/// module or not, and whether Rust unwinds or aborts.
#[test]
fn exceptions_and_panics_cross_the_languages() {
    use End::*;
    let Some(p) = Project::new("exceptions") else { return };
    p.cxx_crates("throws", &[("guard.h", GUARD_H), ("frames.cpp", FRAMES), ("values.cpp", VALUES)], &["-std=c++17"], EXCEPTIONS_MAIN);
    let demo = "target/release/throws-demo";
    let returns = |frame: &str| format!("dropped panics\n{frame}dropped caller\nreturned 11\n");
    let inside = "~half\n~half\ndropped quiet\ndropped loud\nreturned 1044\n".to_string();
    // What a first call prints, and a second one that panics or throws, when
    // Rust unwinds.
    let cases = [
        ("through", returns("~through\n"), "dropped panics\n~through\ndropped caller\ncaught Some(\"two\")\n", Returns),
        ("noexcept", returns("~noexcept\n"), "dropped panics\nstd::terminate\n", Terminates),
        // (The panic's own runtime aborts when C++ destroys it.)
        ("keeps", returns(""), "dropped panics\nkept\n", Aborts),
        ("rethrows", returns(""), "dropped panics\nrethrown\ndropped caller\ncaught Some(\"two\")\n", Returns),
        ("catches", returns("~catches\n"), "dropped panics\n~catches\ndropped caller\ncaught Some(\"two\")\n", Returns),
        ("across", "dropped throws\n~catches\nreturned 1\n".into(), "dropped throws\n~catches\nreturned 101\n", Returns),
        // (Rust's `catch_unwind` takes no exception of another language.)
        ("escapes", "returned 0\n".into(), "", Aborts),
    ];
    let mut strays: Vec<(String, End)> = Vec::new();
    for panic in ["unwind", "abort"] {
        let panics = ("CARGO_PROFILE_RELEASE_PANIC", panic);
        for envs in [&[("FORGE_CXX", "cache")][..], &[("FORGE_CXX", "forge"), ("FORGE_LTO_NATIVE", "0")], &[("FORGE_CXX", "forge")], &[("FORGE_CXX", "forge"), ("FORGE_LTO_PRUNE", "1")]] {
            let (text, trace) = p.forge("throws-demo", &[&[panics], envs].concat());
            let merged = envs[0].1 == "forge" && envs.get(1).is_none_or(|e| e.0 != "FORGE_LTO_NATIVE");
            // (Without C++ in it, the program's module is the one of the first build.)
            assert!(!merged || whole_program(&text).contains(" from 1 crates, 0 Rust->C calls kept indirect"), "{text}");
            assert_eq!(["frames.o", "values.o"].map(|o| trace.contains(o)), [!merged; 2], "{trace}");
            let what = format!("panic={panic} {envs:?}");
            assert_eq!(p.ends(demo, "inside"), (inside.clone(), Returns), "{what}");
            for (case, first, then, end) in &cases {
                let found = p.ends(demo, case);
                if panic == "unwind" {
                    assert_eq!(found, (format!("{first}{then}"), *end), "{case}: {what}");
                } else if !["across", "escapes"].contains(case) {
                    assert_eq!(found, (first.clone(), Aborts), "{case}: {what}");
                } else if merged {
                    // C++ exceptions that enter Rust code built to abort end
                    // the program, since nothing unwinds out of that code.
                    assert!(found.0.starts_with(first) && found.1 != Returns, "{case}: {found:?} {what}");
                } else {
                    // The Rust code alone has no tables that would stop them:
                    // whatever happens is the same with both compilers.
                    let same = strays.len() < 2 || strays.contains(&found);
                    strays.push(found);
                    assert!(same, "{case}: {strays:?} {what}");
                }
            }
            if merged {
                let code = p.code(demo, "rust_small");
                assert!(!code.contains("cxx_small") && !code.contains("\tbl") && !code.contains("\tcall"), "{code}");
                // What drops the guard when the call unwinds, which a call of a
                // `noexcept` function does not.
                let pads = ["rust_quiet", "rust_loud"].map(|f| p.code(demo, f).contains("panic_in_cleanup"));
                assert_eq!(pads, [false, panic == "unwind"], "{what}");
            }
        }
    }
}

/// C functions of a program: each calls the next one, through a table or not.
const MANY: usize = 600;

fn many_c() -> String {
    let mut c = String::from("static int state[8];\nextern int (*const many_table[])(int, int);\n");
    for i in 0..MANY {
        c += &format!("__attribute__((noinline)) int many_{i}(int, int);\n");
    }
    for i in 0..MANY {
        let next = if i % 5 == 0 { format!("many_table[{}]", (i + 7) % MANY) } else { format!("many_{}", (i + 1) % MANY) };
        c += &format!(
            "int many_{i}(int n, int x) {{\n  int s = x ^ {i};\n  for (int k = 0; k < (x & 7); k++) {{ s = s * 31 + state[(s + k) & 7]; state[k] ^= s + {i}; }}\n  \
             return n ? {next}(n - 1, s & 1023) + s : s;\n}}\n"
        );
    }
    c += "int (*const many_table[])(int, int) = {";
    (0..MANY).for_each(|i| c += &format!("many_{i},"));
    c + "};\n"
}

/// A new Rust function renumbers every C function, and changes none: all of
/// them come from the cache of the whole-program step. `verify` compiles the
/// program again without the cache and fails when a byte differs.
#[test]
fn a_new_rust_function_compiles_no_c_again() {
    let Some(p) = Project::new("edit") else { return };
    let write = |name: &str, text: &str| fs::write(p.dir.join(name), text).unwrap();
    write("tiny-sys/tiny.c", &format!("{TINY_C}{}", many_c()));
    let main = |before: &str, value: &str| {
        let imports = "extern \"C\" { fn many_3(n: i32, x: i32) -> i32; }\n";
        write(
            "demo/src/main.rs",
            &format!("{before}{CALLERS}{imports}fn main() {{ let n = std::env::args().count() as i32; println!(\"{{}} {{}}\", unsafe {{ many_3(20, n) }}, {value}); }}\n"),
        );
    };
    let run = || p.tool("./target/release/demo", &[]);
    let verify = [("FORGE_CGU_CACHE", "verify")];

    main("", "n");
    let (text, _) = p.forge("demo", &verify);
    let cold = body_cache(&text);
    // (The C is past the early phase when it is merged.)
    assert!(cold.iter().all(|&(hits, all)| hits == 0 && all > 0) && cold[1].1 >= MANY && cold[2].1 >= MANY, "{text}");
    let first = run();

    main("#[inline(never)]\nfn added(x: i32) -> i32 { std::hint::black_box(x * 3) ^ 5 }\n", "added(n)");
    let (text, _) = p.forge("demo", &verify);
    for ((hits, all), (_, before)) in body_cache(&text).into_iter().zip(cold) {
        // `main` and `added`, when they are large enough to be cached.
        assert!(all >= before && all - hits <= 2, "{text}");
    }
    assert_eq!(run(), first.replace(" 1\n", " 6\n"));
}
