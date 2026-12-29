//! `forge cc -flto` and `forge c++ -flto`: the objects Forge compiled are
//! optimized as one program at the link, without rustc.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use object::{Object as _, ObjectSymbol as _};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
const MACOS: bool = cfg!(target_os = "macos");
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

/// A Clang whose LLVM IR Forge reads. Without one there is nothing to test.
fn clang() -> Option<PathBuf> {
    let mut names = vec!["/usr/bin/clang".to_string()];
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

struct Fixture {
    dir: PathBuf,
    clang: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// What a command said.
struct Said {
    out: Output,
    text: String,
}

impl Said {
    /// The link made one object of `n`, and nothing went to another compiler.
    fn merged(&self, n: usize) -> &Said {
        let objects = format!("link-time optimization: {n} object{} as one, ", if n == 1 { "" } else { "s" });
        assert!(self.ok().text.contains(&objects), "{}", self.text);
        assert!(!self.text.contains("the objects are linked as they are") && !self.text.contains("fallback"), "{}", self.text);
        self
    }

    /// The objects were linked as they are, because of `why`.
    fn native(&self, why: &str) -> &Said {
        let line = self.ok().text.lines().find(|l| l.ends_with(": the objects are linked as they are"));
        assert!(line.is_some_and(|l| l.contains(why)), "{why}: {}", self.text);
        self
    }

    fn ok(&self) -> &Said {
        assert!(self.out.status.success(), "{}", self.text);
        self
    }
}

impl Fixture {
    fn new(name: &str) -> Option<Fixture> {
        let clang = clang()?;
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("forge-native-lto-{}-{id}-{name}", std::process::id()));
        for d in ["home", "tools", "tmp", "src"] {
            fs::create_dir_all(dir.join(d)).unwrap();
        }
        let dir = dir.canonicalize().unwrap();
        // A `rustc` first on `PATH`, which notes that it ran.
        let rustc = dir.join("tools/rustc");
        fs::write(&rustc, format!("#!/bin/sh\necho rustc >> '{}'\nexit 1\n", dir.join("rustc-ran").display())).unwrap();
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&rustc, fs::Permissions::from_mode(0o755)).unwrap();
        Some(Fixture { dir, clang })
    }

    fn src(&self, name: &str) -> PathBuf {
        self.dir.join("src").join(name)
    }

    fn write(&self, files: &[(&str, &str)]) -> &Fixture {
        for (name, text) in files {
            fs::create_dir_all(self.src(name).parent().unwrap()).unwrap();
            fs::write(self.src(name), text).unwrap();
        }
        self
    }

    fn driver(&self, command: &str) -> PathBuf {
        let name = self.clang.file_name().unwrap().to_str().unwrap();
        self.clang.with_file_name(if command == "cc" { name.to_string() } else { name.replacen("clang", "clang++", 1) })
    }

    fn command(&self, program: impl AsRef<std::ffi::OsStr>) -> Command {
        let mut cmd = Command::new(program);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy().into_owned();
            if ["FORGE_", "__FORGE_", "CARGO_", "CC", "CXX", "CFLAGS", "LDFLAGS", "MAKE"].iter().any(|p| text.starts_with(p)) {
                cmd.env_remove(name);
            }
        }
        cmd.current_dir(self.dir.join("src"))
            .env("PATH", std::env::join_paths([self.dir.join("tools"), "/usr/bin".into(), "/bin".into()]).unwrap())
            .env("FORGE_HOME", self.dir.join("home"))
            .env("TMPDIR", self.dir.join("tmp"))
            .env("CC", self.driver("cc"))
            .env("CXX", self.driver("c++"));
        cmd
    }

    /// `forge cc` or `forge c++`, which must not leave a file behind.
    fn forge(&self, command: &str, args: &[&str], envs: &[(&str, &str)]) -> Said {
        // Sources written just now are not stored where times are coarse.
        std::thread::sleep(Duration::from_millis(60));
        let out = self.command(FORGE).arg(command).arg("--forge-explain").args(args).envs(envs.iter().copied()).output().unwrap();
        let left: Vec<_> = fs::read_dir(self.dir.join("tmp")).unwrap().map(|e| e.unwrap().path()).collect();
        assert!(left.is_empty(), "{left:?}");
        assert!(!self.dir.join("rustc-ran").exists(), "rustc ran");
        Said { text: String::from_utf8_lossy(&out.stderr).into_owned(), out }
    }

    fn cc(&self, args: &[&str]) -> Said {
        self.forge("cc", args, &[])
    }

    fn cxx(&self, args: &[&str]) -> Said {
        self.forge("c++", args, &[])
    }

    /// Runs a command of another tool.
    fn tool(&self, program: &str, args: &[&str]) {
        let program = if program == "clang" { self.driver("cc") } else if program == "clang++" { self.driver("c++") } else { program.into() };
        let out = self.command(&program).args(args).output().unwrap();
        assert!(out.status.success(), "{} {args:?}: {}", program.display(), String::from_utf8_lossy(&out.stderr));
    }

    /// A static library, in place of one that is there.
    fn archive(&self, name: &str, objects: &[&str]) {
        let _ = fs::remove_file(self.src(name));
        self.tool("ar", &[&["rcs", name], objects].concat());
    }

    /// What a program says, and its status.
    fn run(&self, program: &str) -> (String, Option<i32>) {
        let out = self.command(self.src(program)).output().unwrap();
        (String::from_utf8(out.stdout).unwrap(), out.status.code())
    }

    /// Links `args` with Clang, then with `forge cc -flto`: both programs must
    /// do the same, which is `expected`.
    fn as_clang(&self, args: &[&str], expected: (&str, i32)) -> Said {
        self.tool("clang", &[&["-O2"], args, &["-o", "reference"]].concat());
        let expected = (expected.0.to_string(), Some(expected.1));
        assert_eq!(self.run("reference"), expected, "by Clang: {args:?}");
        let said = self.cc(&[&["-O2", "-flto"], args, &["-o", "app"]].concat());
        assert_eq!(self.run("app"), expected, "{args:?}: {}", said.ok().text);
        said
    }

    /// The names of the symbols a file defines, without the `_` of macOS.
    fn symbols(&self, file: &str) -> Vec<String> {
        let bytes = fs::read(self.src(file)).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        let name = |s: object::Symbol<'_, '_>| s.name().unwrap().strip_prefix('_').filter(|_| MACOS).unwrap_or(s.name().unwrap()).to_string();
        file.symbols().filter(|s| s.is_definition()).map(name).collect()
    }

    /// What an ELF shared library exports.
    fn exports(&self, file: &str) -> Vec<String> {
        let bytes = fs::read(self.src(file)).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        let mut names: Vec<_> = file.dynamic_symbols().filter(|s| s.is_definition()).map(|s| s.name().unwrap().to_string()).collect();
        // (gold and GNU ld have names of their own.)
        names.retain(|n| !n.starts_with('_'));
        names.sort();
        names
    }

    /// The instructions of a function of a program.
    fn code(&self, program: &str, function: &str) -> String {
        let out = self.command("objdump").args(["-d", program]).output().unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        let start = format!("<{}{function}>:", if MACOS { "_" } else { "" });
        let body = text.split_once(&start).unwrap_or_else(|| panic!("no {start} in\n{text}")).1;
        body.split("\n\n").next().unwrap().to_string()
    }

    fn has_payload(&self, file: &str) -> bool {
        let bytes = fs::read(self.src(file)).unwrap();
        bytes.windows(6).any(|w| w == b"\xffFCCIR")
    }
}

fn has(names: &[String], name: &str) -> bool {
    names.iter().any(|n| n == name)
}

/// The options for each linker there is, of `names` and not on macOS, which has
/// one.
fn linkers(names: &[&str]) -> Vec<String> {
    if MACOS {
        return vec!["-O2".into()];
    }
    let there = names.iter().filter(|name| Path::new(&format!("/usr/bin/ld.{name}")).exists());
    there.map(|name| format!("-fuse-ld={name}")).collect()
}

const HOT: [(&str, &str); 2] = [
    (
        "a.c",
        "#include <stdio.h>\nint b_hot(int x);\nint main(void) {\n  unsigned s = 0;\n  for (int i = 0; i < 1000; i++) s += b_hot(i);\n  printf(\"%u\\n\", s);\n  return 0;\n}\n",
    ),
    ("b.c", "static int bias = 1;\nvoid set_bias(int b) { bias = b; }\nint b_hot(int x) { return x * 3 + bias; }\nint b_unused(int x) { return x * 99; }\n"),
];

#[test]
fn c_functions_are_inlined_across_files() {
    let Some(f) = Fixture::new("c") else { return };
    f.write(&HOT);
    f.tool("clang", &["-O2", "a.c", "b.c", "-o", "reference"]);
    let expected = f.run("reference");
    assert_eq!(expected, ("1499500\n".into(), Some(0)));
    // Without `-flto`, the call is there.
    f.cc(&["-O2", "a.c", "b.c", "-o", "plain"]).ok();
    assert!(f.code("plain", "main").contains("b_hot") && has(&f.symbols("plain"), "b_unused"));
    assert_eq!(f.run("plain"), expected);
    let check = |program: &str| {
        assert_eq!(f.run(program), expected, "{program}");
        assert!(!f.code(program, "main").contains("b_hot"), "{program}: {}", f.code(program, "main"));
        let symbols = f.symbols(program);
        assert!(!has(&symbols, "b_hot") && !has(&symbols, "b_unused") && !f.has_payload(program), "{program}: {symbols:?}");
    };
    // One command for all, then one for each, with every form of the option.
    f.cc(&["-O2", "-flto", "a.c", "b.c", "-o", "app"]).merged(2);
    check("app");
    for (mode, name) in [("-flto", "separate"), ("-flto=thin", "thin"), ("-flto=full", "full"), ("-flto=auto", "auto")] {
        f.cc(&["-O2", mode, "-c", "a.c"]).ok();
        f.cc(&["-O2", mode, "-c", "b.c", "-o", "b.o"]).ok();
        f.cc(&["-O2", mode, "a.o", "b.o", "-o", name]).merged(2);
        check(name);
    }
    // The objects are ordinary ones for any other linker.
    assert!(f.has_payload("a.o") && f.has_payload("b.o"));
    f.tool("clang", &["a.o", "b.o", "-o", "other"]);
    assert_eq!(f.run("other"), expected);
    // The compiler's own way, without Forge's modules.
    for (args, envs) in [
        (&["--forge-no-embed-ir", "-O2", "-flto", "a.c", "b.c", "-o", "none"][..], &[][..]),
        (&["-O2", "-flto", "a.c", "b.c", "-o", "none"], &[("FORGE_CC_EMBED_IR", "0")]),
        (&["-O2", "-flto", "a.c", "b.c", "-o", "none"], &[("FORGE_CC", "cache")]),
        (&["--forge-mode=off", "-O2", "-flto", "a.c", "b.c", "-o", "none"], &[]),
    ] {
        let said = f.forge("cc", &[args, if MACOS { &[] } else { &["-fuse-ld=lld"] }].concat(), envs);
        if MACOS || Path::new("/usr/bin/ld.lld").exists() {
            assert_eq!((said.ok().out.status.code(), f.run("none")), (Some(0), expected.clone()));
        }
        assert!(said.text.contains("the compiler's command (-flto, and "), "{}", said.text);
    }
}

#[test]
fn the_cache_keeps_objects_and_programs_apart() {
    let Some(f) = Fixture::new("cache") else { return };
    f.write(&HOT);
    let compile = |options: &[&str]| f.cc(&[&["-O2", "-c", "b.c", "-o", "b.o"], options].concat()).text;
    assert!(compile(&[]).contains("compiled by Forge"));
    assert!(compile(&["-flto"]).contains("compiled by Forge"), "another key");
    assert!(compile(&["-flto=thin"]).contains("compiled by Forge"), "another key");
    for options in [&[][..], &["-flto"], &["-flto=thin"], &["-flto=full"]] {
        assert!(compile(options).contains("object from the cache"), "{options:?}");
    }
    f.cc(&["-O2", "-flto", "-c", "a.c"]).ok();
    let link = |objects: &[&str]| f.cc(&[&["-O2", "-flto", "-o", "app"], objects].concat());
    assert!(link(&["a.o", "b.o"]).merged(2).text.contains("optimized by Forge"));
    let first = fs::read(f.src("app")).unwrap();
    assert!(link(&["a.o", "b.o"]).merged(2).text.contains("from the cache"));
    assert_eq!(fs::read(f.src("app")).unwrap(), first);
    // Another source, another symbol that something else needs: another program.
    f.write(&[("b.c", &HOT[1].1.replace("x * 3", "x * 5")), ("n.c", "extern void set_bias(int);\n__attribute__((constructor)) static void c(void) { set_bias(2); }\n")]);
    compile(&["-flto"]);
    assert!(link(&["a.o", "b.o"]).merged(2).text.contains("optimized by Forge"));
    assert_eq!(f.run("app").0, "2498500\n");
    f.tool("clang", &["-O2", "-c", "n.c"]);
    assert!(link(&["a.o", "b.o", "n.o"]).merged(2).text.contains("optimized by Forge"));
    assert_eq!(f.run("app").0, "2499500\n");
    assert!(has(&f.symbols("app"), "set_bias"), "a native object calls it");
}

const CXX: [(&str, &str); 4] = [
    (
        "shared.h",
        r#"#pragma once
#include <stdexcept>
#include <string>
struct Custom : std::runtime_error {
  using std::runtime_error::runtime_error;
  virtual int code() const;
};
template <class T> T square(T x) { return x * x; }
inline int next_id() { static int id = 0; return ++id; }
inline int shared_total = 0;
struct Shape {
  virtual ~Shape() { shared_total += 1; }
  virtual int area(int) const = 0;
};
struct Guard {
  std::string &log;
  ~Guard() { log += "~"; }
};
int risky(int x, std::string &log);
// (Forge leaves a `thread_local` other files use to Clang on macOS.)
#ifdef __APPLE__
#define THREAD_LOCAL __thread
#else
#define THREAD_LOCAL thread_local
#endif
extern THREAD_LOCAL int depth;
int enter();
"#,
    ),
    (
        "a.cpp",
        r#"#include "shared.h"
#include <iostream>
#include <vector>
int main() {
  std::string log;
  std::vector<int> seen;
  for (int i = 0; i < 6; i++) {
    try {
      Guard g{log};
      seen.push_back(risky(i, log));
    } catch (const Custom &e) {
      log += std::string("custom:") + e.what() + std::to_string(e.code());
    } catch (const std::exception &e) {
      log += std::string("std:") + e.what();
    } catch (int n) {
      log += "int:" + std::to_string(n);
    } catch (...) {
      log += "other";
    }
  }
  for (int s : seen) std::cout << s << ' ';
  std::cout << log << ' ' << next_id() << ' ' << shared_total << ' ' << square<int>(7) << ' ' << square<double>(1.5) << ' ' << enter() + depth << '\n';
}
"#,
    ),
    (
        "b.cpp",
        r#"#include "shared.h"
THREAD_LOCAL int depth = 3;
int enter() { return ++depth; }
int Custom::code() const { return 42; }
namespace {
struct Square : Shape {
  int area(int x) const override {
    if (x == 2) throw Custom("two");
    if (x == 3) throw std::out_of_range("three");
    if (x == 4) throw 4;
    if (x == 5) throw "five";
    return square<int>(x) + next_id();
  }
};
}
int risky(int x, std::string &log) {
  Guard g{log};
  Square s;
  const Shape &shape = s;
  return shape.area(x) + static_cast<int>(square<double>(2));
}
"#,
    ),
    ("c.c", "int plain_c(int x) { return x + 1; }\n"),
];

#[test]
fn cxx_exceptions_and_inline_functions_cross_files() {
    let Some(f) = Fixture::new("cxx") else { return };
    f.write(&CXX);
    f.tool("clang++", &["-std=c++20", "-O2", "a.cpp", "b.cpp", "-o", "reference"]);
    let expected = f.run("reference");
    assert!(expected.0.contains("custom:two42") && expected.1 == Some(0), "{expected:?}");
    if MACOS || Path::new("/usr/bin/ld.lld").exists() {
        let lld: &[&str] = if MACOS { &[] } else { &["-fuse-ld=lld"] };
        f.tool("clang++", &[&["-std=c++20", "-O2", "-flto", "a.cpp", "b.cpp", "-o", "reference"], lld].concat());
        assert_eq!(f.run("reference"), expected);
    }
    f.cxx(&["-std=c++20", "-O2", "-flto", "a.cpp", "b.cpp", "-o", "app"]).merged(2);
    assert_eq!(f.run("app"), expected);
    let symbols = f.symbols("app");
    assert!(!symbols.iter().any(|s| s.contains("risky")), "{symbols:?}");
    // One at a time, at several levels, with the other file of the program
    // compiled by Clang: what both have is one.
    for level in ["-O1", "-O2", "-O3", "-Os", "-Oz"] {
        for source in ["a.cpp", "b.cpp"] {
            f.cxx(&["-std=c++20", level, "-flto=thin", "-c", source]).ok();
        }
        f.cxx(&[level, "-flto=thin", "a.o", "b.o", "-o", "app"]).merged(2);
        assert_eq!(f.run("app"), expected, "{level}");
    }
    for (ours, theirs) in [("a", "b"), ("b", "a")] {
        f.cxx(&["-std=c++20", "-O2", "-flto", "-c", &format!("{ours}.cpp")]).ok();
        f.tool("clang++", &["-std=c++20", "-O2", "-c", &format!("{theirs}.cpp")]);
        let said = f.cxx(&["-O2", "-flto", "a.o", "b.o", "-o", "app"]);
        assert!(said.merged(1).text.contains(&format!("{theirs}.o stays a native object: it has no Forge IR")), "{}", said.text);
        assert_eq!(f.run("app"), expected, "{theirs} by Clang");
    }
}

/// A file that uses a template another one instantiates (`extern template`)
/// has a copy of its functions to inline, which is no definition.
#[test]
fn extern_templates_have_one_definition() {
    let Some(f) = Fixture::new("extern-template") else { return };
    f.write(&[
        ("counter.h", "#pragma once\ntemplate <class T> struct Counter {\n  T n = 0;\n  void add(T x) { n += x; }\n  T slow(T x);\n};\ntemplate <class T> T Counter<T>::slow(T x) { for (T i = 0; i < x; i++) n ^= i * 7; return n; }\nextern template struct Counter<int>;\n"),
        ("main.cpp", "#include \"counter.h\"\n#include <cstdio>\n#include <string>\nint main() {\n  Counter<int> c;\n  std::string s;\n  for (int i = 0; i < 100; i++) { c.add(i); s.push_back(char('a' + i % 26)); }\n  std::printf(\"%d %d %zu\\n\", c.n, c.slow(50), s.size());\n}\n"),
        ("counter.cpp", "#include \"counter.h\"\ntemplate struct Counter<int>;\n"),
    ]);
    f.tool("clang++", &["-std=c++20", "-O2", "main.cpp", "counter.cpp", "-o", "reference"]);
    let expected = f.run("reference");
    f.cxx(&["-std=c++20", "-O2", "-flto", "main.cpp", "counter.cpp", "-o", "app"]).merged(2);
    assert_eq!(f.run("app"), expected);
    // The definition in a native object, and in an archive.
    f.cxx(&["-std=c++20", "-O2", "-flto", "-c", "main.cpp"]).ok();
    f.cxx(&["-std=c++20", "-O2", "-flto", "-c", "counter.cpp"]).ok();
    f.archive("libcounter.a", &["counter.o"]);
    f.cxx(&["-O2", "-flto", "main.o", "libcounter.a", "-o", "app"]).merged(2);
    assert_eq!(f.run("app"), expected);
    f.tool("clang++", &["-std=c++20", "-O2", "-c", "counter.cpp"]);
    f.cxx(&["-O2", "-flto", "main.o", "counter.o", "-o", "app"]).merged(1);
    assert_eq!(f.run("app"), expected);
}

#[test]
fn c_and_cxx_are_one_program() {
    let Some(f) = Fixture::new("mixed-languages") else { return };
    f.write(&[
        ("main.cpp", "#include <cstdio>\nextern \"C\" int plain_c(int);\nextern \"C\" int from_cxx(int x) { if (x < 0) throw x; return x * 2; }\nint main() {\n  try { std::printf(\"%d %d\\n\", plain_c(5), plain_c(-5)); } catch (int x) { std::printf(\"caught %d\\n\", x); }\n  return plain_c(1);\n}\n"),
        ("c.c", "int from_cxx(int);\nint plain_c(int x) { return from_cxx(x) + 1; }\n"),
    ]);
    f.cxx(&["-O2", "-flto", "-c", "main.cpp"]).ok();
    // Without unwind tables in C, an exception does not cross it.
    f.cc(&["-O2", "-flto", "-fexceptions", "-c", "c.c"]).ok();
    f.cxx(&["-flto", "main.o", "c.o", "-o", "app"]).merged(2);
    assert_eq!(f.run("app"), ("caught -5\n".into(), Some(3)));
    assert!(!has(&f.symbols("app"), "plain_c"));
}

/// The members of an archive that nothing needs are not in the program, and
/// what native objects name is.
#[test]
fn archives_stay_lazy_next_to_native_objects() {
    let Some(f) = Fixture::new("archives") else { return };
    f.write(&[
        ("main.c", "#include <stdio.h>\nint used(int);\nint native(int);\nint main(void) { printf(\"%d %d\\n\", used(1), native(2)); return 0; }\n"),
        // Compiled by Clang: it asks for symbols of the other objects.
        ("native.c", "int for_native(int);\nextern int table[2];\nint native(int x) { return for_native(x) + table[1]; }\nint clash(void) { return 1; }\n"),
        ("used.c", "int helper(int);\nint used(int x) { return helper(x) + 1; }\n"),
        ("helper.c", "int helper(int x) { return x * 10; }\nint for_native(int x) { return x + 100; }\nint table[2] = {1, 1000};\n"),
        // A symbol another object has, and a constructor that ends the program.
        ("clash.c", "int clash(void) { return 2; }\nint never(void) { return clash(); }\n"),
        ("abort.c", "#include <stdlib.h>\n__attribute__((constructor)) static void stop(void) { abort(); }\nint also_never(void) { return 1; }\n"),
    ]);
    for name in ["main", "used", "helper", "clash", "abort"] {
        f.cc(&["-O2", "-flto", "-c", &format!("{name}.c")]).ok();
    }
    f.tool("clang", &["-O2", "-c", "native.c"]);
    f.archive("libparts.a", &["abort.o", "clash.o", "helper.o", "used.o"]);
    let check = |said: Said, program: &str| {
        said.merged(3);
        assert_eq!(f.run(program), ("11 1102\n".into(), Some(0)), "{}", said.text);
        let symbols = f.symbols(program);
        for gone in ["used", "helper", "never", "also_never", "stop"] {
            assert!(!has(&symbols, gone), "{gone}: {symbols:?}");
        }
        for kept in ["for_native", "table", "native", "clash"] {
            assert!(has(&symbols, kept), "{kept}: {symbols:?}");
        }
    };
    check(f.cc(&["-O2", "-flto", "main.o", "native.o", "libparts.a", "-o", "app"]), "app");
    check(f.cc(&["-O2", "-flto", "main.o", "native.o", "-L.", "-lparts", "-o", "found"]), "found");
    // The native object first: what it needs comes after it.
    check(f.cc(&["-O2", "-flto", "native.o", "main.o", "libparts.a", "-o", "first"]), "first");
    // A native program of which only the library is Forge's.
    f.tool("clang", &["-O2", "-c", "main.c", "-o", "main-native.o"]);
    let said = f.cc(&["-O2", "-flto", "main-native.o", "native.o", "libparts.a", "-o", "library"]);
    assert_eq!((said.merged(2).out.status.code(), f.run("library").0), (Some(0), "11 1102\n".into()));
    // Files of one name, in two directories.
    fs::create_dir_all(f.src("one")).unwrap();
    fs::copy(f.src("used.o"), f.src("one/same.o")).unwrap();
    if !MACOS {
        // The files of a thin archive are next to it.
        let _ = fs::remove_file(f.src("libthin.a"));
        f.tool("ar", &["csrDT", "libthin.a", "one/same.o", "helper.o", "clash.o"]);
        let said = f.cc(&["-O2", "-flto", "main.o", "native.o", "libthin.a", "-o", "thin"]);
        assert_eq!((said.merged(3).out.status.code(), f.run("thin").0), (Some(0), "11 1102\n".into()));
    }
}

/// Not which of two members of one name the linker loaded: the other one can
/// define a symbol in another way, or have a constructor.
#[test]
fn members_of_one_name_are_for_the_linker() {
    let Some(f) = Fixture::new("same-name") else { return };
    f.write(&[
        ("a.c", "__attribute__((weak)) int hook(void) { return 10; }\nint bar(void);\nint main(void) { return hook() + bar(); }\n"),
        ("x/util.c", "int hook(void) { return 20; }\n"),
        ("y/util.c", "int bar(void) { return 0; }\n"),
        ("y/other.c", "int bar(void) { return 0; }\n"),
    ]);
    for name in ["a", "x/util", "y/util", "y/other"] {
        f.cc(&["-O2", "-flto", "-c", &format!("{name}.c"), "-o", &format!("{name}.o")]).ok();
    }
    f.tool("ar", &["qc", "libx.a", "x/util.o", "y/util.o"]);
    f.tool("ranlib", &["libx.a"]);
    f.tool("ar", &["qc", "libx2.a", "x/util.o", "y/other.o"]);
    f.tool("ranlib", &["libx2.a"]);
    for linker in linkers(&["bfd", "gold", "lld"]) {
        f.as_clang(&[&linker, "a.o", "libx.a"], ("", 10)).native("libx.a has several members util.o");
        f.as_clang(&[&linker, "a.o", "libx2.a"], ("", 10)).merged(2);
    }
}

/// The linker loads a native member for a function nothing calls, and the
/// constructor of that member runs.
#[test]
fn native_members_stay_when_their_only_call_goes() {
    let Some(f) = Fixture::new("registered") else { return };
    f.write(&[
        ("plugin.c", "extern int registered;\n__attribute__((constructor)) static void reg(void) { registered = 1; }\nvoid touch(void) {}\n"),
        ("main.c", "int registered = 0;\nvoid touch(void);\nvoid keep(void) { touch(); }\nint main(void) { return registered; }\n"),
        ("called.c", "int registered = 0;\nvoid touch(void);\nint main(void) { touch(); return registered; }\n"),
    ]);
    f.tool("clang", &["-O2", "-c", "plugin.c"]);
    f.archive("libp.a", &["plugin.o"]);
    for linker in linkers(&["bfd", "gold", "lld"]) {
        f.as_clang(&[&linker, "main.c", "libp.a"], ("", 1)).native("the linker does not load libp.a(plugin.o) any more");
        f.as_clang(&[&linker, "called.c", "libp.a"], ("", 1)).merged(1);
    }
}

/// The same for a shared library, when the command asks for those with a use.
#[test]
fn shared_libraries_stay_when_their_only_call_goes() {
    let Some(f) = Fixture::new("needed") else { return };
    f.write(&[
        ("side.c", "#include <stdio.h>\n__attribute__((constructor)) static void start(void) { puts(\"side\"); }\nint side(void) { return 0; }\n"),
        ("unused.c", "int side(void);\nint unused(void) { return side(); }\nint main(void) { return 3; }\n"),
        ("used.c", "int side(void);\nint main(void) { return side() + 3; }\n"),
    ]);
    let library = if MACOS { "libside.dylib" } else { "libside.so" };
    let path = f.src(library);
    f.tool("clang", &["-O2", "-fPIC", "-shared", "side.c", "-o", path.to_str().unwrap()]);
    let option = if MACOS { "-Wl,-dead_strip_dylibs" } else { "-Wl,--as-needed" };
    for linker in linkers(&["bfd", "gold", "lld"]) {
        f.as_clang(&[&linker, option, "unused.c", path.to_str().unwrap()], ("side\n", 3)).native("the program would not load ");
        f.as_clang(&[&linker, option, "used.c", path.to_str().unwrap()], ("side\n", 3)).merged(1);
    }
}

/// Two native members with a weak definition of one function, which the linker
/// loads in the order of what asks for them.
#[test]
fn weak_definitions_of_native_members_are_those_of_the_first_link() {
    let Some(f) = Fixture::new("weak-order") else { return };
    let member = |n: u32, name: &str| format!("__attribute__((weak)) int hook(void) {{ return {n}; }}\nint {name}(void) {{ return 0; }}\n");
    f.write(&[
        ("one.c", &member(1, "one")),
        ("two.c", &member(2, "two")),
        ("main.c", "int one(void), hook(void), helper(void);\nint first(void) { return one(); }\nint main(void) { return helper() + first() + hook(); }\n"),
        ("helper.c", "int two(void);\nint helper(void) { return two(); }\n"),
    ]);
    for name in ["one", "two"] {
        f.tool("clang", &["-O2", "-c", &format!("{name}.c")]);
    }
    for name in ["main", "helper"] {
        f.cc(&["-O2", "-flto", "-c", &format!("{name}.c")]).ok();
    }
    f.archive("libn.a", &["one.o", "two.o"]);
    for linker in linkers(&["bfd", "gold", "lld"]) {
        f.as_clang(&[&linker, "main.o", "helper.o", "libn.a"], ("", 1));
        // (GNU ld and gold only look in an archive for what is asked before.)
        if MACOS || linker.ends_with("lld") {
            f.as_clang(&[&linker, "libn.a", "main.o", "helper.o"], ("", 1));
            f.as_clang(&[&linker, "libn.a", "helper.o", "main.o"], ("", if MACOS { 1 } else { 2 }));
        }
    }
}

/// The object of the program goes where the first mention of an archive is, and
/// the member whose constructor it has was loaded later.
#[test]
fn constructors_run_in_the_order_of_the_first_link() {
    let Some(f) = Fixture::new("order") else { return };
    let logs = |n: u32, rest: &str| format!("extern int order[8], seen;\n__attribute__((constructor)) static void c(void) {{ order[seen++] = {n}; }}\n{rest}\n");
    f.write(&[
        ("main.c", "#include <stdio.h>\nint order[8] = {0}, seen = 0;\nvoid nat(void);\nint main(void) { nat(); printf(\"%d%d\\n\", order[0], order[1]); return 0; }\n"),
        ("f.c", &logs(1, "void f(void) {}")),
        ("nat.c", &logs(2, "void f(void);\nvoid nat(void) { f(); }")),
        ("plain.c", "int plain = 0;\nvoid set_plain(void) { plain++; }\n"),
    ]);
    for name in ["main", "nat"] {
        f.tool("clang", &["-O2", "-c", &format!("{name}.c")]);
    }
    for (source, object) in [("main.c", "ours.o"), ("f.c", "f.o"), ("plain.c", "plain.o")] {
        f.cc(&["-O2", "-flto", "-c", source, "-o", object]).ok();
    }
    f.archive("libf.a", &["f.o"]);
    f.archive("libnat.a", &["nat.o"]);
    let why = "libf.a(f.o) would run before those of ";
    for linker in linkers(&["bfd", "gold", "lld"]) {
        // (The linker of macOS takes the libraries in the order of their first
        // mention, whatever it loads from them.)
        let said = f.as_clang(&[&linker, "main.o", "libf.a", "libnat.a", "libf.a"], (if MACOS { "12\n" } else { "21\n" }, 0));
        if MACOS { said.merged(1) } else { said.native(why) };
        f.as_clang(&[&linker, "main.o", "-L.", "-lnat", "plain.o", "-lf"], ("21\n", 0)).native(why);
        // Where the object is before both, the member stays native instead.
        let said = f.as_clang(&[&linker, "ours.o", "-L.", "-lnat", "-lf"], ("21\n", 0));
        assert!(said.merged(1).text.contains("libf.a(f.o) stays a native object: its constructors run after those of"), "{}", said.text);
    }
}

/// `ld -r` joins an object of Forge's and one of the C compiler, and the module
/// in the result only speaks of the first one.
#[test]
fn joined_objects_keep_what_another_compiler_wrote() {
    let Some(f) = Fixture::new("joined") else { return };
    let asm = if cfg!(target_arch = "x86_64") { "movl $41, %0" } else { "mov %w0, #41" };
    f.write(&[
        ("a.c", "int state = 0;\nint part(void) { return state; }\n"),
        ("r.c", &format!("extern int state;\n__attribute__((constructor)) static void c(void) {{ int x; __asm__(\"{asm}\" : \"=r\"(x)); state = x; }}\n")),
        ("b.c", "extern int state;\n__attribute__((constructor)) static void c(void) { state += 1; }\nint more(void) { return 1; }\n"),
        ("main.c", "int part(void);\nint main(void) { return part(); }\n"),
    ]);
    for linker in linkers(&["bfd", "gold", "lld"]) {
        let said = f.cc(&[&linker, "-O2", "-flto", "-r", "-nostdlib", "a.c", "r.c", "-o", "part.o"]);
        assert!(said.native("the linker's option `-r`").text.contains("r.c: fallback ("), "{}", said.text);
        let said = f.as_clang(&[&linker, "main.c", "part.o"], ("", 41));
        said.merged(1);
        // (The linker of macOS takes the module out of the object.)
        let why = if MACOS { "it has no Forge IR" } else { "another compiler wrote a part of its object" };
        assert!(said.text.contains(&format!("part.o stays a native object: {why}")), "{}", said.text);
        // Without the name of the source, what it has still says it.
        if !MACOS {
            f.tool("objcopy", &["--strip-unneeded", "part.o"]);
            let said = f.as_clang(&[&linker, "main.c", "part.o"], ("", 41));
            assert!(said.merged(1).text.contains("part.o stays a native object: the section `.init_array` of its object"), "{}", said.text);
        }
        // Objects of Forge's alone are one with their modules.
        f.cc(&[&linker, "-O2", "-flto", "-r", "-nostdlib", "a.c", "b.c", "-o", "ours.o"]).native("the linker's option `-r`");
        f.as_clang(&[&linker, "main.c", "ours.o"], ("", 1)).merged(if MACOS { 1 } else { 2 });
    }
}

/// Options about the archives and the places of the objects: the new object is
/// in no archive, and has another place.
#[test]
fn shared_libraries_export_what_the_first_link_did() {
    let Some(f) = Fixture::new("exports") else { return };
    if MACOS {
        return;
    }
    f.write(&[
        ("impl.c", "int impl(int x) { return x + 1; }\n"),
        ("api.c", "int impl(int);\nint api(int x) { return impl(x); }\n"),
    ]);
    for name in ["impl", "api"] {
        f.cc(&["-O2", "-flto", "-fPIC", "-c", &format!("{name}.c")]).ok();
    }
    f.archive("libimpl.a", &["impl.o"]);
    let check = |args: &[&str], expected: &[&str]| {
        f.tool("clang", &[&["-shared"], args, &["-o", "reference.so"]].concat());
        assert_eq!(f.exports("reference.so"), expected, "by Clang: {args:?}");
        let said = f.cc(&[&["-O2", "-flto", "-shared"], args, &["-o", "app.so"]].concat());
        assert_eq!(f.exports("app.so"), expected, "{args:?}: {}", said.ok().text);
        said
    };
    for linker in linkers(&["bfd", "gold", "lld"]) {
        check(&[&linker, "api.o", "libimpl.a"], &["api", "impl"]).merged(2);
        for option in ["-Wl,--exclude-libs,ALL", "-Wl,--exclude-libs=libimpl.a"] {
            check(&[&linker, "api.o", "libimpl.a", option], &["api"]).native("the linker's option `--exclude-libs");
        }
    }
    // `_init` runs without a table or an option that names it.
    f.write(&[
        ("init.c", "int ran = 0;\n__attribute__((visibility(\"hidden\"))) void _init(void) { ran = 5; }\nint get(void) { return ran; }\n"),
        ("user.c", "int get(void);\nint main(void) { return get(); }\n"),
    ]);
    f.cc(&["-O2", "-flto", "-fPIC", "-c", "init.c"]).ok();
    for linker in linkers(&["bfd", "gold", "lld"]) {
        f.cc(&[&linker, "-flto", "-shared", "-nostartfiles", "init.o", "-o", "libinit.so"]).merged(1);
        f.tool("clang", &["user.c", "-L.", "-linit", &format!("-Wl,-rpath,{}", f.dir.join("src").display()), "-o", "user"]);
        assert_eq!(f.run("user").1, Some(5), "{linker}");
    }
    for linker in linkers(&["lld"]) {
        check(&[&linker, "-Wl,--start-lib", "impl.o", "-Wl,--end-lib", "api.o"], &["api", "impl"]).native("the linker's option `--start-lib`");
    }
}

/// What a program has without a call of it: constructors, destructors, data
/// the linker collects, weak and hidden symbols, variables of threads.
#[test]
fn roots_weak_symbols_and_variables_of_threads_are_kept() {
    let Some(f) = Fixture::new("roots") else { return };
    f.write(&[
        (
            "main.c",
            r#"#include <pthread.h>
#include <stdio.h>
int hook(void); int choice(void); int only_weak(void); extern int order[4]; extern int seen;
extern _Thread_local int mine; void bump(int); int sum_of_set(void);
extern int missing(void) __attribute__((weak));
static void *work(void *p) { bump(5); return (void *)(long)mine; }
int main(void) {
  pthread_t t; void *r; bump(1);
  pthread_create(&t, 0, work, 0); pthread_join(t, &r);
  printf("%d%d%d %d %d %d %d/%ld %d\n", order[0], order[1], order[2], hook(), choice(), only_weak(), mine, (long)r, sum_of_set());
  return 0;
}
"#,
        ),
        (
            "parts.c",
            r#"#include <stdio.h>
int order[4] = {0}, seen = 0; _Thread_local int mine = 10;
void bump(int n) { mine += n; }
__attribute__((constructor(101))) static void first(void) { order[seen++] = 1; }
__attribute__((constructor)) static void second(void) { order[seen++] = 2; }
__attribute__((destructor)) static void last(void) { puts("destroyed"); }
__attribute__((weak)) int hook(void) { return 1; }
__attribute__((weak)) int only_weak(void) { return 7; }
int call_hidden(void);
int choice(void) { return call_hidden() + hook(); }
"#,
        ),
        (
            "strong.c",
            r#"extern int order[4], seen;
__attribute__((constructor)) static void third(void) { order[seen++] = 3; }
int hook(void) { return 20; }
__attribute__((visibility("hidden"))) int call_hidden(void) { return 300; }
"#,
        ),
        (
            "set.c",
            if MACOS {
                "__attribute__((used, section(\"__DATA,__myset\"))) static const int a = 4;\n__attribute__((used, section(\"__DATA,__myset\"))) static const int b = 5;\nextern const int start[] __asm__(\"section$start$__DATA$__myset\"), stop[] __asm__(\"section$end$__DATA$__myset\");\nint sum_of_set(void) { int s = 0; for (const int *p = start; p < stop; p++) s += *p; return s; }\n"
            } else {
                "__attribute__((used, section(\"myset\"))) static const int a = 4;\n__attribute__((used, section(\"myset\"))) static const int b = 5;\nextern const int __start_myset[], __stop_myset[];\nint sum_of_set(void) { int s = 0; for (const int *p = __start_myset; p < __stop_myset; p++) s += *p; return s; }\n"
            },
        ),
    ]);
    let sources = ["main.c", "parts.c", "strong.c", "set.c"];
    f.tool("clang", &[&["-O2", "-pthread", "-o", "reference"][..], &sources].concat());
    let expected = f.run("reference");
    assert_eq!(expected.0, "123 20 320 7 11/15 9\ndestroyed\n");
    let said = f.cc(&[&["-O2", "-flto", "-pthread", "-o", "app"][..], &sources].concat());
    assert!(said.ok().text.contains(" as one, "), "{}", said.text);
    assert_eq!(f.run("app"), expected, "{}", said.text);
    // Each of them native in turn.
    let mut kept_in_order = 0;
    for native in sources {
        let objects: Vec<String> = sources.iter().map(|s| s.replace(".c", ".o")).collect();
        for (source, object) in sources.iter().zip(&objects) {
            let args = ["-O2", "-pthread", "-c", source, "-o", object];
            if *source == native { f.tool("clang", &args) } else { f.cc(&[&args[..], &["-flto"]].concat()).ok(); }
        }
        let objects: Vec<&str> = objects.iter().map(String::as_str).collect();
        let said = f.cc(&[&["-O2", "-flto", "-pthread", "-o", "app"], &objects[..]].concat());
        assert!(said.ok().text.contains(" as one, "), "{}", said.text);
        assert_eq!(f.run("app"), expected, "{native} by Clang: {}", said.text);
        kept_in_order += usize::from(said.text.contains("strong.o stays a native object: its constructors run after those of parts.o"));
    }
    assert_eq!(kept_in_order, 1, "with parts.c by Clang");
}

#[test]
fn shared_libraries_keep_what_they_export() {
    let Some(f) = Fixture::new("shared") else { return };
    f.write(&[
        ("api.c", "int inner(int);\nint api(int x) { return inner(x) + 1; }\nint other_api(void) { return 5; }\n"),
        ("inner.c", "int api_again(int);\n__attribute__((visibility(\"hidden\"))) int inner(int x) { return x * 4; }\nint exported(int x) { return inner(x); }\n"),
        ("user.c", "#include <stdio.h>\nint api(int), exported(int), other_api(void);\nint main(void) { printf(\"%d %d %d\\n\", api(2), exported(3), other_api()); return 0; }\n"),
        ("plugin.c", "#include <dlfcn.h>\n#include <stdio.h>\nint from_program(int x) { return x + 1; }\nint main(void) { int (*g)(int) = (int (*)(int))dlsym(RTLD_DEFAULT, \"from_program\"); printf(\"%d\\n\", g ? g(1) : -1); return 0; }\n"),
    ]);
    let (option, library) = if MACOS { ("-dynamiclib", "libapi.dylib") } else { ("-shared", "libapi.so") };
    f.cc(&["-O2", "-flto", "-fPIC", option, "api.c", "inner.c", "-o", library]).merged(2);
    let symbols = f.symbols(library);
    assert!(["api", "exported", "other_api"].iter().all(|n| has(&symbols, n)), "{symbols:?}");
    assert!(!f.code(library, "api").contains("inner"), "{}", f.code(library, "api"));
    let rpath = format!("-Wl,-rpath,{}", f.dir.join("src").display());
    f.cc(&["-O2", "-flto", "user.c", "-L.", "-lapi", &rpath, "-o", "user"]).merged(1);
    let out = f.command(f.src("user")).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout), "9 12 5\n", "{}", String::from_utf8_lossy(&out.stderr));
    // A program whose symbols are for what it loads.
    let export = if MACOS { "-Wl,-export_dynamic" } else { "-rdynamic" };
    f.cc(&["-O2", "-flto", "plugin.c", export, "-o", "plugin"]).merged(1);
    assert_eq!(f.run("plugin").0, "2\n");
}

/// What this step does not know how to do is linked as it is, or by the
/// compiler's own link-time optimization, and says why.
#[test]
fn other_links_are_those_of_the_objects() {
    let Some(f) = Fixture::new("fallbacks") else { return };
    f.write(&HOT);
    f.write(&[
        ("wrapped.c", "int __real_b_hot(int);\nint __wrap_b_hot(int x) { return __real_b_hot(x) + 1; }\n"),
        ("extra.c", "#include <stdio.h>\n__attribute__((constructor)) static void hello(void) { puts(\"extra\"); }\n"),
        ("broken.c", "int missing_function(void);\nint main(void) { return missing_function(); }\n"),
    ]);
    for name in ["a", "b", "wrapped", "extra", "broken"] {
        f.cc(&["-O2", "-flto", "-c", &format!("{name}.c")]).ok();
    }
    f.archive("libextra.a", &["extra.o"]);
    // A relocatable object, from sources and from objects.
    f.cc(&["-O2", "-flto", "-r", "a.o", "b.o", "-nostdlib", "-o", "both.o"]).native("the linker's option `-r`");
    f.cc(&["-O2", "-flto", "both.o", "-o", "from-both"]).ok();
    assert_eq!(f.run("from-both").0, "1499500\n");
    f.cc(&["-O2", "-flto", "-r", "a.c", "b.c", "-nostdlib", "-o", "both2.o"]).native("the linker's option `-r`");
    f.tool("clang", &["both2.o", "-o", "from-both"]);
    assert_eq!(f.run("from-both").0, "1499500\n");
    // Members nothing needs, which the command asks for.
    let load: &[&str] = if MACOS { &["-Wl,-force_load,libextra.a"] } else { &["-Wl,--whole-archive", "libextra.a", "-Wl,--no-whole-archive"] };
    let said = f.cc(&[&["-O2", "-flto", "a.o", "b.o"], load, &["-o", "loaded"]].concat());
    said.native(if MACOS { "`-force_load`" } else { "`--whole-archive`" });
    assert_eq!(f.run("loaded").0, "extra\n1499500\n");
    if MACOS {
        for option in ["-Wl,-all_load", "-ObjC"] {
            assert!(f.cc(&["-O2", "-flto", "a.o", "b.o", option, "-o", "app"]).ok().text.contains(option.trim_start_matches("-Wl,")));
            assert_eq!(f.run("app").0, "1499500\n");
        }
    } else {
        f.cc(&["-O2", "-flto", "a.o", "b.o", "wrapped.o", "-Wl,--wrap=b_hot", "-o", "wrap"]).native("`--wrap=b_hot`");
        assert_eq!(f.run("wrap").0, "1500500\n");
        // An option that gives a symbol the address of another.
        f.cc(&["-O2", "-flto", "a.o", "b.o", "-Wl,--defsym=alias=b_hot", "-o", "app"]).native("`--defsym=alias=b_hot`");
        f.write(&[("script.ld", "PROVIDE(alias = b_hot);\n"), ("libs.ld", "INPUT(b.o)\n")]);
        f.cc(&["-O2", "-flto", "a.o", "b.o", "script.ld", "-o", "app"]).native("script.ld is a linker script");
        assert_eq!(f.run("app").0, "1499500\n");
        // A script that names an input: the linker says which.
        f.cc(&["-O2", "-flto", "a.o", "libs.ld", "-o", "app"]).merged(1);
        assert_eq!(f.run("app").0, "1499500\n");
    }
    // LLVM bitcode is for LLVM.
    let lld: &[&str] = if MACOS { &[] } else { &["-fuse-ld=lld"] };
    if MACOS || Path::new("/usr/bin/ld.lld").exists() {
        f.tool("clang", &["-O2", "-flto", "-c", "b.c", "-o", "bitcode.o"]);
        let said = f.cc(&[&["-O2", "-flto", "a.o", "bitcode.o", "-o", "app"], lld].concat());
        assert!(said.ok().text.contains("bitcode.o is LLVM bitcode: the compiler's own"), "{}", said.text);
        assert_eq!(f.run("app").0, "1499500\n");
        // In an archive (whose index only LLVM's tools can write).
        if MACOS {
            f.archive("libbitcode.a", &["bitcode.o"]);
            let said = f.cc(&["-O2", "-flto", "a.o", "libbitcode.a", "-o", "app"]);
            assert!(said.ok().text.contains("libbitcode.a has LLVM bitcode: the compiler's own"), "{}", said.text);
            assert_eq!(f.run("app").0, "1499500\n");
        }
    }
    // The same where an option, or no object of Forge's, ends the attempt.
    if MACOS {
        f.tool("clang", &["-O2", "-c", "a.c", "-o", "na.o"]);
        for main in ["a.o", "na.o"] {
            let said = f.cc(&["-O2", "-flto", main, "-Wl,-force_load,libbitcode.a", "-o", "app"]);
            assert!(said.ok().text.contains("libbitcode.a has LLVM bitcode: the compiler's own"), "{main}: {}", said.text);
            assert_eq!(f.run("app").0, "1499500\n");
        }
    } else if Path::new("/usr/bin/ld.lld").exists() && Path::new("/usr/bin/llvm-ar").exists() {
        f.tool("clang", &["-O2", "-c", "a.c", "-o", "na.o"]);
        f.tool("llvm-ar", &["rcs", "libbitcode.a", "bitcode.o"]);
        for main in ["a.o", "na.o"] {
            for library in [&["-Wl,--whole-archive", "libbitcode.a", "-Wl,--no-whole-archive"][..], &["-Wl,--whole-archive,-L.,-lbitcode,--no-whole-archive"]] {
                let said = f.cc(&[&["-O2", "-flto", "-fuse-ld=lld", main], library, &["-o", "app"]].concat());
                assert!(said.ok().text.contains("libbitcode.a has LLVM bitcode: the compiler's own"), "{main} {library:?}: {}", said.text);
                assert_eq!(f.run("app").0, "1499500\n");
            }
        }
    }
    // Nothing of Forge's, and too little time.
    f.tool("clang", &["-O2", "-c", "a.c", "-o", "na.o"]);
    f.tool("clang", &["-O2", "-c", "b.c", "-o", "nb.o"]);
    f.cc(&["-O2", "-flto", "na.o", "nb.o", "-o", "app"]).native("no object has Forge's IR");
    assert_eq!(f.run("app").0, "1499500\n");
    f.forge("cc", &["-O2", "-flto", "a.o", "b.o", "-o", "app"], &[("FORGE_CC_TIMEOUT", "0")]).native("timeout: more than 0 s");
    assert_eq!(f.run("app").0, "1499500\n");
    // The errors of a link are those of the linker.
    let said = f.cc(&["-O2", "-flto", "broken.o", "-o", "broken"]);
    assert!(!said.out.status.success() && said.text.contains("missing_function"), "{}", said.text);
}

/// A response file can hold more than the arguments of a process: whatever
/// links the objects has it as a file.
#[test]
fn response_files_stay_files() {
    let Some(f) = Fixture::new("response") else { return };
    f.write(&HOT);
    for source in ["a.c", "b.c"] {
        f.cc(&["-O2", "-flto", "-c", source]).ok();
    }
    let long: String = (0..25_000).map(|n| format!("-DPADDING_{n}={}\n", "x".repeat(80))).collect();
    let quiet = "-Wno-unused-command-line-argument";
    f.write(&[("objects.rsp", &format!("{quiet} a.o b.o\n{long}")), ("lto.rsp", &format!("-flto {quiet} a.o b.o\n{long}"))]);
    // Inputs, which are not for the compilation of a source next to them.
    f.archive("libb.a", &["b.o"]);
    f.write(&[("inputs.rsp", &format!("{}libb.a\n", "./".repeat(450)).repeat(2_500))]);
    // The compiler, which notes its commands.
    let (log, compiler) = (f.dir.join("log"), f.dir.join("tools/noting"));
    fs::write(&compiler, format!("#!/bin/sh\necho \"$*\" | cut -c1-200 >> '{}'\nexec '{}' \"$@\"\n", log.display(), f.driver("cc").display())).unwrap();
    fs::set_permissions(&compiler, fs::metadata(f.dir.join("tools/rustc")).unwrap().permissions()).unwrap();
    let link = |args: &[&str]| {
        let _ = (fs::remove_file(&log), fs::remove_file(f.src("app")));
        let said = f.forge("cc", &[args, &["-o", "app"]].concat(), &[("CC", compiler.to_str().unwrap())]);
        said.ok();
        assert_eq!(f.run("app").0, "1499500\n", "{}", said.text);
        (said, fs::read_to_string(&log).unwrap().lines().last().unwrap().to_string())
    };
    link(&["-O2", "-flto", "@objects.rsp"]).0.merged(2);
    let unknown = if MACOS { "-Wl,-all_load" } else { "-Wl,--defsym=alias=b_hot" };
    let native = |args: &[&str]| {
        let (said, last) = link(args);
        said.native("the linker's option `-");
        last
    };
    assert_eq!(native(&["-flto", "@objects.rsp", unknown]), format!("@objects.rsp {unknown} -o app"));
    assert_eq!(native(&["@lto.rsp", unknown]), format!("@lto.rsp {unknown} -o app -fno-lto"));
    // With a source, whose object the file does not have.
    for options in [&["-O2"][..], &["-O2", "-flto"], &["-O2", "-flto", unknown]] {
        let (said, last) = link(&[options, &["a.c", "@inputs.rsp"]].concat());
        assert!(last.starts_with('@') && last.contains("link.rsp"), "{last}: {}", said.text);
    }
    f.tool("clang", &["-O2", "-flto", "-c", "b.c", "-o", "b.o"]);
    if MACOS {
        assert_eq!(link(&["-flto", "@objects.rsp"]).1, "-flto @objects.rsp -o app");
    }
}

/// A source Forge leaves to the C compiler has a native object, under `-flto`
/// as well.
#[test]
fn sources_of_the_c_compiler_have_native_objects() {
    let Some(f) = Fixture::new("native-sources") else { return };
    let asm = if cfg!(target_arch = "x86_64") { "movl $41, %0" } else { "mov %w0, #41" };
    f.write(&[
        ("main.c", "#include <stdio.h>\nint by_hand(void);\nint twice(int x) { return 2 * x; }\nint main(void) { printf(\"%d\\n\", by_hand()); return 0; }\n"),
        ("asm.c", &format!("int twice(int);\nint by_hand(void) {{ int x; __asm__(\"{asm}\" : \"=r\"(x)); return twice(x); }}\n")),
    ]);
    let said = f.cc(&["-O2", "-flto", "main.c", "asm.c", "-o", "app"]);
    assert!(said.ok().text.contains("asm.c: fallback (") && said.text.contains("1 object as one, "), "{}", said.text);
    assert_eq!(f.run("app").0, "82\n");
    assert!(has(&f.symbols("app"), "twice"));
    // At `-O0`, every one of them.
    let said = f.cc(&["-flto", "main.c", "asm.c", "-o", "app"]);
    said.native("no object has Forge's IR");
    assert_eq!(f.run("app").0, "82\n");
}

/// A structure of one member in C for macOS with `-mabi=aapcs`: it starts
/// elsewhere on the stack than for a file without the option, and a function in
/// a native object keeps its place, whichever file the program names first.
#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn a_structure_stays_where_a_native_function_reads_it() {
    let Some(f) = Fixture::new("places") else { return };
    let head = "typedef float v4 __attribute__((vector_size(16)));\n\
        typedef struct { float a; } F1; typedef struct __attribute__((packed)) { v4 a; } P1;\n\
        #define FULL double r0, double r1, double r2, double r3, double r4, double r5, double r6, double r7\n\
        float f1(FULL, float x, F1 s, float y); float p1(FULL, float x, P1 s, float y);\n";
    let with = |text: &str| format!("{head}{text}");
    f.write(&[
        ("names.c", &with("int calls(void);\nvoid *address(int n) { return n ? (void *)f1 : (void *)p1; }\nint main(int argc, char **argv) { return argc > 5 ? !address(argc) : calls(); }\n")),
        ("calls.c", &with("#include <stdio.h>\nint calls(void) {\n  F1 a = { 2 }; P1 b = { { 2, 2, 2, 2 } };\n  \
            printf(\"%g %g\\n\", f1(0, 0, 0, 0, 0, 0, 0, 0, 1, a, 3), p1(0, 0, 0, 0, 0, 0, 0, 0, 1, b, 3));\n  return 0;\n}\n")),
        ("native.c", &with("float f1(FULL, float x, F1 s, float y) { return x * 100 + s.a * 10 + y; }\nfloat p1(FULL, float x, P1 s, float y) { return x * 100 + s.a[1] * 10 + y; }\n")),
    ]);
    f.tool("clang", &["-O2", "-mabi=aapcs", "-c", "native.c"]);
    f.cc(&["-O2", "-flto", "-c", "names.c"]).ok();
    f.cc(&["-O2", "-flto", "-mabi=aapcs", "-c", "calls.c"]).ok();
    assert!(f.has_payload("names.o") && f.has_payload("calls.o") && !f.has_payload("native.o"));
    for objects in [["names.o", "calls.o"], ["calls.o", "names.o"]] {
        f.cc(&[&["-O2", "-flto"], &objects[..], &["native.o", "-o", "app"]].concat()).merged(2);
        assert_eq!(f.run("app"), ("123 123\n".to_string(), Some(0)), "{objects:?}");
    }
}

/// Debug information goes where that of a link without `-flto` does.
#[test]
fn debug_information_survives_the_link() {
    let Some(f) = Fixture::new("debug") else { return };
    f.write(&HOT);
    f.cc(&["-O2", "-g", "-flto", "-c", "a.c"]).ok();
    f.cc(&["-O2", "-g", "-flto", "-c", "b.c"]).ok();
    f.cc(&["-O2", "-g", "-flto", "a.o", "b.o", "-o", "app"]).merged(2);
    assert_eq!(f.run("app").0, "1499500\n");
    let program = if MACOS { "app.dSYM/Contents/Resources/DWARF/app" } else { "app" };
    let bytes = fs::read(f.src(program)).unwrap();
    use object::ObjectSection as _;
    let file = object::File::parse(&*bytes).unwrap();
    let info = file.sections().find(|s| s.name().is_ok_and(|n| n.ends_with("debug_info"))).unwrap();
    assert!(info.size() > 0);
    if !MACOS {
        let out = f.command("objdump").args(["--dwarf=decodedline", "app"]).output().unwrap();
        let lines = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(lines.contains("a.c") && lines.contains("b.c"), "{lines}");
    }
}

/// Make with the variables anyone sets, and a library in between.
#[test]
fn make_builds_a_program_with_flto() {
    let Some(f) = Fixture::new("make") else { return };
    f.write(&HOT);
    f.write(&[("Makefile", "app: a.o libb.a\n\t$(CC) $(CFLAGS) $(LDFLAGS) -o $@ a.o -L. -lb\nlibb.a: b.o\n\tar rcs $@ $^\n")]);
    let out = f.command("make").args([&format!("CC={FORGE} cc --forge-explain"), "CFLAGS=-O2 -flto -MMD", "-j4"]).output().unwrap();
    // (`CC` is also where the compiler of `forge cc` is: `cc` on `PATH`.)
    let text = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{text}");
    assert!(text.contains("2 objects as one, "), "{text}");
    assert_eq!(f.run("app").0, "1499500\n");
    assert!(!has(&f.symbols("app"), "b_hot"));
}

/// The dependency file of a link (CMake asks GNU ld and lld for one) has the
/// files of the command, not those of this step.
#[test]
fn dependency_files_of_links_name_the_command_s_files() {
    let Some(f) = Fixture::new("depfile") else { return };
    if MACOS {
        return;
    }
    f.write(&HOT);
    for source in ["a.c", "b.c"] {
        f.cc(&["-O2", "-flto", "-c", source]).ok();
    }
    f.archive("libb.a", &["b.o"]);
    for linker in ["bfd", "lld"] {
        if !Path::new(&format!("/usr/bin/ld.{linker}")).exists() {
            continue;
        }
        f.cc(&["-O2", "-flto", &format!("-fuse-ld={linker}"), "a.o", "libb.a", "-o", "app", "-Xlinker", "--dependency-file=link.d"]).merged(2);
        let text = fs::read_to_string(f.src("link.d")).unwrap();
        assert!(text.starts_with("app: \\\n") && text.contains("a.o") && text.contains("libb.a"), "{text}");
        assert!(!text.contains("/tmp/forge-"), "{text}");
        assert_eq!(f.run("app").0, "1499500\n");
    }
}

/// Every linker there is gives the same program.
#[test]
fn each_linker_says_what_it_loads() {
    let Some(f) = Fixture::new("linkers") else { return };
    if MACOS {
        return;
    }
    f.write(&HOT);
    for source in ["a.c", "b.c"] {
        f.cc(&["-O2", "-flto", "-c", source]).ok();
    }
    f.archive("libb.a", &["b.o"]);
    for linker in ["bfd", "gold", "lld", "mold"] {
        if !["/usr/bin/ld.", "/usr/bin/"].iter().any(|p| Path::new(&format!("{p}{linker}")).exists()) {
            continue;
        }
        let said = f.cc(&["-O2", "-flto", &format!("-fuse-ld={linker}"), "a.o", "libb.a", "-o", "app"]);
        if linker == "mold" { said.native("the linker does not say what it loads") } else { said.merged(2) };
        assert_eq!(f.run("app").0, "1499500\n", "{linker}");
        let said = f.cc(&["-O2", "-flto", "-static", &format!("-fuse-ld={linker}"), "a.o", "libb.a", "-o", "app"]);
        if linker != "mold" {
            said.merged(2);
        }
        assert_eq!(f.run("app").0, "1499500\n", "{linker} -static");
    }
}

fn partitions(said: &Said, hits: usize) {
    assert!(said.ok().text.contains(&format!("in 2 closed partitions ({hits} from the cache)")), "{}", said.text);
    assert!(!said.text.contains("fallback"), "{}", said.text);
}

#[test]
fn sealed_objects_follow_edits_native_roots_and_profile_contents() {
    use forge::ir::pgo::{FuncProfile, PgoProfile};
    let Some(f) = Fixture::new("closed") else { return };
    let main = "#include <stdio.h>\nint leaf(int), spare(int), edit(int);\nint main(void){printf(\"%d %d\\n\",leaf(3),edit(4));}\n";
    f.write(&[
        ("main.c", main),
        ("leaf.c", "int leaf(int x){return x*5;} int spare(int x){return x+11;}"),
        ("edit.c", "int edit(int x){return x+1;}"),
    ]);
    f.tool("clang", &["-O2", "-c", "main.c"]);
    let compile = |file, opt| { f.cc(&[opt, "-flto", "-c", file]).ok(); };
    compile("leaf.c", "-O2");
    compile("edit.c", "-O2");
    let args = ["-O2", "-flto", "main.o", "leaf.o", "edit.o", "-o", "app"];
    let link = |hits, restored, output: &str| {
        let said = f.cc(&args);
        partitions(&said, hits);
        assert!(said.text.contains(&format!("{restored} functions restored")), "{}", said.text);
        assert_eq!(f.run("app"), (output.into(), Some(0)));
    };
    link(0, 0, "15 5\n");
    link(2, 3, "15 5\n");
    f.write(&[("edit.c", "int edit(int x){return x+7;}")]);
    compile("edit.c", "-O2");
    link(1, 2, "15 11\n");
    assert!(!has(&f.symbols("app"), "spare"));

    // Only the native caller changed. One additional definition must survive.
    f.write(&[("main.c", &main.replace("leaf(3)", "leaf(3)+spare(1)"))]);
    f.tool("clang", &["-O2", "-c", "main.c"]);
    link(1, 1, "27 11\n");
    assert!(has(&f.symbols("app"), "spare"));
    link(2, 3, "27 11\n");

    compile("leaf.c", "-O3");
    f.cc(&args).merged(2); // Different module-wide optimization policies.
    compile("edit.c", "-O3");
    link(0, 0, "27 11\n");
    let profiled = |count, hits| {
        let p = PgoProfile::from_entries(vec![FuncProfile {
            name: "leaf".into(), cfg_hash: 1, num_blocks: 1, num_counters: 1, counters: vec![count],
        }]);
        fs::write(f.src("p.fprof"), p.write_bytes()).unwrap();
        partitions(&f.forge("cc", &args, &[("FORGE_PGO_USE", "p.fprof")]), hits);
        assert_eq!(f.run("app"), ("27 11\n".into(), Some(0)));
    };
    profiled(1, 0);
    profiled(1, 2);
    profiled(2, 0);
}

#[test]
fn connected_callers_keep_inlining_and_invalidate_with_the_callee() {
    let Some(f) = Fixture::new("connected") else { return };
    f.write(&[
        ("main.c", "#include <stdio.h>\nint caller(int), leaf(int); int main(void){printf(\"%d %d\\n\",caller(5),leaf(6));}"),
        ("caller.c", "int callee(int); int caller(int x){return callee(x)+1;}"),
        ("callee.c", "int callee(int x){return x*2;}"),
        ("leaf.c", "int leaf(int x){return x+3;}"),
    ]);
    f.tool("clang", &["-O2", "-c", "main.c"]);
    for file in ["caller.c", "callee.c", "leaf.c"] {
        f.cc(&["-O2", "-flto", "-c", file]).ok();
    }
    let args = ["-O2", "-flto", "main.o", "caller.o", "leaf.o", "callee.o", "-o", "app"];
    let check = |hits, expected: &str| {
        partitions(&f.cc(&args), hits);
        assert!(!f.code("app", "caller").contains("callee"));
        assert!(!has(&f.symbols("app"), "callee"));
        assert_eq!(f.run("app"), (expected.into(), Some(0)));
    };
    check(0, "11 9\n");
    f.write(&[("callee.c", "int callee(int x){return x*4;}")]);
    f.cc(&["-O2", "-flto", "-c", "callee.c"]).ok();
    check(1, "21 9\n");
    f.write(&[("leaf.c", "int leaf(int x){return x+8;}")]);
    f.cc(&["-O2", "-flto", "-c", "leaf.c"]).ok();
    check(1, "21 14\n");

    // A formerly independent unit now supplies an address. Even a previously
    // cached caller must see the new edge and the same function identity.
    f.write(&[
        ("caller.c", "int callee(int),leaf(int); int (*address(void))(int){return leaf;} int caller(int x){return callee(x);}"),
        ("main.c", "int caller(int),leaf(int); int (*address(void))(int); int main(void){return address()!=leaf || caller(5)!=20 || address()(6)!=14;}"),
    ]);
    f.cc(&["-O2", "-flto", "-c", "caller.c"]).ok();
    f.tool("clang", &["-O2", "-c", "main.c"]);
    f.cc(&args).merged(3);
    assert_eq!(f.run("app"), ("".into(), Some(0)));
}

#[test]
fn two_links_publish_the_same_closed_objects() {
    let Some(f) = Fixture::new("writers") else { return };
    f.write(&[
        ("main.c", "int a(void), b(void); int main(void){return a()+b();}"),
        ("a.c", "int a(void){return 12;}"),
        ("b.c", "int b(void){return 23;}"),
    ]);
    f.tool("clang", &["-c", "main.c"]);
    for file in ["a.c", "b.c"] {
        f.cc(&["-O2", "-flto", "-c", file]).ok();
    }
    let args = ["-O2", "-flto", "main.o", "a.o", "b.o", "-o"];
    // Both processes share the store, with independent staging and outputs.
    let writers = ["one", "two"].map(|name| {
        let child = f.command(FORGE).args(["cc", "--forge-explain"]).args(args).arg(name)
            .stderr(std::process::Stdio::piped()).spawn().unwrap();
        (name, child)
    });
    for (name, child) in writers {
        let out = child.wait_with_output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && log.contains("in 2 closed partitions"), "{log}");
        assert_eq!(f.run(name), ("".into(), Some(35)));
    }
    partitions(&f.cc(&[&args[..], &["three"]].concat()), 2);
    assert_eq!(f.run("three"), ("".into(), Some(35)));
}

#[test]
fn unsafe_sibling_edits_rejoin_the_whole_program() {
    let Some(f) = Fixture::new("rejoin") else { return };
    f.write(&[
        ("main.c", "int leaf(void), edit(void); int main(void){return leaf()+edit();}"),
        ("leaf.c", "int leaf(void){return 3;}"),
        ("edit.c", "int edit(void){return 7;}"),
    ]);
    f.tool("clang", &["-O2", "-c", "main.c"]);
    for file in ["leaf.c", "edit.c"] {
        f.cc(&["-O2", "-flto", "-c", file]).ok();
    }
    let args = ["-O2", "-flto", "main.o", "leaf.o", "edit.o", "-o", "app"];
    partitions(&f.cc(&args), 0);
    let section = if MACOS { "__DATA,__other" } else { ".other" };
    for (source, status) in [
        ("__attribute__((weak)) int edit(void){return 8;}", 11),
        ("static int x; __attribute__((constructor)) static void create(void){x=9;} int edit(void){return x;}", 12),
        (&format!("__attribute__((section(\"{section}\"))) int x=10; int edit(void){{return x;}}"), 13),
        ("int other(void){return 10;} int (*address(void))(void){return other;} int edit(void){return 11;}", 14),
    ] {
        f.write(&[("edit.c", source)]);
        f.cc(&["-O2", "-flto", "-c", "edit.c"]).ok();
        f.cc(&args).merged(2);
        assert_eq!(f.run("app"), ("".into(), Some(status)));
    }
}

#[test]
fn an_unreadable_profile_does_not_disable_native_lto() {
    let Some(f) = Fixture::new("unreadable-profile") else { return };
    // A symlink loop forces a read error other than NotFound even as root.
    std::os::unix::fs::symlink("p.fprof", f.src("p.fprof")).unwrap();
    check_unavailable_profile(&f);
}

#[test]
fn a_missing_profile_does_not_disable_native_lto() {
    let Some(f) = Fixture::new("absent-profile") else { return };
    check_unavailable_profile(&f);
}

fn check_unavailable_profile(f: &Fixture) {
    f.write(&HOT);
    f.cc(&["-O2", "-flto", "-c", "a.c", "b.c"]).ok();
    let link = || f.forge("cc", &["-O2", "-flto", "a.o", "b.o", "-o", "app"], &[("FORGE_PGO_USE", "p.fprof")]);
    link().merged(2);
    assert_eq!(f.run("app"), ("1499500\n".into(), Some(0)));
    let warm = link();
    assert!(warm.merged(2).text.contains("as one, from the cache"), "{}", warm.text);
    f.write(&[("new.fprof", "unavailable")]);
    fs::rename(f.src("new.fprof"), f.src("p.fprof")).unwrap();
    let changed = link();
    assert!(changed.merged(2).text.contains("as one, optimized by Forge"), "{}", changed.text);
}

#[cfg(target_os = "macos")]
#[test]
fn cached_links_keep_both_maps_and_the_optimized_image() {
    let Some(f) = Fixture::new("two-links") else { return };
    f.write(&HOT);
    f.cc(&["-O2", "-flto", "-c", "a.c", "b.c"]).ok();
    let args = ["-O2", "-flto", "a.o", "b.o", "-o", "app"];
    f.forge("cc", &args, &[("FORGE_CC_LINK_PLAN", "0")]).merged(2);
    let reference = fs::read(f.src("app")).unwrap();
    let cold = f.cc(&args);
    assert_eq!(cold.merged(2).text.matches("resolved link plan").count(), 2, "{}", cold.text);
    fs::remove_file(f.src("app")).unwrap();
    let warm = f.cc(&args);
    assert!(warm.merged(2).text.contains("cached reference link plan"), "{}", warm.text);
    assert!(warm.text.contains("cached final link plan") && !warm.text.contains("resolved link plan"), "{}", warm.text);
    assert!(fs::read(f.src("app")).unwrap() == reference);
    assert_eq!(f.run("app"), ("1499500\n".into(), Some(0)));
    assert!(!has(&f.symbols("app"), "b_hot"));
}
