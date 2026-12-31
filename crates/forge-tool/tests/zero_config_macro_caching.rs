//! Caching around impure proc-macros, without configuration. Needs the
//! plugin of this tree, named by `FORGE_BACKEND` (a release build: a debug
//! plugin verifies its IR and keeps no backend records); skipped without it.
//!
//! 1. A crate that runs an impure macro (one that writes files) is compiled
//!    by every build, and the macro runs every time. When it expands to the
//!    same code, the backend takes the optimized object from a
//!    self-contained local record instead of optimizing again; when it
//!    expands differently, or the record is damaged or gone, the crate is
//!    compiled from scratch and the program sees the new code.
//! 2. A crate that can see such a macro (a dependency on it, direct or
//!    through a library that re-exports it) but expands none of them is
//!    stored whole (the dylib guard), and taken from the store by the next
//!    build, whether or not rustc loads the macro's dylib: libraries,
//!    programs and test harnesses. Once it expands the macro, in whatever
//!    way, it is compiled again every time.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join("rustc");
    if sibling.is_file() { sibling } else { PathBuf::from("rustc") }
}

fn backend() -> Option<PathBuf> {
    std::env::var_os("FORGE_BACKEND").map(PathBuf::from).filter(|p| p.is_file())
}

const WRITER_MAC: &str = r#"extern crate proc_macro;
use proc_macro::TokenStream;
use std::path::PathBuf;

/// Adds a line to a file each time it runs (crates that use it may compile
/// at the same time), and expands to `TEST_MACRO_VALUE`.
#[proc_macro]
pub fn emit(_input: TokenStream) -> TokenStream {
    use std::io::Write;
    let counter = PathBuf::from(std::env::var("TEST_COUNTER_FILE").expect("TEST_COUNTER_FILE"));
    if let Some(dir) = counter.parent() {
        std::fs::create_dir_all(dir).expect("create the counter's directory");
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&counter).expect("open the counter");
    file.write_all(b"run\n").expect("count the run");
    let value: u64 = std::env::var("TEST_MACRO_VALUE").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    format!("pub const VALUE: u64 = {value};").parse().unwrap()
}
"#;

/// `#[inline(never)]` keeps each function in its own crate's code: rustc
/// compiles a small function where it is called, which leaves nothing for
/// the backend of the crate that defines it.
const QUIET: &str = "#[inline(never)]\npub fn quiet() -> u64 {\n    42\n}\n";

fn package(name: &str, deps: &str, extra: &str) -> String {
    format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{extra}\n[dependencies]\n{deps}")
}

struct Sandbox {
    dir: PathBuf,
    plugin: PathBuf,
}

impl Sandbox {
    fn new(name: &str, plugin: PathBuf) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("forge-zero-config-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ws = dir.join("ws");
        let files: &[(&str, String)] = &[
            ("Cargo.toml", "[workspace]\nmembers = [\"writer_mac\", \"app\", \"show\", \"quiet\", \"wrapper_lib\", \"quiet2\"]\nresolver = \"2\"\n".into()),
            ("writer_mac/Cargo.toml", package("writer_mac", "", "[lib]\nproc-macro = true\n")),
            ("writer_mac/src/lib.rs", WRITER_MAC.into()),
            ("app/Cargo.toml", package("app", "writer_mac = { path = \"../writer_mac\" }\n", "")),
            (
                "app/src/lib.rs",
                "writer_mac::emit!();\npub fn mix(xs: &[u64]) -> u64 {\n    xs.iter().fold(VALUE, |acc, x| acc.rotate_left(5) ^ x.wrapping_mul(0x9e37_79b9_7f4a_7c15))\n}\n".into(),
            ),
            ("show/Cargo.toml", package("show", "app = { path = \"../app\" }\n", "")),
            ("show/src/main.rs", "fn main() {\n    println!(\"{} {}\", app::VALUE, app::mix(&[1, 2, 3]));\n}\n".into()),
            ("quiet/Cargo.toml", package("quiet", "writer_mac = { path = \"../writer_mac\" }\n", "")),
            ("quiet/src/lib.rs", QUIET.into()),
            ("wrapper_lib/Cargo.toml", package("wrapper_lib", "writer_mac = { path = \"../writer_mac\" }\n", "")),
            ("wrapper_lib/src/lib.rs", "pub use writer_mac::emit;\n#[inline(never)]\npub fn runtime() -> u64 {\n    3\n}\n".into()),
            ("quiet2/Cargo.toml", package("quiet2", "wrapper_lib = { path = \"../wrapper_lib\" }\n", "")),
            ("quiet2/src/lib.rs", "#[inline(never)]\npub fn quiet2() -> u64 {\n    5\n}\n".into()),
        ];
        for (file, text) in files {
            let path = ws.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        Sandbox { dir, plugin }
    }

    fn ws(&self) -> PathBuf {
        self.dir.join("ws")
    }

    fn runs(&self) -> u64 {
        fs::read_to_string(self.dir.join("counter.txt")).map_or(0, |s| s.lines().count() as u64)
    }

    /// `forge <args...>` into the fresh target directory `target`, with the
    /// macro expanding to `value`: its stderr, after checking that it
    /// succeeded. `FORGE_VERBOSE` lists every unit (`forge:   hit app`).
    fn run_with_env(&self, target: &str, value: u64, args: &[&str], env: &[(&str, &str)]) -> String {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
            if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
                cmd.env_remove(name);
            }
        }
        cmd.env_remove("CI");
        cmd.args(args).current_dir(self.ws());
        cmd.env("FORGE_BACKEND", &self.plugin)
            .env("FORGE_CARGO", env!("CARGO"))
            .env("FORGE_RUSTC", toolchain_rustc())
            .env("FORGE_HOME", self.dir.join("home"))
            .env("FORGE_STORE", self.dir.join("store"))
            .env("CARGO_TARGET_DIR", self.dir.join(target))
            .env("FORGE_SCHEDULER", "0")
            .env("FORGE_NATIVE_CACHE", "0")
            .env("FORGE_VERBOSE", "1")
            .env("CARGO_NET_OFFLINE", "true")
            .env("CARGO_INCREMENTAL", "0")
            .env("TEST_COUNTER_FILE", self.dir.join("counter.txt"))
            .env("TEST_MACRO_VALUE", value.to_string());
        for &(k, v) in env {
            cmd.env(k, v);
        }
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        stderr
    }

    /// `forge build --release` into the fresh target directory `target`.
    fn build(&self, target: &str, value: u64, extra: &[&str]) -> String {
        let mut args = vec!["build", "--release", "--offline"];
        args.extend_from_slice(extra);
        self.run_with_env(target, value, &args, &[])
    }

    /// `forge check` into the fresh target directory `target`.
    fn check(&self, target: &str, value: u64, extra: &[&str], env: &[(&str, &str)]) -> String {
        let mut args = vec!["check", "--offline"];
        args.extend_from_slice(extra);
        self.run_with_env(target, value, &args, env)
    }

    /// `forge clippy` into the fresh target directory `target`.
    fn clippy(&self, target: &str, value: u64, extra: &[&str], env: &[(&str, &str)]) -> String {
        let mut args = vec!["clippy", "--offline"];
        args.extend_from_slice(extra);
        self.run_with_env(target, value, &args, env)
    }

    /// What the program built into `target` prints.
    fn show(&self, target: &str) -> String {
        let out = Command::new(self.dir.join(target).join("release/show")).output().unwrap();
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    }

    /// The backend's self-contained local records.
    fn local_records(&self) -> Vec<PathBuf> {
        let dir = self.dir.join("store/v2/lto/libraries");
        let mut records: Vec<PathBuf> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "local"))
            .collect();
        records.sort();
        records
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// `FORGE_VERBOSE` lines of `krate` of kind `kind` (`hit`, `miss`,
/// `backend-reuse`).
fn unit_lines<'a>(stderr: &'a str, kind: &str, krate: &str) -> Vec<&'a str> {
    let prefix = format!("forge:   {kind} {krate} ");
    stderr.lines().filter(|l| l.starts_with(&prefix)).collect()
}

/// Why a crate that expands an impure macro is not stored.
const EXPANDED: &str = "loads impure proc-macro (rustc expanded one of its macros)";

fn reused(stderr: &str, krate: &str) -> bool {
    !unit_lines(stderr, "backend-reuse", krate).is_empty()
}

/// What `mix(&[1, 2, 3])` returns with `VALUE = value`.
fn expected(value: u64) -> String {
    let mix = [1u64, 2, 3].iter().fold(value, |acc, x| acc.rotate_left(5) ^ x.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    format!("{value} {mix}")
}

#[test]
fn impure_macro_crate_reuses_backend_code_from_a_local_record() {
    let Some(plugin) = backend() else {
        eprintln!("skipped: FORGE_BACKEND is not set");
        return;
    };
    let s = Sandbox::new("backend-reuse", plugin);

    // Cold: the macro runs, `app` is not stored, and the backend keeps a
    // local record of its optimized code.
    let cold = s.build("t1", 7, &[]);
    assert_eq!(s.runs(), 1);
    assert_eq!(s.show("t1"), expected(7));
    assert!(!unit_lines(&cold, "miss", "app").is_empty() && !reused(&cold, "app"), "{cold}");
    assert!(unit_lines(&cold, "miss", "app")[0].contains("loads impure proc-macro"), "{cold}");
    assert!(!s.local_records().is_empty(), "no local record: {cold}");

    // A new target directory, and no stored unit for `app`: the macro runs
    // again, and the optimizer does not.
    let warm = s.build("t2", 7, &[]);
    assert_eq!(s.runs(), 2, "the impure macro did not run again: {warm}");
    assert!(unit_lines(&warm, "hit", "app").is_empty(), "{warm}");
    assert!(reused(&warm, "app"), "no backend reuse: {warm}");
    assert!(warm.contains("compiled unit") && warm.contains("reused optimized code"), "{warm}");
    assert_eq!(s.show("t2"), expected(7));

    // The macro expands to other code: other IR, compiled from scratch.
    let changed = s.build("t3", 9, &[]);
    assert_eq!(s.runs(), 3);
    assert!(!reused(&changed, "app"), "reused the old expansion: {changed}");
    assert_eq!(s.show("t3"), expected(9));
    let again = s.build("t4", 9, &[]);
    assert_eq!(s.runs(), 4);
    assert!(reused(&again, "app"), "{again}");
    assert_eq!(s.show("t4"), expected(9));

    // Damaged, cut short or gone: compiled again, with the right code, and
    // the record written anew.
    type Damage = fn(&Path);
    let damages: [(&str, Damage); 3] = [
        ("flipped", |p| {
            let mut bytes = fs::read(p).unwrap();
            let at = bytes.len() / 2;
            bytes[at] ^= 0xff;
            fs::write(p, bytes).unwrap();
        }),
        ("truncated", |p| {
            let bytes = fs::read(p).unwrap();
            fs::write(p, &bytes[..bytes.len() / 2]).unwrap();
        }),
        ("removed", |p| fs::remove_file(p).unwrap()),
    ];
    for (i, (what, damage)) in damages.iter().enumerate() {
        for record in s.local_records() {
            damage(&record);
        }
        let target = format!("damaged{i}");
        let runs = s.runs();
        let rebuilt = s.build(&target, 9, &[]);
        assert_eq!(s.runs(), runs + 1);
        assert!(!reused(&rebuilt, "app"), "{what} record reused: {rebuilt}");
        assert!(!rebuilt.contains("panicked"), "{rebuilt}");
        assert_eq!(s.show(&target), expected(9), "{what}");
        let healed = s.build(&format!("healed{i}"), 9, &[]);
        assert!(reused(&healed, "app"), "{what} record not written again: {healed}");
    }
}

#[test]
fn crate_that_expands_no_impure_macro_is_stored_whole_under_the_guard() {
    let Some(plugin) = backend() else {
        eprintln!("skipped: FORGE_BACKEND is not set");
        return;
    };
    let s = Sandbox::new("guard", plugin);

    // `quiet` has an unused dependency on the impure macro, `quiet2` one on
    // a library that re-exports it: rustc loads no dylib for either.
    // `wrapper_lib` loads it to re-export it, and `show` links `app`. None
    // of them runs the macro, and all are stored. `app` runs it.
    let first = s.build("t1", 7, &[]);
    for krate in ["quiet", "quiet2", "wrapper_lib", "show"] {
        let miss = unit_lines(&first, "miss", krate);
        assert!(miss.len() == 1 && miss[0].ends_with(" stored"), "{krate} not stored: {first}");
    }
    let miss = unit_lines(&first, "miss", "app");
    assert!(miss.len() == 1 && miss[0].ends_with(EXPANDED), "{first}");
    assert_eq!(s.runs(), 1);

    // A new target directory: they come from the store, rustc never runs
    // for them. `app` still runs its macro.
    let second = s.build("t2", 7, &[]);
    for krate in ["quiet", "quiet2", "wrapper_lib", "show"] {
        assert_eq!(unit_lines(&second, "hit", krate).len(), 1, "{krate} not taken from the store: {second}");
        assert!(unit_lines(&second, "miss", krate).is_empty(), "{second}");
    }
    assert!(unit_lines(&second, "hit", "app").is_empty(), "{second}");
    assert_eq!(s.runs(), 2);

    // `app` expands to other code: what is built on it is another unit,
    // however often its own source was seen before.
    let changed = s.build("changed", 9, &[]);
    assert!(unit_lines(&changed, "hit", "show").is_empty(), "{changed}");
    assert_eq!(s.show("changed"), expected(9));
    assert_eq!(s.runs(), 3);

    // Now `quiet` uses the macro, and is not stored; the backend still
    // reuses its code next time. `quiet2` uses a function of the library
    // that re-exports the macro: rustc loads the dylib and expands nothing.
    fs::write(s.ws().join("quiet/src/lib.rs"), "writer_mac::emit!();\n#[inline(never)]\npub fn quiet() -> u64 {\n    VALUE + 1\n}\n").unwrap();
    fs::write(s.ws().join("quiet2/src/lib.rs"), "#[inline(never)]\npub fn quiet2() -> u64 {\n    wrapper_lib::runtime() + 2\n}\n").unwrap();
    let using = s.build("t3", 7, &[]);
    let miss = unit_lines(&using, "miss", "quiet");
    assert!(miss.len() == 1 && miss[0].ends_with(EXPANDED), "{using}");
    assert!(!reused(&using, "quiet"), "reused the code of its old source: {using}");
    let miss = unit_lines(&using, "miss", "quiet2");
    assert!(miss.len() == 1 && miss[0].ends_with(" stored"), "{using}");
    assert_eq!(s.runs(), 5, "app and quiet both run the macro: {using}");
    let next = s.build("t4", 7, &[]);
    assert!(unit_lines(&next, "hit", "quiet").is_empty(), "taken from the store: {next}");
    assert!(reused(&next, "quiet"), "no backend reuse: {next}");
    assert_eq!(unit_lines(&next, "hit", "quiet2").len(), 1, "{next}");
    assert_eq!(s.runs(), 7);

    // Back to not using it: taken from the store again (the earlier entry).
    fs::write(s.ws().join("quiet/src/lib.rs"), QUIET).unwrap();
    let back = s.build("t5", 7, &[]);
    assert_eq!(unit_lines(&back, "hit", "quiet").len(), 1, "{back}");

    // LLVM gives no such proof: the unit is not stored.
    let llvm = s.build("t6", 7, &["--llvm"]);
    let miss = unit_lines(&llvm, "miss", "quiet");
    assert!(miss.len() == 1 && miss[0].ends_with("loads impure proc-macro"), "{llvm}");
}

/// More macros of `writer_mac`, each counted as `emit` is.
const MORE_MACROS: &str = r#"
#[proc_macro]
pub fn number(input: TokenStream) -> TokenStream {
    emit(input);
    "7".parse().unwrap()
}
#[proc_macro_derive(Count)]
pub fn count(input: TokenStream) -> TokenStream {
    emit(input);
    TokenStream::new()
}
#[proc_macro_attribute]
pub fn counted(_: TokenStream, item: TokenStream) -> TokenStream {
    emit(TokenStream::new());
    item
}
#[proc_macro_attribute]
pub fn erased(_: TokenStream, item: TokenStream) -> TokenStream {
    emit(item);
    TokenStream::new()
}
"#;

/// Every way to expand an impure macro keeps a unit out of the store, and a
/// unit next to them that only expands a pure one is stored, as a library, a
/// program and a test harness.
#[test]
fn only_an_expansion_of_an_impure_macro_keeps_a_unit_out_of_the_store() {
    let Some(plugin) = backend() else {
        eprintln!("skipped: FORGE_BACKEND is not set");
        return;
    };
    let s = Sandbox::new("expansions", plugin);
    let write = |file: &str, text: &str| {
        let path = s.ws().join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    };
    write("Cargo.toml", "[workspace]\nmembers = [\"writer_mac\", \"pure_mac\", \"wrapper_lib\", \"user\"]\nresolver = \"2\"\n");
    write("writer_mac/src/lib.rs", &format!("{WRITER_MAC}{MORE_MACROS}"));
    write("pure_mac/Cargo.toml", &package("pure_mac", "", "[lib]\nproc-macro = true\n"));
    let pure = r#"extern crate proc_macro;
use proc_macro::TokenStream;
#[proc_macro]
pub fn one(_: TokenStream) -> TokenStream {
    "1".parse().unwrap()
}
#[proc_macro]
pub fn call(input: TokenStream) -> TokenStream {
    format!("{input}!();").parse().unwrap()
}
"#;
    write("pure_mac/src/lib.rs", pure);
    write(
        "wrapper_lib/src/lib.rs",
        "pub use writer_mac::*;\n#[macro_export]\nmacro_rules! wrapped {\n    () => { $crate::emit!(); };\n}\npub fn runtime() -> u64 {\n    3\n}\n",
    );
    write("user/Cargo.toml", &package("user", "wrapper_lib = { path = \"../wrapper_lib\" }\npure_mac = { path = \"../pure_mac\" }\n", ""));
    write("user/src/lib.rs", "pub fn four() -> u64 {\n    wrapper_lib::runtime() + pure_mac::one!()\n}\n#[test]\nfn adds() {\n    assert_eq!(four(), 4);\n}\n");
    write("user/src/main.rs", "fn main() {\n    println!(\"{}\", user::four());\n}\n");
    write("user/tests/calls.rs", "#[test]\nfn calls() {\n    assert_eq!(user::four() + wrapper_lib::runtime(), 7);\n}\n");
    let expanding = [
        ("reexport", "wrapper_lib::emit!();"),
        ("rules", "wrapper_lib::wrapped!();"),
        ("derive", "#[derive(wrapper_lib::Count)]\npub struct S;"),
        ("attribute", "#[wrapper_lib::counted]\npub fn f() {}"),
        ("erased", "#[wrapper_lib::erased]\npub fn f() {}"),
        ("eager", "pub const TEXT: &str = concat!(wrapper_lib::number!());"),
        ("nested", "pure_mac::call!(wrapper_lib::emit);"),
    ];
    for (name, source) in expanding {
        write(&format!("user/tests/{name}.rs"), &format!("{source}\n#[test]\nfn runs() {{}}\n"));
    }
    let args = ["--workspace", "--lib", "--bins", "--tests"];

    // `user`: the library, the program and the test harness of each.
    let first = s.build("t1", 7, &args);
    for (krate, units) in [("user", 4), ("calls", 1)] {
        let miss = unit_lines(&first, "miss", krate);
        assert!(miss.len() == units && miss.iter().all(|l| l.ends_with(" stored")), "{krate}: {first}");
    }
    assert_eq!(s.runs(), expanding.len() as u64);
    let second = s.build("t2", 7, &args);
    for (krate, units) in [("user", 4), ("calls", 1)] {
        assert_eq!(unit_lines(&second, "hit", krate).len(), units, "{krate}: {second}");
    }
    for (krate, _) in expanding {
        for build in [&first, &second] {
            let miss = unit_lines(build, "miss", krate);
            assert!(miss.len() == 1 && miss[0].ends_with(EXPANDED), "{krate}: {build}");
        }
    }
    assert_eq!(s.runs(), 2 * expanding.len() as u64);

    // The pure macro starts to write files: what expands it is not stored.
    write("pure_mac/src/lib.rs", &pure.replace("    \"1\"", "    let _ = std::fs::create_dir_all(std::env::temp_dir());\n    \"1\""));
    for target in ["t3", "t4"] {
        let impure = s.build(target, 7, &args);
        let miss = unit_lines(&impure, "miss", "user");
        assert_eq!(miss.iter().filter(|l| l.ends_with(EXPANDED)).count(), 2, "the library and its test harness: {impure}");
    }
}

fn has_clippy_driver() -> bool {
    let rustc = toolchain_rustc();
    rustc.parent().is_some_and(|dir| dir.join("clippy-driver").is_file())
}

/// `cargo check` and `cargo clippy` load the Forge plugin as a transparent
/// LLVM dylib guard (`__FORGE_LLVM_GUARD=1`) for impure-exposed metadata-only
/// units: crates that expand no impure macro are stored whole and hit on a
/// fresh target directory (including under parallel `-Zthreads`), while crates
/// that actually expand an impure macro stay uncached and `--llvm` opts out.
#[test]
fn check_and_clippy_store_crates_that_expand_no_impure_macro_under_the_guard() {
    let Some(plugin) = backend() else {
        eprintln!("skipped: FORGE_BACKEND is not set");
        return;
    };
    let s = Sandbox::new("check-clippy-guard", plugin);
    // Add a real warn-by-default clippy lint in `quiet2` so we verify clippy
    // diagnostics are both produced under the guard plugin and replayed on a
    // cached hit.
    fs::write(
        s.ws().join("quiet2/src/lib.rs"),
        "#[inline(never)]\npub fn quiet2() -> u64 {\n    let x = wrapper_lib::runtime() + 2;\n    x\n}\n",
    )
    .unwrap();
    let targets = ["--workspace", "--lib", "--bins", "--tests"];

    // 1. `forge check`: cold miss stores every non-expanding crate (lib, bin,
    //    and test harnesses); `app` runs the impure macro and is not stored.
    let first = s.check("c1", 7, &targets, &[]);
    for (krate, units) in [("quiet", 2), ("quiet2", 2), ("wrapper_lib", 2), ("show", 2)] {
        let miss = unit_lines(&first, "miss", krate);
        assert!(miss.len() == units && miss.iter().all(|l| l.ends_with(" stored")), "check cold {krate}: {first}");
    }
    let app_miss = unit_lines(&first, "miss", "app");
    assert!(app_miss.len() == 2 && app_miss.iter().all(|l| l.ends_with(EXPANDED)), "check cold app: {first}");
    assert_eq!(s.runs(), 2, "lib + test harness of app: {first}");

    // Fresh target directory: all non-expanding check units hit the store.
    let second = s.check("c2", 7, &targets, &[]);
    for (krate, units) in [("quiet", 2), ("quiet2", 2), ("wrapper_lib", 2), ("show", 2)] {
        assert_eq!(unit_lines(&second, "hit", krate).len(), units, "check warm {krate}: {second}");
        assert!(unit_lines(&second, "miss", krate).is_empty(), "{second}");
    }
    assert!(unit_lines(&second, "hit", "app").is_empty(), "{second}");
    assert_eq!(s.runs(), 4);

    // Parallel frontend (`-Zthreads=4`): metadata encoding runs before the
    // guard scans hygiene tables, so parallel metadata encoding never panics.
    let par_cold = s.check("c3", 7, &["--workspace", "--lib", "--bins"], &[("FORGE_THREADS", "4")]);
    for krate in ["quiet", "quiet2", "wrapper_lib", "show"] {
        let miss = unit_lines(&par_cold, "miss", krate);
        assert!(miss.len() == 1 && miss[0].ends_with(" stored"), "parallel check {krate}: {par_cold}");
    }
    let par_warm = s.check("c4", 7, &["--workspace", "--lib", "--bins"], &[("FORGE_THREADS", "4")]);
    for krate in ["quiet", "quiet2", "wrapper_lib", "show"] {
        assert_eq!(unit_lines(&par_warm, "hit", krate).len(), 1, "parallel check warm {krate}: {par_warm}");
    }

    // Flipping `quiet` to expand the impure macro keeps it out of the store;
    // reverting hits the previously stored entry.
    fs::write(s.ws().join("quiet/src/lib.rs"), "writer_mac::emit!();\npub fn quiet() -> u64 { VALUE + 1 }\n").unwrap();
    let expanded = s.check("c5", 7, &targets, &[]);
    let miss = unit_lines(&expanded, "miss", "quiet");
    assert!(miss.len() == 2 && miss.iter().all(|l| l.ends_with(EXPANDED)), "{expanded}");
    fs::write(s.ws().join("quiet/src/lib.rs"), QUIET).unwrap();
    let reverted = s.check("c6", 7, &targets, &[]);
    assert_eq!(unit_lines(&reverted, "hit", "quiet").len(), 2, "{reverted}");

    // Explicit `-Zcodegen-backend=llvm` (for instance from
    // `[profile.dev.package."*"]`) is still covered by the transparent LLVM
    // guard: the wrapper appends `-Zcodegen-backend=<forge>` last, and the
    // guard delegates directly to LLVM.
    let explicit_llvm_cold = s.check("c6b", 7, &["-p", "quiet"], &[("RUSTFLAGS", "-Zcodegen-backend=llvm")]);
    let miss = unit_lines(&explicit_llvm_cold, "miss", "quiet");
    assert!(miss.len() == 1 && miss[0].ends_with(" stored"), "explicit llvm cold: {explicit_llvm_cold}");
    let explicit_llvm_warm = s.check("c6c", 7, &["-p", "quiet"], &[("RUSTFLAGS", "-Zcodegen-backend=llvm")]);
    assert_eq!(unit_lines(&explicit_llvm_warm, "hit", "quiet").len(), 1, "explicit llvm warm: {explicit_llvm_warm}");

    // `--llvm` opts out of the plugin guard, preserving LLVM-only behavior.
    let check_llvm = s.check("c7", 7, &["--llvm", "-p", "quiet"], &[]);
    let miss = unit_lines(&check_llvm, "miss", "quiet");
    assert!(miss.len() == 1 && miss[0].ends_with("loads impure proc-macro"), "{check_llvm}");

    // 2. `forge clippy`: same guard coverage for clippy-driver across lib, bin,
    //    and test targets, with clippy warnings preserved on cache hit.
    if !has_clippy_driver() {
        eprintln!("skipped clippy assertions: clippy-driver not installed in toolchain");
        return;
    }
    let clippy_cold = s.clippy("k1", 7, &targets, &[]);
    for (krate, units) in [("quiet", 2), ("quiet2", 2), ("wrapper_lib", 2), ("show", 2)] {
        let miss = unit_lines(&clippy_cold, "miss", krate);
        assert!(miss.len() == units && miss.iter().all(|l| l.ends_with(" stored")), "clippy cold {krate}: {clippy_cold}");
    }
    let app_miss = unit_lines(&clippy_cold, "miss", "app");
    assert!(app_miss.len() == 2 && app_miss.iter().all(|l| l.ends_with(EXPANDED)), "clippy cold app: {clippy_cold}");
    assert!(clippy_cold.contains("clippy::let_and_return"), "cold clippy did not emit let_and_return warning: {clippy_cold}");

    let clippy_warm = s.clippy("k2", 7, &targets, &[]);
    for (krate, units) in [("quiet", 2), ("quiet2", 2), ("wrapper_lib", 2), ("show", 2)] {
        assert_eq!(unit_lines(&clippy_warm, "hit", krate).len(), units, "clippy warm {krate}: {clippy_warm}");
        assert!(unit_lines(&clippy_warm, "miss", krate).is_empty(), "{clippy_warm}");
    }
    assert!(unit_lines(&clippy_warm, "hit", "app").is_empty(), "{clippy_warm}");
    assert!(clippy_warm.contains("clippy::let_and_return"), "warm clippy did not replay let_and_return warning: {clippy_warm}");

    // Changing `app`'s macro expansion invalidates `show` in clippy too.
    let clippy_changed = s.clippy("k3", 9, &["-p", "show"], &[]);
    assert!(unit_lines(&clippy_changed, "hit", "show").is_empty(), "{clippy_changed}");

    // `--llvm` opts out for clippy as well.
    let clippy_llvm = s.clippy("k4", 7, &["--llvm", "-p", "quiet"], &[]);
    let miss = unit_lines(&clippy_llvm, "miss", "quiet");
    assert!(miss.len() == 1 && miss[0].ends_with("loads impure proc-macro"), "{clippy_llvm}");
}
