//! A library whose codegen units are compiled as one module still has one
//! object for each: linkers load archive members whole (#1911).

use crate::source_tests::{plugin, rustc, scratch};
use object::{Object, ObjectSymbol};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// rustc with the backend, working in `dir`. The environment's whole-program
/// settings must not choose the mode of the test.
fn forge(plugin: &Path, dir: &Path) -> Command {
    let mut cmd = rustc();
    // rustc loads the plugin directly. Wrapper flags such as
    // FORGE_NO_LLVM_FALLBACK are unknown to the backend and disable
    // the library cache. Pass only the settings each test requests.
    for key in std::env::vars_os().map(|(key, _)| key) {
        if key.to_str().is_none_or(|k| k.starts_with("FORGE_") || k.starts_with("__FORGE_")) {
            cmd.env_remove(key);
        }
    }
    cmd.current_dir(dir)
        .arg(format!("-Zcodegen-backend={}", plugin.canonicalize().unwrap().display()))
        .arg("--edition=2024");
    cmd
}

fn run(cmd: &mut Command, what: &str) -> Output {
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{what}:\n{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    out
}

/// The global functions and statics that each object of a crate in an
/// archive defines, but for weak ones. Not the metadata, nor the marker of the
/// crate's module.
fn members(archive: &Path, krate: &str) -> Vec<BTreeSet<String>> {
    let data = std::fs::read(archive).unwrap();
    let archive = object::read::archive::ArchiveFile::parse(&*data).unwrap();
    let mut out = Vec::new();
    for member in archive.members() {
        let member = member.unwrap();
        let name = String::from_utf8_lossy(member.name()).into_owned();
        if !name.split('.').any(|part| part == krate) || !name.ends_with(".o") || name.contains("forge-lto-module") {
            continue;
        }
        let file = object::File::parse(member.data(&*data).unwrap()).unwrap();
        out.push(
            file.symbols()
                .filter(|s| s.is_definition() && s.is_global() && !s.is_weak())
                .map(|s| s.name().unwrap().trim_start_matches('_').to_owned())
                .collect(),
        );
    }
    out
}

/// `libstub.a` in `dir`, a C library that defines `accessor_fn` as well.
fn stub_archive(dir: &Path) {
    std::fs::write(dir.join("stub.c"), "unsigned accessor_fn(void) { return 0; }\n").unwrap();
    run(Command::new("cc").current_dir(dir).args(["-c", "stub.c", "-o", "stub.o"]), "cc");
    run(Command::new("ar").current_dir(dir).args(["rcs", "libstub.a", "stub.o"]), "ar");
}

#[cfg(all(feature = "backend", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn inlined_call_from_defining_unit_extracts_the_archive_member() {
    use forge::ir::{parse::parse_module, units::Units};

    let parts = [
        "decl @hook(i64) -> i64 weak_import
func @probe() -> i64 export {
block0:
  p = symbol_addr @hook
  return p
}",
        "func @hook(i64) -> i64 export noinline {
block0(x: i64):
  y = iadd x, x
  return y
}
func @helper(i64) -> i64 export alwaysinline {
block0(x: i64):
  y = call @hook(x)
  return y
}",
        "decl @helper(i64) -> i64 import
func @entry(i64) -> i64 export {
block0(x: i64):
  y = call @helper(x)
  z = iadd y, x
  return z
}",
    ]
    .map(|s| parse_module(s).unwrap());
    let (module, units) = Units::merge(["a", "b", "c"].map(String::from).into(), parts.into(), "00C0FFEE".into()).unwrap();
    let opts = forge::CompileOptions { triple: "x86_64-unknown-linux-gnu".into(), opt_level: forge::OptLevel::O2, ..Default::default() };
    let objects = std::sync::Mutex::new(std::collections::BTreeMap::new());
    forge::compile_module_units(module, &opts, &units, None, &|index, bytes| {
        objects.lock().unwrap().insert(index, bytes);
        Ok(())
    })
    .unwrap();
    let objects = objects.into_inner().unwrap();
    let caller = object::File::parse(&*objects[&2]).unwrap();
    assert!(caller.symbol_by_name("helper").is_none(), "helper was not inlined");
    let hook = caller.symbol_by_name("hook").unwrap();
    assert!(hook.is_undefined() && !hook.is_weak());
    let probe = object::File::parse(&*objects[&0]).unwrap();
    assert!(probe.symbol_by_name("hook").unwrap().is_weak());

    let dir = scratch("archive-members-inlined");
    for (index, bytes) in objects {
        std::fs::write(dir.join(format!("{index}.o")), bytes).unwrap();
    }
    run(Command::new("ar").current_dir(&dir).args(["rcs", "lib.a", "0.o", "1.o", "2.o"]), "ar");
    run(Command::new("ld").current_dir(&dir).args(["-r", "-u", "entry", "lib.a", "-o", "linked.o"]), "ld");
    let linked = std::fs::read(dir.join("linked.o")).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let file = object::File::parse(&*linked).unwrap();
    assert!(file.symbol_by_name("hook").unwrap().is_definition());
    assert!(file.symbol_by_name("probe").is_none());
}

/// The report of #1911: the program takes `accessor_fn` from a fallback
/// archive, then `used_fn` from the library. The member with `used_fn` must
/// not define `accessor_fn` again.
#[test]
fn a_fallback_archive_does_not_collide_with_an_unused_unit() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("archive-members-fallback");
    stub_archive(&dir);
    std::fs::write(
        dir.join("a.rs"),
        "pub mod used {\n    #[unsafe(no_mangle)]\n    pub extern \"C\" fn used_fn() -> u32 { 1 }\n}\n\
         pub mod accessor {\n    #[unsafe(no_mangle)]\n    pub extern \"C\" fn accessor_fn() -> u32 { 2 }\n}\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("main.rs"),
        "extern crate a;\nunsafe extern \"C\" { safe fn used_fn() -> u32; safe fn accessor_fn() -> u32; }\n\
         fn main() { println!(\"{}\", accessor_fn() + used_fn()); }\n",
    )
    .unwrap();
    type Mode = (&'static str, &'static [&'static str], &'static [(&'static str, &'static str)]);
    let modes: &[Mode] = &[
        ("lto-off", &["-Copt-level=3", "-Clto=off"], &[]),
        ("linker-plugin-lto", &["-Copt-level=3", "-Clinker-plugin-lto"], &[]),
        ("release", &["-Copt-level=3"], &[]),
        ("abort", &["-Copt-level=3", "-Cpanic=abort", "-Clto=off"], &[]),
        ("profile", &["-Copt-level=3", "-Cpanic=abort", "-Clto=off"], &[("FORGE_PGO_GEN", "profiles")]),
        // What cargo passes for a release build without LTO.
        ("cargo-release", &["-Copt-level=3", "-Cembed-bitcode=no"], &[]),
        ("debug", &["-Copt-level=0", "-Cdebuginfo=2"], &[]),
        ("one-thread", &["-Copt-level=3", "-Clto=off", "-Zthreads=1"], &[]),
        ("not-ahead", &["-Copt-level=3", "-Clto=off", "-Zthreads=4"], &[("FORGE_NO_LOWER_AHEAD", "1")]),
    ];
    for &(tag, flags, env) in modes {
        let out = dir.join(tag);
        std::fs::create_dir(&out).unwrap();
        let rlib = out.join("liba.rlib");
        run(
            forge(&plugin, &out)
                .envs(env.iter().copied())
                .args(["--crate-type=rlib", "--crate-name=a", "-Ccodegen-units=16"])
                .args(flags)
                .arg(dir.join("a.rs"))
                .arg("-o")
                .arg(&rlib),
            tag,
        );
        let objects = members(&rlib, "a");
        assert!(objects.len() > 1, "{tag}: {objects:?}");
        for name in ["used_fn", "accessor_fn"] {
            assert_eq!(objects.iter().filter(|o| o.contains(name)).count(), 1, "{tag}: {objects:?}");
        }
        assert!(!objects.iter().any(|o| o.contains("used_fn") && o.contains("accessor_fn")), "{tag}: {objects:?}");

        let exe = out.join("main");
        let mut main = forge(&plugin, &out);
        if flags.contains(&"-Cpanic=abort") {
            main.args(["-Cpanic=abort", "-Copt-level=3"]);
        }
        run(
            main.args(["--crate-type=bin", "-Clto=off", "-lstatic=stub", "-L"])
                .arg(&dir)
                .arg(dir.join("main.rs"))
                .arg(format!("--extern=a={}", rlib.display()))
                .arg("-o")
                .arg(&exe),
            tag,
        );
        assert_eq!(run(Command::new(&exe).current_dir(&out).env_remove("FORGE_PGO_GEN_OUT"), tag).stdout, b"1\n", "{tag}");
        if tag == "profile" {
            let mut profiles = std::fs::read_dir(out.join("profiles")).unwrap();
            assert!(profiles.any(|f| f.unwrap().path().extension().is_some_and(|ext| ext == "fprof")));
        }
    }

    // One codegen unit is one object.
    let rlib = dir.join("libone.rlib");
    run(
        forge(&plugin, &dir)
            .args(["--crate-type=rlib", "--crate-name=one", "-Ccodegen-units=1", "-Copt-level=3", "-Clto=off", "a.rs", "-o"])
            .arg(&rlib),
        "one unit",
    );
    assert_eq!(members(&rlib, "one").len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The optional reference is a pointer in a private data cell. The
/// strong reference in another archive member must not change its binding.
#[cfg(target_os = "linux")]
#[test]
fn an_unused_unit_cannot_strengthen_a_weak_import() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("archive-members-weak");
    std::fs::write(dir.join("weak.rs"), r#"
#![no_std]
#![feature(linkage)]
pub mod optional {
    unsafe extern "C" {
        #[linkage = "extern_weak"]
        static hook: Option<unsafe extern "C" fn() -> u32>;
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn probe() -> u32 {
        unsafe { match hook { None => 7, Some(f) => f() } }
    }
}
pub mod required {
    unsafe extern "C" { fn hook() -> u32; }
    #[unsafe(no_mangle)]
    pub extern "C" fn call_hook() -> u32 { unsafe { hook() } }
}
"#).unwrap();
    run(
        forge(&plugin, &dir).args([
            "--crate-type=rlib", "-Ccodegen-units=16", "-Cpanic=abort", "-Copt-level=3", "-Clto=off", "weak.rs",
        ]),
        "compile weak and strong users",
    );
    let data = std::fs::read(dir.join("libweak.rlib")).unwrap();
    let archive = object::read::archive::ArchiveFile::parse(&*data).unwrap();
    let mut bindings = Vec::new();
    for member in archive.members() {
        let member = member.unwrap();
        if !member.name().ends_with(b".o") {
            continue;
        }
        let file = object::File::parse(member.data(&*data).unwrap()).unwrap();
        for sym in file.symbols().filter(|s| s.is_undefined() && s.name() == Ok("hook")) {
            bindings.push(sym.is_weak());
        }
    }
    bindings.sort_unstable();
    assert_eq!(bindings, [false, true]);
    std::fs::write(dir.join("main.c"), "unsigned probe(void); int main(void) { return probe() != 7; }").unwrap();
    run(Command::new("cc").current_dir(&dir).args(["main.c", "libweak.rlib", "-o", "main"]), "link without hook");
    run(&mut Command::new(dir.join("main")), "run without hook");
    std::fs::remove_dir_all(dir).unwrap();
}

/// Units that share everything the optimizer and the compiler can share:
/// equal bodies, equal constants, private functions and statics of another
/// module, inline functions, thread-locals, tables and unwinding.
const SHARED: &str = r#"
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

static CALLS: AtomicU64 = AtomicU64::new(0);
thread_local!(static DEPTH: Cell<u64> = const { Cell::new(0) });

#[inline]
fn tick(by: u64) -> u64 {
    DEPTH.with(|d| d.set(d.get() + 1));
    CALLS.fetch_add(by, Ordering::Relaxed)
}

pub trait Step { fn step(&self, x: u64) -> u64; fn name(&self) -> &'static str; }

pub mod a {
    pub(crate) static TABLE: [u64; 4] = [3, 1, 4, 1];
    #[inline(never)]
    pub(crate) fn mix(x: u64) -> u64 { super::tick(1); x.rotate_left(7) ^ TABLE[(x % 4) as usize] }
    #[inline(never)]
    pub fn same(x: &[u64]) -> u64 { let mut h = 7u64; for v in x { h = h.wrapping_mul(31).wrapping_add(super::b::mix(*v)); } h }
    pub struct S;
    impl super::Step for S { fn step(&self, x: u64) -> u64 { super::b::mix(x) + 1 } fn name(&self) -> &'static str { "shared name" } }
}
pub mod b {
    static mut LAST: u64 = 0;
    #[inline(never)]
    pub(crate) fn mix(x: u64) -> u64 { super::tick(2); unsafe { LAST = LAST.wrapping_add(x); LAST ^ super::a::TABLE[3] } }
    #[inline(never)]
    pub fn same(x: &[u64]) -> u64 { let mut h = 7u64; for v in x { h = h.wrapping_mul(31).wrapping_add(super::b::mix(*v)); } h }
    pub struct S;
    impl super::Step for S { fn step(&self, x: u64) -> u64 { super::a::mix(x) + 2 } fn name(&self) -> &'static str { "shared name" } }
}
pub mod c {
    pub struct Guard<'a>(pub &'a std::cell::Cell<u64>);
    impl Drop for Guard<'_> { #[inline(never)] fn drop(&mut self) { self.0.set(self.0.get() + 5); } }
    #[inline(never)]
    pub fn may_panic(x: u64) -> u64 { if x > 100 { panic!("too large: {x}") } super::a::mix(x) }
    pub fn caught(x: u64) -> u64 {
        let c = std::cell::Cell::new(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { let _g = Guard(&c); may_panic(x) }));
        r.unwrap_or(1000) + c.get()
    }
}
pub fn steps() -> [Box<dyn Step>; 2] { [Box::new(a::S), Box::new(b::S)] }
pub fn totals() -> (u64, u64) { (CALLS.load(Ordering::Relaxed), DEPTH.with(|d| d.get())) }
#[unsafe(no_mangle)]
pub extern "C" fn shared_run(x: u64) -> u64 {
    let mut h = a::same(&[x, 2, 3]).wrapping_add(b::same(&[x, 5, 6]));
    for s in steps() { h = h.wrapping_mul(33).wrapping_add(s.step(x) + s.name().len() as u64); }
    h.wrapping_add(c::caught(x)).wrapping_add(c::caught(x + 200)).wrapping_add(totals().0 * 7 + totals().1)
}
"#;

/// [`SHARED`] gives the result of a single codegen unit in every kind of
/// output, with every way to link it.
#[test]
fn units_that_share_code_link_in_every_kind_of_output() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("archive-members-shared");
    std::fs::write(dir.join("shared.rs"), SHARED).unwrap();
    std::fs::write(
        dir.join("main.rs"),
        "fn main() { std::panic::set_hook(Box::new(|_| {})); println!(\"{}\", shared::shared_run(std::hint::black_box(9))); }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("main.c"),
        "#include <stdio.h>\nunsigned long long shared_run(unsigned long long);\n\
         int main(void) { printf(\"%llu\\n\", shared_run(9)); return 0; }\n",
    )
    .unwrap();
    let build = |tag: &str, types: &str, lib_flags: &[&str]| -> PathBuf {
        let out = dir.join(tag);
        std::fs::create_dir(&out).unwrap();
        run(
            forge(&plugin, &out)
                .args([&format!("--crate-type={types}"), "--crate-name=shared", "--out-dir=."])
                .args(lib_flags)
                .arg(dir.join("shared.rs")),
            tag,
        );
        out
    };
    let link = |tag: &str, out: &Path, bin_flags: &[&str]| -> Vec<u8> {
        let exe = out.join(format!("main{}", bin_flags.concat().replace(['=', '-'], "_")));
        run(
            forge(&plugin, out)
                .args(["--crate-type=bin"])
                .args(bin_flags)
                .arg(dir.join("main.rs"))
                .arg(format!("--extern=shared={}", out.join("libshared.rlib").display()))
                .arg("-o")
                .arg(&exe),
            &format!("{tag} {bin_flags:?}"),
        );
        run(&mut Command::new(&exe), &format!("{tag} {bin_flags:?}")).stdout
    };

    let one = build("one", "rlib", &["-Ccodegen-units=1", "-Copt-level=2", "-Clto=off"]);
    let expected = link("one", &one, &["-Clto=off"]);
    let modes: &[(&str, &[&str])] = &[
        ("off", &["-Copt-level=2", "-Clto=off"]),
        ("plugin", &["-Copt-level=2", "-Clinker-plugin-lto"]),
        ("release", &["-Copt-level=3", "-Cembed-bitcode=no"]),
        ("size", &["-Copt-level=s", "-Clto=off"]),
        ("debuginfo", &["-Copt-level=2", "-Clto=off", "-Cdebuginfo=2"]),
        ("debug", &["-Copt-level=0", "-Cdebuginfo=2"]),
    ];
    for (tag, flags) in modes {
        let flags = [&["-Ccodegen-units=16"], *flags].concat();
        let out = build(tag, "rlib", &flags);
        let objects = members(&out.join("libshared.rlib"), "shared");
        assert!(objects.len() > 1, "{tag}: {objects:?}");
        let (all, count) = (objects.iter().flatten().collect::<BTreeSet<_>>(), objects.iter().flatten().count());
        if cfg!(target_os = "linux") && *tag != "debug" {
            assert_eq!(all.len(), count, "{tag}: defined twice: {objects:?}");
        }
        for lto in ["-Clto=off", "-Clto=thin", "-Clto=fat"] {
            if lto != "-Clto=off" && flags.contains(&"-Cembed-bitcode=no") {
                continue;
            }
            assert_eq!(link(tag, &out, &["-Copt-level=2", lto]), expected, "{tag} {lto}");
        }
    }

    // Together with a shared library, and as a static one for C.
    let out = build("both", "rlib,cdylib,staticlib", &["-Ccodegen-units=16", "-Copt-level=2"]);
    assert_eq!(link("both", &out, &["-Clto=off"]), expected);
    assert!(members(&out.join("libshared.a"), "shared").len() > 1);
    let native = String::from_utf8(
        run(
            forge(&plugin, &out).args(["--crate-type=staticlib", "--print=native-static-libs", "--crate-name=x", "--out-dir=x", "-"])
                .stdin(std::process::Stdio::null()),
            "native libraries",
        )
        .stderr,
    )
    .unwrap();
    let native = native.lines().find_map(|l| l.split_once("native-static-libs: ")).map_or("", |(_, libs)| libs);
    let c = |exe: &str, lib: &[&str]| {
        run(Command::new("cc").current_dir(&out).arg("../main.c").args(lib).args(["-o", exe]), exe);
        // (The default hook prints the panics on stderr.)
        run(Command::new(out.join(exe)).current_dir(&out), exe).stdout
    };
    let static_libs: Vec<&str> = std::iter::once("libshared.a").chain(native.split_whitespace()).collect();
    assert_eq!(c("with-static", &static_libs), expected);
    let dylib = if cfg!(target_os = "macos") { "libshared.dylib" } else { "libshared.so" };
    assert_eq!(c("with-shared", &[&format!("./{dylib}")]), expected);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A library restored from its record has the same objects as when it was
/// compiled.
#[test]
fn a_restored_library_has_every_object() {
    let Some(plugin) = plugin() else { return };
    let dir = scratch("archive-members-restored");
    std::fs::write(dir.join("shared.rs"), SHARED).unwrap();
    let build = |tag: &str| {
        let rlib = dir.join("libshared.rlib");
        let out = run(
            forge(&plugin, &dir)
                .env("FORGE_TIME", "1")
                .env("FORGE_LTO", "1")
                .env("__FORGE_LTO_CACHE", dir.join("cache").join("lto"))
                .env("__FORGE_LTO_CACHE_ID", "archive-members")
                .env("__FORGE_LTO_LOCAL", "1")
                .args(["--crate-type=rlib", "--crate-name=shared", "-Ccodegen-units=16", "-Copt-level=2", "-Clto=off", "shared.rs", "-o"])
                .arg(&rlib),
            tag,
        );
        (String::from_utf8_lossy(&out.stderr).into_owned(), members(&rlib, "shared"), std::fs::read(&rlib).unwrap())
    };
    let (cold, objects, first) = build("compiled");
    assert!(!cold.contains("reused optimized library IR") && objects.len() > 1, "{objects:?}\n{cold}");
    let (warm, restored, second) = build("restored");
    // (Nothing is recorded with the IR verifier on, as in debug builds.)
    assert!(cfg!(debug_assertions) || warm.contains("reused optimized library IR (local record)"), "compiled again:\n{warm}");
    assert_eq!(objects, restored);
    assert!(first == second, "the restored archive differs");
    let _ = std::fs::remove_dir_all(&dir);
}
