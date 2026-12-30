//! `available_externally` functions: the bodies Clang writes for what another
//! object defines, C++'s `extern template` (`std::basic_string<char>` of the
//! C++ library) and C's `extern inline`. Forge inlines them, and the object it
//! writes never defines them: the calls that stay and the addresses taken name
//! the other object's definition.
//!
//! Only the machine's own architecture: nothing runs under Rosetta.

#![cfg(unix)]

use std::path::Path;
use std::process::Command;

mod cpp_support;
use cpp_support::*;

use forge::{InlinePolicy, OptLevel};
use forge_llvm_ir::{LowerOptions, Lowered, lower_module, parse_module};

/// A directory for the files of test `tag`, and the `clang` arguments of the
/// machine's own architecture only (unlike [`env`], which also looks for
/// Rosetta). `None` without `clang++`.
fn native(tag: &str) -> Option<Env> {
    if !Command::new("clang++").arg("--version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("skipping {tag}: `clang++` not found in PATH");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("forge-cpp-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let target = match () {
        _ if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") => ("arm64", vec!["-arch", "arm64"]),
        _ if cfg!(target_os = "macos") => ("x86_64", vec!["-arch", "x86_64"]),
        _ => (std::env::consts::ARCH, Vec::new()),
    };
    Some(Env { dir, targets: vec![target] })
}

fn lower(ll: &str) -> Lowered {
    let src = std::fs::read_to_string(ll).unwrap();
    lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap_or_else(|e| panic!("{ll}: {e}"))
}

/// The names of the `available_externally` definitions of an LLVM IR file.
fn available_externally(ll: &str) -> Vec<String> {
    let src = std::fs::read_to_string(ll).unwrap();
    let names = src.lines().filter(|l| l.starts_with("define available_externally ")).filter_map(|l| {
        let at = l.find(" @")? + 2;
        let name = &l[at..];
        Some(match name.strip_prefix('"') {
            Some(quoted) => quoted[..quoted.find('"')?].to_string(),
            None => name[..name.find('(')?].to_string(),
        })
    });
    let mut names: Vec<String> = names.collect();
    names.sort();
    names
}

/// The global symbols an object defines and those it uses, without Mach-O's
/// leading underscore.
fn symbols(file: &str) -> (Vec<String>, Vec<String>) {
    use object::{Object as _, ObjectSymbol as _};
    let bytes = std::fs::read(file).unwrap();
    let object = object::File::parse(&*bytes).unwrap();
    let macho = object.format() == object::BinaryFormat::MachO;
    let (mut defined, mut used) = (Vec::new(), Vec::new());
    for s in object.symbols().filter(|s| s.is_global()) {
        let Ok(name) = s.name() else { continue };
        let name = if macho { name.strip_prefix('_').unwrap_or(name) } else { name };
        if s.is_undefined() { &mut used } else { &mut defined }.push(name.to_string());
    }
    (defined, used)
}

fn c_compile(target: &[&str], args: &[&str]) {
    tool("clang", &[target, &["-O2", "-w", "-std=gnu11"][..], args].concat());
}

fn c_source(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/c").join(name).to_str().unwrap().to_string()
}

/// A JSON writer on `std::string`, with and without exceptions: the program
/// prints what Clang's does, at every level, and no object defines a member
/// the library has. At `-O2` the hot ones (`push_back`, `size`, `operator[]`)
/// leave no call behind.
#[test]
fn std_string_members_are_inlined_and_never_defined() {
    for (tag, flags) in [("noexc", &["-std=c++17", "-fno-exceptions"][..]), ("exc", &["-std=c++17"][..])] {
        let Some(env) = native(&format!("avail-ext-{tag}")) else { return };
        let (arch, target) = &env.targets[0];
        let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
        let src = source("string_writer.cpp");
        let (reference, ll) = (path("ref"), path("in.ll"));
        compile(target, &[flags, &[&src, "-o", &reference]].concat());
        compile(target, &[flags, EMIT, &[&src, "-o", &ll]].concat());
        let copies = available_externally(&ll);
        if copies.is_empty() {
            eprintln!("skipping {tag}: this C++ library has no `extern template` for std::string");
            return;
        }
        let stats = lower(&ll).stats;
        assert!(stats.available_externally > 0, "{tag}: {stats:?}");
        assert_eq!(stats.available_externally_dropped, 0, "{tag}: {stats:?}");
        let want = run(&reference);
        assert!(want.status.success() && !want.stdout.is_empty(), "{tag}: {want:?}");
        for (i, level) in LEVELS.iter().copied().enumerate() {
            let (obj, exe) = (path(&format!("{i}.o")), path(&format!("{i}")));
            forge_compile(&ll, &obj, level);
            let (defined, used) = symbols(&obj);
            let wrong: Vec<&String> = copies.iter().filter(|c| defined.contains(c)).collect();
            assert!(wrong.is_empty(), "{tag} {level:?}: the object defines {wrong:?}");
            if level == (OptLevel::O2, InlinePolicy::Default) {
                let hot = ["push_back", "4sizeEv", "ixEm"];
                let left: Vec<&String> = copies.iter().filter(|c| used.contains(c) && hot.iter().any(|h| c.contains(h))).collect();
                assert!(left.is_empty(), "{tag} {level:?}: calls of {left:?} stay");
            }
            compile(target, &[flags, &[&obj, "-o", &exe]].concat());
            assert_same(&format!("{tag} {arch} {level:?}"), &want, &run(&exe));
        }
    }
}

/// Members of a template another object instantiates, with a `throw` in one:
/// inlined inside a `try`, never defined, and their addresses are those of
/// the object that instantiates them.
#[test]
fn extern_template_members_with_exceptions() {
    let Some(env) = native("avail-ext-box") else { return };
    let (arch, target) = &env.targets[0];
    let flags = &["-std=c++17"][..];
    let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
    let (inst, uses) = (source("avail_ext_inst.cpp"), source("avail_ext_use.cpp"));
    compile(target, &[flags, &["-c", &inst, "-o", &path("inst.o")]].concat());
    compile(target, &[flags, &["-c", &uses, "-o", &path("use-clang.o")]].concat());
    compile(target, &[flags, EMIT, &[&uses, "-o", &path("use.ll")]].concat());
    let copies = available_externally(&path("use.ll"));
    assert!(copies.iter().any(|c| c.contains("3Box") && c.contains("3get")), "{copies:?}");
    let reference = path("ref");
    compile(target, &[&path("use-clang.o"), &path("inst.o"), "-o", &reference]);
    let want = run(&reference);
    assert!(String::from_utf8_lossy(&want.stdout).contains("same getter: 1, same add: 1"), "{want:?}");
    for (i, level) in LEVELS.iter().copied().enumerate() {
        let (obj, exe) = (path(&format!("use{i}.o")), path(&format!("prog{i}")));
        forge_compile(&path("use.ll"), &obj, level);
        let (defined, used) = symbols(&obj);
        let wrong: Vec<&String> = copies.iter().filter(|c| defined.contains(c)).collect();
        assert!(wrong.is_empty(), "{level:?}: the object defines {wrong:?}");
        // The addresses taken name the instantiation.
        assert!(copies.iter().any(|c| c.contains("3get") && used.contains(c)), "{level:?}: {used:?}");
        compile(target, &[&obj, &path("inst.o"), "-o", &exe]);
        assert_same(&format!("box {arch} {level:?}"), &want, &run(&exe));
    }
}

/// GNU `extern inline` in C: `twice` is inlined and its address is the
/// library's; `copy_asm` has assembly Forge does not lower, and only that
/// function is left to the library: the file is still Forge's.
#[test]
fn extern_inline_c_with_unsupported_body() {
    let Some(env) = native("avail-ext-c") else { return };
    let (arch, target) = &env.targets[0];
    if !Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()) {
        return;
    }
    let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
    let (lib, uses) = (c_source("extern_inline_lib.c"), c_source("extern_inline_use.c"));
    c_compile(target, &["-c", &lib, "-o", &path("lib.o")]);
    c_compile(target, &["-c", &uses, "-o", &path("use-clang.o")]);
    c_compile(target, &[EMIT, &[&uses, "-o", &path("use.ll")]].concat());
    assert_eq!(available_externally(&path("use.ll")), ["copy_asm", "twice"]);
    let lowered = lower(&path("use.ll"));
    assert_eq!((lowered.stats.available_externally, lowered.stats.available_externally_dropped), (1, 1));
    let d = &lowered.module.decls;
    let linkage = |n: &str| d.func(d.func_by_name(n).unwrap()).linkage;
    assert_eq!((linkage("twice"), linkage("copy_asm")), (forge::ir::Linkage::AvailableExternally, forge::ir::Linkage::Import));
    let reference = path("ref");
    tool("clang", &[target, &[&path("use-clang.o"), &path("lib.o"), "-o", &reference][..]].concat());
    let want = run(&reference);
    assert!(String::from_utf8_lossy(&want.stdout).contains("same twice: 1, same copy_asm: 1"), "{want:?}");
    for (i, level) in LEVELS.iter().copied().enumerate() {
        let (obj, exe) = (path(&format!("use{i}.o")), path(&format!("prog{i}")));
        forge_compile(&path("use.ll"), &obj, level);
        let (defined, used) = symbols(&obj);
        assert!(!defined.iter().any(|s| s == "twice" || s == "copy_asm"), "{level:?}: {defined:?}");
        assert!(used.iter().any(|s| s == "twice") && used.iter().any(|s| s == "copy_asm"), "{level:?}: {used:?}");
        tool("clang", &[target, &[&obj, &path("lib.o"), "-o", &exe][..]].concat());
        assert_same(&format!("extern inline {arch} {level:?}"), &want, &run(&exe));
    }
}
