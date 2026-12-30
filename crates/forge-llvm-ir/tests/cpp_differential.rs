//! Differential tests on C++ programs without exceptions: each one is compiled
//! to LLVM IR by the local `clang++`, lowered and compiled by Forge, linked
//! and run, and must behave like the program `clang++ -O2` builds. Then the
//! two files of one program, each by either compiler, and linked in either
//! order: what C++ lets several objects define must be there once.
//!
//! On macOS every program also runs as x86-64 when Rosetta is installed.

#![cfg(unix)]

use std::process::Command;

mod cpp_support;
use cpp_support::*;

use forge_llvm_ir::{LowerOptions, lower_module, parse_module};

/// What `-fno-exceptions` leaves of C++.
const FLAGS: &[&str] = &["-std=c++17", "-fno-exceptions"];

fn clang(target: &[&str], args: &[&str]) {
    compile(target, &[FLAGS, args].concat());
}

macro_rules! programs {
    ($($name:ident)*) => {
        $(#[test]
        fn $name() {
            check_program(stringify!($name), FLAGS, &LEVELS);
        })*
    };
}

programs! { classes templates library statics loops }

/// Thread-local variables of another file, with a constructor and a destructor
/// for each thread. Mach-O's wrappers keep registers for their callers, which
/// only Clang's definitions do: there the file that defines them is Clang's.
#[test]
fn thread_local_variables_of_another_object() {
    let Some(env) = env("tls") else { return };
    for (arch, target) in &env.targets {
        let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
        for side in ["uses", "defines"] {
            let src = source(&format!("tls_{side}.cpp"));
            clang(target, &["-c", &src, "-o", &path(&format!("{side}-clang.o"))]);
            clang(target, &[EMIT, &[&src, "-o", &path(&format!("{side}.ll"))]].concat());
        }
        forge_compile(&path("uses.ll"), &path("uses-forge.o"), LEVELS[1]);
        let build = |uses: &str, defines: &str| {
            let exe = path("tls");
            clang(target, &[&path(&format!("uses-{uses}.o")), &path(&format!("defines-{defines}.o")), "-o", &exe]);
            run(&exe)
        };
        let want = build("clang", "clang");
        assert!(want.status.success() && !want.stdout.is_empty());
        assert_same(&format!("{arch}: used by Forge"), &want, &build("forge", "clang"));
        if cfg!(target_os = "macos") {
            let src = std::fs::read_to_string(path("defines.ll")).unwrap();
            let refused = lower_module(&parse_module(&src).unwrap(), &LowerOptions::default()).unwrap_err();
            assert_eq!(refused.reason().unwrap().kind, forge_llvm_ir::ReasonKind::CallingConvention);
            continue;
        }
        forge_compile(&path("defines.ll"), &path("defines-forge.o"), LEVELS[1]);
        assert_same(&format!("{arch}: defined by Forge"), &want, &build("clang", "forge"));
        assert_same(&format!("{arch}: both"), &want, &build("forge", "forge"));
    }
}

/// The symbols an object or a program defines, without those of one file.
fn defined(file: &str) -> Vec<String> {
    use object::{Object as _, ObjectSymbol as _};
    let bytes = std::fs::read(file).unwrap();
    let object = object::File::parse(&*bytes).unwrap();
    let symbols = object.symbols().filter(|s| !s.is_undefined() && s.name().is_ok_and(|n| n.contains("_Z")));
    symbols.map(|s| s.name().unwrap().to_string()).collect()
}

/// One program of two files that share templates, inline functions and
/// variables, virtual tables and guards.
#[test]
fn objects_of_both_compilers_share_their_definitions() {
    let Some(env) = env("shared") else { return };
    for (arch, target) in &env.targets {
        let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
        for side in ["a", "b"] {
            let src = source(&format!("shared_{side}.cpp"));
            clang(target, &["-c", &src, "-ffunction-sections", "-fdata-sections", "-o", &path(&format!("{side}-clang.o"))]);
            clang(target, &[EMIT, &[&src, "-o", &path(&format!("{side}.ll"))]].concat());
            for (i, level) in LEVELS.into_iter().enumerate() {
                forge_compile(&path(&format!("{side}.ll")), &path(&format!("{side}-forge{i}.o")), level);
            }
        }
        let object = |side: &str, by: &str| path(&format!("{side}-{by}.o"));
        let program = path("program");
        let build = |objects: &[&str], more: &[&str]| {
            clang(target, &[objects, more, &["-o", &program]].concat());
            run(&program)
        };
        let (a, b) = (object("a", "clang"), object("b", "clang"));
        // The order of the objects is that of their constructors.
        let want = [build(&[&a, &b], &[]), build(&[&b, &a], &[])];
        assert!(want[0].status.success() && want[0].stdout != want[1].stdout, "{want:?}");
        for i in 0..LEVELS.len() {
            let forge = format!("forge{i}");
            for (by_a, by_b) in [(&*forge, &*forge), (&*forge, "clang"), ("clang", &*forge)] {
                let what = format!("{arch}: a by {by_a}, b by {by_b}");
                let (a, b) = (object("a", by_a), object("b", by_b));
                assert_same(&what, &want[0], &build(&[&a, &b], &[]));
                let mut names = defined(&program);
                let all = names.len();
                names.sort();
                names.dedup_by(|x, y| x == y && !x.contains("hidden_helper") && !x.contains("_GLOBAL_"));
                // (Two `static` functions of one name are two.)
                assert!(all - names.len() <= 3, "{what}: {} symbols are there twice", all - names.len());
                assert_same(&format!("{what}, b first"), &want[1], &build(&[&b, &a], &[]));
                // What no one uses goes, whoever compiled it.
                let gc = if cfg!(target_os = "macos") { "-Wl,-dead_strip" } else { "-Wl,--gc-sections" };
                assert_same(&format!("{what}, {gc}"), &want[0], &build(&[&a, &b], &[gc]));
                // One object of the two.
                let joined = path("joined.o");
                tool("clang++", &[target, &["-r", "-nostdlib", &a, &b, "-o", &joined][..]].concat());
                assert_same(&format!("{what}, joined"), &want[0], &build(&[&joined], &[]));
            }
        }
        if cfg!(target_os = "linux") {
            for linker in ["-fuse-ld=lld", "-static"] {
                let works = Command::new("clang++").args([CFLAGS, FLAGS, &[&a, &b, linker, "-o", &program]].concat()).output();
                if !works.is_ok_and(|o| o.status.success()) {
                    eprintln!("skipping {linker}");
                    continue;
                }
                for (by_a, by_b) in [("forge1", "forge1"), ("forge1", "clang"), ("clang", "forge1")] {
                    assert_same(&format!("{linker} {by_a} {by_b}"), &want[0], &build(&[&object("a", by_a), &object("b", by_b)], &[linker]));
                }
            }
        }
    }
}
