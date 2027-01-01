//! Differential tests on C++ exceptions: programs, and generated ones, compiled
//! to LLVM IR by the local `clang++`, lowered and compiled by Forge, that must
//! print what the program `clang++ -O2` builds prints. Then programs whose
//! objects come from Forge, from Clang and from `g++`, in every combination.
//!
//! Every program ends itself after a minute: what goes wrong with an unwind
//! inside one frame is an endless loop.
//!
//! On macOS every program also runs as x86-64 when Rosetta is installed.

#![cfg(unix)]

use std::process::Command;

mod cpp_support;
use cpp_support::*;

use forge::{InlinePolicy, OptLevel};
use forge_llvm_ir::{LowerOptions, ReasonKind, lower_module, parse_module};

/// Forge's `-O0` too: no pass is there to hide what the lowering does.
const ALL_LEVELS: [(OptLevel, InlinePolicy); 5] =
    [(OptLevel::O0, InlinePolicy::Default), LEVELS[0], LEVELS[1], LEVELS[2], LEVELS[3]];
const CXX17: &[&str] = &["-std=c++17"];
/// The last standard with exception specifications that name types.
const CXX14: &[&str] = &["-std=c++14"];

#[test]
fn handlers() {
    check_program("eh_catch", CXX17, &ALL_LEVELS);
}

#[test]
fn cleanups() {
    check_program("eh_unwind", CXX17, &ALL_LEVELS);
}

#[test]
fn specifications() {
    check_program("eh_spec", CXX14, &ALL_LEVELS);
}

#[test]
fn library() {
    check_program("eh_library", CXX17, &ALL_LEVELS);
}

/// Whether `g++` is GCC (on macOS it is Clang).
fn gcc() -> bool {
    let version = Command::new("g++").arg("--version").output();
    version.is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("Free Software Foundation"))
}

/// Every way to build a program of `sources` from the objects of several
/// compilers prints what Clang's prints.
fn check_mixed(env: &Env, name: &str, sources: &[String], flags: &[&str], levels: &[(OptLevel, InlinePolicy)]) {
    for (arch, target) in &env.targets {
        let path = |n: &str| env.dir.join(format!("{name}-{arch}-{n}")).to_str().unwrap().to_string();
        let mut compilers = vec!["clang".to_string()];
        compilers.extend((0..levels.len()).map(|i| format!("forge{i}")));
        if gcc() {
            compilers.push("gcc".to_string());
        }
        for (k, src) in sources.iter().enumerate() {
            compile(target, &[flags, &["-c", src, "-o", &path(&format!("{k}-clang.o"))]].concat());
            compile(target, &[flags, EMIT, &[src, "-o", &path(&format!("{k}.ll"))]].concat());
            if gcc() {
                tool("g++", &[CFLAGS, flags, &["-c", src, "-o", &path(&format!("{k}-gcc.o"))]].concat());
            }
            for (i, &level) in levels.iter().enumerate() {
                forge_compile(&path(&format!("{k}.ll")), &path(&format!("{k}-forge{i}.o")), level);
            }
        }
        // (The first is all Clang.)
        let mut combinations: Vec<Vec<&str>> = vec![Vec::new()];
        for _ in sources {
            combinations = combinations.iter().flat_map(|c| compilers.iter().map(move |by| [&c[..], &[by.as_str()]].concat())).collect();
        }
        let build = |(i, by): (usize, &Vec<&str>)| {
            let objects: Vec<String> = by.iter().enumerate().map(|(k, by)| path(&format!("{k}-{by}.o"))).collect();
            let mut args: Vec<&str> = objects.iter().map(String::as_str).collect();
            let exe = path(&format!("exe{i}"));
            args.extend(["-o", &exe]);
            compile(target, &args);
            let out = run(&exe);
            let _ = std::fs::remove_file(&exe);
            out
        };
        let want = build((0, &combinations[0]));
        assert!(want.status.success() && !want.stdout.is_empty(), "{name}: the clang build crashed: {want:?}");
        // (A level of Forge next to another one tells nothing new.)
        let rest: Vec<_> = combinations
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, by)| by.iter().filter(|b| b.starts_with("forge")).all(|b| by.iter().all(|o| !o.starts_with("forge") || o == b)))
            .collect();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads.min(rest.len()) {
                s.spawn(|| {
                    while let Some(&(i, by)) = rest.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                        assert_same(&format!("{name} {arch} {by:?}"), &want, &build((i, by)));
                    }
                });
            }
        });
    }
}

#[test]
fn objects_of_several_compilers_throw_into_each_other() {
    let Some(env) = env("eh-mixed") else { return };
    let sources = ["a", "b", "c"].map(|side| source(&format!("eh_mixed_{side}.cpp")));
    check_mixed(&env, "mixed", &sources, CXX17, &[LEVELS[0], LEVELS[1], LEVELS[2]]);
}

/// The files that use exceptions in a way Forge does not compile.
#[test]
fn what_is_left_to_the_compiler() {
    let Some(env) = env("eh-refused") else { return };
    let (arch, target) = &env.targets[0];
    let ll = env.dir.join("in.ll");
    let source = env.dir.join("in.cpp");
    std::fs::write(&source, "struct G { ~G(); }; int f(); int g() { G g; return f(); } int main() { try { return g(); } catch (int i) { return i; } }").unwrap();
    compile(target, &[CXX17, EMIT, &[source.to_str().unwrap(), "-o", ll.to_str().unwrap()]].concat());
    let src = std::fs::read_to_string(&ll).unwrap();
    let lower = |src: &str| lower_module(&parse_module(src).unwrap(), &LowerOptions::default()).map(|_| ());
    lower(&src).unwrap_or_else(|e| panic!("{arch}: {e}"));
    for (from, to, what) in [
        ("@__gxx_personality_v0", "@__gnu_objc_personality_v0", "personality @__gnu_objc_personality_v0"),
        ("@__gxx_personality_v0", "@rust_eh_personality", "personality @rust_eh_personality"),
        ("catch ptr @_ZTIi", "catch ptr inttoptr (i64 8 to ptr)", "catch of a constant expression"),
    ] {
        assert!(src.contains(from), "{from}");
        let refused = lower(&src.replace(from, to)).unwrap_err();
        assert_eq!(refused.reason().unwrap().kind, ReasonKind::Exceptions, "{refused}");
        assert!(refused.to_string().contains(what), "{refused}");
    }
}

/// The seeds of the generated programs. `FORGE_EH_SEEDS=FROM..TO` asks for
/// others.
fn seeds() -> std::ops::Range<u64> {
    let Ok(asked) = std::env::var("FORGE_EH_SEEDS") else { return 1..13 };
    let range = asked.split_once("..").and_then(|(a, b)| Some(a.parse().ok()?..b.parse().ok()?));
    range.unwrap_or_else(|| panic!("FORGE_EH_SEEDS={asked} is not FROM..TO"))
}

/// Random nesting of everything that has to do with exceptions: the order of
/// the events is the same, for the step of each program that throws.
#[test]
fn generated_programs() {
    let Some(env) = env("eh-random") else { return };
    let next = std::sync::atomic::AtomicU64::new(seeds().start);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).div_ceil(2);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let seed = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if !seeds().contains(&seed) {
                        return;
                    }
                    check_generated(&env, seed);
                }
            });
        }
    });
}

fn check_generated(env: &Env, seed: u64) {
    let program = cpp_support::generate::program(seed);
    let file = |n: &str| env.dir.join(format!("{seed}{n}")).to_str().unwrap().to_string();
    std::fs::write(file(".h"), &program.header).unwrap();
    for (side, text) in ["a", "b"].into_iter().zip(&program.files) {
        std::fs::write(file(&format!("{side}.cpp")), text.replace("HEADER", &format!("{seed}.h"))).unwrap();
    }
    let sources = ["a", "b"].map(|side| file(&format!("{side}.cpp")));
    // (Its numbers grow at every step.)
    let flags: &[&str] = &["-fwrapv", CXX14[0]];
    for (arch, target) in &env.targets {
        let path = |n: &str| file(&format!("-{arch}-{n}"));
        let link = |a: &str, b: &str| {
            let exe = path(&format!("{a}-{b}"));
            compile(target, &[&path(&format!("a-{a}.o")), &path(&format!("b-{b}.o")), "-o", &exe]);
            let out = run(&exe);
            let _ = std::fs::remove_file(&exe);
            out
        };
        for (side, src) in ["a", "b"].into_iter().zip(&sources) {
            compile(target, &[flags, &["-c", src, "-o", &path(&format!("{side}-clang.o"))]].concat());
            compile(target, &[flags, EMIT, &[src, "-o", &path(&format!("{side}.ll"))]].concat());
            for (i, level) in ALL_LEVELS.into_iter().enumerate() {
                forge_compile(&path(&format!("{side}.ll")), &path(&format!("{side}-forge{i}.o")), level);
            }
        }
        let want = link("clang", "clang");
        assert!(want.status.success() && !want.stdout.is_empty(), "seed {seed} {arch}: the clang build crashed: {want:?}");
        for (i, level) in ALL_LEVELS.iter().enumerate() {
            let forge = format!("forge{i}");
            assert_same(&format!("seed {seed} {arch} {level:?}"), &want, &link(&forge, &forge));
            // (Copies of one inline function by both compilers.)
            let (a, b) = if i % 2 == 0 { (&*forge, "clang") } else { ("clang", &*forge) };
            assert_same(&format!("seed {seed} {arch} {level:?}, {a} with {b}"), &want, &link(a, b));
        }
    }
}
