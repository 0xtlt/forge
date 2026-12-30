//! The function cache's keys leave out symbol IDs and the numbers in names
//! the compiler makes (`forge_ir::body_cache::BodyKey`). That is sound only
//! if no cached phase lets either choose its result, which these tests
//! check: they fill the cache from one program, compile the same program
//! with its symbols in another order and its generated names renumbered, and
//! do the work of every hit again (`BodyCacheOptions::verify`).

#[path = "common/shuffle.rs"]
mod shuffle;

use forge::ir::body_cache::{BodyCacheOptions, BodyCacheStats, with_body_cache_opts};
use forge::ir::{DataKind, Linkage, Module, merge_modules, parse::parse_module, verify::verify_module};
use forge_interp::progen;
use std::fmt::Write as _;
use std::path::PathBuf;

/// The targets, with the experimental ones when they are enabled.
fn triples() -> Vec<&'static str> {
    let mut all = vec![
        "x86_64-unknown-linux-gnu",
        "x86_64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "wasm32-unknown-unknown",
        "wasm32-wasip1",
    ];
    if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() == Ok("1") {
        all.extend(["x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu", "aarch64-pc-windows-msvc"]);
    }
    all
}

const VERIFY: BodyCacheOptions =
    BodyCacheOptions { allow_non_whole_program: true, allow_debug: false, min_funcs: 1, min_insts: 1, verify: true };

/// Compiles `m`, then `m` shuffled by each seed with the cache `m` left.
/// Every hit is checked in place; the object is compared with one made
/// without a cache. Returns the hits and lookups of the shuffled builds.
fn check(tag: &str, m: &Module, opts: &forge::CompileOptions, seeds: std::ops::Range<u64>) -> BodyCacheStats {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("stable-keys-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let build = |m: &Module, cache: Option<PathBuf>| {
        with_body_cache_opts(cache, VERIFY, || forge::compile_module(m.clone(), opts).unwrap_or_else(|e| panic!("{tag}: {e}")))
    };
    let mut total = BodyCacheStats::default();
    for seed in seeds {
        let cache = dir.join(format!("{seed}.bodies"));
        build(m, Some(cache.clone()));
        let other = shuffle::shuffled(m, seed);
        verify_module(&other).unwrap();
        let (warm, stats) = build(&other, Some(cache));
        assert!(warm == build(&other, None).0, "{tag}, seed {seed}: the cached object differs");
        for (sum, one) in [(&mut total.early, stats.early), (&mut total.bodies, stats.bodies), (&mut total.codegen, stats.codegen)] {
            sum.hits += one.hits;
            sum.misses += one.misses;
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
    total
}

fn options(triple: &str, opt_level: forge::OptLevel) -> forge::CompileOptions {
    forge::CompileOptions { triple: triple.to_string(), opt_level, verify: true, ..Default::default() }
}

/// Functions that name many symbols: tables of functions and constants with
/// numbered names, calls of the same few helpers from several blocks, and
/// blocks that end in one of four functions that do not return, alike but
/// for the constant they pass (what the backends merge).
fn program(functions: usize, seed: usize, ptr32: bool) -> Module {
    let (ptr, word) = if ptr32 { ("i32", 4) } else { ("i64", 8) };
    let mut ir = String::from(if ptr32 { "ptr32\n" } else { "" });
    for k in 0..4 {
        writeln!(ir, "decl @fail{k}({ptr}, i64) import noreturn cold").unwrap();
        writeln!(ir, "decl @help{k}({ptr}, i64) -> i64 import").unwrap();
        writeln!(ir, "data @word{k} export data align 8 = \"\\0{k}\\00\\00\\00\\00\\00\\00\\00\"").unwrap();
    }
    let table = |k: usize| (k * 7 + seed) % functions;
    for k in 0..functions {
        writeln!(ir, "data @__forge_alloc.{k} local rodata align 8 = \"message {:08}\"", k % 16).unwrap();
        let zeros = "\\00".repeat(3 * word);
        writeln!(
            ir,
            "data @__forge_alloc.{} local rodata align 8 = \"{zeros}\" reloc 0 @f{} reloc {word} @__forge_alloc.{} reloc {} @word{}",
            functions + k, table(k), table(k + 1), 2 * word, k % 4
        )
        .unwrap();
    }
    for k in 0..functions {
        let pick = |n: usize| (k * 13 + n * 5 + seed) % 4;
        writeln!(ir, "func @f{k}({ptr}, i64) -> i64 local {{\nblock0(p: {ptr}, x: i64):").unwrap();
        writeln!(ir, "  t = symbol_addr @__forge_alloc.{}\n  w = symbol_addr @word{}", functions + k, pick(0)).unwrap();
        writeln!(ir, "  q = load.{ptr} t+{word}\n  a0 = load.i64 w\n  s0 = iadd a0, x\n  jump block1(s0)").unwrap();
        for n in 1..=6 {
            let (at, bad) = (2 * n - 1, 2 * n);
            writeln!(ir, "block{at}(v{n}: i64):\n  k{n} = iconst.i64 {}\n  c{n} = icmp ult v{n}, k{n}", n * 40 + k % 3).unwrap();
            writeln!(ir, "  brif c{n}, block{bad}, block{}", 20 + n).unwrap();
            writeln!(ir, "block{bad}: cold\n  m{n} = symbol_addr @__forge_alloc.{}", (k + n % 3) % functions).unwrap();
            writeln!(ir, "  i{n} = iconst.i64 {}\n  call @fail{}(m{n}, i{n})\n  trap 1", n % 2, pick(n % 3)).unwrap();
            writeln!(ir, "block{}:\n  r{n} = call @help{}(q, v{n})\n  y{n} = bxor r{n}, x", 20 + n, pick(n)).unwrap();
            writeln!(ir, "  jump block{}(y{n})", 2 * n + 1).unwrap();
        }
        let callee = if k + 1 < functions { format!("  z = call @f{}(p, v7)\n", k + 1) } else { "  z = imul v7, x\n".into() };
        writeln!(ir, "block13(v7: i64):\n{callee}  return z\n}}").unwrap();
    }
    writeln!(ir, "func @main({ptr}, i64) -> i64 export {{\nblock0(p: {ptr}, x: i64):\n  r = call @f0(p, x)\n  return r\n}}").unwrap();
    let mut m = parse_module(&ir).unwrap();
    m.decls.whole_program = true;
    m.decls.unreachable_traps = true;
    m
}

fn assert_reused(tag: &str, stats: BodyCacheStats, percent: usize) {
    for (phase, s) in [("early", stats.early), ("bodies", stats.bodies), ("codegen", stats.codegen)] {
        assert!(s.total() > 0 && s.hits * 100 >= s.total() * percent, "{tag} {phase}: {} hits of {}", s.hits, s.total());
    }
}

/// On every target, a program whose symbols all moved is restored whole and
/// right.
#[test]
fn a_shuffled_program_hits_what_it_would_compile() {
    for triple in triples() {
        for (n, level) in [forge::OptLevel::O1, forge::OptLevel::O2, forge::OptLevel::O3].into_iter().enumerate() {
            let m = program(48, n, triple.starts_with("wasm32"));
            let tag = format!("{triple}-{level:?}");
            assert_reused(&tag, check(&tag, &m, &options(triple, level), 1..4), 60);
        }
    }
}

/// The same for random programs (`forge_interp::progen`), several merged.
#[test]
fn shuffled_random_programs_hit_what_they_would_compile() {
    let scale: u64 = std::env::var("FORGE_FUZZ_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    for (n, triple) in triples().into_iter().filter(|t| !t.starts_with("wasm32")).enumerate() {
        for round in 0..scale {
            let first = 100 * round + 10 * n as u64;
            let parts = (first..first + 6).map(|seed| {
                let mut m = progen::generate(seed, &progen::GenConfig::default()).module;
                for (f, body) in m.decls.funcs.iter_mut().zip(&mut m.bodies) {
                    if let Some(body) = body {
                        f.name = format!("s{seed}_{}", f.name);
                        body.name.clone_from(&f.name);
                    }
                }
                for (k, d) in m.decls.datas.iter_mut().enumerate().filter(|(_, d)| d.linkage != Linkage::Import) {
                    d.name = if d.linkage == Linkage::Local && d.kind == DataKind::ReadOnly { format!("__forge_alloc.{k}") } else { format!("s{seed}_{}", d.name) };
                }
                m.decls.rebuild_indices();
                m
            });
            let mut m = merge_modules(parts.collect());
            m.decls.whole_program = true;
            verify_module(&m).unwrap();
            let tag = format!("{triple}-progen{first}");
            assert_reused(&tag, check(&tag, &m, &options(triple, forge::OptLevel::O3), 1..3), 30);
        }
    }
}
