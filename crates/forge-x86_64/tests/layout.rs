//! Fewer jumps and shorter compares, after register allocation: the moves
//! of an edge block go before the conditional branch to it
//! (`src/emit/edge_hoist.rs`), blocks that end the same way share that end
//! (`src/emit/tail_merge.rs`), and an unsigned compare with the sign bit is
//! a `test` of the value with itself.
//!
//! The shape of the code is checked everywhere. The functions also run
//! (under Rosetta on an Apple host) where that is possible, against what
//! they compute.

mod common;

use std::borrow::Borrow;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, Triple};

/// The first function of `ir`, with the block order the optimizer's layout
/// would give it (the order of the text): the edge moves need the loops.
fn compile(ir: &str) -> CompiledFunction {
    compile_profiled(ir, None)
}

/// `compile`, with the profile's count for each block when there is one.
fn compile_profiled(ir: &str, counts: Option<&[u64]>) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let mut body = body.clone();
    body.emit_order = body.layout.clone();
    if let Some(counts) = counts {
        body.pgo_entry_count = Some(counts[0]);
        body.pgo_block_counts = counts.to_vec();
    }
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let f = isa.compile_function(&module.decls, &body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(f.relocs.is_empty());
    f
}

fn count(code: &[u8], bytes: &[u8]) -> usize {
    code.windows(bytes.len()).filter(|w| *w == bytes).count()
}

fn at(code: &[u8], bytes: &[u8]) -> usize {
    code.windows(bytes.len()).position(|w| w == bytes).unwrap_or_else(|| panic!("{bytes:02x?} in {code:02x?}"))
}

/// `jmp rel8` (no function here has that byte anywhere else: each test
/// checks it).
const JMP: u8 = 0xeb;

enum Run {
    /// `f(a, b) == want` for each `(a, b, want)`.
    Values(Vec<(u64, u64, u64)>),
    /// `f(buffer, x)` for each `(x, result, the four words of the buffer)`.
    Buffer(Vec<(u64, u64, [u64; 4])>),
}

/// Runs the functions (System V, two integer arguments, an integer result)
/// in one program. Quietly skipped without a C compiler for the target or
/// a way to run its programs.
fn run(name: &str, funcs: &[(impl Borrow<CompiledFunction>, Run)]) {
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, run)) in funcs.iter().enumerate() {
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = common::image(f.borrow()).iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
        writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);").unwrap();
        match run {
            Run::Values(cases) => {
                writeln!(c, "static const uint64_t t{i}[][3] = {{").unwrap();
                for (a, b, want) in cases {
                    writeln!(c, "{{{a}ull, {b}ull, {want}ull}},").unwrap();
                }
                writeln!(c, "}};").unwrap();
                writeln!(
                    main,
                    " for (int k = 0; k < {}; k++) {{ uint64_t y = f{i}(t{i}[k][0], t{i}[k][1]); if (y != t{i}[k][2]) {{ bad = 1;\n\
                     printf(\"f{i}(%llx, %llx) = %llx, not %llx\\n\", (long long)t{i}[k][0], (long long)t{i}[k][1], (long long)y, (long long)t{i}[k][2]); }} }}",
                    cases.len()
                )
                .unwrap();
            }
            Run::Buffer(cases) => {
                writeln!(c, "static const uint64_t t{i}[][6] = {{").unwrap();
                for (x, want, words) in cases {
                    writeln!(c, "{{{x}ull, {want}ull, {}ull, {}ull, {}ull, {}ull}},", words[0], words[1], words[2], words[3]).unwrap();
                }
                writeln!(c, "}};").unwrap();
                writeln!(
                    main,
                    " for (int k = 0; k < {}; k++) {{ uint64_t b[4] = {{~0ull, ~0ull, ~0ull, ~0ull}}; uint64_t y = f{i}((uint64_t)b, t{i}[k][0]);\n\
                     if (y != t{i}[k][1]) {{ bad = 1; printf(\"f{i}(%llx) = %llx, not %llx\\n\", (long long)t{i}[k][0], (long long)y, (long long)t{i}[k][1]); }}\n\
                     for (int w = 0; w < 4; w++) if (b[w] != t{i}[k][2 + w]) {{ bad = 1;\n\
                     printf(\"f{i}(%llx): word %d = %llx, not %llx\\n\", (long long)t{i}[k][0], w, (long long)b[w], (long long)t{i}[k][2 + w]); }} }}",
                    cases.len()
                )
                .unwrap();
            }
        }
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-layout-{name}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        return;
    };
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&o).arg("-o").arg(&exe).output();
    if built.is_ok_and(|b| b.status.success())
        && let Ok(out) = Command::new(&exe).output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    } else {
        eprintln!("x86-64 programs do not run here: {name} only compiled");
    }
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}

const NUMBERS: [u64; 10] = [0, 1, 4, 5, 6, 99, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x8000_0000_0000_0000];

fn pairs() -> impl Iterator<Item = (u64, u64)> {
    NUMBERS.into_iter().flat_map(|a| NUMBERS.into_iter().map(move |b| (a, b)))
}

/// 0: d = a * b; a `cc` b ? 2(d) : 1    1: s = a + 100; 2(s)
/// 2(v): v + d + a
fn diamond(cc: &str, taken_has_the_move: bool) -> CompiledFunction {
    let br = if taken_has_the_move { "block2(d), block1" } else { "block1, block2(d)" };
    compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n k = iconst.i64 100\n d = imul a, b\n c = icmp {cc} a, b\n brif c, {br}\n\
         block1:\n s = iadd a, k\n jump block2(s)\nblock2(v: i64):\n t = iadd v, d\n r = iadd t, a\n return r\n}}\n"
    ))
}

#[test]
fn the_moves_of_an_edge_go_before_the_branch_to_it() {
    // mov rcx, rdi; imul rcx, rsi; mov rax, rcx; cmp rdi, rsi; je 2;
    // lea rax, [rdi + 100]; 2: add rax, rcx; add rax, rdi; ret
    let eq = diamond("eq", true);
    let ult = diamond("ult", false);
    for f in [&eq, &ult] {
        // `v = d` is dead where `s` is computed: no block of its own, no
        // jump over the other side.
        assert_eq!(count(&f.code, &[JMP]), 0, "{:02x?}", f.code);
        assert!(at(&f.code, &[0x48, 0x89, 0xc8]) < at(&f.code, &[0x48, 0x39, 0xf7]), "{:02x?}", f.code);
    }
    let model = |taken: fn(u64, u64) -> bool| {
        pairs().map(|(a, b)| (a, b, (if taken(a, b) { a.wrapping_mul(b) } else { a.wrapping_add(100) }).wrapping_add(a.wrapping_mul(b)).wrapping_add(a))).collect()
    };
    // A loop: the moves of its back edge write what the exit reads (the
    // accumulator before the last step), and stay on the edge.
    // i = prev = 0, acc = x; do { i++; (acc, prev) = (acc * i + prev, acc) } while (i < n); acc + prev
    let lp = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(n: i64, x: i64):\n z = iconst.i64 0\n jump block1(z, x, z)\n\
         block1(i: i64, acc: i64, prev: i64):\n one = iconst.i64 1\n i2 = iadd i, one\n m = imul acc, i2\n nacc = iadd m, prev\n c = icmp ult i2, n\n brif c, block1(i2, nacc, acc), block2\n\
         block2:\n r = iadd nacc, acc\n return r\n}\n",
    );
    assert_eq!(count(&lp.code, &[JMP]), 1, "{:02x?}", lp.code);
    let steps = |n: u64, x: u64| {
        let (mut i, mut acc, mut prev) = (0u64, x, 0u64);
        loop {
            i += 1;
            (acc, prev) = (acc.wrapping_mul(i).wrapping_add(prev), acc);
            if i >= n {
                return acc.wrapping_add(prev);
            }
        }
    };
    let loops = [0u64, 1, 2, 3, 7].into_iter().flat_map(|n| NUMBERS.into_iter().map(move |x| (n, x, steps(n, x)))).collect();
    run("edges", &[(&eq, Run::Values(model(|a, b| a == b))), (&ult, Run::Values(model(|a, b| a >= b))), (&lp, Run::Values(loops))]);
}

/// 0: x < 5 ? 1 : 2    1: a = x + 5; `tail(a)`    2: b = x * 5; `tail(b)`
/// where the tail stores its argument at `p`, then `stores`, then goes to
/// block 3 (which returns the word at `p`) or returns `x`.
fn tails(stores: &str, join: bool) -> CompiledFunction {
    let end = if join { " jump block3\n" } else { " return x\n" };
    let last = if join { "block3:\n r = load.i64 p\n return r\n" } else { "" };
    compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(p: i64, x: i64):\n k = iconst.i64 5\n c = icmp ult x, k\n brif c, block1, block2\n\
         block1:\n a = iadd x, k\n store a, p\n{stores}{end}block2:\n b = imul x, k\n store b, p\n{stores}{end}{last}}}\n"
    ))
}

#[test]
fn blocks_that_end_the_same_way_share_that_end() {
    // `mov [rdi + 8], rsi` / `mov [rdi + 8], rax` (the second with `x` in
    // rax, for the functions that return it).
    let (x8, x8_ret) = ([0x48, 0x89, 0x77, 0x08], [0x48, 0x89, 0x47, 0x08]);
    // cmp rsi, 5; jae 2; lea rax, [rsi + 5]; jmp 3; 2: lea rax, [rsi + 4*rsi];
    // 3: mov [rdi], rax; mov [rdi + 8], rsi; mov qword [rdi + 16], 5; ...
    // The block before the join keeps the stores, the other one jumps to
    // them: the jump it had, to another place.
    let join = tails(" store x, p+8\n store k, p+16\n", true);
    assert_eq!((count(&join.code, &x8), count(&join.code, &[JMP])), (1, 1), "{:02x?}", join.code);
    // Returns: a jump more on one path, for three instructions and up.
    let short = tails(" store x, p+8\n", false);
    assert_eq!((count(&short.code, &x8_ret), count(&short.code, &[JMP])), (2, 0), "{:02x?}", short.code);
    let long = tails(" store x, p+8\n store k, p+16\n store x, p+24\n", false);
    assert_eq!((count(&long.code, &x8_ret), count(&long.code, &[JMP])), (1, 1), "{:02x?}", long.code);
    let first = |x: u64| if x < 5 { x + 5 } else { x.wrapping_mul(5) };
    let cases = |words: fn(u64, u64) -> [u64; 4], result: fn(u64, u64) -> u64| NUMBERS.into_iter().map(|x| (x, result(x, first(x)), words(x, first(x)))).collect();
    run(
        "tails",
        &[
            (&join, Run::Buffer(cases(|x, a| [a, x, 5, !0], |_, a| a))),
            (&short, Run::Buffer(cases(|x, a| [a, x, !0, !0], |x, _| x))),
            (&long, Run::Buffer(cases(|x, a| [a, x, 5, x], |x, _| x))),
        ],
    );
}

#[test]
fn an_unsigned_compare_with_the_sign_bit_is_a_test() {
    let set = |ty: &str, cc: &str, k: u64| {
        compile(&format!("func @f({ty}, i64) -> i64 export {{\nblock0(x: {ty}, y: i64):\n k = iconst.{ty} {k}\n c = icmp {cc} x, k\n r = uext.i64 c\n return r\n}}\n"))
    };
    // xor eax, eax; test edi, edi; sets al / setns al; ret
    let sets = |cc: u8| vec![0x31, 0xc0, 0x85, 0xff, 0x0f, cc, 0xc0, 0xc3];
    let (s, ns) = (0x98, 0x99);
    let mut all = Vec::new();
    for (cc, k, want, model) in [
        ("ugt", 0x7fff_ffffu64, s, (|x| x > 0x7fff_ffff) as fn(u32) -> bool),
        ("uge", 0x8000_0000, s, |x| x >= 0x8000_0000),
        ("ule", 0x7fff_ffff, ns, |x| x <= 0x7fff_ffff),
        ("ult", 0x8000_0000, ns, |x| x < 0x8000_0000),
    ] {
        let f = set("i32", cc, k);
        assert_eq!(f.code, sets(want), "{cc} {k:x}");
        all.push((f, Run::Values(NUMBERS.into_iter().map(|x| (x, 0, u64::from(model(x as u32)))).collect())));
    }
    // 64 bits: no constant in a register for the compare.
    // xor eax, eax; test rdi, rdi; setns al; ret
    let wide = set("i64", "ult", 1 << 63);
    assert_eq!(wide.code, [0x31, 0xc0, 0x48, 0x85, 0xff, 0x0f, ns, 0xc0, 0xc3]);
    all.push((wide, Run::Values(NUMBERS.into_iter().map(|x| (x, 0, u64::from(x < 1 << 63))).collect())));
    // The neighbors of the sign bit, and the signed compares, are compares.
    for (cc, k) in [("ugt", 0x7fff_fffeu64), ("ult", 0x8000_0001), ("uge", 0x7fff_ffff), ("ule", 0x8000_0000), ("sgt", 0x7fff_ffff), ("eq", 0x8000_0000)] {
        let f = set("i32", cc, k);
        assert_eq!(count(&f.code, &[0x85, 0xff]), 0, "{cc} {k:x}: {:02x?}", f.code);
    }
    // A branch: test rdi, rdi; js.
    let br = compile(
        "func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n k = iconst.i64 9223372036854775808\n c = icmp ult x, k\n brif c, block1, block2\n\
         block1:\n r = iadd x, y\n return r\nblock2:\n return y\n}\n",
    );
    assert_eq!(br.code[..5], [0x48, 0x85, 0xff, 0x78, br.code[4]], "{:02x?}", br.code);
    all.push((br, Run::Values(pairs().map(|(x, y)| (x, y, if x < 1 << 63 { x.wrapping_add(y) } else { y })).collect())));
    // `y + (x <u sign bit)` is not an add with the carry of a compare: the
    // test leaves no carry. xor eax, eax; test edi, edi; setns al; add rax, rsi; ret
    let carry = compile("func @f(i32, i64) -> i64 export {\nblock0(x: i32, y: i64):\n k = iconst.i32 2147483648\n c = icmp ult x, k\n z = uext.i64 c\n r = iadd y, z\n return r\n}\n");
    assert_eq!(carry.code, [0x31, 0xc0, 0x85, 0xff, 0x0f, ns, 0xc0, 0x48, 0x01, 0xf0, 0xc3]);
    all.push((carry, Run::Values(pairs().map(|(x, y)| (x, y, y.wrapping_add(u64::from((x as u32) < 0x8000_0000)))).collect())));
    run("sign", &all);
}

/// 0: x < y ? 1 : 2(x, y)    1: t = x + y; t < 7 ? 2(y, t) : 3
/// 2(a, b): a - b    3: t * x, or with `split`: t == x ? t * x : t ^ y
fn edges(split: bool, counts: Option<&[u64]>) -> CompiledFunction {
    let three = if split {
        " c3 = icmp eq t, x\n brif c3, block4, block5\nblock4:\n m = imul t, x\n return m\nblock5:\n e = bxor t, y\n return e\n"
    } else {
        " m = imul t, x\n return m\n"
    };
    compile_profiled(
        &format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n c = icmp ult x, y\n brif c, block1, block2(x, y)\n\
             block1:\n t = iadd x, y\n k = iconst.i64 7\n c1 = icmp ult t, k\n brif c1, block2(y, t), block3\n\
             block3:\n{three}block2(a: i64, b: i64):\n d = isub a, b\n return d\n}}\n"
        ),
        counts,
    )
}

#[test]
fn with_a_profile_the_colder_edge_block_goes_after_a_return() {
    // mov rdi, rsi; mov rsi, rax: the moves of the edge from block1 to
    // block2, rare by the profile. Without one they follow the branch and
    // block3 is a jump away; with it, block3 comes right after the branch
    // and the moves after its return, from where they fall into block2 or
    // jump to it.
    let (moves, imul) = ([0x48, 0x89, 0xf7, 0x48, 0x89, 0xc6], [0x48, 0x0f, 0xaf, 0xc7]);
    let mut all = Vec::new();
    for split in [false, true] {
        let counts: &[u64] = if split { &[1000, 990, 20, 980, 500, 480] } else { &[1000, 990, 20, 980] };
        let plain = edges(split, None);
        let profiled = edges(split, Some(counts));
        assert!(at(&plain.code, &moves) < at(&plain.code, &imul), "{:02x?}", plain.code);
        assert!(at(&profiled.code, &moves) > at(&profiled.code, &imul), "{:02x?}", profiled.code);
        assert_eq!(count(&plain.code, &[JMP]), 1, "{:02x?}", plain.code);
        assert_eq!(count(&profiled.code, &[JMP]), usize::from(split), "{:02x?}", profiled.code);
        let model = move |x: u64, y: u64| {
            if x >= y {
                return x.wrapping_sub(y);
            }
            let t = x.wrapping_add(y);
            if t < 7 {
                y.wrapping_sub(t)
            } else if !split || t == x {
                t.wrapping_mul(x)
            } else {
                t ^ y
            }
        };
        let cases = || Run::Values(pairs().chain([(0, 3), (1, 2), (0, 1 << 40)]).map(|(x, y)| (x, y, model(x, y))).collect());
        all.push((plain, cases()));
        all.push((profiled, cases()));
    }
    run("cold-edges", &all);
}
