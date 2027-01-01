//! Binary-tree switch lowering on AArch64: zero duplicate pivot compares,
//! zero `b -> b` trampolines, and exact runtime results on native ARM64 across
//! sparse ASCII switches, mixed ranges, 64-bit boundary pivots, and block-arg
//! switches.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, Triple};

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let triple = if cfg!(target_os = "macos") { "aarch64-apple-darwin" } else { "aarch64-unknown-linux-gnu" };
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    let f = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(f.relocs.is_empty());
    f
}

fn words(code: &[u8]) -> Vec<u32> {
    assert_eq!(code.len() % 4, 0);
    code.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

/// Immediate value compared by `subs wzr/xzr, rn, #imm12{, lsl #12}` (`cmp rn, #imm`).
fn cmp_imm(w: u32) -> Option<u64> {
    // 32/64-bit SUBS (immediate) with Rd = 31 (WZR/XZR), sh in {0, 1}.
    if w & 0x7f80_001f == 0x7100_001f {
        let imm12 = u64::from((w >> 10) & 0xfff);
        let shift = if (w >> 22) & 1 != 0 { 12 } else { 0 };
        Some(imm12 << shift)
    } else {
        None
    }
}

/// Checks that no unconditional `b` branches directly to another unconditional `b`.
fn assert_no_b_trampolines(code: &[u8]) {
    let ws = words(code);
    for (i, &w) in ws.iter().enumerate() {
        if w & 0xfc00_0000 != 0x1400_0000 {
            continue;
        }
        let imm26 = ((w as i32) << 6) >> 6;
        let dst = i as isize + imm26 as isize;
        if dst >= 0 && (dst as usize) < ws.len() && dst as usize != i {
            let tw = ws[dst as usize];
            assert!(
                tw & 0xfc00_0000 != 0x1400_0000,
                "trampoline b at word {i} -> b at word {dst}: {ws:08x?}"
            );
        }
    }
}

fn probes(bits: u32, keys: impl Iterator<Item = u64>) -> Vec<u64> {
    let mask = u64::MAX >> (64 - bits);
    let mut v: Vec<u64> = (0..140)
        .chain([63, 64, 127, 128, 255, 256, 4095, 4096, 4097, 1 << 16, 1 << 31, 1 << 32, mask, mask >> 1, (mask >> 1) + 1])
        .collect();
    for k in keys {
        v.extend([k.wrapping_sub(1), k, k.wrapping_add(1), k ^ (1 << (bits - 1)), k.wrapping_add(32), k.wrapping_add(64)]);
    }
    for x in &mut v {
        *x &= mask;
    }
    v.sort_unstable();
    v.dedup();
    v
}

fn dirty(bits: u32, x: u64) -> u64 {
    if bits == 64 { x } else { x | 0xdead_beef_5a5a_a5a5 << bits }
}

fn dispatch_ir(bits: u32, cases: &[(u64, usize)], arms: usize) -> String {
    let ty = format!("i{bits}");
    let list: Vec<_> = cases.iter().map(|(k, a)| format!("{k}: block{}", a + 1)).collect();
    let mut ir = format!("func @f({ty}, i64) -> i64 export {{\nblock0(x: {ty}, y: i64):\n switch x, block{} [{}]\n", arms + 1, list.join(", "));
    for a in 1..=arms + 1 {
        writeln!(ir, "block{a}:\n k{a} = iconst.i64 {}\n z{a} = bxor y, y\n r{a} = iadd z{a}, k{a}\n return r{a}", a * 100).unwrap();
    }
    ir + "}\n"
}

type Runs = Vec<(CompiledFunction, Vec<(u64, u64)>)>;

fn run(name: &str, funcs: &Runs) {
    if !cfg!(target_arch = "aarch64") {
        return;
    }
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, cases)) in funcs.iter().enumerate() {
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = f.code.iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 2\n{sym}: .byte {}", bytes.join(",")).unwrap();
        writeln!(c, "uint64_t f{i}(uint64_t);\nstatic const uint64_t t{i}[][2] = {{").unwrap();
        for (x, y) in cases {
            writeln!(c, "{{{x}ull, {y}ull}},").unwrap();
        }
        writeln!(c, "}};").unwrap();
        writeln!(
            main,
            " for (int k = 0; k < {}; k++) {{ uint64_t y = f{i}(t{i}[k][0]); if (y != t{i}[k][1]) {{ bad = 1;\n\
             printf(\"f{i}(%llx) = %llx, not %llx\\n\", (unsigned long long)t{i}[k][0], (unsigned long long)y, (unsigned long long)t{i}[k][1]); }} }}",
            cases.len()
        )
        .unwrap();
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("a64-switch-tree-{name}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let built = Command::new("cc").arg("-w").arg(&s).arg(&o).arg("-o").arg(&exe).output().unwrap();
    assert!(built.status.success(), "cc failed: {}", String::from_utf8_lossy(&built.stderr));
    let out = Command::new(&exe).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}

#[test]
fn binary_tree_switches_have_no_duplicate_pivot_compares() {
    let mut all = Runs::new();
    let ascii_keys: [u64; 12] = (*b"!#&*<>[\\]_`~").map(u64::from);
    let ascii_cases: Vec<(u64, usize)> = ascii_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();

    for bits in [8, 16, 32, 64] {
        let f = compile(&dispatch_ir(bits, &ascii_cases, ascii_cases.len()));
        assert_no_b_trampolines(&f.code);
        let ws = words(&f.code);
        let cmps: Vec<u64> = ws.iter().filter_map(|&w| cmp_imm(w)).collect();
        for &k in &ascii_keys {
            assert_eq!(
                cmps.iter().filter(|&&c| c == k).count(),
                1,
                "bits={bits} key=0x{k:02x} compared != 1 time: cmps={cmps:x?}"
            );
        }
        assert_eq!(cmps.len(), ascii_keys.len(), "bits={bits} unexpected extra cmp: {cmps:x?}");
        let runs = probes(bits, ascii_keys.iter().copied())
            .into_iter()
            .map(|x| (dirty(bits, x), (ascii_cases.iter().find(|c| c.0 == x).map_or(ascii_cases.len(), |c| c.1) as u64 + 1) * 100))
            .collect();
        all.push((f, runs));
    }

    // 3-way sparse switch.
    let triple_keys: [u64; 3] = [10, 60, 120];
    let triple_cases: Vec<(u64, usize)> = triple_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    for bits in [8, 32, 64] {
        let f = compile(&dispatch_ir(bits, &triple_cases, 3));
        assert_no_b_trampolines(&f.code);
        let cmps: Vec<u64> = words(&f.code).iter().filter_map(|&w| cmp_imm(w)).collect();
        for &k in &triple_keys {
            assert_eq!(cmps.iter().filter(|&&c| c == k).count(), 1, "triple bits={bits} key={k}: {cmps:?}");
        }
        let runs = probes(bits, triple_keys.iter().copied())
            .into_iter()
            .map(|x| (dirty(bits, x), (triple_cases.iter().find(|c| c.0 == x).map_or(3, |c| c.1) as u64 + 1) * 100))
            .collect();
        all.push((f, runs));
    }

    // Mixed ranges and singletons.
    let mut mixed = Vec::new();
    for k in 0..=2 {
        mixed.push((k, 0));
    }
    mixed.push((10, 1));
    for k in 20..=25 {
        mixed.push((k, 2));
    }
    mixed.push((40, 3));
    for k in 60..=65 {
        mixed.push((k, 4));
    }
    mixed.push((90, 5));
    for k in 110..=115 {
        mixed.push((k, 6));
    }
    mixed.push((127, 7));
    for bits in [8, 16, 32, 64] {
        let f = compile(&dispatch_ir(bits, &mixed, 8));
        assert_no_b_trampolines(&f.code);
        let cmps: Vec<u64> = words(&f.code).iter().filter_map(|&w| cmp_imm(w)).collect();
        for k in [10u64, 40, 90, 127] {
            assert_eq!(cmps.iter().filter(|&&c| c == k).count(), 1, "mixed bits={bits} key={k}: {cmps:?}");
        }
        let runs = probes(bits, mixed.iter().map(|c| c.0))
            .into_iter()
            .map(|x| (dirty(bits, x), (mixed.iter().find(|c| c.0 == x).map_or(8, |c| c.1) as u64 + 1) * 100))
            .collect();
        all.push((f, runs));
    }

    // 64-bit boundary values including non-imm12 constants (4097, i64::MIN, i64::MAX, u64::MAX).
    let boundary_keys: [u64; 11] = [
        0,
        1,
        4095,
        4096,
        4097,
        0x7fff_ffff,
        0x8000_0000,
        1u64 << 40,
        i64::MAX as u64,
        i64::MIN as u64,
        u64::MAX,
    ];
    let boundary_cases: Vec<(u64, usize)> = boundary_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let f = compile(&dispatch_ir(64, &boundary_cases, boundary_cases.len()));
    assert_no_b_trampolines(&f.code);
    let runs = probes(64, boundary_keys.iter().copied())
        .into_iter()
        .map(|x| (x, (boundary_cases.iter().find(|c| c.0 == x).map_or(boundary_cases.len(), |c| c.1) as u64 + 1) * 100))
        .collect();
    all.push((f, runs));

    // Block-argument binary-tree switch (phi moves on pivot match, leaves, and default).
    let mut ir = String::from("func @f(i8, i64) -> i64 export {\nblock0(x: i8, y: i64):\n");
    for (i, _) in ascii_keys.iter().enumerate() {
        writeln!(ir, " k{i} = iconst.i64 {}", (i + 1) * 17).unwrap();
        writeln!(ir, " v{i} = bxor y, y").unwrap();
        writeln!(ir, " a{i} = iadd v{i}, k{i}").unwrap();
    }
    writeln!(ir, " kd = iconst.i64 999").unwrap();
    writeln!(ir, " vd = bxor y, y").unwrap();
    writeln!(ir, " ad = iadd vd, kd").unwrap();
    let list: Vec<_> = ascii_keys.iter().enumerate().map(|(i, &k)| format!("{k}: block1(a{i})")).collect();
    writeln!(ir, " switch x, block1(ad) [{}]", list.join(", ")).unwrap();
    writeln!(ir, "block1(res: i64):\n return res\n}}").unwrap();
    let f_args = compile(&ir);
    assert_no_b_trampolines(&f_args.code);
    let cmps: Vec<u64> = words(&f_args.code).iter().filter_map(|&w| cmp_imm(w)).collect();
    for &k in &ascii_keys {
        assert_eq!(cmps.iter().filter(|&&c| c == k).count(), 1, "block-arg key=0x{k:02x}: {cmps:x?}");
    }
    let arg_runs = probes(8, ascii_keys.iter().copied())
        .into_iter()
        .map(|x| {
            let want = ascii_keys.iter().position(|&k| k == x).map_or(999, |i| (i as u64 + 1) * 17);
            (dirty(8, x), want)
        })
        .collect();
    all.push((f_args, arg_runs));

    run("pivots", &all);
}

#[test]
fn dense_cluster_with_sparse_outlier_uses_jump_table() {
    let keys: Vec<u64> = [1, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 255].to_vec();
    let cases: Vec<(u64, usize)> = keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let f = compile(&dispatch_ir(8, &cases, cases.len()));
    assert_no_b_trampolines(&f.code);
    // Dense cluster [1..=20] uses a jump table instead of comparing all 17 keys.
    let cmps: Vec<u64> = words(&f.code).iter().filter_map(|&w| cmp_imm(w)).collect();
    assert!(cmps.len() <= 4, "expected dense cluster jump table with <=4 compares, got {cmps:x?}");
    let runs = (0u64..=255)
        .map(|x| (dirty(8, x), (cases.iter().find(|c| c.0 == x).map_or(cases.len(), |c| c.1) as u64 + 1) * 100))
        .collect();
    run("dense_cluster_outlier", &vec![(f, runs)]);
}

#[test]
fn dense_byte_switches_cover_the_full_byte_without_a_range_check() {
    let mut funcs = Vec::new();
    for (lo, hi, step) in [(0, 255, 0), (11, 198, 0), (0, 191, 6), (19, 255, 4)] {
        let cases: Vec<(u64, usize)> = (lo..=hi)
            .filter(|&k| step == 0 || k % step != 1)
            .enumerate()
            .map(|(i, k)| (k, i % 29))
            .collect();
        let with_arg = dispatch_ir(8, &cases, 29)
            .replace("switch x, block30 [", "switch x, block30(x) [")
            .replace("block30:", "block30(arg: i8):")
            .replace("z30 = bxor y, y", "z30 = uext.i64 arg");
        let f = compile(&with_arg);
        let code = words(&f.code);
        assert!(
            code.iter().take(6).all(|&w| cmp_imm(w).is_none()),
            "{:08x?}",
            &code[..6]
        );
        let runs = (0u64..=255)
            .map(|x| {
                (
                    dirty(8, x),
                    cases
                        .iter()
                        .find(|c| c.0 == x)
                        .map_or(3000 + x, |c| (c.1 as u64 + 1) * 100),
                )
            })
            .collect();
        funcs.push((f, runs));
    }
    // A wide selector with exclusively byte-sized keys must still
    // route values beyond 255 to the default.
    let cases: Vec<_> = (0u64..=191).map(|k| (k, k as usize % 29)).collect();
    let wide = compile(&dispatch_ir(16, &cases, 29));
    funcs.push((
        wide,
        [0u64, 191, 192, 254, 255, 256, 511, 65535]
            .into_iter()
            .map(|x| {
                (
                    dirty(16, x),
                    if x <= 191 { (x % 29 + 1) * 100 } else { 3000 },
                )
            })
            .collect(),
    ));
    run("dense_byte", &funcs);
}
