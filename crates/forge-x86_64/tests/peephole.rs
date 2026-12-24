//! x86-64 peephole, layout, switch, low-mask, chars-loop, float-compare,
//! widening-mul, byte-rotate, and byte-SAD integration tests.

mod common;

use std::fmt::Write as _;

use common::{DARWIN, LINUX, WIN64, compile_for, compile_noreloc as compile, count, disasm_objdump, find, has, image, parse_verify, run_c_asm};
use forge_codegen::{CodegenContext, CompiledFunction, RelocKind, TargetIsa, Triple};
use forge_x86_64::X64Isa;

fn imm_q_stores(f: &CompiledFunction) -> usize { count(&f.code, &[0x48, 0xc7]) }
fn sse_stores(f: &CompiledFunction) -> usize { count(&f.code, &[0x0f, 0x11]) }
fn xorps(f: &CompiledFunction) -> usize { count(&f.code, &[0x0f, 0x57]) }
fn movzx(f: &CompiledFunction) -> usize { count(&f.code, &[0x0f, 0xb6]) }
fn word(i: usize) -> u64 { 0x1111_1111_1111_1111 * (i as u64 + 1) }
fn buffer(changes: &[(usize, u64)]) -> [u64; 8] {
    let mut b: [u64; 8] = std::array::from_fn(word);
    for &(i, v) in changes { b[i] = v; }
    b
}

#[derive(Clone)]
enum Run {
    Buffer([u64; 8], Option<u64>),
    Buffer4(Vec<(u64, u64, [u64; 4])>),
    Values(Vec<(u64, u64, u64)>),
    MemValues(Vec<(u64, u64, u64)>),
    OneArg(Vec<(u64, u64)>, u64),
    Bytes(Vec<(Vec<u8>, u64)>),
}

fn run(name: &str, funcs: &[(&CompiledFunction, Run)]) {
    let fptrs: Vec<&CompiledFunction> = funcs.iter().map(|(f, _)| *f).collect();
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (_, r)) in funcs.iter().enumerate() {
        match r {
            Run::Buffer(want, res) => {
                let list = want.iter().map(|w| format!("{w}ull")).collect::<Vec<_>>().join(",");
                writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);\nstatic const uint64_t w{i}[8] = {{{list}}};").unwrap();
                writeln!(main, " {{ uint64_t b[8]; for (int k=0;k<8;k++) b[k]=0x1111111111111111ull*(k+1);\n  uint64_t r=f{i}((uint64_t)b,(uint64_t)b);\n  for(int k=0;k<8;k++) if(b[k]!=w{i}[k]){{bad=1;printf(\"f{i}[%d]=%llx!=%llx\\n\",k,(long long)b[k],(long long)w{i}[k]);}}").unwrap();
                if let Some(rv) = res { writeln!(main, "  if(r!={rv}ull){{bad=1;printf(\"f{i}=%llx!=%llx\\n\",(long long)r,{rv}ull);}}").unwrap(); }
                writeln!(main, "  (void)r; }}").unwrap();
            }
            Run::Buffer4(cases) => {
                writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);\nstatic const uint64_t t{i}[][6] = {{").unwrap();
                for (x, want, w) in cases { writeln!(c, "{{{x}ull,{want}ull,{}ull,{}ull,{}ull,{}ull}},", w[0], w[1], w[2], w[3]).unwrap(); }
                writeln!(c, "}};").unwrap();
                writeln!(main, " for(int k=0;k<{};k++){{uint64_t b[4]={{~0ull,~0ull,~0ull,~0ull}};uint64_t y=f{i}((uint64_t)b,t{i}[k][0]);\n  if(y!=t{i}[k][1]){{bad=1;printf(\"f{i}(%llx)=%llx!=%llx\\n\",(long long)t{i}[k][0],(long long)y,(long long)t{i}[k][1]);}}\n  for(int w=0;w<4;w++) if(b[w]!=t{i}[k][2+w]){{bad=1;printf(\"f{i}(%llx)[%d]=%llx!=%llx\\n\",(long long)t{i}[k][0],w,(long long)b[w],(long long)t{i}[k][2+w]);}}}}", cases.len()).unwrap();
            }
            Run::Values(cases) => {
                writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);\nstatic const uint64_t t{i}[][3] = {{").unwrap();
                for (a, b, w) in cases { writeln!(c, "{{{a}ull,{b}ull,{w}ull}},").unwrap(); }
                writeln!(c, "}};").unwrap();
                writeln!(main, " for(int k=0;k<{};k++){{uint64_t y=f{i}(t{i}[k][0],t{i}[k][1]);if(y!=t{i}[k][2]){{bad=1;printf(\"f{i}(%llx,%llx)=%llx!=%llx\\n\",(long long)t{i}[k][0],(long long)t{i}[k][1],(long long)y,(long long)t{i}[k][2]);}}}}", cases.len()).unwrap();
            }
            Run::MemValues(cases) => {
                writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);\nstatic const uint64_t t{i}[][3] = {{").unwrap();
                for (a, b, w) in cases { writeln!(c, "{{{a}ull,{b}ull,{w}ull}},").unwrap(); }
                writeln!(c, "}};").unwrap();
                writeln!(main, " for(int k=0;k<{};k++){{uint64_t s=t{i}[k][0];uint64_t y=f{i}((uint64_t)&s,t{i}[k][1]);if(y!=t{i}[k][2]){{bad=1;printf(\"f{i}([%llx],%llx)=%llx!=%llx\\n\",(long long)t{i}[k][0],(long long)t{i}[k][1],(long long)y,(long long)t{i}[k][2]);}}}}", cases.len()).unwrap();
            }
            Run::OneArg(cases, second) => {
                writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);\nstatic const uint64_t t{i}[][2] = {{").unwrap();
                for (x, y) in cases { writeln!(c, "{{{x}ull,{y}ull}},").unwrap(); }
                writeln!(c, "}};").unwrap();
                writeln!(main, " for(int k=0;k<{};k++){{uint64_t y=f{i}(t{i}[k][0],{second}ull);if(y!=t{i}[k][1]){{bad=1;printf(\"f{i}(%llx)=%llx!=%llx\\n\",(long long)t{i}[k][0],(long long)y,(long long)t{i}[k][1]);}}}}", cases.len()).unwrap();
            }
            Run::Bytes(cases) => {
                writeln!(c, "uint64_t f{i}(const uint8_t *, uint64_t);").unwrap();
                for (k, (inp, want)) in cases.iter().enumerate() {
                    if inp.is_empty() {
                        writeln!(main, " {{uint8_t d=0;uint64_t y=f{i}(&d,0);if(y!={want}ull){{bad=1;printf(\"f{i}[{k}]=%llu!={want}\\n\",(unsigned long long)y);}}}}").unwrap();
                    } else {
                        let arr = inp.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(",");
                        writeln!(main, " {{static const uint8_t d[]={{{arr}}};uint64_t y=f{i}(d,{});if(y!={want}ull){{bad=1;printf(\"f{i}[{k}]=%llu!={want}\\n\",(unsigned long long)y);}}}}", inp.len()).unwrap();
                    }
                }
            }
        }
    }
    c.push_str(&main);
    c.push_str(" if (!bad) puts(\"ok\");\n return bad;\n}\n");
    run_c_asm(name, &fptrs, &c, &[]);
}

fn on_buffer(body: &str) -> CompiledFunction {
    compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(p: i64, q: i64):\n z = iconst.i64 0\n n = bxor p, p\n q2 = iadd q, n\n{body}}}\n"))
}

fn operands() -> Vec<(u64, u64)> {
    let v = [0u64, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 1 << 32, i64::MAX as u64, 1 << 63, u64::MAX - 1, u64::MAX];
    v.iter().flat_map(|&a| v.iter().map(move |&b| (a, b))).collect()
}

fn float_grid(f64: bool) -> Vec<u64> {
    if f64 {
        [0.0f64, -0.0, 1.0, -1.0, 20.0, 21600.0, 1e300, -2.5, f64::MIN_POSITIVE / 2.0, f64::INFINITY, f64::NEG_INFINITY]
            .iter().map(|v| v.to_bits()).chain([0x7ff8_0000_0000_0000, 0xfff8_0000_0000_0001, 0x7ff0_0000_0000_0001]).collect()
    } else {
        [0.0f32, -0.0, 1.0, -1.0, 20.0, 21600.0, 3e38, -2.5, f32::MIN_POSITIVE / 2.0, f32::INFINITY, f32::NEG_INFINITY]
            .iter().map(|v| u64::from(v.to_bits())).chain([0x7fc0_0000, 0xffc0_0001, 0x7f80_0001]).collect()
    }
}

fn float_select(f64: bool, cc: &str, x: u64, y: u64, a: u64, b: u64) -> u64 {
    let (lt, gt, le, ge) = if f64 {
        let (x, y) = (f64::from_bits(x), f64::from_bits(y)); (x < y, x > y, x <= y, x >= y)
    } else {
        let (x, y) = (f32::from_bits(x as u32), f32::from_bits(y as u32)); (x < y, x > y, x <= y, x >= y)
    };
    if match cc { "lt" => lt, "gt" => gt, "le" => le, "ge" => ge, _ => unreachable!() } { a } else { b }
}

fn float_fn(f64: bool, body: &str) -> CompiledFunction {
    let (ty, int) = if f64 { ("f64", "i64") } else { ("f32", "i32") };
    let narrow = if f64 { " ai = iadd a, z\n bi = iadd b, z\n" } else { " ai = trunc.i32 a\n bi = trunc.i32 b\n" };
    let widen = if f64 { " r = iadd ri, z\n" } else { " r = uext.i64 ri\n" };
    compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n z = iconst.i64 0\n{narrow} x = bitcast.{ty} ai\n y = bitcast.{ty} bi\n{body} ri = bitcast.{int} m\n{widen} return r\n}}\n"))
}

#[test]
fn scalar_updates_stack_addresses_and_dword_and() {
    // 1. Immediate scalar updates fold into memory operands.
    let inc = on_buffer(" x = load.i32 p+8\n one = iconst.i32 1\n y = iadd one, x\n store y, p+8\n return z\n");
    let ovw = on_buffer(" x = load.i32 p+8\n one = iconst.i32 1\n y = iadd x, one\n store z, p+8\n store y, p+8\n return z\n");
    let vol = on_buffer(" x = load.i32 volatile p+8\n one = iconst.i32 1\n y = iadd x, one\n store volatile y, p+8\n return z\n");
    let shr = on_buffer(" x = load.i32 p+8\n one = iconst.i32 1\n y = iadd x, one\n store y, p+8\n r = uext.i64 x\n return r\n");
    assert_eq!(count(&inc.code, &[0xff, 0x47, 8]), 1);
    for f in [&ovw, &vol, &shr] { assert_eq!(count(&f.code, &[0xff, 0x47, 8]), 0); }

    // 2. Scaled stack addresses use frame register directly.
    let st_idx = compile("func @f(i64, i64) -> i64 export {\n ss0 = slot 24 align 8\nblock0(index: i64, unused: i64):\n base = stack_addr ss0\n a = iconst.i64 11\n b = iconst.i64 13\n c = iconst.i64 15\n store a, base\n store b, base+8\n store c, base+16\n shift = iconst.i64 3\n scaled = ishl index, shift\n ptr = iadd base, scaled\n old = load.i64 ptr\n one = iconst.i64 1\n new = iadd old, one\n store new, ptr\n result = load.i64 ptr\n return result\n}");
    assert!(st_idx.code.windows(3).any(|w| w[0] == 0xff && matches!(w[1], 0x04 | 0x44 | 0x84) && matches!(w[2] & 0xc7, 0xc4 | 0xc5)));

    // 3. Masks clearing high word use 32-bit `and`.
    let mk = |bits: u64| compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, u: i64):\n m = iconst.i64 0x{bits:x}\n r = band x, m\n return r\n}}"));
    let (low, top32, wide) = (mk(0xfff), mk(0x8000_0003), mk(0xffff_ffff_0000_0003));
    for f in [&low, &top32] {
        assert!(f.code.contains(&0x25) || has(&f.code, &[0x81, 0xe0]));
        assert_eq!(count(&f.code, &[0x48, 0x25]) + count(&f.code, &[0x48, 0x81]), 0);
    }

    let upd = buffer(&[(1, word(1) + 1)]);
    run("updates-idx-and", &[
        (&inc, Run::Buffer(upd, Some(0))), (&ovw, Run::Buffer(buffer(&[(1, (word(1) as u32 + 1) as u64)]), Some(0))),
        (&vol, Run::Buffer(upd, Some(0))), (&shr, Run::Buffer(upd, Some(word(1) as u32 as u64))),
        (&st_idx, Run::Values(vec![(0, 0, 12), (1, 0, 14), (2, 0, 16)])),
        (&low, Run::Values(vec![(u64::MAX, 0, 0xfff), (0xffff_ffff_1234_565a, 0, 0x65a)])),
        (&top32, Run::Values(vec![(u64::MAX, 0, 0x8000_0003), (0xffff_ffff_7fff_ffff, 0, 3)])),
        (&wide, Run::Values(vec![(u64::MAX, 0, 0xffff_ffff_0000_0003)])),
    ]);
}

#[test]
fn zero_store_merging_and_barriers() {
    let up = on_buffer(" store z, p+8\n store z, p+16\n return z\n");
    let down = on_buffer(" store z, p+16\n store z, p+8\n return z\n");
    let two = on_buffer(" store z, p\n store z, p+8\n store z, p+24\n store z, p+32\n return z\n");
    for f in [&up, &down] { assert_eq!((imm_q_stores(f), sse_stores(f), xorps(f)), (0, 1, 1)); }
    assert_eq!((imm_q_stores(&two), sse_stores(&two), xorps(&two)), (0, 2, 1));
    let singles = on_buffer(" z4 = iconst.i32 0\n store z, p+8\n store z, p+16\n store z, p+40\n store z4, p+52\n return z\n");
    assert_eq!((imm_q_stores(&singles), sse_stores(&singles), xorps(&singles)), (0, 3, 1));
    assert_eq!(count(&singles.code, &[0xf2, 0x0f, 0x11]) + count(&singles.code, &[0xf3, 0x0f, 0x11]), 2);
    let apart = on_buffer(" k = iconst.i64 7\n store z, p+8\n store k, p+32\n store z, p+16\n return z\n");
    assert_eq!((sse_stores(&apart), xorps(&apart)), (1, 1));
    let slots = compile("func @f(i64, i64) -> i64 export {\n ss0 = slot 32 align 8\n ss1 = slot 8 align 8\nblock0(p: i64, q: i64):\n z = iconst.i64 0\n k = iconst.i64 9\n a = stack_addr ss0\n b = stack_addr ss1\n store z, a\n store k, b\n store z, a+8\n store z, a+16\n store z, a+24\n store k, a+8\n x = load.i64 a\n y = load.i64 a+8\n w = load.i64 a+24\n v = load.i64 b\n r0 = iadd x, y\n r1 = iadd r0, w\n r = iadd r1, v\n return r\n}\n");
    assert_eq!((sse_stores(&slots), xorps(&slots)), (2, 1));
    for body in [" store z, p+8\n store z, p+24\n return z\n", " store z, p+8\n return z\n", " z4 = iconst.i32 0\n store z4, p+8\n store z4, p+12\n return z\n", " k = iconst.i64 1\n store k, p+8\n store k, p+16\n return z\n"] {
        let f = on_buffer(body);
        assert_eq!((sse_stores(&f), xorps(&f)), (0, 0), "{body}");
    }
    let overlap = on_buffer(" k = iconst.i32 2147483647\n store z, p+8\n store k, p+12\n store z, p+16\n return z\n");
    let alias = on_buffer(" k = iconst.i64 5\n store z, p+8\n store k, q2+8\n store z, p+16\n return z\n");
    let load = on_buffer(" store z, p+8\n v = load.i64 p+8\n store z, p+16\n return v\n");
    let load_alias = on_buffer(" store z, p+8\n v = load.i64 q2+8\n store z, p+16\n return v\n");
    let atomic_bar = on_buffer(" k = iconst.i64 3\n o = iconst.i64 40\n a = iadd q2, o\n store z, p+8\n atomic_store release k, a\n store z, p+16\n return z\n");
    for f in [&overlap, &alias, &load, &load_alias, &atomic_bar] {
        assert!((sse_stores(f), xorps(f)) == (0, 0) && imm_q_stores(f) >= 2);
    }
    let rebase = compile("func @f(i64, i64) -> i64 export {\nblock0(p: i64, q: i64):\n z = iconst.i64 0\n k = iconst.i64 8\n store z, p+8\n p2 = iadd p, k\n store z, p2+16\n return z\n}\n");
    assert_eq!((sse_stores(&rebase), xorps(&rebase)), (0, 0));
    let vol = on_buffer(" store volatile z, p+8\n store volatile z, p+16\n store z, p+32\n store z, p+40\n return z\n");
    let vol_bar = on_buffer(" store z, p+8\n store volatile z, p+32\n store z, p+16\n return z\n");
    let at_pair = on_buffer(" k = iconst.i64 8\n a = iadd p, k\n b = iadd a, k\n atomic_store relaxed z, a\n atomic_store relaxed z, b\n return z\n");
    assert_eq!((sse_stores(&vol), xorps(&vol)), (1, 1));
    assert_eq!((imm_q_stores(&vol_bar), sse_stores(&vol_bar)), (2, 0));
    assert_eq!((sse_stores(&at_pair), xorps(&at_pair)), (0, 0));

    // Zero stores must not merge across AVX memory ops.
    let hdr = "func @f(i64, i64) -> i64 export target_features \"avx2\" {\nblock0(p: i64, q: i64):\n z = iconst.i64 0\n";
    let avx_st = compile(&format!("{hdr} w = load.v256 q+32\n store z, p\n h = vhalf.hi w\n store h, p\n store z, p+8\n return z\n}}\n"));
    let avx_alu = compile(&format!("{hdr} a = load.v256 q+32\n store z, p\n b = load.v256 p\n s = viadd.i64x4 a, b\n store z, p+8\n store s, q+32\n return z\n}}\n"));
    let avx_ins = compile(&format!("{hdr} lo = load.v128 q+32\n store z, p\n hi = load.v128 p\n w = vconcat lo, hi\n store z, p+8\n store w, q+32\n return z\n}}\n"));
    for f in [&avx_st, &avx_alu, &avx_ins] { assert_eq!((sse_stores(f), imm_q_stores(f)), (0, 2)); }
    let w = word;
    run("zero-stores", &[
        (&up, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))), (&down, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))),
        (&two, Run::Buffer(buffer(&[(0, 0), (1, 0), (3, 0), (4, 0)]), Some(0))),
        (&singles, Run::Buffer(buffer(&[(1, 0), (2, 0), (5, 0), (6, w(6) & 0xffff_ffff)]), Some(0))),
        (&apart, Run::Buffer(buffer(&[(1, 0), (2, 0), (4, 7)]), Some(0))), (&slots, Run::Buffer(buffer(&[]), Some(18))),
        (&overlap, Run::Buffer(buffer(&[(1, 0x7fff_ffff_0000_0000), (2, 0)]), Some(0))),
        (&alias, Run::Buffer(buffer(&[(1, 5), (2, 0)]), Some(0))), (&load, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))),
        (&load_alias, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))),
        (&atomic_bar, Run::Buffer(buffer(&[(1, 0), (2, 0), (5, 3)]), Some(0))),
        (&rebase, Run::Buffer(buffer(&[(1, 0), (3, 0)]), Some(0))),
        (&vol, Run::Buffer(buffer(&[(1, 0), (2, 0), (4, 0), (5, 0)]), Some(0))),
        (&vol_bar, Run::Buffer(buffer(&[(1, 0), (2, 0), (4, 0)]), Some(0))), (&at_pair, Run::Buffer(buffer(&[(1, 0), (2, 0)]), Some(0))),
        (&avx_st, Run::Buffer(buffer(&[(0, w(6)), (1, 0)]), Some(0))),
        (&avx_alu, Run::Buffer(buffer(&[(0, 0), (1, 0), (4, w(4)), (5, w(5).wrapping_add(w(1))), (6, w(6).wrapping_add(w(2))), (7, w(7).wrapping_add(w(3)))]), Some(0))),
        (&avx_ins, Run::Buffer(buffer(&[(0, 0), (1, 0), (4, w(4)), (5, w(5)), (6, 0), (7, w(1))]), Some(0))),
    ]);
}

#[test]
fn setcc_three_way_unsigned_halves_carry_and_narrow_tests() {
    let ops = operands();
    let mut funcs = Vec::new();
    let preds: [(&str, fn(u64, u64) -> bool); 10] = [
        ("eq", |a, b| a == b), ("ne", |a, b| a != b), ("slt", |a, b| (a as i64) < b as i64), ("sle", |a, b| a as i64 <= b as i64),
        ("sgt", |a, b| a as i64 > b as i64), ("sge", |a, b| a as i64 >= b as i64), ("ult", |a, b| a < b), ("ule", |a, b| a <= b),
        ("ugt", |a, b| a > b), ("uge", |a, b| a >= b),
    ];
    for (cc, pred) in preds {
        let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n c = icmp {cc} a, b\n r = uext.i64 c\n return r\n}}\n"));
        assert_eq!(movzx(&f), 0, "{cc}");
        funcs.push((f, Run::Values(ops.iter().map(|&(a, b)| (a, b, u64::from(pred(a, b)))).collect())));
        let f2 = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n c = icmp {cc} a, b\n s = select c, a, b\n e = uext.i64 c\n t = iadd s, e\n u = bxor t, a\n r = iadd u, b\n return r\n}}\n"));
        funcs.push((f2, Run::Values(ops.iter().map(|&(a, b)| (a, b, ((if pred(a, b) { a } else { b }).wrapping_add(u64::from(pred(a, b))) ^ a).wrapping_add(b))).collect())));
    }
    let floats = [0.0f64, -0.0, 1.5, -1.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 3.0e300];
    let fpreds: [(&str, fn(f64, f64) -> bool); 8] = [
        ("eq", |a, b| a == b), ("ne", |a, b| a != b), ("lt", |a, b| a < b), ("le", |a, b| a <= b),
        ("gt", |a, b| a > b), ("ge", |a, b| a >= b), ("ord", |a, b| !a.is_nan() && !b.is_nan()), ("uno", |a, b| a.is_nan() || b.is_nan()),
    ];
    for (cc, pred) in fpreds {
        let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n x = bitcast.f64 a\n y = bitcast.f64 b\n c = fcmp {cc} x, y\n r = uext.i64 c\n return r\n}}\n"));
        assert_eq!(movzx(&f), 0, "{cc}");
        funcs.push((f, Run::Values(floats.iter().flat_map(|&a| floats.iter().map(move |&b| (a.to_bits(), b.to_bits(), u64::from(pred(a, b))))).collect())));
    }
    // Three-way compare (`sbb r32, 0`).
    let sbb0 = |f: &CompiledFunction| f.code.windows(3).filter(|w| w[0] == 0x83 && w[1] & 0xf8 == 0xd8 && w[2] == 0).count();
    for (ty, gt, lt, carry) in [("i32", "ugt", "ult", true), ("i8", "ugt", "ult", true), ("i32", "sgt", "slt", false)] {
        let mid = if ty == "i8" { " d = isub g, l\n" } else { " x = uext.i32 g\n y = uext.i32 l\n d = isub x, y\n" };
        let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n g = icmp {gt} a, b\n l = icmp {lt} a, b\n{mid} r = sext.i64 d\n return r\n}}\n"));
        assert_eq!(sbb0(&f), usize::from(carry), "{ty} {gt}");
        funcs.push((f, Run::Values(ops.iter().map(|&(a, b)| (a, b, (if carry { a.cmp(&b) } else { (a as i64).cmp(&(b as i64)) }) as i64 as u64)).collect())));
    }
    // Comparing unsigned halves.
    for (cc, pred) in [("ult", (|a, b| a < b) as fn(u64, u64) -> bool), ("ule", |a, b| a <= b), ("ugt", |a, b| a > b), ("uge", |a, b| a >= b)] {
        let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n n = iconst.i64 32\n x = ushr a, n\n y = ushr b, n\n u = trunc.i32 a\n v = trunc.i32 b\n t = icmp eq y, x\n hi = icmp {cc} x, y\n lo = icmp {cc} u, v\n c = select t, lo, hi\n r = uext.i64 c\n return r\n}}\n"));
        funcs.push((f, Run::Values(ops.iter().map(|&(a, b)| (a, b, u64::from(pred(a, b)))).collect())));
    }
    // Adding unsigned compare preserves carry order.
    for (a, b) in [(0, 1), (1, 0), (0, 0)] {
        let (av, bv) = (word(a) as u32, word(b) as u32);
        for (cc, bit) in [("ult", av < bv), ("uge", av >= bv), ("ugt", av > bv), ("ule", av <= bv)] {
            let f = on_buffer(&format!(" a = load.i32 p+{}\n b = load.i32 p+{}\n c = icmp {cc} a, b\n f = uext.i64 c\n base = uext.i64 b\n r = iadd base, f\n return r\n", 8 * a, 8 * b));
            funcs.push((f, Run::Buffer(buffer(&[]), Some(u64::from(bv) + u64::from(bit)))));
        }
    }
    // Narrow tested zero-extensions drop `movzx` iff unsigned.
    let xs = [0u64, 1, 0x7f, 0x80, 0xff, 0x100, 0x7fff, 0x8000, 0xffff, 0x1_0000, 0xdead_beef_0000_ff00, 0xffff_ffff_ffff_ff80, u64::MAX, 0x1234_5678_9abc_de01];
    for (ty, cc, k, narrow, model) in [
        ("i8", "eq", 0u64, true, (|x| x as u8 == 0) as fn(u64) -> bool), ("i8", "ne", 0, true, |x| x as u8 != 0),
        ("i8", "ult", 200, true, |x| (x as u8) < 200), ("i8", "ugt", 0x7f, true, |x| x as u8 > 0x7f),
        ("i16", "uge", 0x8000, true, |x| x as u16 >= 0x8000), ("i8", "slt", 100, false, |x| ((x as u8) as i32) < 100),
        ("i8", "sgt", 0, false, |x| ((x as u8) as i32) > 0),
    ] {
        let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n x = trunc.{ty} a\n z = uext.i32 x\n k = iconst.i32 {k}\n c = icmp {cc} z, k\n brif c, block1, block2\nblock1:\n o = iconst.i64 11\n return o\nblock2:\n t = iconst.i64 22\n return t\n}}\n"));
        assert_eq!(count(&f.code, &[0x0f, 0xb6]) + count(&f.code, &[0x0f, 0xb7]) == 0, narrow, "{ty} {cc} {k}");
        funcs.push((f, Run::Values(xs.iter().map(|&x| (x, 0, if model(x) { 11 } else { 22 })).collect())));
    }
    let kept_ext = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n x = trunc.i8 a\n z = uext.i32 x\n k = iconst.i32 0\n c = icmp eq z, k\n brif c, block1, block2\nblock1:\n o = iconst.i64 11\n return o\nblock2:\n w = uext.i64 z\n return w\n}\n");
    assert_eq!(movzx(&kept_ext), 1);
    funcs.push((kept_ext, Run::Values([0u64, 1, 0x100, 0xff, 0xdead_beef_0000_ff00].iter().map(|&x| (x, 0, if x as u8 == 0 { 11 } else { u64::from(x as u8) })).collect())));
    let refs: Vec<_> = funcs.iter().map(|(f, r)| (f, r.clone())).collect();
    run("cmp-setcc-carry", &refs);
}

#[test]
fn dword_and_flags_and_register_rmw_folding() {
    let join_band = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n m = iconst.i64 3\n a = iconst.i64 11\n b = iconst.i64 29\n c = iconst.i64 100\n d = iconst.i64 200\n k = band x, m\n s0 = select k, a, b\n s1 = select k, c, d\n t = iadd s0, s1\n r = iadd t, y\n return r\n}");
    let join_icmp = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n m = iconst.i64 3\n z = iconst.i64 0\n a = iconst.i64 11\n b = iconst.i64 29\n c = iconst.i64 100\n d = iconst.i64 200\n k = band x, m\n cond = icmp eq k, z\n s0 = select cond, b, a\n s1 = select cond, d, c\n t = iadd s0, s1\n r = iadd t, y\n return r\n}");
    let shared_and = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n m = iconst.i64 3\n a = iconst.i64 11\n b = iconst.i64 29\n k = band x, m\n s = select k, a, b\n t = iadd s, k\n r = iadd t, y\n return r\n}");
    let sign_bit = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n m = iconst.i64 2147483651\n z = iconst.i64 0\n k = band x, m\n neg = icmp slt k, z\n a = iconst.i64 1000\n s = select neg, a, y\n r = iadd s, k\n return r\n}");
    let has_testb = |f: &CompiledFunction| has(&f.code, &[0xa8, 0x03]) || f.code.windows(3).any(|w| w[0] == 0xf6 && (w[1] & 0x38) == 0 && w[2] == 0x03);
    for f in [&join_band, &join_icmp] { assert!(has_testb(f) && !has(&f.code, &[0x48, 0x85])); }
    assert!(!has(&shared_and.code, &[0x48, 0x85]) && has(&sign_bit.code, &[0x48, 0x85]));

    // Register scalar RMW folding.
    let mk_reg = |body: &str| compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(p: i64, by: i64):\n{body} return by\n}}\n"));
    let sq = mk_reg(" x = load.i64 p\n y = iadd x, by\n store y, p\n");
    let rect = mk_reg(" x0 = load.i64 p\n y0 = iadd x0, by\n store y0, p\n x1 = load.i64 p+8\n y1 = bxor x1, by\n store y1, p+8\n");
    let multi = mk_reg(" a = load.i64 p\n a1 = iadd by, a\n store a1, p\n b = load.i64 p+8\n b1 = isub b, by\n store b1, p+8\n c = load.i64 p+16\n c1 = band c, by\n store c1, p+16\n d = load.i64 p+24\n d1 = bor d, by\n store d1, p+24\n by32 = trunc.i32 by\n e = load.i32 p+32\n e1 = iadd e, by32\n store e1, p+32\n by8 = trunc.i8 by\n g = load.i8 p+40\n g1 = bxor g, by8\n store g1, p+40\n");
    let rev = mk_reg(" x = load.i64 p\n y = isub by, x\n store y, p\n");
    let sub16 = mk_reg(" by16 = trunc.i16 by\n x = load.i16 p+2\n y = isub x, by16\n store y, p+2\n");
    let comm2 = mk_reg(" x = load.i64 p\n store by, p+8\n y = load.i64 p\n z = iadd x, y\n store z, p\n");
    let vol = mk_reg(" x = load.i64 volatile p\n y = iadd x, by\n store y, p\n");
    assert_eq!(count(&sq.code, &[0x48, 0x01, 0x37]), 1);
    assert_eq!((count(&rect.code, &[0x48, 0x01, 0x37]), count(&rect.code, &[0x48, 0x31, 0x77, 0x08])), (1, 1));
    assert_eq!((count(&multi.code, &[0x48, 0x29, 0x77, 0x08]), count(&multi.code, &[0x48, 0x21, 0x77, 0x10]), count(&multi.code, &[0x48, 0x09, 0x77, 0x18])), (1, 1, 1));
    assert_eq!((count(&rev.code, &[0x48, 0x29, 0x37]), count(&vol.code, &[0x48, 0x01, 0x37]), count(&sub16.code, &[0x66, 0x29, 0x77, 0x02])), (0, 0, 1));
    assert!(comm2.code.windows(3).any(|w| w[0] == 0x48 && w[1] == 0x01 && (w[2] & 0xc7) == 0x07));

    let with_by = |body: &str| compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(p: i64, q: i64):\n by = load.i64 p+56\n{body} return by\n}}\n"));
    let by = word(7);
    let (r_sq, r_rect, r_multi, r_rev, r_sub16, r_comm2, r_vol) = (
        with_by(" x = load.i64 p\n y = iadd x, by\n store y, p\n"),
        with_by(" x0 = load.i64 p\n y0 = iadd x0, by\n store y0, p\n x1 = load.i64 p+8\n y1 = bxor x1, by\n store y1, p+8\n"),
        with_by(" a = load.i64 p\n a1 = iadd by, a\n store a1, p\n b = load.i64 p+8\n b1 = isub b, by\n store b1, p+8\n c = load.i64 p+16\n c1 = band c, by\n store c1, p+16\n d = load.i64 p+24\n d1 = bor d, by\n store d1, p+24\n by32 = trunc.i32 by\n e = load.i32 p+32\n e1 = iadd e, by32\n store e1, p+32\n by8 = trunc.i8 by\n g = load.i8 p+40\n g1 = bxor g, by8\n store g1, p+40\n"),
        with_by(" x = load.i64 p\n y = isub by, x\n store y, p\n"),
        with_by(" by16 = trunc.i16 by\n x = load.i16 p+2\n y = isub x, by16\n store y, p+2\n"),
        with_by(" x = load.i64 p\n store by, p+8\n y = load.i64 p\n z = iadd x, y\n store z, p\n"),
        with_by(" x = load.i64 volatile p\n y = iadd x, by\n store y, p\n"),
    );
    let xs = [0u64, 1, 2, 3, 4, 7, 0x8000_0000, 0x8000_0003, u64::MAX];
    let jc: Vec<_> = xs.iter().map(|&x| (x, 5, if x & 3 != 0 { 111 } else { 229 } + 5)).collect();
    run("flags-rmw", &[
        (&join_band, Run::Values(jc.clone())), (&join_icmp, Run::Values(jc)),
        (&shared_and, Run::Values(xs.iter().map(|&x| (x, 5, (if x & 3 != 0 { 11 } else { 29 }) + (x & 3) + 5)).collect())),
        (&sign_bit, Run::Values(xs.iter().map(|&x| (x, 5, 5 + (x & 0x8000_0003))).collect())),
        (&r_sq, Run::Buffer(buffer(&[(0, word(0).wrapping_add(by))]), Some(by))),
        (&r_rect, Run::Buffer(buffer(&[(0, word(0).wrapping_add(by)), (1, word(1) ^ by)]), Some(by))),
        (&r_multi, Run::Buffer(buffer(&[
            (0, word(0).wrapping_add(by)), (1, word(1).wrapping_sub(by)), (2, word(2) & by), (3, word(3) | by),
            (4, (word(4) & !0xffff_ffff) | ((word(4) as u32).wrapping_add(by as u32) as u64)), (5, word(5) ^ (by & 0xff)),
        ]), Some(by))),
        (&r_rev, Run::Buffer(buffer(&[(0, by.wrapping_sub(word(0)))]), Some(by))),
        (&r_sub16, Run::Buffer(buffer(&[(0, (word(0) & !0xffff_0000) | ((((word(0) >> 16) as u16).wrapping_sub(by as u16) as u64) << 16))]), Some(by))),
        (&r_comm2, Run::Buffer(buffer(&[(0, word(0).wrapping_add(word(0))), (1, by)]), Some(by))),
        (&r_vol, Run::Buffer(buffer(&[(0, word(0).wrapping_add(by))]), Some(by))),
    ]);
}

#[test]
fn alignment_cold_joins_and_phase_pinning() {
    let tiny4 = compile("func @f(i64, i64) export {\nblock0(p: i64, by: i64):\n x = load.i64 p\n y = iadd x, by\n store y, p\n return\n}");
    let tiny8 = compile("func @f(i64) -> i64 export {\nblock0(p: i64):\n x = load.i64 p\n y = imul x, x\n return y\n}");
    let tiny9 = compile("func @f(i64) -> i64 export {\nblock0(p: i64):\n x = load.i64 p\n y = load.i64 p+8\n z = imul x, y\n return z\n}");
    assert_eq!((tiny4.code.len(), tiny4.align, tiny8.code.len(), tiny8.align, tiny9.code.len(), tiny9.align), (4, 4, 8, 8, 9, 16));

    let tight = compile("func @f(i64, i64) -> i64 export {\nblock0(n: i64, seed: i64):\n z = iconst.i64 0\n jump block1(z, seed)\nblock1(i: i64, acc: i64):\n c = icmp ult i, n\n brif c, block2, block3\nblock2:\n k = iconst.i64 3\n t = imul i, k\n acc1 = bxor acc, t\n one = iconst.i64 1\n i1 = iadd i, one\n jump block1(i1, acc1)\nblock3:\n return acc\n}");
    let larger = compile("func @f(i64, i64) -> i64 export {\nblock0(n: i64, seed: i64):\n z = iconst.i64 0\n jump block1(z, seed)\nblock1(i: i64, acc: i64):\n c = icmp ult i, n\n brif c, block2, block3\nblock2:\n k1 = iconst.i64 0x9e3779b97f4a7c15\n k2 = iconst.i64 0xbf58476d1ce4e5b9\n t1 = imul i, k1\n t2 = bxor acc, t1\n t3 = imul t2, k2\n t4 = iadd t3, i\n t5 = imul t4, k1\n t6 = bxor t5, t2\n t7 = imul t6, k2\n t8 = iadd t7, t3\n one = iconst.i64 1\n i1 = iadd i, one\n jump block1(i1, t8)\nblock3:\n return acc\n}");
    let small = |len: usize| if len <= 64 { (len as u32).next_power_of_two().clamp(16, 64) } else { 16 };
    assert_eq!((tight.align, larger.align), (small(tight.code.len()).max(32), small(larger.code.len())));
    let back_edge = |code: &[u8], first: bool| -> (usize, usize) {
        let mut it = code.windows(2).enumerate()
            .filter(|(_, w)| matches!(w[0], 0x70..=0x7f | 0xeb) && (w[1] as i8) < 0)
            .filter_map(|(i, w)| (i + 2).checked_sub((w[1] as i8).unsigned_abs() as usize).map(|h| (h, i + 2)));
        (if first { it.next() } else { it.next_back() }).expect("no backedge")
    };
    let has_nop = |s: &[u8]| s.contains(&0x90) || has(s, &[0x0f, 0x1f]);
    assert_eq!(back_edge(&tight.code, false).0 % 32, 0);
    let (lh, le) = back_edge(&larger.code, false);
    assert!(lh % 16 == 0 && le - lh > 32);

    // Cold and call_sink joins inside a loop get zero NOPs.
    let cold_join = compile("func @f(i64, i64) -> i64 export {\nblock0(n: i64, seed: i64):\n z = iconst.i64 0\n jump block1(z, seed)\nblock1(i: i64, acc: i64):\n c = icmp ult i, n\n brif c, block2, block5\nblock2:\n m = iconst.i64 7\n rem = band i, m\n hit = icmp eq rem, m\n brif hit, block3, block4(acc)\nblock3: cold\n k = iconst.i64 0x12345678\n acc_c = iadd acc, k\n jump block4(acc_c)\nblock4(acc_j: i64):\n one = iconst.i64 1\n i1 = iadd i, one\n acc1 = bxor acc_j, i\n jump block1(i1, acc1)\nblock5:\n return acc\n}");
    let (ch, ce) = back_edge(&cold_join.code, true);
    assert!(ch % (if ce - ch <= 32 { 32 } else { 16 }) == 0 && !has_nop(&cold_join.code[ch..ce]));

    let m = parse_verify("decl @grow(i64) -> i64 import\nfunc @f(i64, i64) -> i64 export {\nblock0(n: i64, seed: i64):\n z = iconst.i64 0\n jump block1(z, seed)\nblock1(i: i64, acc: i64):\n eq = icmp eq i, n\n brif eq, block2, block3(acc)\nblock2:\n r = call @grow(acc)\n jump block3(r)\nblock3(acc_j: i64):\n one = iconst.i64 1\n i1 = iadd i, one\n acc1 = iadd acc_j, i\n lim = iconst.i64 100\n more = icmp ult i1, lim\n brif more, block1(i1, acc1), block4\nblock4:\n return acc1\n}");
    let mut b = m.defined_funcs().next().unwrap().1.clone();
    b.emit_order = b.layout.clone();
    let sunk = X64Isa::new(Triple::parse(LINUX).unwrap()).compile_function(&m.decls, &b, &mut CodegenContext::default()).unwrap();
    let ret_off = sunk.code.iter().position(|&b| b == 0xc3).unwrap();
    assert!(sunk.relocs.len() == 1 && (sunk.relocs[0].offset as usize) > ret_off);
    let (sh, se) = back_edge(&sunk.code[..ret_off], true);
    assert!(sh % (if se - sh <= 32 { 32 } else { 16 }) == 0 && !has_nop(&sunk.code[sh..se]));

    let shared_exit = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n z = iconst.i64 0\n c0 = icmp eq a, z\n brif c0, block1, block2\nblock1:\n trap 0\nblock2:\n c1 = icmp eq b, z\n brif c1, block3, block4\nblock3: cold\n trap 0\nblock4:\n s = iadd a, b\n return s\n}");
    assert!(shared_exit.align == small(shared_exit.code.len()) && !has_nop(&shared_exit.code));

    // Phase-pinned >64B call-free loop aligns to 64B under -O3 and 1B under -Oz.
    let (phase_ir, phase_cf) = (14..=40).find_map(|ops| {
        let mut ir = String::from("func @phase_kernel(i64, i64) -> i64 export {\nblock0(n: i64, seed: i64):\n z = iconst.i64 0\n jump block1(z, seed)\nblock1(i: i64, acc: i64):\n c = icmp ult i, n\n brif c, block2, block3\nblock2:\n v0 = iadd acc, i\n");
        for k in 1..=ops { writeln!(ir, " k{k} = iconst.i64 {}\n v{k} = {} v{}, k{k}", 0x1234_5678u64 + k as u64 * 17, if k % 2 == 1 { "bxor" } else { "iadd" }, k - 1).unwrap(); }
        writeln!(ir, " one = iconst.i64 1\n i1 = iadd i, one\n jump block1(i1, v{ops})\nblock3:\n return acc\n}}").unwrap();
        let cf = compile(&ir);
        (cf.align == 64).then_some((ir, cf))
    }).expect("expected 64B phase-pinned loop");
    assert_eq!(phase_cf.align, 64);
    let mut pm = parse_verify(&phase_ir);
    pm.bodies.iter_mut().find_map(|b| b.as_mut()).unwrap().opt_size = forge_ir::OptSize::MinSize;
    let cf_oz = X64Isa::new(Triple::parse(LINUX).unwrap()).compile_function(&pm.decls, pm.defined_funcs().next().unwrap().1, &mut CodegenContext::default()).unwrap();
    assert_eq!(cf_oz.align, 1);

    let te = |n, s| (0..n).fold(s, |a: u64, i: u64| a ^ i.wrapping_mul(3));
    let le_fn = |n, s| (0..n).fold(s, |a: u64, i: u64| {
        let t2 = a ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let t3 = t2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let t6 = t3.wrapping_add(i).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ t2;
        t6.wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(t3)
    });
    let ce_fn = |n, s| (0..n).fold(s, |a: u64, i: u64| (if i & 7 == 7 { a.wrapping_add(0x1234_5678) } else { a }) ^ i);
    run("loop-align-cold", &[
        (&tight, Run::Values(vec![(0, 7, 7), (1, 7, te(1, 7)), (100, 42, te(100, 42))])),
        (&larger, Run::Values(vec![(0, 7, 7), (1, 7, le_fn(1, 7)), (100, 42, le_fn(100, 42))])),
        (&cold_join, Run::Values(vec![(0, 5, 5), (1, 5, ce_fn(1, 5)), (32, 99, ce_fn(32, 99))])),
    ]);
}

#[test]
fn sib_f64x2_fconst_fp_commutativity_and_lane_width() {
    // SIB displacement + multi-use scale + 32-bit wraparound negative check.
    let sib_u = compile("func @f(i64, i64) -> i64 export {\nblock0(buf: i64, j: i64):\n sh = iconst.i64 3\n off = ishl j, sh\n p1 = iadd buf, off\n p2 = iadd buf, off\n a = load.i64 p1\n b = load.i64 p1+16\n c = load.i64 p2-8\n s1 = iadd a, b\n s2 = iadd s1, c\n store s2, p2+16\n return s2\n}");
    let sib_j2 = compile("func @f(i64, i64) -> i64 export {\nblock0(p: i64, q: i64):\n z = bxor p, p\n two = iconst.i64 2\n j = iadd z, two\n sh = iconst.i64 3\n off = ishl j, sh\n p1 = iadd p, off\n p2 = iadd q, off\n a = load.i64 p1\n b = load.i64 p1+16\n c = load.i64 p2-8\n s1 = iadd a, b\n s2 = iadd s1, c\n store s2, p2+16\n return s2\n}");
    assert_eq!((count(&sib_u.code, &[0x48, 0xc1]), count(&sib_j2.code, &[0x48, 0xc1])), (0, 0));
    let narrow_sib = compile("func @f(i64, i64) -> i64 export {\nblock0(p: i64, u: i64):\n z = bxor p, p\n z32 = trunc.i32 z\n k = iconst.i32 536870913\n idx = iadd z32, k\n sh = iconst.i32 3\n off32 = ishl idx, sh\n off64 = uext.i64 off32\n p1 = iadd p, off64\n p2 = iadd p, off64\n a = load.i64 p1\n b = load.i64 p2+8\n r = iadd a, b\n return r\n}");

    // f64x2 splat/high-extract avoids pshufd, uses movddup.
    let f64_in = compile("func @f(i64, i64) -> i64 export {\nblock0(a_bits: i64, b_bits: i64):\n a = bitcast.f64 a_bits\n b = bitcast.f64 b_bits\n v0 = splat.f64x2 a\n v1 = insertlane.f64x2 v0, b, 1\n sp = splat.f64x2 a\n sum = vfadd.f64x2 v1, sp\n hi = extractlane.f64x2 sum, 1\n r = bitcast.i64 hi\n return r\n}");
    let f64_both = compile("func @f(i64, i64) -> i64 export {\nblock0(a_bits: i64, b_bits: i64):\n a = bitcast.f64 a_bits\n b = bitcast.f64 b_bits\n v0 = splat.f64x2 a\n v1 = insertlane.f64x2 v0, b, 1\n sp = splat.f64x2 a\n prod = vfmul.f64x2 v1, sp\n lo = extractlane.f64x2 prod, 0\n hi = extractlane.f64x2 prod, 1\n diff = fsub hi, lo\n r = bitcast.i64 diff\n return r\n}");
    for f in [&f64_in, &f64_both] { assert!(count(&f.code, &[0x0f, 0x70]) == 0 && count(&f.code, &[0x0f, 0x12]) >= 1); }

    // Scalar fconst RIP-relative SSE fold + strict NaN preservation.
    let mul_lhs = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, u: i64):\n x = bitcast.f64 a\n c = fconst.f64 0x4004000000000000\n y = fmul c, x\n r = bitcast.i64 y\n return r\n}");
    let sub_div = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, u: i64):\n x = bitcast.f64 a\n c1 = fconst.f64 0x3ff8000000000000\n c2 = fconst.f64 0x4000000000000000\n y = fsub x, c1\n z = fdiv y, c2\n r = bitcast.i64 z\n return r\n}");
    let add_f32 = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, u: i64):\n a32 = trunc.i32 a\n x = bitcast.f32 a32\n c = fconst.f32 0x3fc00000\n y = fadd c, x\n r32 = bitcast.i32 y\n r = uext.i64 r32\n return r\n}");
    let lhs_nan = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, u: i64):\n x = bitcast.f64 a\n n1 = fconst.f64 0x7ff8000000000011\n y = fadd n1, x\n r = bitcast.i64 y\n return r\n}");
    let has_rip = |c: &[u8], pfx: u8, opc: u8| {
        c.windows(4).any(|w| w[0] == pfx && w[1] == 0x0f && w[2] == opc && (w[3] & 0xc7) == 0x05)
            || c.windows(5).any(|w| w[0] == pfx && (w[1] & 0xf0) == 0x40 && w[2] == 0x0f && w[3] == opc && (w[4] & 0xc7) == 0x05)
    };
    assert!(has_rip(&mul_lhs.code, 0xf2, 0x59) && !has_rip(&mul_lhs.code, 0xf2, 0x10));
    assert!(has_rip(&sub_div.code, 0xf2, 0x5c) && has_rip(&sub_div.code, 0xf2, 0x5e) && !has_rip(&sub_div.code, 0xf2, 0x10));
    assert!(has_rip(&add_f32.code, 0xf3, 0x58) && !has_rip(&add_f32.code, 0xf3, 0x10));
    assert!(!has_rip(&lhs_nan.code, 0xf2, 0x58));

    // FP commutativity + Tier 2A SToF + vec non-NaN lane-width guard.
    let vbody = "func @f(i64, i64) -> i64 export {\nblock0(p: i64, q: i64):\n a = load.v128 p\n b = load.v128 q\n prod = vfmul.f64x2 a, b\n store prod, q\n store a, p+16\n return p\n}";
    assert!(count(&compile(vbody).code, &[0x0f, 0x28]) >= 1 && count(&compile(&format!("commute_float_nans\n{vbody}")).code, &[0x0f, 0x28]) == 0);
    let tier2a = compile("func @f(i64, i64) -> i64 export {\nblock0(xb: i64, n: i64):\n x = bitcast.f64 xb\n nf = stof.f64 n\n s = fadd x, nf\n b = fadd s, x\n r = bitcast.i64 b\n return r\n}");
    assert_eq!(count(&tier2a.code, &[0x0f, 0x28]), 0);
    let lw_tail = " b32 = trunc.i32 b_bits\n bf = bitcast.f32 b32\n b = splat.f32x4 bf\n sum = vfadd.f32x4 a, b\n l0 = extractlane.f32x4 sum, 0\n l1 = extractlane.f32x4 a, 1\n r0 = bitcast.i32 l0\n r1 = bitcast.i32 l1\n lo = uext.i64 r0\n hi = uext.i64 r1\n sh = iconst.i64 32\n hs = ishl hi, sh\n r = bor lo, hs\n return r\n}";
    let splat_lw = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(b_bits: i64, u: i64):\n c = fconst.f64 0x3ff000007fc00001\n a = splat.f64x2 c\n{lw_tail}"));
    let vstof_lw = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(n: i64, b_bits: i64):\n iv = splat.i64x2 n\n a = vstof.f64x2 iv\n{lw_tail}"));
    assert!(count(&splat_lw.code, &[0x0f, 0x28]) >= 1 && count(&vstof_lw.code, &[0x0f, 0x28]) >= 1);

    let esum = word(2).wrapping_add(word(4)).wrapping_add(word(1));
    let (n1, n2, n3) = (0x7ff8_0000_0000_0011u64, 0xfff8_0000_0000_0022u64, 0xfff8_0000_0000_0042u64);
    run("sib-fp-comm", &[
        (&sib_j2, Run::Buffer(buffer(&[(4, esum)]), Some(esum))),
        (&narrow_sib, Run::Buffer(buffer(&[]), Some(word(1).wrapping_add(word(2))))),
        (&f64_in, Run::Values(vec![(3.5f64.to_bits(), (-1.25f64).to_bits(), (-1.25 + 3.5f64).to_bits()), ((-0.0f64).to_bits(), 42.0f64.to_bits(), 42.0f64.to_bits())])),
        (&f64_both, Run::Values(vec![(3.5f64.to_bits(), (-1.25f64).to_bits(), (-1.25f64 * 3.5 - 3.5 * 3.5).to_bits()), ((-0.0f64).to_bits(), 42.0f64.to_bits(), (42.0f64 * -0.0 - (-0.0f64 * -0.0)).to_bits())])),
        (&mul_lhs, Run::Values(vec![(3.0f64.to_bits(), 0, (2.5 * 3.0f64).to_bits()), ((-0.0f64).to_bits(), 0, (2.5 * -0.0f64).to_bits()), (f64::INFINITY.to_bits(), 0, f64::INFINITY.to_bits()), (n2, 0, n2)])),
        (&sub_div, Run::Values(vec![(5.5f64.to_bits(), 0, ((5.5 - 1.5) / 2.0f64).to_bits()), (n2, 0, n2)])),
        (&add_f32, Run::Values(vec![(2.25f32.to_bits() as u64, 0, (1.5f32 + 2.25).to_bits() as u64), ((-1.5f32).to_bits() as u64, 0, (1.5f32 - 1.5).to_bits() as u64)])),
        (&lhs_nan, Run::Values(vec![(n2, 0, n1), (1.0f64.to_bits(), 0, n1)])),
        (&tier2a, Run::Values(vec![(1.5f64.to_bits(), 4, 7.0f64.to_bits()), (n3, 4, n3)])),
        (&splat_lw, Run::Values(vec![(0x7fc0_0042, 0, (0x3ff0_0000u64 << 32) | 0x7fc0_0001)])),
        (&vstof_lw, Run::Values(vec![((1u64 << 52) + 0x7fc0_0001, 0x7fc0_0042, (0x4330_0000u64 << 32) | 0x7fc0_0001)])),
    ]);
}

#[test]
fn u64tof_cold_stubs_and_inner_loop_backedge_inversion() {
    let to_f64 = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, u: i64):\n f = utof.f64 x\n r = bitcast.i64 f\n return r\n}");
    let to_f32 = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, u: i64):\n f = utof.f32 x\n r32 = bitcast.i32 f\n r = uext.i64 r32\n return r\n}");
    for f in [&to_f64, &to_f32] {
        assert!(find(&f.code, &[0x49, 0xd1, 0xeb]) > f.code.iter().position(|&b| b == 0xc3).unwrap());
    }
    let hi_loop = compile("func @f(i64, i64) -> i64 export {\nblock0(base: i64, n: i64):\n zi = iconst.i64 0\n one = iconst.i64 1\n k1 = iconst.i64 1024\n k2 = iconst.i64 1025\n k3 = iconst.i64 3072\n k4 = iconst.i64 3\n k5 = iconst.i64 5\n k6 = iconst.i64 7\n k7 = iconst.i64 9\n k8 = iconst.i64 11\n k9 = iconst.i64 13\n zf = fconst.f64 0x0\n jump block1(zi, zf, zf, zf, zf, zf, zf, zf, zf, zf)\nblock1(i: i64, a0: f64, a1: f64, a2: f64, a3: f64, a4: f64, a5: f64, a6: f64, a7: f64, a8: f64):\n v0 = iadd base, i\n v1 = iadd v0, k1\n v2 = iadd v0, k2\n v3 = iadd v0, k3\n v4 = iadd v0, k4\n v5 = iadd v0, k5\n v6 = iadd v0, k6\n v7 = iadd v0, k7\n v8 = iadd v0, k8\n v9 = iadd v0, k9\n d0 = utof.f64 v0\n d1 = utof.f64 v1\n d2 = utof.f64 v2\n d3 = utof.f64 v3\n d4 = utof.f64 v4\n d5 = utof.f64 v5\n d6 = utof.f64 v6\n d7 = utof.f64 v7\n d8 = utof.f64 v8\n s9 = utof.f32 v9\n d9 = fpromote.f64 s9\n b0 = fadd a0, d0\n b1 = fadd a1, d1\n b2 = fadd a2, d2\n b3 = fadd a3, d3\n b4 = fadd a4, d4\n b5 = fadd a5, d5\n b6 = fadd a6, d6\n b7 = fadd a7, d7\n b8 = fadd a8, d8\n b8b = fadd b8, d9\n chk = bxor v8, v9\n cz = bxor chk, chk\n in1 = iadd i, one\n in2 = iadd in1, cz\n done = icmp eq in2, n\n brif done, block2(b0, b1, b2, b3, b4, b5, b6, b7, b8b), block1(in2, b0, b1, b2, b3, b4, b5, b6, b7, b8b)\nblock2(r0: f64, r1: f64, r2: f64, r3: f64, r4: f64, r5: f64, r6: f64, r7: f64, r8: f64):\n s01 = fadd r0, r1\n s23 = fadd r2, r3\n s45 = fadd r4, r5\n s67 = fadd r6, r7\n s03 = fadd s01, s23\n s47 = fadd s45, s67\n s07 = fadd s03, s47\n tot = fadd s07, r8\n out = bitcast.i64 tot\n return out\n}");
    let ret_pos = hi_loop.code.iter().position(|&b| b == 0xc3).unwrap();
    let stubs_pos: Vec<_> = hi_loop.code.windows(3).enumerate().filter_map(|(i, w)| (w == [0x49, 0xd1, 0xeb]).then_some(i)).collect();
    assert!(stubs_pos.len() == 10 && stubs_pos.iter().all(|&p| p > ret_pos));
    let stubs = &hi_loop.code[ret_pos..];
    assert!(stubs.windows(5).any(|w| (w[0] == 0xf2 || w[0] == 0xf3) && w[1] == 0x4d && w[2] == 0x0f && w[3] == 0x2a));
    assert!(stubs.windows(3).any(|w| w[0] == 0x4d && w[1] == 0x89 && (w[2] & 0xc7) == 0xc3));

    // Inner loop back-edge condition inversion (int + compound float FEq->FNe).
    let nested = compile("func @f(i64, i64) -> i64 export {\n ss0 = slot 8 align 8\n ss1 = slot 8 align 8\nblock0(on: i64, inn: i64):\n pa = stack_addr ss0\n pi = stack_addr ss1\n z = iconst.i64 0\n one = iconst.i64 1\n store z, pa\n store z, pi\n jump block1\nblock1:\n i = load.i64 pi\n od = icmp eq i, on\n brif od, block4, block2\nblock2:\n in1 = iadd i, one\n store in1, pi\n jump block3(z)\nblock3(j: i64):\n old = load.i64 pa\n s1 = iadd old, j\n s2 = iadd s1, i\n store s2, pa\n jn = iadd j, one\n id = icmp eq jn, inn\n brif id, block1, block3(jn)\nblock4:\n res = load.i64 pa\n return res\n}");
    assert!(nested.code.windows(4).any(|w| w[0] == 0x75 && (w[1] as i8) < 0 && ((w[2] == 0xeb && (w[3] as i8) < 0) || w[2] == 0xe9)));
    assert!(!nested.code.windows(4).any(|w| w[0] == 0x74 && (w[1] as i8) < 0 && w[2] == 0xeb && (w[3] as i8) < 0));
    let nested_fp = compile("func @f(i64, i64) -> i64 export {\n ss0 = slot 8 align 8\n ss1 = slot 8 align 8\nblock0(on: i64, tb: i64):\n pc = stack_addr ss0\n pi = stack_addr ss1\n z = iconst.i64 0\n one = iconst.i64 1\n zf = fconst.f64 0x0\n onef = fconst.f64 0x3ff0000000000000\n tgt = bitcast.f64 tb\n store z, pc\n store z, pi\n jump block1\nblock1:\n i = load.i64 pi\n od = icmp eq i, on\n brif od, block4, block2\nblock2:\n in1 = iadd i, one\n store in1, pi\n jump block3(zf)\nblock3(x: f64):\n cnt = load.i64 pc\n cnt1 = iadd cnt, one\n store cnt1, pc\n xn = fadd x, onef\n id = fcmp eq xn, tgt\n brif id, block1, block3(xn)\nblock4:\n res = load.i64 pc\n return res\n}");
    assert!(nested_fp.code.windows(5).any(|w| w[0] == 0x75 && (w[1] as i8) < 0 && w[2] == 0x7a && (w[3] as i8) < 0 && (w[4] == 0xeb || w[4] == 0xe9)));

    let inputs: &[u64] = &[
        0, 1, 2, 42, (1 << 53) - 1, 1 << 53, (1 << 53) + 1, (1 << 63) - 1, 1 << 63, (1 << 63) + 1, (1 << 63) + 2, (1 << 63) + 3,
        (1 << 63) + 1023, (1 << 63) + 1024, (1 << 63) + 1025, (1 << 63) + 2048, (1 << 63) + 3071, (1 << 63) + 3072, (1 << 63) + 3073,
        (1 << 63) + (1 << 39) - 1, (1 << 63) + (1 << 39), (1 << 63) + (1 << 39) + 1, (1 << 63) + (3 << 39) - 1, (1 << 63) + (3 << 39), (1 << 63) + (3 << 39) + 1,
        u64::MAX - 1, u64::MAX,
    ];
    let hi_exp = |base: u64, n: u64| {
        let mut a = [0.0f64; 9];
        let ks = [0u64, 1024, 1025, 3072, 3, 5, 7, 9, 11];
        for i in 0..n {
            let v0 = base.wrapping_add(i);
            for (slot, k) in a.iter_mut().zip(ks) { *slot += v0.wrapping_add(k) as f64; }
            a[8] += (v0.wrapping_add(13) as f32) as f64;
        }
        (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])) + a[8]).to_bits()
    };
    let n_exp = |o: u64, i_: u64| (0..o).fold(0u64, |acc, i| (0..i_).fold(acc, |acc, j| acc.wrapping_add(j).wrapping_add(i)));
    run("u64tof-backedge", &[
        (&to_f64, Run::Values(inputs.iter().map(|&x| (x, 0, (x as f64).to_bits())).collect())),
        (&to_f32, Run::Values(inputs.iter().map(|&x| (x, 0, (x as f32).to_bits() as u64)).collect())),
        (&hi_loop, Run::Values([(0, 4), ((1 << 63) - 10, 16), (1 << 63, 8), ((1 << 63) + 1020, 10), (u64::MAX - 20, 10)].map(|(b, n)| (b, n, hi_exp(b, n))).into())),
        (&nested, Run::Values([(0, 5), (1, 1), (4, 7), (10, 20)].map(|(o, i)| (o, i, n_exp(o, i))).into())),
        (&nested_fp, Run::Values(vec![(0, 3.0f64.to_bits(), 0), (2, 4.0f64.to_bits(), 8), (3, 1.0f64.to_bits(), 3)])),
    ]);
}

#[test]
fn fcmp_div_rem_and_fminmax_fusions() {
    let is_ord = compile("func @f(i64, i64) -> i64 export {\nblock0(b: i64, u: i64):\n x = bitcast.f64 b\n c = fcmp eq x, x\n r = uext.i64 c\n return r\n}");
    let is_nan = compile("func @f(i64, i64) -> i64 export {\nblock0(b: i64, u: i64):\n x = bitcast.f64 b\n c = fcmp ne x, x\n r = uext.i64 c\n return r\n}");
    assert_eq!((count(&is_ord.code, &[0x0f, 0x9b]), count(&is_ord.code, &[0x0f, 0x94])), (1, 0));
    assert_eq!((count(&is_nan.code, &[0x0f, 0x9a]), count(&is_nan.code, &[0x0f, 0x95])), (1, 0));

    let udr = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n q = udiv a, b\n r = urem a, b\n c = iconst.i64 1000\n qc = imul q, c\n res = iadd qc, r\n return res\n}");
    let sdr = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n q = sdiv a, b\n r = srem a, b\n c = iconst.i64 1000\n qc = imul q, c\n res = iadd qc, r\n return res\n}");
    let cdiv = |c: &[u8]| c.windows(3).filter(|w| matches!(w[0], 0x48 | 0x49) && w[1] == 0xf7 && (w[2] & 0xf0) == 0xf0).count();
    assert_eq!((cdiv(&udr.code), cdiv(&sdr.code)), (1, 1));

    let max0 = compile("func @f(i64, i64) -> i64 export {\nblock0(b: i64, u: i64):\n x = bitcast.f64 b\n z = fconst.f64 0x0\n m = fmax x, z\n r = bitcast.i64 m\n return r\n}");
    let min_nz = compile("func @f(i64, i64) -> i64 export {\nblock0(b: i64, u: i64):\n x = bitcast.f64 b\n z = fconst.f64 0x8000000000000000\n m = fmin x, z\n r = bitcast.i64 m\n return r\n}");
    assert_eq!((count(&max0.code, &[0x66, 0x0f, 0x2e]), count(&min_nz.code, &[0x66, 0x0f, 0x2e])), (0, 0));

    let mut all: Vec<(CompiledFunction, Run)> = Vec::new();
    let fvals = [0.0f64, -0.0, 1.5, -2.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    all.push((is_ord, Run::Values(fvals.iter().map(|&v| (v.to_bits(), 0, u64::from(!v.is_nan()))).collect())));
    all.push((is_nan, Run::Values(fvals.iter().map(|&v| (v.to_bits(), 0, u64::from(v.is_nan()))).collect())));
    all.push((udr, Run::Values(vec![(0, 7, 0), (17, 5, 3002), (1000, 13, 76012), (u64::MAX, 1000, (u64::MAX / 1000) * 1000 + u64::MAX % 1000)])));
    all.push((sdr, Run::Values([(0i64, 7i64), (17, 5), (-17, 5), (17, -5), (-17, -5)].into_iter().map(|(a, b)| (a as u64, b as u64, ((a / b) * 1000 + a % b) as u64)).collect())));
    all.push((max0, Run::Values(fvals.iter().map(|&v| (v.to_bits(), 0, (if v.is_nan() || v == 0.0 { 0.0 } else { v.max(0.0) }).to_bits())).collect())));
    all.push((min_nz, Run::Values(fvals.iter().map(|&v| (v.to_bits(), 0, (if v.is_nan() || v == 0.0 { -0.0 } else { v.min(-0.0) }).to_bits())).collect())));

    // Self-compare branch/select + value-switch join-param float properties.
    let svals = [0.0f64, -0.0, 1.5, f64::INFINITY, f64::NAN, f64::from_bits(0x7ff0_0000_0000_0001)];
    for (cc, nt) in [("eq", false), ("ne", true)] {
        all.push((compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, bits: i64):\n x = bitcast.f64 bits\n c = fcmp {cc} x, x\n brif c, block1, block2\nblock1:\n o = iconst.i64 7\n return o\nblock2:\n z = iconst.i64 9\n return z\n}}\n")),
            Run::Values(svals.iter().map(|v| (0, v.to_bits(), if v.is_nan() == nt { 7 } else { 9 })).collect())));
        all.push((compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, bits: i64):\n x = bitcast.f64 bits\n c = fcmp {cc} x, x\n s = select c, a, bits\n return s\n}}\n")),
            Run::Values(svals.iter().map(|v| (5, v.to_bits(), if v.is_nan() == nt { 5 } else { v.to_bits() })).collect())));
    }
    for trap in [true, false] {
        for (yb, inp, want_base) in [(1.0f64.to_bits(), f64::NAN.to_bits(), 1.0f64.to_bits()), (0, (-0.0f64).to_bits(), 0)] {
            let pfx = if trap { "unreachable_traps\n" } else { "" };
            let def = if trap { "block5:\n trap 1\n" } else { "block5:\n k5 = iconst.i64 50\n jump block6(v, k5)\n" };
            let f = compile(&format!("{pfx}func @f(i64, i64) -> i64 export {{\nblock0(sel: i64, bits: i64):\n v = bitcast.f64 bits\n switch sel, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n k1 = iconst.i64 10\n jump block6(v, k1)\nblock2:\n k2 = iconst.i64 20\n jump block6(v, k2)\nblock3:\n k3 = iconst.i64 30\n jump block6(v, k3)\nblock4:\n k4 = iconst.i64 40\n jump block6(v, k4)\n{def}block6(p: f64, n: i64):\n yc = iconst.i64 {yb}\n y = bitcast.f64 yc\n m = fmax y, p\n r = bitcast.i64 m\n s = iadd r, n\n return s\n}}\n"));
            assert!(count(&f.code, &[0x66, 0x0f, 0x2e]) >= 1);
            all.push((f, Run::Values((0..4u64).map(|s| (s, inp, want_base.wrapping_add(10 * (s + 1)))).collect())));
        }
    }
    // fcmp_mem all CCs both orders.
    for cc in ["eq", "ne", "lt", "le", "gt", "ge"] {
        for mem_left in [false, true] {
            for br in [false, true] {
                let (l, r) = if mem_left { ("m", "x") } else { ("x", "m") };
                let tail = if br { " brif c, block1, block2\nblock1:\n o = iconst.i64 1\n return o\nblock2:\n z = iconst.i64 0\n return z\n" } else { " r = uext.i64 c\n return r\n" };
                let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(p: i64, bits: i64):\n x = bitcast.f64 bits\n m = load.f64 p\n c = fcmp {cc} {l}, {r}\n{tail}}}\n"));
                assert!(count(&f.code, &[0x66, 0x0f, 0x2e]) >= 1);
                let cases = fvals.iter().flat_map(|&mv| fvals.iter().map(move |&xv| {
                    let (a, b) = if mem_left { (mv, xv) } else { (xv, mv) };
                    let w = match cc { "eq" => a == b, "ne" => a != b, "lt" => a < b, "le" => a <= b, "gt" => a > b, _ => a >= b };
                    (mv.to_bits(), xv.to_bits(), u64::from(w))
                })).collect();
                all.push((f, Run::MemValues(cases)));
            }
        }
    }
    // div_rem fusion variants across i8/i16/i32/i64 signed/unsigned and both orders.
    for (ty, bits) in [("i8", 8u32), ("i16", 16), ("i32", 32), ("i64", 64)] {
        let mask = u64::MAX >> (64 - bits);
        for (dop, rop, signed) in [("sdiv", "srem", true), ("udiv", "urem", false)] {
            for rf in [false, true] {
                let (o1, o2) = if rf { (format!("r = {rop} x, y"), format!("q = {dop} x, y")) } else { (format!("q = {dop} x, y"), format!("r = {rop} x, y")) };
                let (ext, qv, rv) = if bits == 64 { (String::new(), "q", "r") } else {
                    let s = if signed { "s" } else { "u" };
                    (format!(" qe = {s}ext.i64 q\n re = {s}ext.i64 r\n"), "qe", "re")
                };
                let nar = if bits == 64 { " x = iadd a, z0\n y = iadd b, z0\n".into() } else { format!(" x = trunc.{ty} a\n y = trunc.{ty} b\n") };
                let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n z0 = iconst.i64 0\n{nar} {o1}\n {o2}\n{ext} k = iconst.i64 1000\n m = imul {qv}, k\n s = iadd m, {rv}\n return s\n}}\n"));
                let cases = [(17i64, 5i64), (-17, 5), (17, -5), (-17, -5), (0, 3), (100, 7), (-128, 3), (127, -1)].iter().map(|&(a, b)| {
                    let (a, b) = ((a as u64) & mask, (b as u64) & mask);
                    let w = if signed {
                        let sx = |v: u64| ((v << (64 - bits)) as i64) >> (64 - bits);
                        let (sa, sb) = (sx(a), sx(b));
                        (sx(sa.wrapping_div(sb) as u64 & mask).wrapping_mul(1000).wrapping_add(sx(sa.wrapping_rem(sb) as u64 & mask))) as u64
                    } else { (a / b).wrapping_mul(1000).wrapping_add(a % b) };
                    (a, b, w)
                }).collect();
                all.push((f, Run::Values(cases)));
            }
        }
    }
    let refs: Vec<_> = all.iter().map(|(f, r)| (f, r.clone())).collect();
    run("fcmp-divrem", &refs);
}

#[test]
fn unordered_float_zeros_and_float_select_min_max() {
    let mut all: Vec<(CompiledFunction, Run)> = Vec::new();
    let vals = [0.0f32, -0.0, 1.5, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    for feat in ["", " target_features \"avx2\""] {
        for op in ["fmin", "fmax"] {
            let ir = |hdr: &str, y: &str| format!("{hdr}func @f(i64, i64) -> i64 export{feat} {{\nblock0(p: i64, q: i64):\n xi = trunc.i32 p\n x = bitcast.f32 xi\n yi = trunc.i32 q\n y = {y}\n m = {op} x, y\n z = fconst.f32 0x0\n s = fadd m, z\n i = bitcast.i32 s\n r = uext.i64 i\n return r\n}}");
            let apply = |x: f32, y: f32| if op == "fmin" { x.min(y) } else { x.max(y) };
            let mt = |f: &CompiledFunction| {
                let opc = if op == "fmin" { 0x5d } else { 0x5f };
                (f.code.iter().filter(|&&b| b == opc).count(), f.code.windows(2).filter(|w| matches!(w[0], 0x0f | 0xf8 | 0x78) && w[1] == 0x2e).count())
            };
            let (strict, relaxed) = (compile(&ir("", "bitcast.f32 yi")), compile(&ir("unordered_float_zeros\n", "bitcast.f32 yi")));
            assert_eq!((mt(&strict).0, mt(&relaxed).0), (2, 1));
            let pairs: Vec<_> = vals.iter().flat_map(|&x| vals.iter().map(move |&y| (x, y)))
                .filter(|(x, y)| !(x.is_nan() && y.is_nan()))
                .map(|(x, y)| (x.to_bits() as u64, y.to_bits() as u64, (apply(x, y) + 0.0).to_bits() as u64)).collect();
            all.push((strict, Run::Values(pairs.clone())));
            all.push((relaxed, Run::Values(pairs)));
            let num = compile(&ir("unordered_float_zeros\n", "stof.f32 yi"));
            assert_eq!(mt(&num), (1, 0));
            all.push((num, Run::Values(vals.iter().flat_map(|&x| [0i32, 3, -3].map(|y| (x.to_bits() as u64, y as u32 as u64, (apply(x, y as f32) + 0.0).to_bits() as u64))).collect())));
        }
    }
    all.push((compile("unordered_float_zeros\nfunc @f(i64, i64) -> i64 export {\nblock0(p: i64, q: i64):\n x = stof.f32 p\n n = fneg.f32 x\n z = fconst.f32 0x0\n m = fmax z, n\n i = bitcast.i32 m\n r = uext.i64 i\n return r\n}"),
        Run::Values(vec![(0, 0, 0), (2, 0, 0), (-2i64 as u64, 0, 2.0f32.to_bits() as u64)])));

    let sse_mm = |f: &CompiledFunction| (count(&f.code, &[0x0f, 0x5d]), count(&f.code, &[0x0f, 0x5f]));
    let ucom = |f: &CompiledFunction| count(&f.code, &[0x0f, 0x2e]);
    for f64 in [false, true] {
        let grid = float_grid(f64);
        let (ty, int, na, nb, w) = if f64 { ("f64", "i64", "iadd a, z", "iadd b, z", "iadd ri, z") } else { ("f32", "i32", "trunc.i32 a", "trunc.i32 b", "uext.i64 ri") };
        for cc in ["lt", "gt", "le", "ge"] {
            for swap in [false, true] {
                let (a, b) = if swap { ("y", "x") } else { ("x", "y") };
                let f = float_fn(f64, &format!(" c = fcmp {cc} x, y\n m = select c, {a}, {b}\n"));
                if cc == "lt" || cc == "gt" {
                    assert_eq!((sse_mm(&f), ucom(&f)), (if (cc == "gt") != swap { (0, 1) } else { (1, 0) }, 0));
                } else { assert_eq!(sse_mm(&f), (0, 0)); }
                let cases = grid.iter().flat_map(|&x| grid.iter().map(move |&y| (x, y, float_select(f64, cc, x, y, if swap { y } else { x }, if swap { x } else { y })))).collect();
                all.push((f, Run::Values(cases)));
            }
        }
        for &(lo, hi) in &[(20.0, 21600.0), (0.0, 1.0), (-0.0, 0.0), (1.0, 1.0), (f64::NEG_INFINITY, f64::INFINITY)] {
            let (lb, hb) = if f64 { (lo.to_bits(), hi.to_bits()) } else { (u64::from((lo as f32).to_bits()), u64::from((hi as f32).to_bits())) };
            let f = float_fn(f64, &format!(" lo = fconst.{ty} {lb:#x}\n hi = fconst.{ty} {hb:#x}\n c1 = fcmp lt x, lo\n t = select c1, lo, x\n c2 = fcmp gt t, hi\n m = select c2, hi, t\n"));
            assert_eq!((sse_mm(&f), ucom(&f)), ((1, 1), 0));
            all.push((f, Run::Values(grid.iter().map(|&x| (x, 0, if f64 { f64::from_bits(x).clamp(lo, hi).to_bits() } else { u64::from(f32::from_bits(x as u32).clamp(lo as f32, hi as f32).to_bits()) })).collect())));
        }
        let f_re = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n z = iconst.i64 0\n ai = {na}\n bi = {nb}\n x = bitcast.{ty} ai\n y = bitcast.{ty} bi\n c = fcmp gt x, y\n m = select c, y, x\n ri = bitcast.{int} m\n r = {w}\n cw = uext.i64 c\n out = bxor r, cw\n return out\n}}\n"));
        assert_eq!(sse_mm(&f_re), (1, 0));
        all.push((f_re, Run::Values(grid.iter().flat_map(|&x| grid.iter().map(move |&y| (x, y, float_select(f64, "gt", x, y, y, x) ^ float_select(f64, "gt", x, y, 1, 0)))).collect())));
        let f_xb = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n z = iconst.i64 0\n ai = {na}\n bi = {nb}\n x = bitcast.{ty} ai\n y = bitcast.{ty} bi\n c = fcmp lt x, y\n k = icmp eq a, b\n brif k, block1, block2\nblock1:\n return z\nblock2:\n m = select c, y, x\n ri = bitcast.{int} m\n r = {w}\n return r\n}}\n"));
        assert_eq!((sse_mm(&f_xb), ucom(&f_xb)), ((0, 1), 0));
        all.push((f_xb, Run::Values(grid.iter().flat_map(|&x| grid.iter().map(move |&y| (x, y, if x == y { 0 } else { float_select(f64, "lt", x, y, y, x) }))).collect())));
        let f_mem = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(p: i64, b: i64):\n z = iconst.i64 0\n x = load.{ty} p\n bi = {nb}\n y = bitcast.{ty} bi\n c = fcmp lt x, y\n m = select c, y, x\n ri = bitcast.{int} m\n r = {w}\n return r\n}}\n"));
        assert_eq!((sse_mm(&f_mem), ucom(&f_mem)), ((0, 1), 0));
        all.push((f_mem, Run::MemValues(grid.iter().flat_map(|&x| grid.iter().map(move |&y| (x, y, float_select(f64, "lt", x, y, y, x)))).collect())));
    }
    // Branchless select fcmp zero -> cmpsd + andps.
    let f_gt = compile("func @f_gt(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n fa = bitcast.f64 a\n fb = bitcast.f64 b\n z = fconst.f64 0x0\n c = fcmp gt fa, fb\n r = select c, fa, z\n out = bitcast.i64 r\n return out\n}");
    let f_le = compile("func @f_le(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n fa = bitcast.f64 a\n fb = bitcast.f64 b\n z = fconst.f64 0x0\n c = fcmp le fa, fb\n r = select c, z, fa\n out = bitcast.i64 r\n return out\n}");
    for f in [&f_gt, &f_le] { assert!(has(&f.code, &[0x0f, 0xc2]) && has(&f.code, &[0x0f, 0x54])); }
    let svals = [0.0f64, -0.0, 1.5, -2.5, f64::NAN, f64::INFINITY];
    all.push((f_gt, Run::Values(svals.iter().flat_map(|&a| svals.iter().map(move |&b| (a.to_bits(), b.to_bits(), (if a > b { a } else { 0.0 }).to_bits()))).collect())));
    all.push((f_le, Run::Values(svals.iter().flat_map(|&a| svals.iter().map(move |&b| (a.to_bits(), b.to_bits(), (if a <= b { 0.0 } else { a }).to_bits()))).collect())));
    let refs: Vec<_> = all.iter().map(|(f, r)| (f, r.clone())).collect();
    run("fminmax-select", &refs);
}

#[test]
fn loads_scales_strides_umulhi_got_diffs_pair_copy_fence_ctz_bitops() {
    let mut all: Vec<(CompiledFunction, Run)> = Vec::new();
    // 1. Packed u32 load -> pmuludq.
    let pmul = on_buffer(" raw = load.i64 p+4\n packed = splat.i64x2 raw\n zero = vconst 0, 0\n wide = shuffle packed, zero, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]\n sq = vimul.i64x2 wide, wide\n sum = vreduce_iadd.i64x2 sq\n return sum\n");
    assert!(pmul.code.windows(4).any(|w| w[..3] == [0x0f, 0x38, 0x35] && w[3] < 0xc0) && count(&pmul.code, &[0x0f, 0xf4]) == 1);
    all.push((pmul, Run::Buffer(buffer(&[]), Some((word(0) as u32 as u64).pow(2) + (word(1) as u32 as u64).pow(2)))));

    // 2. Masked i64 loads narrow + symmetric stack amode + RIP-relative symbol load.
    let wv = 0x1234_5678_9abc_def5u64;
    for (m, exp_b6, exp_b7, cases) in [
        (255u64, Some(1), None, vec![(wv, 0, wv & 0xff), (0, 0, 0)]),
        (65535, None, Some(1), vec![(wv, 0, wv & 0xffff), (u64::MAX, 0, 0xffff)]),
        (4294967295, None, None, vec![(wv, 0, wv & 0xffff_ffff), (u64::MAX, 0, 0xffff_ffff)]),
        (7, None, None, vec![(wv, 0, wv & 7), (0xff, 0, 7)]),
    ] {
        let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(p: i64, b: i64):\n x = load.i64 p\n m = iconst.i64 {m}\n r = band x, m\n return r\n}}\n"));
        assert_eq!(count(&f.code, &[0x48, 0x8b]), 0);
        if let Some(n) = exp_b6 { assert_eq!(movzx(&f), n); }
        if let Some(n) = exp_b7 { assert_eq!(count(&f.code, &[0x0f, 0xb7]), n); }
        all.push((f, Run::MemValues(cases)));
    }
    let f_slot = compile("func @f(i64, i64) -> i64 export {\n ss0 = slot 64 align 8\nblock0(i: i64, v: i64):\n m = iconst.i64 56\n off = band i, m\n s = stack_addr ss0\n store v, s\n p = iadd off, s\n r = load.i64 p\n return r\n}");
    assert_eq!(count(&f_slot.code, &[0x48, 0x8d]), 0);
    all.push((f_slot, Run::Values(vec![(0, 0xdead_beef, 0xdead_beef)])));
    for triple in [LINUX, DARWIN] {
        let cf = compile_for(triple, "data @g local rodata align 8 = \"01234567\"\nfunc @f() -> i64 export {\nblock0:\n p = symbol_addr @g\n r = load.i64 p\n return r\n}\n");
        assert!(cf.relocs.len() == 1 && count(&cf.code, &[0x48, 0x8d]) == 0, "{triple}");
    }

    // 3. Scaled mul {3,5,9}*2^k -> LEA, deferred scale RMW/ADC, conditional stride, stack_addr wrap.
    let has_imul = |f: &CompiledFunction| f.code.contains(&0x6b) || f.code.contains(&0x69) || has(&f.code, &[0x0f, 0xaf]);
    for k in [6u64, 10, 12, 18, 20, 24, 36, 40, 72] {
        let af = compile(&format!("func @a(i64, i64) -> i64 export {{\nblock0(base: i64, idx: i64):\n c = iconst.i64 {k}\n off = imul idx, c\n p = iadd base, off\n return p\n}}"));
        let mf = compile(&format!("func @m(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n c = iconst.i64 {k}\n r = imul x, c\n return r\n}}"));
        assert!(!has_imul(&af) && !has_imul(&mf), "{k}");
        all.push((af, Run::Values(vec![(1000, 0, 1000), (1000, 7, 1000 + 7 * k), (0x1000_0000, 12345, 0x1000_0000 + 12345 * k)])));
        all.push((mf, Run::Values(vec![(0, 0, 0), (1, 0, k), (13, 0, 13 * k), (u64::MAX, 0, u64::MAX.wrapping_mul(k))])));
    }
    for (k, order, cases) in [(12, "x, off", vec![(100, 5, 160), (0, 7, 84), (1000, 0, 1000)]), (12, "off, x", vec![(100, 5, 160), (0, 7, 84), (1000, 0, 1000)]), (20, "x, off", vec![(100, 5, 200), (3, 9, 183)])] {
        all.push((compile(&format!("func @r(i64, i64) -> i64 export {{\n ss0 = slot 8 align 8\nblock0(init: i64, idx: i64):\n p = stack_addr ss0\n store init, p\n c = iconst.i64 {k}\n off = imul idx, c\n x = load.i64 p\n s = iadd {order}\n store s, p\n r = load.i64 p\n return r\n}}")), Run::Values(cases)));
    }
    all.push((compile("func @adc(i64, i64) -> i64 export {\nblock0(lo: i64, idx: i64):\n c12 = iconst.i64 12\n off = imul idx, c12\n k1 = iconst.i64 1\n _s, ov = uadd_overflow lo, k1\n hi = iadd lo, off\n ov64 = uext.i64 ov\n r = iadd hi, ov64\n return r\n}"),
        Run::Values(vec![(10, 5, 70), (u64::MAX, 5, u64::MAX.wrapping_add(61))])));
    let sh_st = compile("func @step(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n l = icmp ult a, b\n base = select l, a, b\n idx = uext.i64 l\n k = iconst.i64 3\n off = ishl idx, k\n r = iadd off, base\n return r\n}");
    let sc_st = compile("func @scaled(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n st = iconst.i64 12\n base = imul a, st\n ge = icmp sge a, b\n idx = uext.i64 ge\n k = iconst.i64 2\n off = imul k, idx\n r = iadd base, off\n return r\n}");
    let (mut sc1, mut sc2) = (Vec::new(), Vec::new());
    for a in [0u64, 1, 23, 1 << 63, u64::MAX - 1, u64::MAX] {
        for b in [0, 1, 23, 1 << 63, u64::MAX] {
            sc1.push((a, b, a.min(b).wrapping_add(if a < b { 8 } else { 0 })));
            sc2.push((a, b, a.wrapping_mul(12).wrapping_add(if (a as i64) >= (b as i64) { 2 } else { 0 })));
        }
    }
    all.push((sh_st, Run::Values(sc1)));
    all.push((sc_st, Run::Values(sc2)));
    all.push((compile("func @f(i64, i64) -> i64 export {\n ss0 = slot 64 align 8\nblock0(i: i64, u: i64):\n p = stack_addr ss0\n q = iadd p, i\n e = stack_addr ss0+64\n lt = icmp ult q, e\n r = uext.i64 lt\n return r\n}"),
        Run::Values([(0, 1), (1, 1), (63, 1), (64, 0), (65, 0), (u64::MAX, 1), (1 << 63, 0)].map(|(i, r)| (i, 0, r)).into())));

    // 4. Constant umulhi32 + shift fusion.
    let edges = [0u64, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff];
    for c in edges.into_iter().chain([0x5b4f_ffcb, 0x8000_0001, 0xcccc_cccd]) {
        for n in 0..32u8 {
            let args = if n % 2 == 0 { "x, c" } else { "c, x" };
            let res = if n == 0 { "r = uext.i64 h".into() } else { format!("k = iconst.i32 {n}\n q = ushr h, k\n r = uext.i64 q") };
            let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n x = trunc.i32 a\n c = iconst.i32 {c}\n h = umulhi {args}\n {res}\n return r\n}}"));
            assert!(f.code.windows(4).any(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xc1 && w[2] & 0xf8 == 0xe8 && w[3] == 32 + n));
            all.push((f, Run::Values(edges.map(|x| (0xdead_beef_0000_0000 | x, 0, (x * c) >> (32 + n))).into())));
        }
    }

    // 5. Imported functions through GOT on ELF only.
    let got_ir = "decl @ext(i64) -> i64 import\nfunc @f(i64, i64) -> i64 export {\nblock0(p: i64, n: i64):\n a = call @ext(p)\n b = iadd a, n\n c = call @ext(b)\n return c\n}";
    for (triple, got) in [(LINUX, true), (DARWIN, false), (WIN64, false)] {
        let f = compile_for(triple, got_ir);
        assert!(!f.relocs.is_empty() && f.relocs.len() <= 2);
        for r in &f.relocs {
            let at = r.offset as usize;
            if got { assert!(r.kind == RelocKind::X86GotPcRel32 && matches!(f.code[at - 2..at], [0xff, 0x15 | 0x25])); }
            else { assert!(r.kind == RelocKind::X86CallPc32 && matches!(f.code[at - 1], 0xe8 | 0xe9)); }
        }
    }

    // 6. Compares of differences with zero + 50k difference chain + 100k nonnull chain (stack safety).
    let diff_fn = |op: &str, cc: &str, tail: &str| compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n x = {op} a, b\n z = iconst.i64 0\n c = icmp {cc} x, z\n brif c, block1, block2\nblock1:\n one = iconst.i64 1\n return one\nblock2:\n{tail}}}\n"));
    let two = " two = iconst.i64 2\n return two\n";
    let (xor_ne, sub_eq, xor_kept) = (diff_fn("bxor", "ne", two), diff_fn("isub", "eq", two), diff_fn("bxor", "ne", " return x\n"));
    let count_rex = |g: &CompiledFunction, os: &[u8]| os.iter().map(|&o| count(&g.code, &[0x48, o])).sum::<usize>();
    for g in [&xor_ne, &sub_eq] { assert_eq!((count_rex(g, &[0x39, 0x3b]), count_rex(g, &[0x31, 0x33, 0x29, 0x2b])), (1, 0)); }
    let mut cir = String::from("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n z = iconst.i64 0\n x0 = bxor a, b\n");
    for i in 1..=50_000 { writeln!(cir, " x{i} = {} x{}, z", if i % 2 == 0 { "bxor" } else { "isub" }, i - 1).unwrap(); }
    cir.push_str(" c = icmp eq x50000, z\n brif c, block1, block2\nblock1:\n one = iconst.i64 1\n return one\nblock2:\n two = iconst.i64 2\n return two\n}\n");
    let chain = std::thread::Builder::new().stack_size(2 << 20).spawn(move || compile(&cir)).unwrap().join().unwrap();
    assert_eq!((count_rex(&chain, &[0x39, 0x3b]), count_rex(&chain, &[0x31, 0x33, 0x29, 0x2b])), (1, 0));
    let nn = |test: &str| {
        let mut ir = String::from("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n n0 = nonnull.i64 a\n");
        for i in 1..100_000 { writeln!(ir, " n{i} = nonnull.i64 n{}", i - 1).unwrap(); }
        write!(ir, " x = isub n99999, b\n{test}block1:\n one = iconst.i64 1\n return one\nblock2:\n two = iconst.i64 2\n return two\n}}\n").unwrap();
        std::thread::Builder::new().stack_size(2 << 20).spawn(move || compile(&ir)).unwrap().join().unwrap()
    };
    let (nn_eq, nn_dir) = (nn(" z = iconst.i64 0\n c = icmp eq x, z\n brif c, block1, block2\n"), nn(" brif x, block2, block1\n"));
    for g in [&nn_eq, &nn_dir] { assert_eq!((count_rex(g, &[0x39, 0x3b]), count_rex(g, &[0x29, 0x2b])), (1, 0)); }
    let m = u64::MAX;
    all.extend([
        (xor_ne, Run::Values(vec![(5, 5, 2), (5, 6, 1), (0, m, 1), (m, m, 2)])),
        (sub_eq, Run::Values(vec![(5, 5, 1), (5, 6, 2), (0, m, 2), (m, m, 1)])),
        (xor_kept, Run::Values(vec![(5, 5, 0), (5, 6, 1), (0, m, 1)])),
        (chain, Run::Values(vec![(5, 5, 1), (5, 6, 2), (0, m, 2), (m, m, 1)])),
        (nn_eq, Run::Values(vec![(5, 5, 1), (5, 6, 2), (m, 1, 2), (m, m, 1)])),
        (nn_dir, Run::Values(vec![(5, 5, 1), (5, 6, 2), (m, 1, 2), (m, m, 1)])),
    ]);

    // 7. Pair-copy + sync atomic load barriers.
    let slot_dst = compile("func @f(i64, i64) -> i64 export {\n ss0 = slot 16 align 8\nblock0(p: i64, q: i64):\n a = stack_addr ss0\n b = stack_addr ss0\n l1 = load.i64 p\n l2 = load.i64 p+8\n store l1, a\n store l2, b+8\n r0 = load.i64 a\n r1 = load.i64 b+8\n r = bxor r0, r1\n return r\n}");
    let same_base = on_buffer(" l1 = load.i64 p+8\n store l1, p+16\n l2 = load.i64 p\n store l2, p+8\n return z\n");
    let slot_src = compile("func @f(i64, i64) -> i64 export {\n ss0 = slot 16 align 8\nblock0(p: i64, q: i64):\n z = iconst.i64 0\n a = stack_addr ss0\n v = load.v128 p\n store v, a\n l1 = load.i64 a+8\n store l1, q+16\n l2 = load.i64 a\n store l2, q+8\n return z\n}");
    let slot_nar = compile("func @f(i64, i64) -> i64 export {\n ss0 = slot 16 align 8\nblock0(p: i64, q: i64):\n z = iconst.i64 0\n a = stack_addr ss0\n k0 = iconst.i64 0x1111111111111111\n k1 = iconst.i64 0x2222222222222222\n store k0, a\n store k1, a+8\n l1 = load.i64 a+8\n store l1, q+16\n l2 = load.i64 a\n store l2, q+8\n return z\n}");
    let mixed = on_buffer(" k = iconst.i64 8\n s = iadd p, k\n l1 = load.i64 p\n l2 = load.i64 s\n store l1, p+8\n store l2, p+16\n return z\n");
    let (ovl, rev_cp, vl, vs, al) = (
        on_buffer(" l1 = load.i64 p\n store l1, p+8\n l2 = load.i64 p+8\n store l2, p+16\n return z\n"),
        on_buffer(" l1 = load.i64 p\n store l1, q2+8\n l2 = load.i64 p+8\n store l2, q2\n return z\n"),
        on_buffer(" l1 = load.i64 volatile p\n store l1, p+8\n l2 = load.i64 p+8\n store l2, p+16\n return z\n"),
        on_buffer(" l1 = load.i64 p\n store volatile l1, p+8\n l2 = load.i64 p+8\n store l2, p+16\n return z\n"),
        on_buffer(" l1 = load.i64 p\n store l1, q+8\n l2 = load.i64 p+8\n store l2, q+16\n return z\n"),
    );
    for f in [&slot_dst, &same_base, &mixed] { assert_eq!(sse_stores(f), 1); }
    assert_eq!(sse_stores(&slot_src), 2);
    for f in [&slot_nar, &ovl, &rev_cp, &vl, &vs, &al] { assert_eq!(sse_stores(f), 0); }
    let (acq, sc, relx) = (
        on_buffer(" l1 = load.i64 p\n l2 = load.i64 p+8\n a = atomic_load.i64 acquire p\n store l1, p+16\n store l2, p+24\n r = bxor a, z\n return r\n"),
        on_buffer(" l1 = load.i64 p\n l2 = load.i64 p+8\n a = atomic_load.i64 seqcst p\n store l1, p+16\n store l2, p+24\n r = bxor a, z\n return r\n"),
        on_buffer(" l1 = load.i64 p\n l2 = load.i64 p+8\n a = atomic_load.i64 relaxed p\n store l1, p+16\n store l2, p+24\n r = bxor a, z\n return r\n"),
    );
    assert_eq!((sse_stores(&acq), sse_stores(&sc), sse_stores(&relx)), (0, 0, 1));
    let (w0, w1) = (word(0), word(1));
    all.extend([
        (slot_dst, Run::Buffer(buffer(&[]), Some(w0 ^ w1))), (same_base, Run::Buffer(buffer(&[(1, w0), (2, w1)]), Some(0))),
        (slot_src, Run::Buffer(buffer(&[(1, w0), (2, w1)]), Some(0))), (slot_nar, Run::Buffer(buffer(&[(1, w0), (2, w1)]), Some(0))),
        (mixed, Run::Buffer(buffer(&[(1, w0), (2, w1)]), Some(0))), (ovl, Run::Buffer(buffer(&[(1, w0), (2, w0)]), Some(0))),
        (rev_cp, Run::Buffer(buffer(&[(1, w0)]), Some(0))), (vl, Run::Buffer(buffer(&[(1, w0), (2, w0)]), Some(0))),
        (vs, Run::Buffer(buffer(&[(1, w0), (2, w0)]), Some(0))), (al, Run::Buffer(buffer(&[(1, w0), (2, w0)]), Some(0))),
        (acq, Run::Buffer(buffer(&[(2, w0), (3, w1)]), Some(w0))), (sc, Run::Buffer(buffer(&[(2, w0), (3, w1)]), Some(w0))),
        (relx, Run::Buffer(buffer(&[(2, w0), (3, w1)]), Some(w0))),
    ]);

    // 8. SeqCst fence (`lock or [rsp], 0`) + explicit mfence/lfence/sfence + clobbers flags.
    assert!(!forge_x86_64::inst::MInst::Fence(forge_x86_64::inst::FenceKind::SeqCst).keeps_flags());
    let lock_or = [0xF0, 0x48, 0x83, 0x0C, 0x24, 0x00];
    for (sym, want) in [("__forge_x86_mfence", [0x0F, 0xAE, 0xF0]), ("__forge_x86_lfence", [0x0F, 0xAE, 0xE8]), ("__forge_x86_sfence", [0x0F, 0xAE, 0xF8])] {
        let f = compile(&format!("decl @{sym}() import\nfunc @f() export {{\nblock0:\n call @{sym}()\n return\n}}"));
        assert_eq!((count(&f.code, &want), count(&f.code, &lock_or)), (1, 0));
    }
    let cmp_f = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n a = iconst.i64 11\n b = iconst.i64 29\n c = icmp eq x, y\n s0 = select c, a, b\n fence seqcst\n brif c, block1, block2\nblock1:\n r1 = iadd s0, a\n return r1\nblock2:\n r2 = iadd s0, b\n return r2\n}");
    let and_f = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n m = iconst.i64 3\n a = iconst.i64 100\n b = iconst.i64 200\n k = band x, m\n s0 = select k, a, b\n fence seqcst\n s1 = select k, y, a\n r = iadd s0, s1\n return r\n}");
    for f in [&cmp_f, &and_f] { assert_eq!((count(&f.code, &lock_or), count(&f.code, &[0x0F, 0xAE, 0xF0])), (1, 0)); }
    all.push((cmp_f, Run::Values(vec![(0, 0, 22), (7, 7, 22), (0, 1, 58), (7, 8, 58), (m, m, 22), (m, 0, 58)])));
    all.push((and_f, Run::Values(vec![(0, 5, 300), (4, 5, 300), (1, 5, 105), (3, 7, 107), (m, 9, 109)])));

    // 9. Compatible nonzero ctz & BMI1 tzcnt.
    let g_ir = "func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n brif x, block1, block2\nblock1:\n v = nonnull.i64 x\n t = ctz.i64 v\n z = iconst.i64 0\n eq = icmp eq t, z\n r = select eq, y, t\n return r\nblock2:\n n = iconst.i64 64\n return n\n}";
    let a_ir = "func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n t = ctz.i64 x\n return t\n}";
    let (cf_g, cf_a) = (compile(g_ir), compile(a_ir));
    let (cf_gb, cf_ab) = (compile(&g_ir.replace("export {", "export target_features \"bmi1\" {")), compile(&a_ir.replace("export {", "export target_features \"bmi1\" {")));
    let pfx = |cf: &CompiledFunction| cf.code.windows(4).any(|w| w[0] == 0xf3 && (0x40..=0x4f).contains(&w[1]) && w[2..] == [0x0f, 0xbc]) || has(&cf.code, &[0xf3, 0x0f, 0xbc]);
    assert!(pfx(&cf_g) && pfx(&cf_gb) && pfx(&cf_ab) && !pfx(&cf_a) && count(&cf_a.code, &[0x0f, 0x44]) == 1 && count(&cf_ab.code, &[0x0f, 0x44]) == 0);
    let mut gc = vec![(0, 101, 64), (1, 101, 101), (3, 101, 101)];
    gc.extend((1..64).map(|n| (1u64 << n, 101, n)));
    let mut ac = vec![(0, 0, 64), (1, 0, 0), (3, 0, 0)];
    ac.extend((1..64).map(|n| (1u64 << n, 0, n)));
    all.push((cf_g, Run::Values(gc.clone())));
    all.push((cf_a, Run::Values(ac.clone())));
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("bmi1") {
        all.push((cf_gb, Run::Values(gc)));
        all.push((cf_ab, Run::Values(ac)));
    }

    // 10. Dynamic bit set/test/clear wrap 32- and 64-bit counts.
    for (ty, bits) in [("i32", 32u64), ("i64", 64)] {
        let mask = if bits == 32 { u64::from(u32::MAX) } else { u64::MAX };
        for op in ["set", "test", "clear"] {
            let comb = match op {
                "set" if bits == 32 => " r = bor x, m\n z = uext.i64 r", "set" => " z = bor x, m",
                "test" => " b = band x, m\n c = icmp ne b, zval\n z = uext.i64 c", _ => " b = band x, m\n c = icmp eq b, zval\n z = uext.i64 c",
            };
            let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(a: i64, n: i64):\n zero = iconst.i64 0\n zval = iconst.{ty} 0\n x = {}\n k = {}\n one = iconst.{ty} 1\n m = ishl one, k\n{comb}\n return z\n}}",
                if bits == 32 { "trunc.i32 a" } else { "iadd a, zero" }, if bits == 32 { "trunc.i32 n" } else { "iadd n, zero" }));
            assert_eq!(count(&f.code, &[0x0f, if op == "set" { 0xab } else { 0xa3 }]), 1);
            let cases = [0u64, 1, 0xfeed_face_1234_5678, u64::MAX, 1 << 63].into_iter().flat_map(|a| {
                (0..130u64).chain([255, 256, u64::MAX, 1 << 63]).map(move |n| {
                    let bit = 1u64 << (n % bits);
                    (a, n, match op { "set" => (a | bit) & mask, "test" => u64::from((a & mask & bit) != 0), _ => u64::from((a & mask & bit) == 0) })
                })
            }).collect();
            all.push((f, Run::Values(cases)));
        }
    }
    let refs: Vec<_> = all.iter().map(|(f, r)| (f, r.clone())).collect();
    run("peephole-misc", &refs);
}

// ========================================================================= Layout

mod layout {
    use super::*;

    const JMP: u8 = 0xeb;
    const NUMBERS: [u64; 10] = [0, 1, 4, 5, 6, 99, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x8000_0000_0000_0000];
    fn pairs() -> impl Iterator<Item = (u64, u64)> { NUMBERS.into_iter().flat_map(|a| NUMBERS.into_iter().map(move |b| (a, b))) }

    fn compile_ordered(ir: &str) -> CompiledFunction {
        let m = parse_verify(ir);
        let mut body = m.defined_funcs().next().unwrap().1.clone();
        body.emit_order = body.layout.clone();
        let f = X64Isa::new(Triple::parse(LINUX).unwrap()).compile_function(&m.decls, &body, &mut CodegenContext::default()).unwrap();
        assert!(f.relocs.is_empty());
        f
    }

    #[test]
    fn empty_edges_and_consecutive_empty_blocks() {
        let m = parse_verify("func @f(i32) -> i64 export {\nblock0(p: i32):\n h = iconst.i64 931373\n k = iconst.i64 15100\n m0 = iconst.i32 686371974\n a0 = band p, m0\n brif a0, block3(k), block1\nblock3(u: i64):\n return u\nblock1:\n k2 = iconst.i64 3341607620413432\n dd = iconst.i64 29707\n m1 = iconst.i32 1\n a1 = band p, m1\n z = iconst.i32 0\n c = icmp eq a1, z\n brif c, block3(k2), block2(dd)\nblock2(hv: i64):\n return h\n}");
        let body = m.defined_funcs().next().unwrap().1;
        let cases = vec![(0, 0, 3_341_607_620_413_432), (1, 0, 931_373), (2, 0, 15_100)];
        let mut funcs = Vec::new();
        for triple in [LINUX, DARWIN] {
            let isa = X64Isa::new(Triple::parse(triple).unwrap());
            for fast in [false, true] {
                let mut ctx = CodegenContext::new();
                ctx.fast = fast;
                let f = isa.compile_function(&m.decls, body, &mut ctx).unwrap();
                let j = find(&f.code, &[0x40, 0xf6, 0xc7, 1]) + 4;
                let (len, disp) = match &f.code[j..] {
                    [0x75, d, ..] => (2, i32::from(*d as i8)),
                    [0x0f, 0x85, a, b, c, d, ..] => (6, i32::from_le_bytes([*a, *b, *c, *d])),
                    _ => panic!("expected jne at {j}: {:02x?}", f.code),
                };
                let target = (j + len).checked_add_signed(disp as isize).unwrap();
                assert!(target < f.code.len() && f.code.last() == Some(&0xc3));
                if !fast { assert_eq!(f.code[target], 0xc3); }
                funcs.push((f, Run::Values(cases.clone())));
            }
        }
        let refs: Vec<_> = funcs.iter().map(|(f, r)| (f, r.clone())).collect();
        run("layout-empty-edge", &refs);

        let consec = "func @f(i32) export {\nblock0(p: i32):\n brif p, block1, block2\nblock1:\n return\nblock2:\n brif p, block3, block4\nblock3:\n jump block4\nblock4:\n k = iconst.i64 7\n jump block5(k)\nblock5(u: i64):\n return\n}";
        assert_eq!(compile_ordered(consec).code, [0x85, 0xff, 0x74, 1, 0xc3, 0xc3]);
        assert_eq!(compile_ordered(&consec.replace("return", "trap 1")).code, [0x85, 0xff, 0x74, 2, 0x0f, 0x0b, 0x0f, 0x0b]);
    }

    #[test]
    fn edge_hoisting_tail_merging_and_sign_bit_tests() {
        let diamond = |cc: &str, taken: bool| compile_ordered(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n k = iconst.i64 100\n d = imul a, b\n c = icmp {cc} a, b\n brif c, {}\nblock1:\n s = iadd a, k\n jump block2(s)\nblock2(v: i64):\n t = iadd v, d\n r = iadd t, a\n return r\n}}\n",
            if taken { "block2(d), block1" } else { "block1, block2(d)" }
        ));
        let (eq, ult) = (diamond("eq", true), diamond("ult", false));
        for f in [&eq, &ult] {
            assert!(count(&f.code, &[JMP]) == 0 && find(&f.code, &[0x48, 0x89, 0xc8]) < find(&f.code, &[0x48, 0x39, 0xf7]));
        }
        let lp = compile_ordered("func @f(i64, i64) -> i64 export {\nblock0(n: i64, x: i64):\n z = iconst.i64 0\n jump block1(z, x, z)\nblock1(i: i64, acc: i64, prev: i64):\n one = iconst.i64 1\n i2 = iadd i, one\n m = imul acc, i2\n nacc = iadd m, prev\n c = icmp ult i2, n\n brif c, block1(i2, nacc, acc), block2\nblock2:\n r = iadd nacc, acc\n return r\n}\n");
        assert_eq!(count(&lp.code, &[JMP]), 1);

        let tails = |st: &str, join: bool| compile_ordered(&format!(
            "func @f(i64, i64) -> i64 export {{\nblock0(p: i64, x: i64):\n k = iconst.i64 5\n c = icmp ult x, k\n brif c, block1, block2\nblock1:\n a = iadd x, k\n store a, p\n{st}{e}block2:\n b = imul x, k\n store b, p\n{st}{e}{l}}}\n",
            e = if join { " jump block3\n" } else { " return x\n" }, l = if join { "block3:\n r = load.i64 p\n return r\n" } else { "" }
        ));
        let (join, short, long) = (tails(" store x, p+8\n store k, p+16\n", true), tails(" store x, p+8\n", false), tails(" store x, p+8\n store k, p+16\n store x, p+24\n", false));
        assert_eq!((count(&join.code, &[0x48, 0x89, 0x77, 0x08]), count(&join.code, &[JMP])), (1, 1));
        assert_eq!((count(&short.code, &[0x48, 0x89, 0x47, 0x08]), count(&short.code, &[JMP])), (2, 0));
        assert_eq!((count(&long.code, &[0x48, 0x89, 0x47, 0x08]), count(&long.code, &[JMP])), (1, 1));

        // Sign-bit unsigned compares become `test`.
        let set = |ty: &str, cc: &str, k: u64| compile_ordered(&format!("func @f({ty}, i64) -> i64 export {{\nblock0(x: {ty}, y: i64):\n k = iconst.{ty} {k}\n c = icmp {cc} x, k\n r = uext.i64 c\n return r\n}}\n"));
        let mut all: Vec<(CompiledFunction, Run)> = Vec::new();
        for (cc, k, want, m) in [("ugt", 0x7fff_ffffu64, 0x98u8, (|x| x > 0x7fff_ffff) as fn(u32) -> bool), ("uge", 0x8000_0000, 0x98, |x| x >= 0x8000_0000), ("ule", 0x7fff_ffff, 0x99, |x| x <= 0x7fff_ffff), ("ult", 0x8000_0000, 0x99, |x| x < 0x8000_0000)] {
            let f = set("i32", cc, k);
            assert_eq!(f.code, [0x31, 0xc0, 0x85, 0xff, 0x0f, want, 0xc0, 0xc3]);
            all.push((f, Run::Values(NUMBERS.into_iter().map(|x| (x, 0, u64::from(m(x as u32)))).collect())));
        }
        let wide = set("i64", "ult", 1 << 63);
        assert_eq!(wide.code, [0x31, 0xc0, 0x48, 0x85, 0xff, 0x0f, 0x99, 0xc0, 0xc3]);
        all.push((wide, Run::Values(NUMBERS.into_iter().map(|x| (x, 0, u64::from(x < 1 << 63))).collect())));
        for (cc, k) in [("ugt", 0x7fff_fffeu64), ("ult", 0x8000_0001), ("uge", 0x7fff_ffff), ("ule", 0x8000_0000), ("sgt", 0x7fff_ffff), ("eq", 0x8000_0000)] {
            assert_eq!(count(&set("i32", cc, k).code, &[0x85, 0xff]), 0);
        }
        let br = compile_ordered("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n k = iconst.i64 9223372036854775808\n c = icmp ult x, k\n brif c, block1, block2\nblock1:\n r = iadd x, y\n return r\nblock2:\n return y\n}\n");
        assert_eq!(br.code[..5], [0x48, 0x85, 0xff, 0x78, br.code[4]]);
        let carry = compile_ordered("func @f(i32, i64) -> i64 export {\nblock0(x: i32, y: i64):\n k = iconst.i32 2147483648\n c = icmp ult x, k\n z = uext.i64 c\n r = iadd y, z\n return r\n}\n");
        assert_eq!(carry.code, [0x31, 0xc0, 0x85, 0xff, 0x0f, 0x99, 0xc0, 0x48, 0x01, 0xf0, 0xc3]);

        let model = |t: fn(u64, u64) -> bool| pairs().map(|(a, b)| (a, b, (if t(a, b) { a.wrapping_mul(b) } else { a.wrapping_add(100) }).wrapping_add(a.wrapping_mul(b)).wrapping_add(a))).collect();
        let steps = |n: u64, x: u64| { let (mut i, mut a, mut p) = (0, x, 0u64); loop { i += 1; (a, p) = (a.wrapping_mul(i).wrapping_add(p), a); if i >= n { return a.wrapping_add(p); } } };
        let first = |x: u64| if x < 5 { x + 5 } else { x.wrapping_mul(5) };
        let tcases = |w: fn(u64, u64) -> [u64; 4], r: fn(u64, u64) -> u64| NUMBERS.into_iter().map(|x| (x, r(x, first(x)), w(x, first(x)))).collect();
        all.extend([
            (eq, Run::Values(model(|a, b| a == b))), (ult, Run::Values(model(|a, b| a >= b))),
            (lp, Run::Values([0u64, 1, 2, 3, 7].into_iter().flat_map(|n| NUMBERS.into_iter().map(move |x| (n, x, steps(n, x)))).collect())),
            (join, Run::Buffer4(tcases(|x, a| [a, x, 5, !0], |_, a| a))),
            (short, Run::Buffer4(tcases(|x, a| [a, x, !0, !0], |x, _| x))),
            (long, Run::Buffer4(tcases(|x, a| [a, x, 5, x], |x, _| x))),
            (br, Run::Values(pairs().map(|(x, y)| (x, y, if x < 1 << 63 { x.wrapping_add(y) } else { y })).collect())),
            (carry, Run::Values(pairs().map(|(x, y)| (x, y, y.wrapping_add(u64::from((x as u32) < 0x8000_0000)))).collect())),
        ]);
        let refs: Vec<_> = all.iter().map(|(f, r)| (f, r.clone())).collect();
        run("layout-all", &refs);
    }
}

// ========================================================================= Switch & Pow2 Switch

mod switches {
    use super::*;

    fn has_bt(f: &CompiledFunction) -> bool { has(&f.code, &[0x0f, 0xa3]) }
    fn has_jt(f: &CompiledFunction) -> bool { f.code.windows(2).any(|w| w[0] == 0xff && w[1] & 0xf8 == 0xe0) }
    fn count_cmp8(code: &[u8], imm: u8) -> usize { code.windows(3).filter(|w| w[0] == 0x83 && (w[1] & 0xf8) == 0xf8 && w[2] == imm).count() }
    fn dirty(bits: u32, x: u64) -> u64 { if bits == 64 { x } else { x | 0xdead_beef_5a5a_a5a5 << bits } }

    fn probes(bits: u32, keys: impl Iterator<Item = u64>) -> Vec<u64> {
        let mask = u64::MAX >> (64 - bits);
        let mut v: Vec<u64> = (0..140).chain([63, 64, 127, 128, 255, 256, 1 << 16, 1 << 31, 1 << 32, mask, mask >> 1, (mask >> 1) + 1]).collect();
        for k in keys { v.extend([k.wrapping_sub(1), k, k.wrapping_add(1), k ^ (1 << (bits - 1)), k.wrapping_add(32), k.wrapping_add(64)]); }
        for x in &mut v { *x &= mask; }
        v.sort_unstable();
        v.dedup();
        v
    }

    fn dispatch_ir(bits: u32, cases: &[(u64, usize)], arms: usize, trap: bool) -> String {
        let list = cases.iter().map(|(k, a)| format!("{k}: block{}", a + 1)).collect::<Vec<_>>().join(", ");
        let mut ir = format!("func @f(i{bits}, i64) -> i64 export {{\nblock0(x: i{bits}, y: i64):\n switch x, block{} [{list}]\n", arms + 1);
        for a in 1..=arms + 1 {
            if a == arms + 1 && trap { writeln!(ir, "block{a}:\n trap 1").unwrap(); }
            else { writeln!(ir, "block{a}:\n k{a} = iconst.i64 {}\n z{a} = bxor y, y\n r{a} = iadd z{a}, k{a}\n return r{a}", a * 100).unwrap(); }
        }
        ir + "}\n"
    }

    fn check_dispatch(all: &mut Vec<(CompiledFunction, Run)>, bits: u32, cases: &[(u64, usize)], arms: usize) -> CompiledFunction {
        let f = compile(&dispatch_ir(bits, cases, arms, false));
        let rs = probes(bits, cases.iter().map(|c| c.0)).into_iter()
            .map(|x| (dirty(bits, x), (cases.iter().find(|c| c.0 == x).map_or(arms, |c| c.1) as u64 + 1) * 100)).collect();
        all.push((f.clone(), Run::OneArg(rs, 0)));
        f
    }

    fn push_masked(all: &mut Vec<(CompiledFunction, Run)>, f: &CompiledFunction, runs: Vec<(u64, u64)>, mask: u64) {
        if mask == u64::MAX { return all.push((f.clone(), Run::OneArg(runs, 0))); }
        let mut code = vec![0x48, 0x83, 0xec, 8, 0xe8, 0, 0, 0, 0, 0x48, 0x83, 0xc4, 8, 0x48, 0xb9];
        code.extend_from_slice(&mask.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x21, 0xc8, 0xc3]);
        code.resize(code.len().next_multiple_of(16), 0xcc);
        let rel = code.len() as i32 - 9;
        code[5..9].copy_from_slice(&rel.to_le_bytes());
        code.extend_from_slice(&image(f));
        all.push((CompiledFunction { code, constants: Vec::new(), ..f.clone() }, Run::OneArg(runs, 0)));
    }

    #[test]
    fn bitmaps_ranges_jump_tables_and_alignment() {
        let mut all = Vec::new();
        for bits in [8, 16, 32, 64] {
            for (lo, hi) in [(0u64, 2u64), (1, 3), (1, 31), (1, 32), (5, 40), (2, 63), (60, 70), (100, 127)] {
                let cases: Vec<_> = (lo..=hi).map(|k| (k, usize::from(k % 3 == (lo + 1) % 3 || k == lo + 7))).collect();
                let f = check_dispatch(&mut all, bits, &cases, 2);
                assert!(has_bt(&f) && !has_jt(&f));
                if lo == 1 && hi == 3 { assert!(f.code.windows(2).any(|w| w[0] & 0xf8 == 0xf8 && w[1] == 2)); }
            }
            let digits: Vec<_> = (48..58).map(|k| (k, 0)).collect();
            let fd = check_dispatch(&mut all, bits, &digits, 1);
            assert!(!has_bt(&fd) && !has_jt(&fd));
            let many: Vec<_> = (3..30).filter(|k| k % 7 != 0).map(|k| (k, (k % 5) as usize)).collect();
            let jt = check_dispatch(&mut all, bits, &many, 5);
            assert!(has_jt(&jt) && has(&jt.code, &[0x0f, 0xbf]));
            let sparse: Vec<_> = [0, 1, 2, 60, 61, 90, 110, 127].iter().enumerate().map(|(i, &k)| (k, i / 2)).collect();
            check_dispatch(&mut all, bits, &sparse, 4);
        }
        for bits in [8, 32, 64] {
            for keys in [&[1u64, 3, 5][..], &[9, 10, 13, 32], &[0, 31, 32, 63], &[33, 47, 92], &[70, 72, 74, 120]] {
                assert!(has_bt(&check_dispatch(&mut all, bits, &keys.iter().map(|&k| (k, 0)).collect::<Vec<_>>(), 1)));
            }
        }
        let top = u64::MAX - 10;
        check_dispatch(&mut all, 64, &[(top, 0), (top + 2, 0), (top + 5, 0), (u64::MAX, 0)], 1);
        check_dispatch(&mut all, 64, &[1u64 << 40, (1 << 40) + 1, (1 << 40) + 2, 1 << 63, u64::MAX].into_iter().enumerate().map(|(i, k)| (k, i % 3)).collect::<Vec<_>>(), 3);

        // Unreachable default omits bounds check.
        let mut um = parse_verify(&dispatch_ir(32, &[(1, 0), (2, 1), (3, 0)], 2, true));
        um.decls.unreachable_traps = true;
        let uf = X64Isa::new(Triple::parse(LINUX).unwrap()).compile_function(&um.decls, um.defined_funcs().next().unwrap().1, &mut CodegenContext::default()).unwrap();
        let bt = find(&uf.code, &[0x0f, 0xa3]);
        assert!(has(&uf.code[..bt], &[0b1010, 0, 0, 0]) && !has(&uf.code, &[0x83, 0xff]));
        all.push((uf, Run::OneArg(vec![(1, 100), (2, 200), (3, 100)], 0)));

        // Literals vs wide offsets.
        let cases32: Vec<_> = (0..32).map(|k| (k, (k % 5) as usize)).collect();
        let mut lit_b = String::from(" t0 = bitcast.f64 y\n");
        for i in 1..=2150 { writeln!(lit_b, " c{i} = fconst.f64 {:#x}\n t{i} = fadd t{}, c{i}", (i as f64 + 0.25).to_bits(), i - 1).unwrap(); }
        lit_b.push_str(" v = bitcast.i64 t2150\n z1 = bxor v, v");
        let lf = compile(&dispatch_ir(64, &cases32, 5, false).replace(" z1 = bxor y, y", &lit_b));
        assert!(lf.code.len() < i16::MAX as usize && image(&lf).len() > i16::MAX as usize && has_jt(&lf) && has(&lf.code, &[0x0f, 0xbf]));
        all.push((lf, Run::OneArg(vec![(0, 100), (4, 500), (31, 200), (32, 600)], 0)));

        let mut wide_b = String::from(" t0 = iconst.i64 17\n");
        for i in 1..=6000 { writeln!(wide_b, " m{i} = imul t{}, y\n t{i} = iadd m{i}, y", i - 1).unwrap(); }
        wide_b.push_str(" z1 = bxor t6000, t6000");
        let wf = compile(&dispatch_ir(64, &cases32, 5, false).replace(" z1 = bxor y, y", &wide_b));
        assert!(wf.code.len() > i16::MAX as usize && has_jt(&wf) && !has(&wf.code, &[0x0f, 0xbf]));
        all.push((wf, Run::OneArg(vec![(0, 100), (4, 500), (31, 200), (32, 600)], 0)));

        // Dense cluster with sparse outlier uses jump table; jump table alignment uses int3.
        let dcases: Vec<_> = [1u64, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 255].into_iter().enumerate().map(|(i, k)| (k, i)).collect();
        assert!(has_jt(&check_dispatch(&mut all, 8, &dcases, dcases.len())));
        let mut saw_pad = false;
        for arms in 5..=12 {
            let f = compile(&dispatch_ir(64, &(0..arms).map(|k| (k as u64, k)).collect::<Vec<_>>(), arms, false));
            let lea = find(&f.code, &[0x4C, 0x8D, 0x1D]);
            let base = (lea as isize + 7 + i32::from_le_bytes(f.code[lea + 3..lea + 7].try_into().unwrap()) as isize) as usize;
            let end = f.code[..base].iter().rposition(|&b| b == 0xC3).unwrap() + 1;
            let pad = &f.code[end..base];
            assert!(base % 4 == 0 && pad.len() < 4 && pad.iter().all(|&b| b == 0xCC));
            saw_pad |= !pad.is_empty();
        }
        assert!(saw_pad);
        let refs: Vec<_> = all.iter().map(|(f, r)| (f, r.clone())).collect();
        run("switch-dispatch", &refs);
    }

    #[test]
    fn value_tables_shared_arms_and_binary_tree_pivots() {
        let mut all = Vec::new();
        let val_check = |all: &mut Vec<(CompiledFunction, Run)>, bits: u32, ret: u32, cases: &[(u64, i64)], def: i64, direct: bool, join: bool| {
            let (ty, rt) = (format!("i{bits}"), format!("i{ret}"));
            let list = (0..cases.len()).map(|i| if direct { format!("{}: block99(c{i}, x)", cases[i].0) } else { format!("{}: block{}", cases[i].0, i + 1) }).collect::<Vec<_>>().join(", ");
            let mut ir = format!("func @f({ty}) -> {rt} export {{\nblock0(x: {ty}):\n");
            if direct { for (i, (_, v)) in cases.iter().enumerate() { writeln!(ir, " c{i} = iconst.{rt} {v}").unwrap(); } }
            writeln!(ir, " switch x, block98 [{list}]").unwrap();
            if !direct {
                for (i, (_, v)) in cases.iter().enumerate() {
                    writeln!(ir, "block{}:\n v{i} = iconst.{rt} {v}\n {}", i + 1, if join { format!("jump block99(v{i}, x)") } else { format!("return v{i}") }).unwrap();
                }
            }
            writeln!(ir, "block98:\n d = iconst.{rt} {def}\n {}", if join || direct { "jump block99(d, x)" } else { "return d" }).unwrap();
            if join || direct { writeln!(ir, "block99(r: {rt}, w: {ty}):\n m = bxor w, x\n n = iconst.{ty} 0\n o = icmp eq m, n\n t = select o, r, r\n return t").unwrap(); }
            ir.push_str("}\n");
            let f = compile(&ir);
            let mask = u64::MAX >> (64 - ret);
            let runs = probes(bits, cases.iter().map(|c| c.0)).into_iter().map(|x| (dirty(bits, x), cases.iter().find(|c| c.0 == x).map_or(def, |c| c.1) as u64 & mask)).collect();
            push_masked(all, &f, runs, mask);
            f
        };
        for (set, width) in [
            (&[3i64, 250, 17, 9, 200, 0, 1, 77][..], 1u32), (&[-3, 100, -128, 127, 5, 6, -1, 0], 1),
            (&[300, 2, 65535, 4, 999, 12, 1, 0], 2), (&[-300, 2, -32768, 4, 999, 12, 1, 0], 2),
            (&[300, 2, 4_000_000_000, 4, 999, 12, 1, 0], 4), (&[300, -2_000_000_000, 5, 4, 999, 12, 1, 0], 4),
            (&[300, 1 << 50, 5, 4, 999, 12, 1, -9], 8), (&[1, 0, 0, 1, 1, 0, 1, 1], 0), (&[4, 4, 9, 9, 4, 7, 7, 9], 1),
        ] {
            for bits in [8, 32, 64] {
                for ret in [8, 16, 32, 64] {
                    let half = 1i64 << (ret - 1).min(62);
                    if ret < 64 && set.iter().any(|&v| v < -half || v >= 2 * half) { continue; }
                    for (direct, join) in [(false, true), (true, true), (false, false)] {
                        for lo in [0u64, 2, 40, 100] {
                            let cases: Vec<_> = set.iter().enumerate().map(|(i, &v)| (lo + i as u64, v)).collect();
                            let f = val_check(&mut all, bits, ret, &cases, 1, direct, join);
                            if width <= 4 { assert!(!has_jt(&f) && has_bt(&f) == (width == 0)); }
                        }
                    }
                }
            }
        }
        // Holes, bool membership, 64-bit aligned table.
        let holes: Vec<_> = (4..20u64).filter(|k| k % 3 != 0).map(|k| (k, (k * 7 % 50) as i64)).collect();
        for def in [5, -70000] { assert!(!has_jt(&val_check(&mut all, 32, 64, &holes, def, false, true))); }
        assert!(has_bt(&val_check(&mut all, 8, 8, &[9, 10, 13, 32, 47].map(|k| (k, 1)), 0, false, true)));
        let c64: Vec<_> = (0..8u64).map(|k| (k, 0x0123_4567_89ab_cdef_i64.wrapping_mul(k as i64 | 1))).collect();
        let f64 = val_check(&mut all, 32, 64, &c64, 7, false, true);
        if !has_jt(&f64) {
            let [t] = &f64.constants[..] else { panic!() };
            assert_eq!((&t.bytes, t.align, t.refs.len()), (&c64.iter().flat_map(|c| c.1.to_le_bytes()).collect::<Vec<_>>(), 8, 1));
        }

        // Shared arm, computing arm, several join args + table dedup.
        let arms: String = (1..=6).map(|i| format!("block{i}:\n v{i} = iconst.i64 {}\n jump block9(v{i})\n", i * 11)).collect();
        let sir = format!("func @f(i64) -> i64 export {{\nblock0(x: i64):\n h = iconst.i64 100\n c = icmp ugt x, h\n brif c, block3, block7\nblock7:\n switch x, block8 [{}]\n{arms}block8:\n d = imul x, x\n jump block9(d)\nblock9(r: i64):\n return r\n}}", (0..6).map(|i| format!("{i}: block{}", i + 1)).collect::<Vec<_>>().join(", "));
        let sf = compile(&sir);
        assert!(!has_jt(&sf) && has_jt(&compile(&sir.replace("v2 = iconst.i64 22\n jump", "w2 = iconst.i64 22\n v2 = iadd w2, x\n jump"))));
        all.push((sf, Run::OneArg(probes(64, 0..6).into_iter().map(|x| (x, if x > 100 { 33 } else if x < 6 { (x + 1) * 11 } else { x * x })).collect(), 0)));

        let jarms: String = (1..=8).map(|i| format!("block{i}:\n a{i} = iconst.i64 {}\n b{i} = iconst.i32 {}\n jump block10(a{i}, y, b{i})\n", i * 13 % 101, i * 29 % 211)).collect();
        let jir = format!("func @f(i32) -> i64 export {{\nblock0(x: i32):\n k = iconst.i32 3\n z = imul x, k\n y = uext.i64 z\n switch x, block9 [{}]\n{jarms}block9:\n d = iconst.i64 1\n e = iconst.i32 2\n jump block10(d, y, e)\nblock10(p: i64, q: i64, s: i32):\n t = uext.i64 s\n u = iadd p, q\n v = iadd u, t\n return v\n}}", (0..8).map(|i| format!("{}: block{}", i + 20, i + 1)).collect::<Vec<_>>().join(", "));
        let jf = compile(&jir);
        assert!(!has_jt(&jf));
        all.push((jf, Run::OneArg(probes(32, 20..28).into_iter().map(|x| { let y = u64::from((x as u32).wrapping_mul(3)); (dirty(32, x), if (20..28).contains(&x) { y + (x - 19) * 13 % 101 + (x - 19) * 29 % 211 } else { y + 3 }) }).collect(), 0)));
        let twice = (1..=8).fold(jir, |ir, i| ir.replace(&format!("b{i} = iconst.i32 {}\n", i * 29 % 211), &format!("b{i} = iconst.i32 {}\n", i * 13 % 101)));
        let [t] = &compile(&twice).constants[..] else { panic!() };
        assert_eq!((&t.bytes, t.refs.len()), (&(1..=8).map(|i| (i * 13 % 101) as u8).collect::<Vec<_>>(), 2));

        // Binary-tree switches: zero duplicate pivot compares + block args.
        let ascii: [u64; 12] = (*b"!#&*<>[\\]_`~").map(u64::from);
        let acases: Vec<_> = ascii.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        for bits in [8, 16, 32, 64] {
            let f = check_dispatch(&mut all, bits, &acases, acases.len());
            assert!(!has_bt(&f) && !has_jt(&f) && ascii.iter().all(|&k| count_cmp8(&f.code, k as u8) == 1));
        }
        let tri = [10u64, 60, 120];
        let tcases: Vec<_> = tri.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        for bits in [8, 32, 64] {
            let f = check_dispatch(&mut all, bits, &tcases, 3);
            assert!(!has_bt(&f) && !has_jt(&f) && tri.iter().all(|&k| count_cmp8(&f.code, k as u8) == 1));
        }
        let mut mixed = Vec::new();
        for (arm, rng) in [(0, 0..=2u64), (1, 10..=10), (2, 20..=25), (3, 40..=40), (4, 60..=65), (5, 90..=90), (6, 110..=115), (7, 127..=127)] {
            mixed.extend(rng.map(|k| (k, arm)));
        }
        for bits in [8, 16, 32, 64] {
            let f = check_dispatch(&mut all, bits, &mixed, 8);
            assert!(!has_bt(&f) && !has_jt(&f) && [10u8, 40, 90, 127].iter().all(|&k| count_cmp8(&f.code, k) == 1));
        }
        let bnd: Vec<_> = [0, 1, 0x7fff_ffff, 0x8000_0000, 1u64 << 40, i64::MAX as u64, i64::MIN as u64, u64::MAX - 1, u64::MAX].into_iter().enumerate().map(|(i, k)| (k, i)).collect();
        let bf = check_dispatch(&mut all, 64, &bnd, bnd.len());
        assert!(!has_bt(&bf) && !has_jt(&bf));
        let mut air = String::from("func @f(i8, i64) -> i64 export {\nblock0(x: i8, y: i64):\n");
        for i in 0..ascii.len() { writeln!(air, " k{i} = iconst.i64 {}\n v{i} = bxor y, y\n a{i} = iadd v{i}, k{i}", (i + 1) * 17).unwrap(); }
        writeln!(air, " kd = iconst.i64 999\n vd = bxor y, y\n ad = iadd vd, kd\n switch x, block1(ad) [{}]\nblock1(res: i64):\n return res\n}}",
            ascii.iter().enumerate().map(|(i, &k)| format!("{k}: block1(a{i})")).collect::<Vec<_>>().join(", ")).unwrap();
        let fa = compile(&air);
        assert!(ascii.iter().all(|&k| count_cmp8(&fa.code, k as u8) == 1));
        all.push((fa, Run::OneArg(probes(8, ascii.iter().copied()).into_iter().map(|x| (dirty(8, x), ascii.iter().position(|&k| k == x).map_or(999, |i| (i as u64 + 1) * 17))).collect(), 0)));
        let refs: Vec<_> = all.iter().map(|(f, r)| (f, r.clone())).collect();
        run("switch-values-trees", &refs);
    }

    #[test]
    fn power_of_two_switches() {
        let bsfs = |f: &CompiledFunction| (1..f.code.len()).filter(|&i| f.code[i - 1] == 0x0f && f.code[i] == 0xbc && f.code[i.saturating_sub(3)..i - 1].iter().all(|&b| b != 0xf3)).count();
        let has_and = |f: &CompiledFunction, m: u8| f.code.windows(3).any(|w| w[0] == 0x83 && w[1] & 0xf8 == 0xe0 && w[2] == m);
        let cbr = |f: &CompiledFunction| f.code.windows(2).filter(|w| w[0] == 0x0f && w[1] & 0xf0 == 0x80).count();
        let ir = |sel: &str, keys: &[u64], trap: bool| {
            let list = keys.iter().enumerate().map(|(i, k)| format!("{k}: block{}", i + 2)).collect::<Vec<_>>().join(", ");
            let mut s = format!("{}func @f(i64, i64) -> i64 export {{\nblock0(n: i64, y: i64):\n{sel}\n switch s, block1 [{list}]\n", if trap { "unreachable_traps\n" } else { "" });
            s.push_str(if trap { "block1:\n trap 1\n" } else { "block1:\n k1 = iconst.i64 9900\n z1 = bxor y, y\n r1 = iadd z1, k1\n return r1\n" });
            for i in 0..keys.len() { writeln!(s, "block{}:\n k{} = iconst.i64 {}\n z{} = bxor y, y\n r{} = iadd z{}, k{}\n return r{}", i + 2, i + 2, (i + 1) * 100, i + 2, i + 2, i + 2, i + 2, i + 2).unwrap(); }
            s + "}\n"
        };
        let want = |keys: &[u64], s: u64| keys.iter().position(|&k| k == s).map_or(9900, |i| (i as u64 + 1) * 100);
        let trunc = |ty: &str, v: &str, out: &str| if ty == "i64" { format!(" {out} = bor {v}, {v}") } else { format!(" {out} = trunc.{ty} {v}") };
        let mut p2p: Vec<u64> = (0..300).collect();
        for k in 0..64 { let b = 1u64 << k; p2p.extend([b, b | 1, b | 1 << 63, b.wrapping_neg(), b - 1, b | 0xdead_0000_0000_0000, b | 0xbeef_0000_0000_0000 >> 8]); }
        p2p.extend([u64::MAX, 0xdead_beef_5a5a_a5a5, 1 << 40, 0xffff_ff1f, 0xffff_ff00, 0xffff_0000, 1 << 31, 1 << 63, 3 << 30, 3 << 62, 1 << 32 | 1 << 31]);
        p2p.sort_unstable();
        p2p.dedup();
        let types = [("i8", 8u32), ("i16", 16), ("i32", 32), ("i64", 64)];
        let mut all = Vec::new();
        for (ty, bits) in types {
            let mask = u64::MAX >> (64 - bits);
            // 1 << c dispatches on count.
            for mut keys in [(0..bits.min(9)).map(|k| 1u64 << k).collect::<Vec<_>>(), (0..bits.min(9)).rev().map(|k| 1u64 << k).collect(), ((bits - 6)..bits).map(|k| 1u64 << k).collect(), vec![1 << 5, 2, 8, 2, 4, 1 << 5, 1]] {
                if bits < 64 { keys.push(1 << bits); }
                let f = compile(&ir(&format!("{}\n one = iconst.{ty} 1\n s = ishl one, c", trunc(ty, "n", "c")), &keys, false));
                assert!(has_and(&f, bits as u8 - 1) && (has_jt(&f) || has_bt(&f)) && bsfs(&f) == 0);
                all.push((f, Run::OneArg(p2p.iter().map(|&n| (n, want(&keys, 1u64 << (n % u64::from(bits))))).collect(), 0x5a5a_5a5a_5a5a_5a5a)));
            }
            // Many pow2 keys dispatch on bsf.
            let top = bits - 1;
            for keys in [(0..bits.min(18)).map(|k| 1u64 << k).collect::<Vec<_>>(), ((bits - 6)..bits).map(|k| 1u64 << k).collect(), vec![1 << top, 1 << (top - 1), 1 << (top - 3), 1 << (top - 4), 1 << (top - 5), 1 << (top - 6)], (1..7).map(|k| 1u64 << k).collect()] {
                let f = compile(&ir(&trunc(ty, "n", "s"), &keys, false));
                assert!(bsfs(&f) == 1 && (has_jt(&f) || has_bt(&f)) && cbr(&f) <= 3);
                all.push((f, Run::OneArg(p2p.iter().map(|&x| (x, want(&keys, x & mask))).collect(), 0x5a5a_5a5a_5a5a_5a5a)));
            }
            // Block args.
            let akeys: Vec<u64> = (0..7.min(bits)).map(|k| 1u64 << k).collect();
            let af = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(n: i64, y: i64):\n{}\n a = iconst.i64 7\n b = iconst.i64 11\n d = iconst.i64 13\n switch s, block9(d) [{}]\nblock9(v: i64):\n z = bxor y, y\n r = iadd z, v\n return r\nblock2:\n k2 = iconst.i64 200\n z2 = bxor y, y\n r2 = iadd z2, k2\n return r2\n}}\n",
                trunc(ty, "n", "s"), akeys.iter().enumerate().map(|(i, k)| match i % 3 { 0 => format!("{k}: block9(a)"), 1 => format!("{k}: block9(b)"), _ => format!("{k}: block2") }).collect::<Vec<_>>().join(", ")));
            assert_eq!(bsfs(&af), 1);
            all.push((af, Run::OneArg(p2p.iter().map(|&x| (x, akeys.iter().position(|&k| k == (x & mask)).map_or(13, |i| [7, 11, 200][i % 3]))).collect(), 0x5a5a_5a5a_5a5a_5a5a)));
            // Exhaustive pow2 -> bare bsf.
            let ekeys: Vec<u64> = (0..8.min(bits)).map(|k| 1u64 << k).collect();
            let ef = compile(&ir(&trunc(ty, "n", "s"), &ekeys, true));
            assert!(bsfs(&ef) == 1 && !ef.code.windows(2).any(|w| w[0] == 0x0f && w[1] & 0xf0 == 0x40) && cbr(&ef) == 0);
            all.push((ef, Run::OneArg(ekeys.iter().enumerate().map(|(i, &k)| (k | ((0xdead_beef_0000_0000u64 << bits.min(63)) & !mask), (i as u64 + 1) * 100)).collect(), 0x5a5a_5a5a_5a5a_5a5a)));
        }
        // Top-bit (31/63) + few/mixed/wide-gap negative checks.
        for (ty, bits, keys) in [("i32", 32u32, (26..32).map(|k| 1u64 << k).collect::<Vec<_>>()), ("i64", 64, (58..64).map(|k| 1u64 << k).collect()), ("i64", 64, (27..33).map(|k| 1u64 << k).collect())] {
            let f = compile(&ir(&trunc(ty, "n", "s"), &keys, false));
            assert_eq!(bsfs(&f), 1);
            let m = u64::MAX >> (64 - bits);
            all.push((f, Run::OneArg(p2p.iter().map(|&x| (x, want(&keys, x & m))).collect(), 0x5a5a_5a5a_5a5a_5a5a)));
        }
        for keys in [&[1u64, 2, 4, 8, 16][..], &[1, 2, 4, 8, 16, 32, 64, 24]] {
            let f = compile(&ir(&trunc("i32", "n", "s"), keys, false));
            assert_eq!(bsfs(&f), 0);
            all.push((f, Run::OneArg(p2p.iter().map(|&x| (x, want(keys, x & u64::from(u32::MAX)))).collect(), 0x5a5a_5a5a_5a5a_5a5a)));
        }
        assert!(!has_and(&compile(&ir(" c = bor n, n\n one = iconst.i64 1\n s = ishl one, c", &[1, 1 << 30, 1 << 62], false)), 63));
        let refs: Vec<_> = all.iter().map(|(f, r)| (f, r.clone())).collect();
        run("pow2-switch", &refs);
    }
}

// ========================================================================= Low Mask

mod low_mask {
    use super::*;

    fn shifts(f: &CompiledFunction, amt: u8) -> (usize, usize) {
        let n = |ext: u8| f.code.windows(4).filter(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xc1 && w[2] & 0xf8 == 0xc0 | ext << 3 && w[3] == amt).count();
        (n(4), n(5))
    }
    fn movabs(f: &CompiledFunction) -> usize { f.code.windows(2).filter(|w| w[0] & 0xf8 == 0x48 && w[1] & 0xf8 == 0xb8).count() }
    fn mask(n: u32) -> u64 { if n == 64 { u64::MAX } else { (1u64 << n) - 1 } }
    fn probes() -> Vec<u64> {
        let mut v = vec![0, 1, u64::MAX, 1 << 63, 0xfffb_1234_5678_9abc, 1 << 47, 1 << 48];
        for k in [31, 32, 33, 47, 48, 62, 63] { v.extend([1u64 << k, (1u64 << k) - 1, !((1u64 << k) - 1)]); }
        v
    }
    fn one_mask(m: u64) -> CompiledFunction {
        compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n r = band x, m\n return r\n}}\n", m as i64))
    }

    #[test]
    fn low_mask_widths_liveness_reuse_flags_and_loops() {
        let p = probes();
        let m48 = mask(48);
        let mut all = Vec::new();

        // Source lives on -> movabs; and with zero register copy.
        let live = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n m = iconst.i64 281474976710655\n p = band x, m\n k = iconst.i64 48\n t = ushr x, k\n r = iadd p, t\n return r\n}");
        assert_eq!((shifts(&live, 16), movabs(&live)), ((0, 0), 1));
        assert_eq!(live.code.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && (w[1] == 0x89 || w[1] == 0x8b) && w[2] >= 0xc0).count(), 0);
        all.push((live, Run::Values(p.iter().map(|&x| (x, 0, (x & m48).wrapping_add(x >> 48))).collect())));

        // Later reads (jump arg, select, brif) -> movabs; and.
        for n in [33u32, 47, 48, 56, 62] {
            let m = mask(n);
            let jmp = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n p = band x, m\n brif y, block1(p, x), block2\nblock2:\n jump block1(y, y)\nblock1(a: i64, b: i64):\n r = bxor a, b\n return r\n}}", m as i64));
            let sel = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n c = icmp ult a, y\n r = select c, a, x\n return r\n}}", m as i64));
            let br = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp eq a, z\n brif c, block1(x), block2(a)\nblock1(u: i64):\n return u\nblock2(v: i64):\n k = iconst.i64 1\n w = iadd v, k\n return w\n}}", m as i64));
            for f in [&jmp, &sel, &br] { assert_eq!((shifts(f, (64 - n) as u8), movabs(f)), ((0, 0), 1)); }
            all.push((jmp, Run::Values(p.iter().flat_map(|&x| [(x, 0, 0), (x, 1, (x & m) ^ x)]).collect())));
            all.push((sel, Run::Values(p.iter().flat_map(|&x| p.iter().map(move |&y| (x, y, if x & m < y { x & m } else { x }))).collect())));
            all.push((br, Run::Values(p.iter().map(|&x| (x, 0, if x & m == 0 { x } else { (x & m) + 1 })).collect())));
        }

        // Not read again in block (before, elsewhere, opt_size) -> shl; shr.
        let bef = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n k = iconst.i64 48\n t = ushr x, k\n m = iconst.i64 {}\n p = band x, m\n r = iadd p, t\n return r\n}}", m48 as i64));
        let els = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n p = band x, m\n brif y, block1, block2\nblock1:\n r = bxor p, x\n return r\nblock2:\n return p\n}}", m48 as i64));
        let szm = compile("func @f(i64, i64) -> i64 export {\n opt_size s\nblock0(x: i64, y: i64):\n m = iconst.i64 281474976710655\n p = band x, m\n k = iconst.i64 48\n t = ushr x, k\n r = iadd p, t\n return r\n}");
        for f in [&bef, &els, &szm] { assert_eq!((shifts(f, 16), movabs(f)), ((1, 1), 0)); }
        all.extend([
            (bef, Run::Values(p.iter().map(|&x| (x, 0, (x & m48).wrapping_add(x >> 48))).collect())),
            (els, Run::Values(p.iter().flat_map(|&x| [(x, 0, x & m48), (x, 1, (x & m48) ^ x)]).collect())),
            (szm, Run::Values(p.iter().map(|&x| (x, 0, (x & m48).wrapping_add(x >> 48))).collect())),
        ]);

        // All widths & non-low-bit masks.
        for n in [0, 1, 31, 32, 33, 47, 48, 62, 63, 64] {
            let (m, f, amt) = (mask(n), one_mask(mask(n)), (64 - n.min(63)) as u8);
            if (33..=62).contains(&n) { assert_eq!((shifts(&f, amt), movabs(&f)), ((1, 1), 0)); }
            else if n == 63 { assert_eq!((shifts(&f, 1), movabs(&f)), ((0, 0), 1)); }
            else { assert_eq!((shifts(&f, amt), movabs(&f)), ((0, 0), 0)); }
            all.push((f, Run::Values(p.iter().map(|&x| (x, 0, x & m)).collect())));
        }
        for m in [0x0000_ffff_0000_ffffu64, 0xffff_ffff_ffff_0000, 0x0001_ffff_ffff_fffe, 0x00ff_ffff_ffff_fff0, 0x8000_ffff_ffff_ffff] {
            let f = one_mask(m);
            assert!((1..64).all(|a| shifts(&f, a) == (0, 0)));
            all.push((f, Run::Values(p.iter().map(|&x| (x, 0, x & m)).collect())));
        }

        // Reused mask (2 speed vs 2 size vs 3) & mixed other uses & flags.
        let ir2 = format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n b = band y, m\n r = bxor a, b\n return r\n}}", m48 as i64);
        let (two, two_sz) = (compile(&ir2), compile(&ir2.replace("block0(", " opt_size s\nblock0(")));
        let three = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n b = band y, m\n s = iadd x, y\n c = band s, m\n t = bxor a, b\n r = bxor t, c\n return r\n}}", m48 as i64));
        assert_eq!((shifts(&two, 16), movabs(&two), shifts(&two_sz, 16), movabs(&two_sz), shifts(&three, 16), movabs(&three)), ((0, 0), 1, (2, 2), 0, (0, 0), 1));
        let add_u = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n s = iadd y, m\n r = bxor a, s\n return r\n}}", m48 as i64));
        let ret_u = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp eq a, z\n brif c, block1, block2\nblock1:\n return m\nblock2:\n return a\n}}", m48 as i64));
        for f in [&add_u, &ret_u] { assert!(shifts(f, 16) == (0, 0) && movabs(f) >= 1); }
        let fl_br = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp eq a, z\n brif c, block1, block2\nblock1:\n k1 = iconst.i64 1\n return k1\nblock2:\n k2 = iconst.i64 2\n return k2\n}}", m48 as i64));
        let fl_sel = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n c = icmp ult a, y\n r = select c, a, y\n return r\n}}", m48 as i64));
        let fl_sg = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp sgt a, z\n r = select c, x, y\n return r\n}}", m48 as i64));
        let c2: Vec<_> = p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m48) ^ (y & m48))).collect();
        all.extend([
            (two, Run::Values(c2.clone())), (two_sz, Run::Values(c2)),
            (three, Run::Values(p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m48) ^ (y & m48) ^ (x.wrapping_add(y) & m48))).collect())),
            (add_u, Run::Values(p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m48) ^ y.wrapping_add(m48))).collect())),
            (ret_u, Run::Values(p.iter().map(|&x| (x, 0, if x & m48 == 0 { m48 } else { x & m48 })).collect())),
            (fl_br, Run::Values(p.iter().map(|&x| (x, 0, if x & m48 == 0 { 1 } else { 2 })).collect())),
            (fl_sel, Run::Values(p.iter().flat_map(|&x| p.iter().map(move |&y| (x, y, if x & m48 < y { x & m48 } else { y }))).collect())),
            (fl_sg, Run::Values(p.iter().map(|&x| (x, 7, if (x & m48) as i64 > 0 { x } else { 7 })).collect())),
        ]);

        // Loops + nonnull aliases + after-loop mask + high-bits-zero compare.
        let loop_cases: Vec<_> = p.iter().flat_map(|&x| [0u64, 1, 2, 5].map(move |y| {
            let mut acc = 0u64;
            for _ in 0..y.max(1) { acc = (x & m48).wrapping_add(acc & m48); }
            (x, y, acc)
        })).collect();
        for alias in [false, true] {
            for (def_out, outer) in [(true, false), (false, false), (true, true)] {
                let k = format!(" m = iconst.i64 {}\n", m48 as i64);
                let (top, mut body) = if def_out { (k, String::new()) } else { (String::new(), k) };
                let mv = if alias { body += " n = nonnull.i64 m\n"; "n" } else { "m" };
                let (pre, a, sum) = if outer { (" o = band x, m\n", String::new(), "o") } else { ("", format!(" a = band x, {mv}\n"), "a") };
                let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{top}{pre} z = iconst.i64 0\n jump block1(z, z)\nblock1(i: i64, acc: i64):\n{body}{a} b = band acc, {mv}\n s = iadd {sum}, b\n one = iconst.i64 1\n i1 = iadd i, one\n c = icmp ult i1, y\n brif c, block1(i1, s), block2\nblock2:\n return s\n}}"));
                assert_eq!((shifts(&f, 16), movabs(&f)), ((0, 0), 1));
                all.push((f, Run::Values(loop_cases.clone())));
            }
        }
        let a1 = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n n = nonnull.i64 m\n r = band x, n\n return r\n}}", m48 as i64));
        let a4 = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n n1 = nonnull.i64 m\n n2 = nonnull.i64 m\n a = band x, n1\n b = band y, n1\n s = iadd x, y\n c = band s, n2\n t = bxor x, y\n d = band t, n2\n u = bxor a, b\n v = bxor c, d\n r = bxor u, v\n return r\n}}", m48 as i64));
        let aa = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n n = nonnull.i64 m\n a = band x, n\n s = iadd y, m\n r = bxor a, s\n return r\n}}", m48 as i64));
        let after = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n z = iconst.i64 0\n jump block1(z, x)\nblock1(i: i64, acc: i64):\n s = bxor acc, i\n one = iconst.i64 1\n i1 = iadd i, one\n c = icmp ult i1, y\n brif c, block1(i1, s), block2\nblock2:\n m = iconst.i64 {}\n r = band s, m\n return r\n}}", m48 as i64));
        assert_eq!((shifts(&a1, 16), movabs(&a1), shifts(&after, 16), movabs(&after)), ((1, 1), 0, (1, 1), 0));
        assert_eq!((shifts(&a4, 16), movabs(&a4), shifts(&aa, 16), movabs(&aa)), ((0, 0), 1, (0, 0), 1));
        all.extend([
            (a1, Run::Values(p.iter().map(|&x| (x, 0, x & m48)).collect())),
            (a4, Run::Values(p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m48) ^ (y & m48) ^ (x.wrapping_add(y) & m48) ^ ((x ^ y) & m48))).collect())),
            (aa, Run::Values(p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m48) ^ y.wrapping_add(m48))).collect())),
            (after, Run::Values(p.iter().flat_map(|&x| [0u64, 1, 2, 5].map(move |y| (x, y, (0..y.max(1)).fold(x, |a, i| a ^ i) & m48))).collect())),
        ]);
        for n in [0u32, 1, 28, 31, 32, 47, 48, 56, 62, 63, 64, 127] {
            for zext in [false, true] {
                for eq in [false, true] {
                    let (src, v, cc) = (if zext { " q = trunc.i32 x\n v = uext.i64 q\n" } else { "" }, if zext { "v" } else { "x" }, if eq { "eq" } else { "ne" });
                    let f = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{src} n = iconst.i64 {n}\n z = iconst.i64 0\n m = ushr {v}, n\n c = icmp {cc} m, z\n r = uext.i64 c\n return r\n}}"));
                    all.push((f, Run::Values(p.iter().map(|&x| (x, 0, u64::from(((if zext { x & u64::from(u32::MAX) } else { x }).wrapping_shr(n) == 0) == eq))).collect())));
                }
            }
        }
        let refs: Vec<_> = all.iter().map(|(f, r)| (f, r.clone())).collect();
        run("lowmask-all", &refs);
    }

    #[test]
    fn twenty_thousand_nonnull_and_value_aliases_compile_linearly_on_small_stack() {
        const N: usize = 20_000;
        let m48 = mask(48);
        let mk_nn = |chained: bool| {
            let mut ir = format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n n0 = nonnull.i64 m\n p0 = nonnull.i64 y\n", m48 as i64);
            for i in 1..N {
                let (a, b) = if chained { (format!("n{}", i - 1), format!("p{}", i - 1)) } else { ("m".into(), "y".into()) };
                writeln!(ir, " n{i} = nonnull.i64 {a}\n p{i} = nonnull.i64 {b}").unwrap();
            }
            writeln!(ir, " r = band p{}, n{}\n return r\n}}", N - 1, N - 1).unwrap();
            let t0 = std::time::Instant::now();
            (std::thread::Builder::new().stack_size(256 << 10).spawn(move || compile(&ir)).unwrap().join().unwrap(), t0.elapsed())
        };
        let ((nf, nft), (nc, nct)) = (mk_nn(false), mk_nn(true));
        assert!(nct < nft * 20 + std::time::Duration::from_millis(100));

        let mk_va = |chained: bool, resolved: bool| {
            use forge_ir::{BinaryOp, InstData, Type};
            let m = parse_verify(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n r = band y, m\n return r\n}}", m48 as i64));
            let mut f = m.defined_funcs().next().unwrap().1.clone();
            let (band, args) = f.layout_insts().find_map(|(_, i)| match *f.inst(i) { InstData::Binary { op: BinaryOp::Band, args } => Some((i, args)), _ => None }).unwrap();
            let mut heads = args;
            for (head, target) in heads.iter_mut().zip(args) {
                let vals: Vec<_> = (0..N).map(|_| { let i = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 0 }, &[Type::I64]); f.first_result(i) }).collect();
                if chained { for w in vals.windows(2) { f.replace_uses(w[0], w[1]); } f.replace_uses(vals[N - 1], target); }
                else { for &v in &vals { f.replace_uses(v, target); } }
                *head = vals[0];
            }
            *f.inst_mut(band) = InstData::Binary { op: BinaryOp::Band, args: heads };
            if resolved { f.resolve_all_aliases(); }
            forge_ir::verify::verify_function(&f, None).unwrap();
            let t0 = std::time::Instant::now();
            let cf = std::thread::Builder::new().stack_size(256 << 10).spawn(move || X64Isa::new(Triple::parse(LINUX).unwrap()).compile_function(&m.decls, &f, &mut CodegenContext::default()).unwrap()).unwrap().join().unwrap();
            (cf, t0.elapsed())
        };
        let ((vf, vft), (vc, vct), (vk, vkt)) = (mk_va(false, false), mk_va(true, false), mk_va(true, true));
        assert!(vct < vft * 20 + std::time::Duration::from_millis(100) && vkt < vft * 20 + std::time::Duration::from_millis(100));
        for f in [&nf, &nc, &vf, &vc, &vk] { assert_eq!((shifts(f, 16), movabs(f)), ((1, 1), 0)); }
        let cs = || probes().into_iter().map(|y| (0, y, y & m48)).collect::<Vec<_>>();
        run("lowmask-aliases", &[(&nf, Run::Values(cs())), (&nc, Run::Values(cs())), (&vf, Run::Values(cs())), (&vc, Run::Values(cs())), (&vk, Run::Values(cs()))]);
    }
}

// ========================================================================= Chars Loop

mod chars_loop {
    use super::*;

    const DECODE_SUM_IR: &str = "func @decode_sum(i64, i64) -> i64 export {\n noalias_args 0\nblock0(v0: i64, v1: i64):\n v2 = nonnull.i64 v0\n v3 = iadd v1, v2\n v4 = iconst.i64 0\n jump block1(v2, v4)\nblock1(v5: i64, v6: i64):\n v7 = nonnull.i64 v5\n v8 = icmp eq v3, v7\n brif v8, block11, block2\nblock2:\n v9 = iconst.i64 1\n v10 = load.i8 notrap aligned v5\n v11 = iconst.i8 128\n v12 = icmp ult v10, v11\n brif v12, block3, block4\nblock3:\n v13 = iadd v7, v9\n v14 = uext.i32 v10\n jump block10(v14, v13)\nblock4:\n v15 = iadd v7, v9\n v16 = nonnull.i64 v15\n v17 = icmp eq v3, v16\n jump block5\nblock5:\n v18 = iconst.i8 31\n v19 = band v10, v18\n v20 = uext.i32 v19\n v21 = iconst.i64 2\n v22 = iadd v7, v21\n v23 = load.i8 notrap aligned v5+1\n v24 = iconst.i32 6\n v25 = ishl v20, v24\n v26 = iconst.i8 63\n v27 = band v23, v26\n v28 = uext.i32 v27\n v29 = bor v25, v28\n v30 = iconst.i8 224\n v31 = icmp uge v10, v30\n brif v31, block6, block10(v29, v22)\nblock6:\n v32 = nonnull.i64 v22\n v33 = icmp eq v3, v32\n jump block7\nblock7:\n v34 = iconst.i64 3\n v35 = iadd v7, v34\n v36 = load.i8 notrap aligned v5+2\n v37 = ishl v28, v24\n v38 = band v26, v36\n v39 = uext.i32 v38\n v40 = bor v37, v39\n v41 = iconst.i32 12\n v42 = ishl v20, v41\n v43 = bor v40, v42\n v44 = iconst.i8 240\n v45 = icmp uge v10, v44\n brif v45, block8, block10(v43, v35)\nblock8:\n v46 = nonnull.i64 v35\n v47 = icmp eq v3, v46\n jump block9\nblock9:\n v48 = iconst.i64 4\n v49 = iadd v7, v48\n v50 = load.i8 notrap aligned v5+3\n v51 = iconst.i32 7\n v52 = band v20, v51\n v53 = iconst.i32 18\n v54 = ishl v52, v53\n v55 = ishl v40, v24\n v56 = bor v55, v54\n v57 = band v26, v50\n v58 = uext.i32 v57\n v59 = bor v56, v58\n jump block10(v59, v49)\nblock10(v60: i32, v61: i64):\n v62 = uext.i64 v60\n v63 = iadd v6, v62\n jump block1(v61, v63)\nblock11:\n return v6\n}";

    #[test]
    fn utf8_decode_sum_and_param_zext_soundness() {
        let cf = compile(DECODE_SUM_IR);
        assert!(has(&cf.code, &[0x48, 0xff, 0xc7, 0x48, 0x01, 0xc8]) || has(&cf.code, &[0x48, 0xff, 0xc7, 0xeb]));
        assert!(has(&cf.code, &[0x48, 0x01, 0xc8, 0x48, 0x39, 0xfe]));
        for imm in [2u8, 3, 4] { assert!(has(&cf.code, &[0x48, 0x83, 0xc7, imm])); }
        if let Some(asm) = disasm_objdump("chars-dec", &cf.code, true) {
            assert!(!asm.contains("<bad>") && !asm.lines().any(|l| l.split_whitespace().any(|w| w == "lea")));
            let lines: Vec<_> = asm.lines().collect();
            let i = lines.iter().position(|l| l.contains("inc") && l.contains("rdi")).unwrap();
            assert!((lines[i + 1].contains("add") && lines[i + 1].contains("rax")) || lines[i + 1].contains("jmp"));
        }
        let samples = ["", "Sing, goddess, the anger of Peleus' son Achilles, the accursed anger that brought countless sorrows upon the Achaeans.",
            "\u{03bc}\u{1fc6}\u{03bd}\u{03b9}\u{03bd} \u{1f04}\u{03b5}\u{03b9}\u{03b4}\u{03b5} \u{03b8}\u{03b5}\u{1f70} \u{03a0}\u{03b7}\u{03bb}\u{03b7}\u{03ca}\u{03ac}\u{03b4}\u{03b5}\u{03c9} \u{1f08}\u{03c7}\u{03b9}\u{03bb}\u{1fc6}\u{03bf}\u{03c2}",
            "\u{65e5}\u{672c}\u{8a9e}\u{20ac}\u{2122}", "\u{1f980}\u{1f525}\u{1f680}\u{2728}", "a\u{00e9}\u{03b1}\u{4e2d}\u{1f600}z"];
        let dcases: Vec<_> = samples.iter().map(|s| (s.as_bytes().to_vec(), s.chars().fold(0u64, |a, c| a + c as u64))).collect();

        // param_zext mixed vs all-zext + value-switch signed-byte table + narrow loop phi soundness.
        let mixed = compile("func @m(i64, i64) -> i64 export {\nblock0(x: i64, f: i64):\n z = iconst.i64 0\n c = icmp ne f, z\n brif c, block1, block2\nblock1:\n t = trunc.i32 x\n jump block3(t)\nblock2:\n k = iconst.i32 7\n jump block3(k)\nblock3(p: i32):\n r = uext.i64 p\n return r\n}");
        let all_z = compile("func @a(i64, i64) -> i64 export {\nblock0(x: i64, f: i64):\n z = iconst.i64 0\n c = icmp ne f, z\n brif c, block1, block2\nblock1:\n t = trunc.i32 x\n m = iconst.i32 1\n o = bor t, m\n jump block3(o)\nblock2:\n k = iconst.i32 7\n jump block3(k)\nblock3(p: i32):\n r = uext.i64 p\n s = iadd r, f\n return s\n}");
        let mix_c = compile("func @mc(i64, i64) -> i64 export {\nblock0(x: i64, f: i64):\n z = iconst.i64 0\n c = icmp ne f, z\n brif c, block1, block2\nblock1:\n t = trunc.i32 x\n jump block3(t)\nblock2:\n k = iconst.i32 7\n jump block3(k)\nblock3(p: i32):\n r = uext.i64 p\n s = iadd r, f\n return s\n}");
        let pat = [0xbf, 0x07, 0, 0, 0, 0x48, 0x8d, 0x04, 0x37, 0xc3];
        assert!(has(&all_z.code, &pat) && !has(&mix_c.code, &pat));
        if let (Some(aa), Some(am)) = (disasm_objdump("chars-allz", &all_z.code, true), disasm_objdump("chars-mixz", &mix_c.code, true)) {
            let prev = |asm: &str| {
                let ls: Vec<_> = asm.lines().filter(|l| l.contains('\t')).collect();
                let i = ls.iter().rposition(|l| l.split_whitespace().any(|w| w == "add" || w == "lea")).unwrap();
                ls[i - 1].split_whitespace().collect::<Vec<_>>().join(" ")
            };
            assert!(!prev(&aa).contains("mov eax,") && prev(&am).contains("mov eax,"));
        }
        let vs16 = compile("func @v16(i64, i64) -> i64 export {\nblock0(x: i64, u: i64):\n switch x, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n k0 = iconst.i16 65535\n jump block6(k0)\nblock2:\n k1 = iconst.i16 1\n jump block6(k1)\nblock3:\n k2 = iconst.i16 65408\n jump block6(k2)\nblock4:\n k3 = iconst.i16 2\n jump block6(k3)\nblock5:\n k4 = iconst.i16 0\n jump block6(k4)\nblock6(p: i16):\n r = uext.i64 p\n return r\n}");
        assert!(has(&vs16.code, &[0x0f, 0xbe]));
        let vs8 = compile("func @v8(i64, i64) -> i64 export {\nblock0(x: i64, f: i64):\n switch x, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n k0 = iconst.i8 255\n jump block6(k0)\nblock2:\n k1 = iconst.i8 1\n jump block6(k1)\nblock3:\n k2 = iconst.i8 128\n jump block6(k2)\nblock4:\n k3 = iconst.i8 2\n jump block6(k3)\nblock5:\n k4 = iconst.i8 0\n jump block6(k4)\nblock6(p: i8):\n z = iconst.i64 0\n c = icmp ne f, z\n brif c, block7(p), block8\nblock8:\n k5 = iconst.i8 7\n jump block7(k5)\nblock7(q: i8):\n r = uext.i64 q\n return r\n}");
        let w8 = compile("func @w8(i64, i64) -> i64 export {\nblock0(n: i64, init: i64):\n z = iconst.i64 0\n t = trunc.i8 init\n b0 = iconst.i8 0\n jump block1(z, b0)\nblock1(i: i64, acc: i8):\n c = icmp ult i, n\n brif c, block2, block3\nblock2:\n one64 = iconst.i64 1\n one8 = iconst.i8 1\n i1 = iadd i, one64\n acc1 = iadd acc, one8\n jump block1(i1, acc1)\nblock3:\n r = uext.i64 acc\n return r\n}");
        let w16 = compile("func @w16(i64, i64) -> i64 export {\nblock0(n: i64, u: i64):\n z = iconst.i64 0\n b0 = iconst.i16 0\n jump block1(z, b0)\nblock1(i: i64, acc: i16):\n c = icmp ult i, n\n brif c, block2, block3\nblock2:\n one64 = iconst.i64 1\n s16 = iconst.i16 16384\n i1 = iadd i, one64\n acc1 = iadd acc, s16\n jump block1(i1, acc1)\nblock3:\n r = uext.i64 acc\n return r\n}");
        let lb8 = compile("func @lb8(i64, i64) -> i64 export {\nblock0(ptr: i64, len: i64):\n z = iconst.i64 0\n b0 = iconst.i8 0\n jump block1(z, b0)\nblock1(i: i64, last: i8):\n c = icmp ult i, len\n brif c, block2, block3\nblock2:\n p = iadd ptr, i\n v = load.i8 notrap aligned p\n one = iconst.i64 1\n i1 = iadd i, one\n jump block1(i1, v)\nblock3:\n r = uext.i64 last\n return r\n}");
        assert_eq!(movzx(&lb8), 1);

        run("chars-zext", &[
            (&cf, Run::Bytes(dcases)),
            (&mixed, Run::Values(vec![(0xdead_beef_0000_0042, 1, 0x42), (0xffff_ffff_8000_0001, 1, 0x8000_0001), (0xdead_beef_1234_5678, 0, 7)])),
            (&all_z, Run::Values(vec![(0xdead_beef_0000_0042, 1, 0x44), (0xffff_ffff_8000_0000, 1, 0x8000_0002), (0xdead_beef_1234_5678, 0, 7)])),
            (&vs16, Run::Values(vec![(0, 0, 0xffff), (1, 0, 1), (2, 0, 0xff80), (3, 0, 2), (4, 0, 0), (99, 0, 0)])),
            (&vs8, Run::Values(vec![(0, 1, 0xff), (1, 1, 1), (2, 1, 0x80), (3, 1, 2), (4, 1, 0), (0, 0, 7)])),
            (&w8, Run::Values(vec![(0, 0, 0), (255, 0, 255), (256, 0, 0), (300, 0, 44)])),
            (&w16, Run::Values(vec![(0, 0, 0), (3, 0, 49152), (4, 0, 0), (5, 0, 16384)])),
            (&lb8, Run::Bytes(vec![(vec![], 0), (vec![1, 0x7f, 0xff], 0xff), (vec![0x80], 0x80)])),
        ]);
    }
}

// ========================================================================= Finite Compare

mod finite_compare {
    use super::*;

    #[test]
    fn finite_compares_run_on_every_kind_of_value() {
        let mut funcs = Vec::new();
        let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\n");
        let mut main = String::from("int main(void) {\n int bad = 0;\n if (!__builtin_cpu_supports(\"avx2\")) { puts(\"ok\"); return 0; }\n");
        let mut n = 0usize;
        for (ir_ty, c_ty, bits, inf, limit) in [("f32", "float", 32u32, 0x7f80_0000u64, 0xff00_0000u32), ("f64", "double", 64, 0x7ff0_0000_0000_0000, 0xffe0_0000)] {
            let (sign, quiet, fn1, one) = (1u64 << (bits - 1), inf | (inf >> 1 & !inf), 1u64 << if bits == 32 { 23 } else { 52 }, (inf >> 1) & inf);
            let mut xs = vec![0, 1, fn1 - 1, fn1, one, inf - 1, inf - fn1, inf, inf + 1, quiet - 1, quiet, sign - 1];
            if bits == 64 { xs.extend([0xffff_ffff, inf - (1 << 32), inf | 0xffff_ffff, inf | 0x8000_0000, inf | 1 << 32]); }
            xs.extend(xs.clone().into_iter().map(|x| x | sign));
            let rows = xs.iter().map(|&x| {
                let r = if bits == 32 { f32::from_bits(x as u32).abs() < f32::INFINITY } else { f64::from_bits(x).abs() < f64::INFINITY };
                assert_eq!(r, x & inf != inf);
                format!("{{{x:#x}ull,{}}}", u8::from(r))
            }).collect::<Vec<_>>().join(",");
            writeln!(c, "static const struct {{ uint{bits}_t x; int finite; }} {ir_ty}s[] = {{{rows}}};").unwrap();
            for feat in [" target_features \"avx2\"", ""] {
                for cmp in ["fcmp lt abs, inf", "fcmp gt inf, abs"] {
                    for load in ["", " y = load.TY p\n"] {
                        let x = if load.is_empty() { "x" } else { "y" };
                        let head = format!("func @f(i64, TY) -> i8 export{feat} {{\nblock0(p: i64, x: TY):\n{load} abs = fabs.TY {x}\n inf = fconst.TY {inf:#x}\n cmp = {cmp}\n");
                        for (tail, neg) in [
                            (" return cmp\n}\n", false), (" o = iconst.i8 1\n n = bxor cmp, o\n return n\n}\n", true),
                            (" brif cmp, block1, block2\nblock1:\n a = iconst.i8 1\n return a\nblock2:\n b = iconst.i8 0\n return b\n}\n", false),
                            (" brif cmp, block1, block2\nblock1:\n a = iconst.i8 0\n return a\nblock2:\n b = iconst.i8 1\n return b\n}\n", true),
                        ] {
                            let f = compile(&format!("{head}{tail}").replace("TY", ir_ty));
                            assert_eq!(has(&f.code, &limit.to_le_bytes()), !feat.is_empty());
                            assert!(feat.is_empty() || f.constants.is_empty());
                            writeln!(c, "uint8_t f{n}(const void *, {c_ty});").unwrap();
                            writeln!(main, " for(unsigned k=0;k<sizeof {ir_ty}s/sizeof *{ir_ty}s;k++){{{c_ty} x;memcpy(&x,&{ir_ty}s[k].x,sizeof x);int r=f{n}(&x,x),w={ir_ty}s[k].finite^{};if(r!=w){{bad=1;printf(\"f{n}: %#llx=%d!=%d\\n\",(long long){ir_ty}s[k].x,r,w);}}}}", u8::from(neg)).unwrap();
                            funcs.push(f);
                            n += 1;
                        }
                    }
                }
            }
        }
        c.push_str(&main);
        c.push_str(" if (!bad) puts(\"ok\");\n return bad;\n}\n");
        let refs: Vec<&_> = funcs.iter().collect();
        run_c_asm("finite-compare", &refs, &c, &[]);
    }
}

// ========================================================================= Mul Both Words / Widening Mul / Byte Rotate / Byte SAD

mod mul_rotate_sad {
    use super::*;

    #[test]
    fn mul_both_words_pairs_low_and_high_products() {
        let func = |params: &str, res: &str, body: &str| {
            let ns = params.split(", ").zip(["a", "b", "c", "d"]).map(|(t, n)| format!("{n}: {t}")).collect::<Vec<_>>().join(", ");
            compile(&format!("func @f({params}) -> {res} export {{\nblock0({ns}):\n{body}\n}}\n")).code
        };
        fn body(c: &[u8], len: usize) -> &[u8] { assert!(c.len() > len && c[len] == 0xc3, "{c:02x?}"); &c[..len] }
        let two = |c: &[u8]| count(c, &[0x0f, 0xaf]);
        let one = |c: &[u8]| c.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xf7 && matches!(w[2] & 0xf8, 0xe0 | 0xe8)).count();

        assert_eq!(body(&func("i64, i64", "i128", " x = uext.i128 a\n y = uext.i128 b\n r = imul x, y\n return r"), 6), [0x48, 0x89, 0xf8, 0x48, 0xf7, 0xe6]);
        assert_eq!(body(&func("i64, i64", "i128", " x = sext.i128 a\n y = sext.i128 b\n r = imul x, y\n return r"), 6), [0x48, 0x89, 0xf8, 0x48, 0xf7, 0xee]);
        for w in [" l = imul a, b\n h = umulhi a, b", " h = umulhi a, b\n l = imul a, b", " l = imul a, b\n h = umulhi b, a", " h = umulhi b, a\n l = imul a, b"] {
            let c = func("i64, i64", "i64, i64", &format!("{w}\n return l, h"));
            assert_eq!((two(&c), one(&c)), (0, 1));
        }
        assert_eq!(body(&func("i64, i64", "i64, i64", " l = imul a, b\n h = umulhi a, b\n return l, h"), 6), [0x48, 0x89, 0xf8, 0x48, 0xf7, 0xe6]);
        assert_eq!(body(&func("i64, i64", "i64, i64", " l = imul a, b\n h = smulhi a, b\n return l, h"), 6), [0x48, 0x89, 0xf8, 0x48, 0xf7, 0xee]);
        let c32 = func("i32, i32", "i32, i32", " l = imul a, b\n h = umulhi a, b\n return l, h");
        assert!(two(&c32) == 0 && has(&c32, &[0xf7, 0xe6]));
        let hash = func("i64, i64", "i64", " x = uext.i128 a\n y = uext.i128 b\n p = imul x, y\n l = trunc.i64 p\n n = iconst.i128 64\n s = ushr p, n\n h = trunc.i64 s\n r = bxor l, h\n return r");
        assert_eq!(body(&hash, 9), [0x48, 0x89, 0xf8, 0x48, 0xf7, 0xe6, 0x48, 0x31, 0xd0]);
        for (p, b) in [
            ("i64, i64", " h = umulhi a, b\n t = iadd h, a\n l = imul a, b\n r = bxor t, l\n return r"),
            ("i64, i64, i64", " l = imul a, b\n h = umulhi a, c\n r = bxor l, h\n return r"),
        ] {
            let c = func(p, "i64", b);
            assert_eq!((two(&c), one(&c)), (1, 1));
        }
        assert_eq!((two(&func("i64, i64", "i64", " r = imul a, b\n return r")), one(&func("i64, i64", "i64", " r = umulhi a, b\n return r"))), (1, 1));
        let surv = func("i64, i64, i64, i64", "i64", " l1 = imul a, b\n h1 = umulhi a, b\n l2 = imul c, d\n h2 = smulhi c, d\n x = bxor l1, h1\n y = isub l2, h2\n z = iadd x, y\n w = bxor z, c\n r = iadd w, a\n return r");
        assert_eq!((two(&surv), one(&surv)), (0, 2));
        let first = surv.windows(3).position(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xf7 && matches!(w[2] & 0xf8, 0xe0 | 0xe8)).unwrap();
        assert!(surv[..first].windows(2).any(|w| matches!(w, [0x89, m] if m >> 6 == 3 && (m >> 3) & 7 == 2)));
    }

    #[test]
    fn vector_widening_multiply_pmuludq_pmuldq() {
        let cf_fn = |ty: &str, feat: &str, body: &str| {
            let a = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
            compile(&format!("decl @__forge_x86_vpmovsxdq_256(v128) -> v256 import\nfunc @f({ty}, {ty}) -> {ty} export{a} {{\nblock0(a: {ty}, b: {ty}):\n{body}\n return r\n}}\n"))
        };
        fn body(c: &[u8], len: usize) -> &[u8] { assert!(c.len() == len + 1 && c[len] == 0xc3, "{c:02x?}"); &c[..len] }
        let epu = " m = vconst 0xffffffff, 0xffffffff\n x = vband.i64x2 a, m\n y = vband.i64x2 b, m\n r = vimul.i64x2 x, y";
        assert_eq!(body(&cf_fn("v128", "", epu).code, 4), [0x66, 0x0f, 0xf4, 0xc1]);
        assert_eq!(body(&cf_fn("v128", "avx", epu).code, 4), [0xc5, 0xf9, 0xf4, 0xc1]);
        let epu256 = " h = vconst 0xffffffff, 0xffffffff\n m = vconcat h, h\n x = vband.i64x4 a, m\n y = vband.i64x4 b, m\n r = vimul.i64x4 x, y";
        assert_eq!(body(&cf_fn("v256", "avx2", epu256).code, 4), [0xc5, 0xfd, 0xf4, 0xc1]);

        let epi = " n = vconst 32, 32\n a1 = shuffle a, a, [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]\n a2 = shuffle a1, a1, [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]\n x = vsshr.i64x2 a2, n\n b1 = shuffle b, b, [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]\n b2 = shuffle b1, b1, [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]\n y = vsshr.i64x2 b2, n\n r = vimul.i64x2 x, y";
        assert_eq!(body(&cf_fn("v128", "", epi).code, 5), [0x66, 0x0f, 0x38, 0x28, 0xc1]);
        assert_eq!(body(&cf_fn("v128", "avx", epi).code, 5), [0xc4, 0xe2, 0x79, 0x28, 0xc1]);
        let epi256 = " al = vhalf.lo a\n ah = vhalf.hi a\n a1 = shuffle al, ah, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]\n x = call @__forge_x86_vpmovsxdq_256(a1)\n bl = vhalf.lo b\n bh = vhalf.hi b\n b1 = shuffle bl, bh, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]\n y = call @__forge_x86_vpmovsxdq_256(b1)\n r = vimul.i64x4 x, y";
        assert_eq!(body(&cf_fn("v256", "avx2", epi256).code, 5), [0xc4, 0xe2, 0x7d, 0x28, 0xc1]);

        let fk = cf_fn("v128", "", " m = vconst 0xffffffff, 0xffffffff\n x = vband.i64x2 a, m\n k = vconst 0x9e3779b1, 0x9e3779b1\n r = vimul.i64x2 x, k");
        assert_eq!(body(&fk.code, 11), [0x0f, 0x10, 0x3d, 0, 0, 0, 0, 0x66, 0x0f, 0xf4, 0xc7]);
        let [k] = &fk.constants[..] else { panic!() };
        assert_eq!((&k.bytes[..], &k.refs[..]), (&[0x9e3779b1u64.to_le_bytes(); 2].concat()[..], &[3][..]));
        assert_eq!(body(&cf_fn("v128", "", " m = vconst 0xffffffff, 0xffffffff\n n = vconst 32, 32\n x = vushr.i64x2 a, n\n y = vband.i64x2 b, m\n r = vimul.i64x2 x, y").code, 9), [0x66, 0x0f, 0x73, 0xd0, 0x20, 0x66, 0x0f, 0xf4, 0xc1]);
        assert_eq!(body(&cf_fn("v128", "", " m = vconst 0xffffffff, 0xffffffff\n n = vconst 0xffff, 0xffff\n x = vband.i64x2 a, n\n y = vband.i64x2 b, m\n r = vimul.i64x2 x, y").code, 15)[7..], [0x66, 0x0f, 0xdb, 0xc7, 0x66, 0x0f, 0xf4, 0xc1]);

        for (ty, feat, exp) in [("v128", "", 2), ("v256", "avx", 4)] {
            let c = cf_fn(ty, feat, &format!(" r = vimul.i64x{} a, b", if ty == "v128" { 2 } else { 4 })).code;
            assert_eq!(c.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && w[1..] == [0x0f, 0xaf]).count(), exp);
        }
        let c_avx2 = cf_fn("v256", "avx2", " r = vimul.i64x4 a, b").code;
        assert!(c_avx2.windows(4).any(|w| w[0] == 0xc4 && w[1] & 0x1f == 2 && w[3] == 0x40));
        assert!(c_avx2.windows(3).any(|w| w[0] == 0xc5 && w[2] == 0xf4));
        assert!(!c_avx2.windows(3).any(|w| w[0] & 0xf8 == 0x48 && w[1..] == [0x0f, 0xaf]));
    }

    #[test]
    fn byte_rotations_and_byte_sad_cones() {
        let uses = |asm: &str, m: &str| asm.lines().filter(|l| l.split_whitespace().any(|w| w == m)).count();
        let ctrl = |lane: usize, left: u32| -> [u8; 16] {
            let mut out = [0u8; 16];
            for (k, bytes) in out.chunks_mut(lane).enumerate() {
                let x = (0..lane).fold(0u64, |acc, i| acc | (((k * lane + i) as u64) << (8 * i)));
                let bits = 8 * lane as u32;
                let r = if left == 0 { x } else { (x << left | x >> (bits - left)) & (u64::MAX >> (64 - bits)) };
                bytes.copy_from_slice(&r.to_le_bytes()[..lane]);
            }
            out
        };
        for (tag, ty, lanes, feat, mnem, reg) in [
            ("sse", "v128", "i32x4", "", "pshufb", "xmm"), ("avx", "v128", "i32x4", " target_features \"avx\"", "vpshufb", "xmm"),
            ("avx2", "v128", "i32x4", " target_features \"avx2\"", "vpshufb", "xmm"), ("ymm", "v256", "i32x8", " target_features \"avx2\"", "vpshufb", "ymm"),
        ] {
            let cf = compile(&format!("func @g({ty}, {ty}) -> {ty} export{feat} {{\nblock0(a: {ty}, b: {ty}):\n k8 = iconst.i32 8\n k16 = iconst.i32 16\n k24 = iconst.i32 24\n s8 = splat.{lanes} k8\n s16 = splat.{lanes} k16\n s24 = splat.{lanes} k24\n d = vbxor.{lanes} a, b\n lo = vushr.{lanes} d, s16\n hi = vishl.{lanes} d, s16\n rot16 = vbor.{lanes} lo, hi\n c = viadd.{lanes} rot16, b\n lo8 = vushr.{lanes} c, s8\n hi8 = vishl.{lanes} c, s24\n rot8 = vbor.{lanes} lo8, hi8\n return rot8\n}}"));
            for left in [16, 24] {
                let h = ctrl(4, left);
                let pool = if ty == "v256" { [h, h].concat() } else { h.to_vec() };
                assert!(cf.constants.iter().any(|c| c.bytes == pool));
            }
            if let Some(asm) = disasm_objdump(&format!("rot-{tag}"), &cf.code, true) {
                assert!(!asm.contains("<bad>"));
                let sh: Vec<_> = asm.lines().filter(|l| l.split_whitespace().any(|w| w == mnem)).collect();
                assert!(sh.len() == 2 && sh.iter().all(|l| l.contains(reg) && l.contains("rip")));
                for s in ["psrld", "pslld", "vpsrld", "vpslld", "por", "vpor"] { assert_eq!(uses(&asm, s), 0); }
            }
        }
        for (lanes, lane, join, left) in [("i16x8", 2, "vbor", 8), ("i32x4", 4, "vbxor", 8), ("i32x4", 4, "viadd", 16), ("i64x2", 8, "vbor", 8), ("i64x2", 8, "vbxor", 40), ("i64x2", 8, "viadd", 56)] {
            let (right, int) = (8 * lane as u32 - left, format!("i{}", 8 * lane));
            let cf = compile(&format!("func @r(v128) -> v128 export {{\nblock0(x: v128):\n kl = iconst.{int} {left}\n kr = iconst.{int} {right}\n sl = splat.{lanes} kl\n sr = splat.{lanes} kr\n hi = vishl.{lanes} x, sl\n lo = vushr.{lanes} x, sr\n r = {join}.{lanes} hi, lo\n return r\n}}"));
            assert!(cf.constants.iter().any(|c| c.bytes == ctrl(lane, left)));
            if let Some(asm) = disasm_objdump(&format!("rot-{lanes}-{join}-{left}"), &cf.code, true) { assert_eq!(uses(&asm, "pshufb"), 1); }
        }
        let rot = |l: u32, r: u32, more: &str, feat: &str, ty: &str, lanes: &str| format!("func @r({ty}) -> {ty} export{feat} {{\nblock0(x: {ty}):\n kl = iconst.i32 {l}\n kr = iconst.i32 {r}\n sl = splat.{lanes} kl\n sr = splat.{lanes} kr\n hi = vishl.{lanes} x, sl\n lo = vushr.{lanes} x, sr\n r0 = vbor.{lanes} hi, lo\n{more} return r0\n}}");
        for (tag, ir) in [
            ("rot12", rot(20, 12, "", "", "v128", "i32x4")), ("rot7", rot(25, 7, "", "", "v128", "i32x4")), ("gap", rot(8, 16, "", "", "v128", "i32x4")),
            ("shared", rot(8, 24, " r1 = viadd.i32x4 r0, hi\n r0 = vbxor.i32x4 r1, lo\n", "", "v128", "i32x4").replace("r0 = vbor", "rr = vbor").replace("viadd.i32x4 r0", "viadd.i32x4 rr")),
            ("avx1", rot(8, 24, "", " target_features \"avx\"", "v256", "i32x8")),
        ] {
            let cf = compile(&ir);
            if let Some(asm) = disasm_objdump(&format!("rot-neg-{tag}"), &cf.code, true) {
                assert!(!asm.contains("<bad>") && uses(&asm, "pshufb") + uses(&asm, "vpshufb") == 0);
            }
        }

        // Exact byte SAD cone -> psadbw / vpsadbw.
        for (feat, vt, b, h, w, q) in [("", "v128", "i8x16", "i16x8", "i32x4", "i64x2"), ("target_features \"avx2\"", "v256", "i8x32", "i16x16", "i32x8", "i64x4")] {
            let ir = format!("func @sad(i64, i64) -> {vt} export {feat} {{\nblock0(ap: i64, bp: i64):\n a = load.{vt} notrap ap\n b = load.{vt} notrap bp\n hi = vumax.{b} a, b\n lo = vumin.{b} b, a\n dif = visub.{b} hi, lo\n m16 = iconst.i16 255\n s16 = iconst.i16 8\n vm16 = splat.{h} m16\n vs16 = splat.{h} s16\n lo16 = vband.{h} dif, vm16\n hi16 = vushr.{h} dif, vs16\n hsum = viadd.{h} lo16, hi16\n m32 = iconst.i32 65535\n s32 = iconst.i32 16\n vm32 = splat.{w} m32\n vs32 = splat.{w} s32\n lo32 = vband.{w} hsum, vm32\n hi32 = vushr.{w} hsum, vs32\n wsum = viadd.{w} lo32, hi32\n m64 = iconst.i64 4294967295\n s64 = iconst.i64 32\n vm64 = splat.{q} m64\n vs64 = splat.{q} s64\n lo64 = vband.{q} wsum, vm64\n hi64 = vushr.{q} wsum, vs64\n qsum = viadd.{q} lo64, hi64\n return qsum\n}}");
            let code = compile(&ir).code;
            if feat.is_empty() { assert_eq!(count(&code, &[0x0f, 0xf6]), 1); }
            else {
                let v: Vec<_> = code.windows(4).filter(|x| x[0] == 0xc5 && x[1] & 7 == 5 && x[2] == 0xf6).collect();
                assert!(v.len() == 1 && v[0][3] & 0xc0 != 0xc0);
            }
            assert!(!code.windows(2).any(|x| x[0] == 0x0f && matches!(x[1], 0xda | 0xde)));
            assert!(!code.windows(3).any(|x| x[0] == 0xc5 && matches!(x[2], 0xda | 0xde)));
            let ctrl = compile(&ir.replace(&format!("lo = vumin.{b} b, a"), &format!("mask = vbxor.{b} a, b\n lo = vumin.{b} b, mask"))).code;
            assert!(ctrl.len() > code.len());
        }
    }
}
