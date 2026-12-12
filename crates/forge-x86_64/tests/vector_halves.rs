//! 256-bit vectors read in 128-bit halves without holding more registers
//! than the vectors themselves: a `vhalf.lo` operand reads the `ymm`
//! register of its vector (no copy), a `vhalf.hi` with one use is
//! extracted next to it, and `vpalignr` of a value with itself by whole
//! dwords is a `vpshufd`.

use std::fmt::Write as _;

use forge_codegen::{CodegenContext, TargetIsa, Triple};
use forge_x86_64::X64Isa;

fn compile(ir: &str) -> Vec<u8> {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().expect("no defined function in IR");
    let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let mut ctx = CodegenContext::default();
    isa.compile_function(&m.decls, f, &mut ctx).unwrap_or_else(|e| panic!("{e:?}\n{ir}")).code
}

/// A VEX instruction found in code: its offset, opcode map, `VEX.L`,
/// `VEX.pp`, opcode, ModRM byte and the byte after it (the immediate of a
/// register form).
#[derive(Clone, Copy, Debug)]
struct Vex {
    at: usize,
    map: u8,
    l: bool,
    pp: u8,
    op: u8,
    modrm: u8,
    next: u8,
}

fn vex_insts(code: &[u8]) -> Vec<Vex> {
    let mut out = Vec::new();
    for i in 0..code.len() {
        let (map, b, rest) = match code[i] {
            0xC5 if i + 4 < code.len() => (1, code[i + 1], &code[i + 2..]),
            0xC4 if i + 5 < code.len() => (code[i + 1] & 0x1F, code[i + 2], &code[i + 3..]),
            _ => continue,
        };
        out.push(Vex { at: i, map, l: b & 4 != 0, pp: b & 3, op: rest[0], modrm: rest[1], next: rest[2] });
    }
    out
}

/// No stack frame: a leaf function that spills nothing moves no `rsp`.
fn spills_nothing(code: &[u8]) -> bool {
    code[0] != 0x55 && !code.windows(3).any(|w| w == [0x48, 0x83, 0xEC] || w == [0x48, 0x81, 0xEC])
}

/// Register-to-register vector moves (`vmovaps`, `vmovups`, `vmovdqa`,
/// `vmovdqu`, either direction).
fn vector_copies(code: &[u8]) -> usize {
    vex_insts(code).iter().filter(|v| v.map == 1 && matches!(v.op, 0x28 | 0x29 | 0x10 | 0x11 | 0x6F | 0x7F) && v.modrm >= 0xC0).count()
}

const AVX2: &str = "target_features \"avx2\"";

/// Loads `n` 256-bit values `{name}0..` from `p` at `base`.
fn loads(ir: &mut String, name: &str, n: usize, base: usize) {
    for i in 0..n {
        writeln!(ir, "  {name}{i} = load.v256 p+{}", base + 32 * i).unwrap();
    }
}

#[test]
fn low_half_operands_read_the_vector_register() {
    // The 128-bit transpose that ends a 4-block ChaCha20 or a 2-lane SHA:
    // the low halves of two vectors make one vector, their high halves
    // another, while five other vectors stay live. A copy of each low half
    // would hold two registers more than the 13 vectors (15 allocatable).
    let mut ir = format!("func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n");
    loads(&mut ir, "e", 5, 512);
    loads(&mut ir, "x", 8, 0);
    for k in 0..4 {
        let (a, b) = (2 * k, 2 * k + 1);
        writeln!(ir, "  la{k} = vhalf.lo x{a}\n  lb{k} = vhalf.lo x{b}\n  l{k} = vconcat la{k}, lb{k}").unwrap();
        writeln!(ir, "  store l{k}, q+{}", 64 * k).unwrap();
        writeln!(ir, "  ha{k} = vhalf.hi x{a}\n  hb{k} = vhalf.hi x{b}\n  h{k} = vconcat ha{k}, hb{k}").unwrap();
        writeln!(ir, "  store h{k}, q+{}", 64 * k + 32).unwrap();
    }
    for i in 0..5 {
        writeln!(ir, "  store e{i}, q+{}", 256 + 32 * i).unwrap();
    }
    ir.push_str("  return\n}\n");
    let code = compile(&ir);
    let v = vex_insts(&code);
    // vinserti128 (0F3A 38) for the low halves, vperm2i128 (0F3A 46) for the high ones.
    assert_eq!(v.iter().filter(|v| v.map == 3 && v.op == 0x38 && v.modrm >= 0xC0).count(), 4, "{code:02x?}");
    assert_eq!(v.iter().filter(|v| v.map == 3 && v.op == 0x46 && v.modrm >= 0xC0).count(), 4, "{code:02x?}");
    assert_eq!(vector_copies(&code), 0, "{code:02x?}");
    assert!(spills_nothing(&code), "{code:02x?}");
}

#[test]
fn low_half_of_a_live_vector_feeds_128_bit_ops_without_a_copy() {
    let ir = format!(
        "func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  x = load.v256 p\n  y = load.v128 p+32\n  \
         l = vhalf.lo x\n  s = viadd.i32x4 l, y\n  store s, q\n  w = viadd.i32x8 x, x\n  store w, q+32\n  return\n}}\n"
    );
    let code = compile(&ir);
    assert_eq!(vector_copies(&code), 0, "{code:02x?}");
}

#[test]
fn high_halves_are_extracted_next_to_their_use() {
    // Every high half extracted first, as a `[__m256i; 8]` transmuted to
    // `[__m128i; 16]` (the end of a 4-block ChaCha20 refill): extracted
    // where the IR has them, the eight halves would be live together with
    // the eight vectors still read for their low halves, and five values
    // live across all of it (15 allocatable).
    let mut ir = format!("func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n");
    loads(&mut ir, "e", 4, 512);
    loads(&mut ir, "x", 8, 0);
    ir.push_str("  c = load.v128 p+768\n");
    for i in 0..8 {
        writeln!(ir, "  h{i} = vhalf.hi x{i}").unwrap();
    }
    for i in 0..8 {
        writeln!(ir, "  l{i} = vhalf.lo x{i}\n  s{i} = viadd.i32x4 c, l{i}\n  store s{i}, q+{}", 16 * i).unwrap();
    }
    for i in 0..8 {
        writeln!(ir, "  t{i} = viadd.i32x4 c, h{i}\n  store t{i}, q+{}", 128 + 16 * i).unwrap();
    }
    for i in 0..4 {
        writeln!(ir, "  store e{i}, q+{}", 256 + 32 * i).unwrap();
    }
    ir.push_str("  return\n}\n");
    let code = compile(&ir);
    let v = vex_insts(&code);
    // vextracti128 (0F3A 39, 6 bytes in register form), each followed by
    // the vpaddd (0F FE) of its half.
    let ext: Vec<usize> = v.iter().filter(|v| v.map == 3 && v.op == 0x39 && v.modrm >= 0xC0).map(|v| v.at).collect();
    assert_eq!(ext.len(), 8, "{code:02x?}");
    for at in ext {
        let next = &code[at + 6..];
        let op = if next[0] == 0xC5 { next[2] } else { next[3] };
        assert!(matches!(next[0], 0xC4 | 0xC5) && op == 0xFE, "extract at {at} not next to its use: {code:02x?}");
    }
    assert_eq!(vector_copies(&code), 0, "{code:02x?}");
    assert!(spills_nothing(&code), "{code:02x?}");
}

#[test]
fn palignr_of_a_value_with_itself_by_whole_dwords_is_pshufd() {
    let ir = |k: u8, b: &str| {
        format!(
            "decl @__forge_x86_vpalignr_256_{k}(v256, v256) -> v256 import\n\
             func @r(v256, v256) -> v256 export {AVX2} {{\nblock0(a: v256, b: v256):\n  r = call @__forge_x86_vpalignr_256_{k}(a, {b})\n  return r\n}}\n"
        )
    };
    let pshufd = |code: &[u8]| -> Vec<u8> { vex_insts(code).iter().filter(|v| v.map == 1 && v.op == 0x70 && v.l && v.pp == 1 && v.modrm >= 0xC0).map(|v| v.next).collect() };
    let palignr = |code: &[u8]| vex_insts(code).iter().filter(|v| v.map == 3 && v.op == 0x0F && v.l && v.modrm >= 0xC0).count();
    for (k, sel) in [(4u8, 0x39u8), (8, 0x4E), (12, 0x93)] {
        let code = compile(&ir(k, "a"));
        assert_eq!(pshufd(&code), [sel], "k {k}: {code:02x?}");
        assert_eq!(palignr(&code), 0, "k {k}: {code:02x?}");
        // Two inputs, or bytes that are not whole dwords: `vpalignr`.
        let code = compile(&ir(k, "b"));
        assert!(pshufd(&code).is_empty() && palignr(&code) == 1, "k {k} (a, b): {code:02x?}");
    }
    for k in [1u8, 6, 15] {
        let code = compile(&ir(k, "a"));
        assert!(pshufd(&code).is_empty() && palignr(&code) == 1, "k {k}: {code:02x?}");
    }
}

#[test]
fn avx2_broadcast_insert_extract_and_alu_fold_memory_operands() {
    // 1. VConcat(load.v128 p, load.v128 p) -> vbroadcasti128 (0F38 5A, ModRM < 0xC0).
    let bcast_mem = compile(&format!(
        "func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  a = load.v128 p\n  w = vconcat a, a\n  store w, q\n  return\n}}\n"
    ));
    let v = vex_insts(&bcast_mem);
    assert_eq!(v.iter().filter(|v| v.map == 2 && v.op == 0x5A && v.l && v.modrm < 0xC0).count(), 1, "{bcast_mem:02x?}");

    // 2. VConcat(load.v128 @sym, load.v128 @sym) -> RIP-relative vbroadcasti128.
    let bcast_sym_ir = format!(
        "data @k local rodata align 16 = \"0123456789abcdef\"\n\
         func @t(i64) export {AVX2} {{\nblock0(q: i64):\n  p = symbol_addr @k\n  a = load.v128 p\n  w = vconcat a, a\n  store w, q\n  return\n}}\n"
    );
    let bcast_sym = compile(&bcast_sym_ir);
    let v = vex_insts(&bcast_sym);
    assert_eq!(v.iter().filter(|v| v.map == 2 && v.op == 0x5A && v.l && v.modrm < 0xC0).count(), 1, "{bcast_sym:02x?}");

    // 3. VConcat(lo, load.v128 p+16) -> vinserti128 ymm, ymm, [mem], 1 (0F3A 38, ModRM < 0xC0).
    let ins_mem = compile(&format!(
        "func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  a = load.v128 p\n  b = load.v128 p+16\n  w = vconcat a, b\n  store w, q\n  return\n}}\n"
    ));
    let v = vex_insts(&ins_mem);
    assert_eq!(v.iter().filter(|v| v.map == 3 && v.op == 0x38 && v.l && v.modrm < 0xC0).count(), 1, "{ins_mem:02x?}");

    // 4. store(vhalf.hi(v256), q) -> vextracti128 [mem], ymm, 1 (0F3A 39, ModRM < 0xC0).
    let ext_store = compile(&format!(
        "func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  w = load.v256 p\n  h = vhalf.hi w\n  store h, q\n  return\n}}\n"
    ));
    let v = vex_insts(&ext_store);
    assert_eq!(v.iter().filter(|v| v.map == 3 && v.op == 0x39 && v.l && v.modrm < 0xC0).count(), 1, "{ext_store:02x?}");

    // 5. 256-bit VEX binary ALU with memory operand -> vpaddq ymm, ymm, [mem] (0F D4, L=1, ModRM < 0xC0).
    let alu_mem = compile(&format!(
        "func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  a = load.v256 p\n  b = load.v256 p+32\n  s = viadd.i64x4 a, b\n  store s, q\n  return\n}}\n"
    ));
    let v = vex_insts(&alu_mem);
    assert_eq!(v.iter().filter(|v| v.map == 1 && v.op == 0xD4 && v.l && v.modrm < 0xC0).count(), 1, "{alu_mem:02x?}");
}
