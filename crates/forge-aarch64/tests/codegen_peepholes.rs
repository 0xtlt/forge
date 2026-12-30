//! Codegen and semantic tests for AArch64 lowering, peephole, pairing,
//! and cold-sinking optimizations across Darwin, Linux, and Windows targets.

mod common;

use common::narrow::{compile, count, is_tbz, is_uxtb, is_uxth};
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

fn compile_triple(ir: &str, triple: &str) -> Vec<u32> {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

fn is_sxtb_or_sxth(w: u32) -> bool {
    // sxtb w/x: sbfm rd, rn, #0, #7; sxth w/x: sbfm rd, rn, #0, #15
    (w & 0x7fff_fc00 == 0x1300_1c00)
        || (w & 0x7fff_fc00 == 0x1300_3c00)
        || (w & 0xffff_fc00 == 0x9340_1c00)
        || (w & 0xffff_fc00 == 0x9340_3c00)
}

fn is_ldr_signed(w: u32) -> bool {
    // ldrsb (3980/39c0), ldrsh (7980/79c0), ldrsw (b980) unsigned imm
    let op = w & 0xffc0_0000;
    matches!(op, 0x3980_0000 | 0x39c0_0000 | 0x7980_0000 | 0x79c0_0000 | 0xb980_0000)
}

fn is_madd_or_msub(w: u32) -> bool {
    // madd / msub / mul (32/64-bit)
    w & 0x7fe0_0000 == 0x1b00_0000
}

fn is_eor_reg(w: u32) -> bool {
    w & 0x7f20_0000 == 0x4a00_0000
}

fn is_ubfx_1bit(w: u32) -> bool {
    // ubfx w/x rd, rn, #bit, #1 has immr == imms
    let is_ubfm = w & 0x7f80_0000 == 0x5300_0000;
    let immr = (w >> 16) & 63;
    let imms = (w >> 10) & 63;
    is_ubfm && immr == imms
}

fn is_ldp_int_or_fp(w: u32) -> bool {
    // ldp (signed offset) W/X or S/D/Q
    (w & 0x3bc0_0000) == 0x2940_0000
}

fn is_stp_int_or_fp(w: u32) -> bool {
    // stp (signed offset) W/X or S/D/Q
    (w & 0x3bc0_0000) == 0x2900_0000
}

fn is_ldp_q(w: u32) -> bool {
    w & 0xffc0_0000 == 0xad40_0000
}

fn is_csinc(w: u32) -> bool {
    // csinc: sf 0 0 11010100 rm cond 01 rn rd
    w & 0x7fe0_0c00 == 0x1a80_0400
}

fn is_cmp_ext_uxtb(w: u32) -> bool {
    // subs wzr, wn, wm, uxtb (#0)
    w & 0xffe0_fc1f == 0x6b20_001f
}

fn is_cmp_shifted(w: u32) -> bool {
    // subs zr, rn, rm, shift #amt (amt != 0)
    (w & 0x7f20_001f == 0x6b00_001f) && ((w >> 10) & 63 != 0)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn jit_call(w: &[u32], args: [u64; 4]) -> u64 {
    common::guards::Jit::new(w).call(args)
}

fn is_ccmp_zero(w: u32) -> bool {
    w & 0x7fff_0c10 == 0x7a40_0800
}

#[test]
fn two_selects_with_the_same_fallback_use_one_conditional_compare() {
    for bits in [32, 64] {
        for inner_true in [true, false] {
            for outer_true in [true, false] {
                let inside = if inner_true {
                    "delta, fallback"
                } else {
                    "fallback, delta"
                };
                let outside = if outer_true {
                    "choice, fallback"
                } else {
                    "fallback, choice"
                };
                let ir = format!(
                    r#"
func @guard(i64, i64, i{bits}, i64) -> i64 export {{
block0(x: i64, y: i64, flag: i{bits}, fallback: i64):
  ok = icmp ult x, y
  delta = isub y, x
  choice = select ok, {inside}
  result = select flag, {outside}
  return result
}}
"#
                );
                for target in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
                    let w = compile_triple(&ir, target);
                    assert_eq!(
                        count(&w, is_ccmp_zero),
                        1,
                        "{target} {inside} {outside} {w:08x?}"
                    );
                    assert_eq!(
                        w.iter()
                            .filter(|&&w| w & 0x7fe0_0c00 == 0x1a80_0000)
                            .count(),
                        1,
                        "{w:08x?}"
                    );
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    {
                        let jit = common::guards::Jit::new(&w);
                        for (x, y) in [(0u64, 1u64), (1, 0), (2, 2), (u64::MAX, 0), (0, u64::MAX)] {
                            for flag in [0u64, 1, 2, 1 << 31, 1 << 32, 1 << 63, u64::MAX] {
                                let active = if bits == 32 {
                                    flag as u32 != 0
                                } else {
                                    flag != 0
                                };
                                let want = if (x < y) == inner_true && active == outer_true {
                                    y.wrapping_sub(x)
                                } else {
                                    41
                                };
                                assert_eq!(
                                    jit.call([x, y, flag, 41]),
                                    want,
                                    "{target} {inside} {outside} {flag:x}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_live_intermediate_or_a_distinct_fallback_keeps_the_inner_select() {
    let ir = r#"
func @guard(i64, i64, i32, i64) -> i64 export {
block0(x: i64, y: i64, flag: i32, fallback: i64):
  ok = icmp slt x, y
  choice = select ok, x, fallback
  result = select flag, choice, fallback
  total = iadd result, choice
  return total
}
"#;
    let other = ir
        .replace("choice, fallback", "choice, y")
        .replace("result, choice", "result, x");
    let barrier = ir
        .replace("  result =", "  store x, y\n  result =")
        .replace("result, choice", "result, x");
    for program in [ir, &other, &barrier] {
        let w = compile_triple(program, "aarch64-apple-darwin");
        assert_eq!(count(&w, is_ccmp_zero), 0, "{w:x?}");
    }
}

#[test]
fn selects_test_the_sign_bit_without_materializing_the_shift() {
    for bits in [8, 16, 32, 64] {
        for op in ["ushr", "sshr"] {
            let shift = bits - 1;
            let ir = format!(
                r#"
func @guard(i{bits}, i64, i64, i64) -> i64 export {{
block0(x: i{bits}, a: i64, b: i64, c: i64):
  k = iconst.i{bits} {shift}
  flag = {op} x, k
  u = select flag, a, c
  v = select flag, c, b
  r = iadd u, v
  return r
}}
"#
            );
            for target in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
                let w = compile_triple(&ir, target);
                assert_eq!(count(&w, is_ubfx_1bit), 0, "{op} i{bits} {w:x?}");
                assert_eq!(
                    w.iter()
                        .filter(|&&w| w & 0x7f80_001f == 0x7200_001f)
                        .count(),
                    1,
                    "{op} i{bits} {w:x?}"
                );
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                for x in [
                    0,
                    1,
                    1u64 << shift,
                    (1u64 << shift) - 1,
                    u64::MAX,
                    u64::MAX << shift,
                ] {
                    let want = if x & (1u64 << shift) != 0 { 14 } else { 23 };
                    assert_eq!(jit_call(&w, [x, 3, 12, 11]), want, "{op} i{bits} {x:x}");
                }
            }
        }
    }
}

#[test]
fn a_non_sign_shift_can_still_test_more_than_one_bit() {
    let ir = r#"
func @guard(i8, i64, i64) -> i64 export {
block0(x: i8, a: i64, b: i64):
  k = iconst.i8 6
  flag = ushr x, k
  u = select flag, a, b
  v = uext.i64 flag
  r = iadd u, v
  return r
}
"#;
    let w = compile(ir);
    assert!(!w.is_empty());
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    for x in 0..=255 {
        let shifted = x >> 6;
        assert_eq!(
            jit_call(&w, [x, 3, 12, 11]),
            shifted + if shifted != 0 { 3 } else { 12 }
        );
    }
}

#[test]
fn u16_from_le_bytes_needs_no_uxth() {
    let ir = r#"
func @read_u16_le(i64) -> i64 export {
block0(p: i64):
  b0 = load.i8 p
  b1 = load.i8 p+1
  e0 = uext.i16 b0
  e1 = uext.i16 b1
  c8 = iconst.i16 8
  hi = ishl e1, c8
  v = bor e0, hi
  res = uext.i64 v
  return res
}
"#;
    let w = compile(ir);
    assert_eq!(count(&w, is_uxth), 0, "unexpected uxth: {w:08x?}");
    assert_eq!(count(&w, is_uxtb), 0, "unexpected uxtb: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let buf: [u8; 2] = [0x34, 0x12];
        assert_eq!(jit_call(&w, [buf.as_ptr() as u64, 0, 0, 0]), 0x1234);
        let buf2: [u8; 2] = [0xff, 0x80];
        assert_eq!(jit_call(&w, [buf2.as_ptr() as u64, 0, 0, 0]), 0x80ff);
    }
}

#[test]
fn select_and_umax_narrow_propagate_zero_extension() {
    let ir = r#"
func @sel_u8(i64, i32) -> i64 export {
block0(p: i64, cond: i32):
  b = load.i8 p
  z = iconst.i8 0
  s = select cond, b, z
  r = uext.i64 s
  return r
}
"#;
    let w = compile(ir);
    assert_eq!(count(&w, is_uxtb), 0, "unexpected uxtb after narrow select: {w:08x?}");

    let ir_umax = r#"
func @umax_u8(i8, i8) -> i64 export {
block0(a: i8, b: i8):
  m = umax a, b
  r = uext.i64 m
  return r
}
"#;
    let w2 = compile(ir_umax);
    // Only the two inputs need ext32 inside umax; uext.i64 must not add a third uxtb.
    assert!(count(&w2, is_uxtb) <= 2, "extra uxtb after umax.i8: {w2:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(jit_call(&w2, [0x1205, 0x34f0, 0, 0]), 0xf0);
        assert_eq!(jit_call(&w2, [0x12ff, 0x3401, 0, 0]), 0xff);
    }
}

#[test]
fn cross_block_sext_load_promotes_and_guards_mixed_uses() {
    let ir_promote = r#"
func @sext_cross_block(i64, i32) -> i64 export {
block0(p: i64, c: i32):
  v = load.i8 p
  brif c, block1, block2
block1:
  s1 = sext.i64 v
  return s1
block2:
  s2 = sext.i64 v
  k = iconst.i64 1
  r = iadd s2, k
  return r
}
"#;
    let w = compile(ir_promote);
    assert!(count(&w, is_ldr_signed) >= 1, "expected ldrsb: {w:08x?}");
    assert_eq!(count(&w, is_sxtb_or_sxth), 0, "unexpected sxtb: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let neg: i8 = -7;
        let pos: i8 = 42;
        assert_eq!(jit_call(&w, [&neg as *const i8 as u64, 1, 0, 0]) as i64, -7);
        assert_eq!(jit_call(&w, [&neg as *const i8 as u64, 0, 0, 0]) as i64, -6);
        assert_eq!(jit_call(&w, [&pos as *const i8 as u64, 1, 0, 0]) as i64, 42);
    }

    // Mixed sext + uext must NOT promote to ldrsb (would corrupt uext).
    let ir_mixed = r#"
func @mixed_ext(i64, i32) -> i64 export {
block0(p: i64, c: i32):
  v = load.i8 p
  brif c, block1, block2
block1:
  s = sext.i64 v
  return s
block2:
  u = uext.i64 v
  return u
}
"#;
    let wm = compile(ir_mixed);
    assert!(!wm.is_empty());
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let byte: u8 = 0xfe;
        assert_eq!(jit_call(&wm, [&byte as *const u8 as u64, 1, 0, 0]) as i64, -2);
        assert_eq!(jit_call(&wm, [&byte as *const u8 as u64, 0, 0, 0]), 0xfe);
    }
}

#[test]
fn narrow_and_sext_sign_branches_use_tbz_tbnz() {
    let ir_narrow = r#"
func @i8_sign_br(i8) -> i64 export {
block0(x: i8):
  z = iconst.i8 0
  neg = icmp slt x, z
  brif neg, block1, block2
block1:
  r1 = iconst.i64 11
  return r1
block2:
  r2 = iconst.i64 22
  return r2
}
"#;
    let w = compile(ir_narrow);
    assert!(count(&w, is_tbz) >= 1, "expected tbz/tbnz for i8 <s 0: {w:08x?}");
    assert_eq!(count(&w, is_sxtb_or_sxth), 0, "unexpected sxtb: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(jit_call(&w, [0x0080, 0, 0, 0]), 11);
        assert_eq!(jit_call(&w, [0xff7f, 0, 0, 0]), 22);
    }

    let ir_sext = r#"
func @sext_sign_br(i16) -> i64 export {
block0(x: i16):
  s = sext.i64 x
  z = iconst.i64 0
  neg = icmp slt s, z
  brif neg, block1, block2
block1:
  r1 = iconst.i64 1
  return r1
block2:
  r2 = iconst.i64 0
  return r2
}
"#;
    let w2 = compile(ir_sext);
    assert!(count(&w2, is_tbz) >= 1, "expected tbz/tbnz for sext(i16) <s 0: {w2:08x?}");
    assert_eq!(count(&w2, is_sxtb_or_sxth), 0, "unexpected sxth: {w2:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(jit_call(&w2, [0x8000, 0, 0, 0]), 1);
        assert_eq!(jit_call(&w2, [0x7fff, 0, 0, 0]), 0);
    }
}

#[test]
fn xor_zero_compare_folds_to_cmp() {
    let ir = r#"
func @xor_eq_zero(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  x = bxor a, b
  z = iconst.i64 0
  eq = icmp eq x, z
  brif eq, block1, block2
block1:
  r1 = iconst.i64 7
  return r1
block2:
  r2 = iconst.i64 9
  return r2
}
"#;
    let w = compile(ir);
    assert_eq!(count(&w, is_eor_reg), 0, "expected cmp instead of eor+cbz: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(jit_call(&w, [123, 123, 0, 0]), 7);
        assert_eq!(jit_call(&w, [123, 124, 0, 0]), 9);
    }
}

#[test]
fn cmp_swaps_to_fold_uxtb_and_shifted_operand() {
    let ir_narrow = r#"
func @cmp_dirty_vs_clean(i8, i64) -> i64 export {
block0(dirty: i8, p: i64):
  clean = load.i8 p
  lt = icmp ult dirty, clean
  r = uext.i64 lt
  return r
}
"#;
    let w = compile(ir_narrow);
    assert_eq!(count(&w, is_uxtb), 0, "expected operand swap to eliminate uxtb: {w:08x?}");
    assert!(count(&w, is_cmp_ext_uxtb) >= 1, "expected cmp w_clean, w_dirty, uxtb: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let b: u8 = 10;
        assert_eq!(jit_call(&w, [0xff05, &b as *const u8 as u64, 0, 0]), 1);
        assert_eq!(jit_call(&w, [0xff0a, &b as *const u8 as u64, 0, 0]), 0);
        assert_eq!(jit_call(&w, [0xff14, &b as *const u8 as u64, 0, 0]), 0);
    }

    let ir_shift = r#"
func @cmp_shifted_lhs(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  k = iconst.i64 3
  s = ishl x, k
  lt = icmp ult s, y
  r = uext.i64 lt
  return r
}
"#;
    let ws = compile(ir_shift);
    assert!(count(&ws, is_cmp_shifted) >= 1, "expected shifted cmp after swap: {ws:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(jit_call(&ws, [2, 17, 0, 0]), 1);
        assert_eq!(jit_call(&ws, [2, 16, 0, 0]), 0);
        assert_eq!(jit_call(&ws, [3, 16, 0, 0]), 0);
    }
}

#[test]
fn addsub_constant_mul_strength_reduction() {
    let ir = r#"
func @base_plus_mul24(i64, i64) -> i64 export {
block0(base: i64, idx: i64):
  c = iconst.i64 24
  p = imul idx, c
  r = iadd base, p
  return r
}
"#;
    let w = compile(ir);
    assert_eq!(count(&w, is_madd_or_msub), 0, "expected shifted adds instead of madd: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(jit_call(&w, [1000, 7, 0, 0]), 1000 + 7 * 24);
        assert_eq!(jit_call(&w, [1000, (-3i64) as u64, 0, 0]), 1000u64.wrapping_add((-72i64) as u64));
    }

    let ir_sub14 = r#"
func @base_minus_mul14(i64, i64) -> i64 export {
block0(base: i64, idx: i64):
  c = iconst.i64 14
  p = imul idx, c
  r = isub base, p
  return r
}
"#;
    let w2 = compile(ir_sub14);
    assert_eq!(count(&w2, is_madd_or_msub), 0, "expected shifted add/sub instead of msub: {w2:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(jit_call(&w2, [1000, 9, 0, 0]), 1000 - 9 * 14);
    }
}

#[test]
fn cond_bit_or_one_uses_csinc() {
    let ir = r#"
func @cond_shift_or_one(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp eq a, b
  e = uext.i64 c
  k = iconst.i64 3
  s = ishl e, k
  one = iconst.i64 1
  r = bor s, one
  return r
}
"#;
    let w = compile(ir);
    assert!(count(&w, is_csinc) >= 1, "expected csinc for ((cond << 3) | 1): {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(jit_call(&w, [5, 5, 0, 0]), 9);
        assert_eq!(jit_call(&w, [5, 6, 0, 0]), 1);
    }
}

#[test]
fn multi_use_single_bit_and_uses_ubfx_and_tbnz() {
    let ir = r#"
func @shared_bit_test_and_val(i64, i64) -> i64 export {
block0(x: i64, dst: i64):
  m = iconst.i64 256
  a = band x, m
  z = iconst.i64 0
  flag = icmp ne a, z
  store.i8 flag, dst
  brif flag, block1, block2
block1:
  r1 = iconst.i64 100
  return r1
block2:
  r2 = iconst.i64 200
  return r2
}
"#;
    let w = compile(ir);
    assert!(count(&w, is_ubfx_1bit) >= 1, "expected ubfx for single-bit icmp value: {w:08x?}");
    assert!(count(&w, is_tbz) >= 1, "expected tbnz/tbz directly on bit 8: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let mut out = 99u8;
        assert_eq!(jit_call(&w, [0x100, &mut out as *mut u8 as u64, 0, 0]), 100);
        assert_eq!(out, 1);
        assert_eq!(jit_call(&w, [0x2ff, &mut out as *mut u8 as u64, 0, 0]), 200);
        assert_eq!(out, 0);
    }
}

#[test]
fn pair_adjacent_ldst_pairs_safe_and_skips_volatile_and_stlf_and_q128_stores() {
    // Adjacent non-volatile loads/stores pair into ldp/stp.
    let ir_pair = r#"
func @copy_pair(i64, i64) export {
block0(src: i64, dst: i64):
  a = load.i64 src
  b = load.i64 src+8
  store.i64 a, dst
  store.i64 b, dst+8
  return
}
"#;
    let w = compile(ir_pair);
    assert!(count(&w, is_ldp_int_or_fp) >= 1, "expected ldp: {w:08x?}");
    assert!(count(&w, is_stp_int_or_fp) >= 1, "expected stp: {w:08x?}");

    // Volatile loads/stores must NOT be paired.
    let ir_vol = r#"
func @copy_volatile(i64, i64) export {
block0(src: i64, dst: i64):
  a = load.i64 volatile src
  b = load.i64 volatile src+8
  store.i64 volatile a, dst
  store.i64 volatile b, dst+8
  return
}
"#;
    let wv = compile(ir_vol);
    assert_eq!(count(&wv, is_ldp_int_or_fp), 0, "volatile loads must not pair: {wv:08x?}");
    assert_eq!(count(&wv, is_stp_int_or_fp), 0, "volatile stores must not pair: {wv:08x?}");

    // Store immediately followed by adjacent loads on same base must not widen to ldp.
    let ir_stlf = r#"
func @stlf_guard(i64, i64) -> i64 export {
block0(p: i64, v: i64):
  store.i64 v, p
  a = load.i64 p
  b = load.i64 p+8
  r = iadd a, b
  return r
}
"#;
    let ws = compile(ir_stlf);
    assert_eq!(count(&ws, is_ldp_int_or_fp), 0, "overlapping store must block ldr+ldr -> ldp: {ws:08x?}");

    // Adjacent v128 loads pair into ldp q.
    let ir_q128 = r#"
func @load_v128_pair(i64, i64) export {
block0(src: i64, dst: i64):
  a = load.v128 src
  b = load.v128 src+16
  store.v128 a, dst
  store.v128 b, dst+16
  return
}
"#;
    let wq = compile(ir_q128);
    assert!(count(&wq, is_ldp_q) >= 1, "expected ldp q for adjacent v128 loads: {wq:08x?}");
}

#[test]
fn sink_cold_nonnull_add_and_symbol_addr_portable_across_triples() {
    let ir = r#"
data @cold_msg local rodata align 8 zero 16
decl @cold_sink(i64, i64) import cold
func @loop_with_cold_field(i64, i64) -> i64 export {
block0(ctx: i64, n: i64):
  off = iconst.i64 72
  fld = iadd ctx, off
  nn = nonnull.i64 fld
  msg = symbol_addr @cold_msg
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  done = icmp uge i, n
  brif done, block3, block2
block2:
  v = load.i64 ctx
  acc2 = iadd acc, v
  bad = icmp eq v, z
  brif bad, block4, block5
block5:
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block4: cold
  call @cold_sink(nn, msg)
  return acc2
block3:
  return acc
}
"#;
    for triple in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "aarch64-pc-windows-msvc",
    ] {
        let w = compile_triple(ir, triple);
        assert!(!w.is_empty(), "empty code for {triple}");
        // Entry block must not materialize `add x*, x*, #72` before the loop;
        // `add rd, rn, #72` should only appear near the cold call.
        let is_add72 = |word: u32| (word & 0xffc0_0000 == 0x9100_0000) && ((word >> 10) & 0xfff == 72);
        let pos = w.iter().position(|&word| is_add72(word)).expect("expected sunk add #72");
        assert!(pos > w.len() / 2, "add #72 was not sunk to cold block on {triple}: pos={pos}/{len}", len = w.len());
    }
}

#[test]
fn range_check_swapped_operand_eliminates_uxtb() {
    let ir = r#"
func @digit_swapped_cmp(i64) -> i64 export {
block0(p: i64):
  ch = load.i8 p
  c48 = iconst.i8 48
  d = isub ch, c48
  c9 = iconst.i8 9
  ok = icmp uge c9, d
  brif ok, block1, block2
block1:
  r = uext.i64 d
  return r
block2:
  neg = iconst.i64 -1
  return neg
}
"#;
    let w = compile(ir);
    assert_eq!(count(&w, is_uxtb), 0, "expected swapped range check to eliminate uxtb: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        for &(ch, exp) in &[(b'0', 0u64), (b'7', 7), (b'9', 9), (b'/', u64::MAX), (b':', u64::MAX)] {
            assert_eq!(jit_call(&w, [&ch as *const u8 as u64, 0, 0, 0]), exp);
        }
    }
}

#[test]
fn windows_large_symbol_offset_does_not_sink_out_of_range() {
    let ir = r#"
data @big_data local rodata align 8 zero 64
decl @cold_use(i64) import cold
func @large_sym_off(i32) -> i64 export {
block0(c: i32):
  p = symbol_addr @big_data+2097152
  brif c, block1, block2
block1: cold
  call @cold_use(p)
  z = iconst.i64 1
  return z
block2:
  z2 = iconst.i64 0
  return z2
}
"#;
    for triple in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "aarch64-pc-windows-msvc",
    ] {
        let w = compile_triple(ir, triple);
        assert!(!w.is_empty(), "failed to compile large symbol offset on {triple}");
    }
}

#[test]
fn fp_and_loadpair_result_copy_coalescing_and_csel_zero_fold() {
    // Adjacent f64 loads returned directly in d0/d1 should not suffer spurious copies,
    // and select against zero should use wzr/xzr directly.
    let ir_fp = r#"
func @load_f64_pair_sum(i64) -> f64 export {
block0(p: i64):
  a = load.f64 p
  b = load.f64 p+8
  r = fadd a, b
  return r
}
"#;
    let wf = compile(ir_fp);
    assert!(count(&wf, is_ldp_int_or_fp) >= 1, "expected ldp d0, d1: {wf:08x?}");

    let ir_csel_zero = r#"
func @csel_same_const_and_zero(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = icmp eq a, b
  z = iconst.i64 0
  one = iconst.i64 1
  r = select c, z, one
  return r
}
"#;
    let wc = compile(ir_csel_zero);
    assert!(!wc.is_empty());
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_eq!(jit_call(&wc, [42, 42, 0, 0]), 0);
        assert_eq!(jit_call(&wc, [42, 43, 0, 0]), 1);
    }
}

#[test]
fn asm_inline_asm_stores_are_not_paired_into_stp() {
    let ir = r#"
decl @__forge_a64_asm_b9000000_dn(i32, i64) import
decl @__forge_a64_asm_b9000400_dn(i32, i64) import
func @mmio(i64, i32, i32, i64) -> i64 export {
block0(p: i64, a: i32, b: i32, c: i64):
  call @__forge_a64_asm_b9000000_dn(a, p)
  call @__forge_a64_asm_b9000400_dn(b, p)
  brif c, block1, block2
block1:
  k = iconst.i64 7
  return k
block2:
  z = iconst.i64 9
  return z
}
"#;
    let w = compile(ir);
    assert_eq!(count(&w, is_stp_int_or_fp), 0, "MInst::Raw MMIO stores must not be paired into stp: {w:08x?}");
}

#[test]
fn countdown_exit_can_branch_on_the_decrements_zero_flag() {
    let ir = r#"
func @count(i64, i64) -> i64 export {
block0(start: i64, stop: i64):
  zero = iconst.i64 0
  jump block1(start, zero)
block1(rem: i64, acc: i64):
  one = iconst.i64 1
  next = isub rem, one
  brif next, block2, block3
block2:
  na = iadd acc, one
  more = icmp ult na, stop
  brif more, block1(next, na), block4
block3:
  return acc
block4:
  return na
}
"#;
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        for code in [ir.to_owned(), ir.replace("i64", "i32")] {
            let w = compile_triple(&code, triple);
            assert!(
                w.windows(2).any(|p| p[0] & 0x7fff_fc00 == 0x7100_0400
                    && p[0] & 31 != 31
                    && p[1] & 0xff00_001f == 0x5400_0000),
                "expected subs and b.eq for the exit: {w:08x?}"
            );
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            for n in [1u64, 2, 5, 65] {
                for stop in [1u64, 4, 33, 99] {
                    assert_eq!(
                        jit_call(&w, [n, stop, 0, 0]),
                        (n - 1).min(stop),
                        "{n} {stop}"
                    );
                }
            }
        }
    }
}

#[test]
fn countdown_loop_uses_flag_setting_decrement() {
    let ir = r#"
func @count(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(n, z)
block1(rem: i64, acc: i64):
  c = icmp ne rem, z
  brif c, block2, block3
block2:
  one = iconst.i64 1
  na = iadd acc, rem
  nr = isub rem, one
  jump block1(nr, na)
block3:
  return acc
}
"#;
    let w = compile(ir);
    let is_subs = |w: u32| w & 0x7f80_0000 == 0x7100_0000 && (w >> 10) & 0xfff == 1 && w & 31 == (w >> 5) & 31;
    let is_bne = |w: u32| w & 0xff00_0010 == 0x5400_0000 && w & 15 == 1;
    let is_cbnz = |w: u32| w & 0x7f00_0000 == 0x3500_0000;
    assert_eq!(count(&w, is_subs), 1, "expected subs decrement: {w:08x?}");
    assert_eq!(count(&w, is_bne), 1, "expected b.ne loop branch: {w:08x?}");
    assert_eq!(count(&w, is_cbnz), 0, "unexpected cbnz loop branch: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        for n in [0u64, 1, 2, 5, 50] {
            assert_eq!(jit_call(&w, [n, 0, 0, 0]), n * (n + 1) / 2, "n={n}");
        }
    }
}

#[test]
fn accumulate_multiply_and_shift_executes_like_scalar_math() {
    let ir = r#"
func @f(i64, i64, i64, i64) -> i64 export {
block0(acc: i64, a: i64, b: i64, x: i64):
  p = imul a, b
  k = iconst.i64 11
  s = ushr x, k
  t = iadd p, s
  r = iadd acc, t
  return r
}
"#;
    let w = compile(ir);
    assert!(count(&w, is_madd_or_msub) >= 1, "expected one madd: {w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        for (acc, a, b, x) in [
            (0u64, 0u64, 0u64, 0u64),
            (1, 2, 3, 1 << 11),
            (u64::MAX, 3, 5, u64::MAX),
            (0x1234_5678, u64::MAX, u64::MAX, 0xdead_beef_cafe_babe),
        ] {
            let want = acc.wrapping_add(a.wrapping_mul(b)).wrapping_add(x >> 11);
            assert_eq!(jit_call(&w, [acc, a, b, x]), want, "{acc} {a} {b} {x:#x}");
        }
    }
}

#[test]
fn symbol_addresses_live_across_a_call_take_no_slot() {
    // More addresses than callee-saved registers, each read before and after
    // the call.
    use std::fmt::Write as _;
    const N: usize = 16;
    let mut ir = String::from("decl @g() import\n");
    for k in 0..N {
        writeln!(ir, "data @d{k} local data align 8 zero 32").unwrap();
    }
    ir += "func @f() -> i64 export {\nblock0:\n  s0 = iconst.i64 0\n";
    for k in 0..N {
        writeln!(ir, "  p{k} = symbol_addr @d{k}+8\n  a{k} = load.i64 notrap aligned p{k}\n  store notrap aligned a{k}, p{k}+16").unwrap();
    }
    ir += "  call @g()\n";
    for k in 0..N {
        writeln!(ir, "  b{k} = load.i64 notrap aligned p{k}+8\n  s{} = iadd s{k}, b{k}", k + 1).unwrap();
    }
    writeln!(ir, "  return s{N}\n}}").unwrap();
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let w = compile_triple(&ir, triple);
        // ldr x, [sp, #imm] and adrp.
        let reloads = count(&w, |w| w & 0xffc0_03e0 == 0xf940_03e0);
        let pages = count(&w, |w| w & 0x9f00_0000 == 0x9000_0000);
        assert!(reloads <= 1, "{triple}: {reloads} reloads: {w:08x?}");
        assert!(pages > N, "{triple}: {pages} addresses made: {w:08x?}");
    }
}

#[test]
fn a_select_of_a_difference_reads_its_flags() {
    // `x >= c ? x - c : x`: `subs; csel; ret`.
    for (test, arms) in [("uge x, c", "d, x"), ("ult x, c", "x, d")] {
        for (ty, sf) in [("i64", 1 << 31), ("i32", 0)] {
            let ir = format!(
                "func @f({ty}, {ty}) -> {ty} export {{\nblock0(x: {ty}, c: {ty}):\n  d = isub x, c\n  ok = icmp {test}\n  r = select ok, {arms}\n  return r\n}}\n"
            );
            for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
                let code = compile_triple(&ir, triple);
                let [subs, csel, _ret] = code[..] else { panic!("{triple} {ir}{code:08x?}") };
                assert_eq!(subs & 0xffe0_fc00, 0x6b00_0000 | sf, "{triple} {ir}{code:08x?}");
                assert_eq!(csel & 0xffe0_0c00, 0x1a80_0000 | sf, "{triple} {ir}{code:08x?}");
            }
        }
    }
}

#[test]
fn compiler_fence_emits_no_dmb_and_blocks_pairing() {
    const DMB_ISH: u32 = 0xD503_3BBF;
    const DMB_ISHLD: u32 = 0xD503_39BF;
    const RET: u32 = 0xD65F_03C0;
    let is_dmb = |w: u32| (w & 0xFFFF_F0FF) == 0xD503_30BF;

    // Hardware fences still emit `dmb ish` / `dmb ishld`.
    let hw_seqcst = compile("func @f() export {\nblock0:\n  fence seqcst\n  return\n}\n");
    assert_eq!(hw_seqcst, [DMB_ISH, RET], "{hw_seqcst:08x?}");
    let hw_acquire = compile("func @f() export {\nblock0:\n  fence acquire\n  return\n}\n");
    assert_eq!(hw_acquire, [DMB_ISHLD, RET], "{hw_acquire:08x?}");

    // Singlethread compiler fences emit zero barrier instructions for every ordering.
    for order in ["relaxed", "acquire", "release", "acqrel", "seqcst"] {
        let w = compile(&format!("func @f() export {{\nblock0:\n  fence singlethread {order}\n  return\n}}\n"));
        assert_eq!(w, [RET], "fence singlethread {order}: expected bare ret, got {w:08x?}");
        assert_eq!(count(&w, is_dmb), 0, "fence singlethread {order}: unexpected dmb: {w:08x?}");
    }

    // Adjacent stores merge into `stp` without a fence, but a compiler fence
    // emits `MInst::CompilerBarrier` which blocks pairing and emits no `dmb`.
    let without = compile(
        "func @f(i64, i64, i64) export {
block0(p: i64, a: i64, b: i64):
  store a, p
  store b, p+8
  return
}",
    );
    let with_cf = compile(
        "func @f(i64, i64, i64) export {
block0(p: i64, a: i64, b: i64):
  store a, p
  fence singlethread seqcst
  store b, p+8
  return
}",
    );
    assert_eq!(count(&without, is_stp_int_or_fp), 1, "baseline expected stp pairing: {without:08x?}");
    assert_eq!(count(&with_cf, is_stp_int_or_fp), 0, "compiler fence must block stp pairing: {with_cf:08x?}");
    assert_eq!(count(&with_cf, is_dmb), 0, "compiler fence must not emit dmb: {with_cf:08x?}");
}

#[test]
fn only_a_darwin_selector_stub_supplies_its_own_cmd() {
    let dispatch = |target: &str, name: &str, selector: u64| {
        let ir = format!(r#"
decl @{name}(i64, i64) -> i64 import
func @dispatch(i64) -> i64 export {{
block0(obj: i64):
  cmd = iconst.i64 {selector}
  answer = call @{name}(obj, cmd)
  return answer
}}
"#);
        compile_triple(&ir, target)
    };
    let darwin = "aarch64-apple-darwin";
    let stub = "objc_msgSend$length";
    let direct = dispatch(darwin, stub, 0);
    assert_eq!(direct.len(), 1, "{direct:08x?}");
    assert_eq!(direct[0] & 0xfc00_0000, 0x1400_0000); // b, no frame or link
    for (target, name, selector) in [
        (darwin, "objc_msgSend", 0),
        (darwin, "objc_msgSendSuper2", 0),
        (darwin, "objc_msgSend$", 0),
        (darwin, stub, 17),
        ("aarch64-unknown-linux-gnu", stub, 0),
        ("aarch64-pc-windows-msvc", stub, 0),
    ] {
        let code = dispatch(target, name, selector);
        assert!(code.len() >= 2 && code[..code.len() - 1].iter().any(|w| w & 31 == 1),
            "missing x1 for {name} on {target}: {code:08x?}");
    }
}
