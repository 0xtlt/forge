//! Tests for AArch64 polish optimizations:
//! - multiply-by-small-constant strength reduction (`add`/`sub` shifted, `lsl`),
//! - widening 32x32 -> 64 multiplies (`umull` / `smull`),
//! - `bfi` operand coalescing & `d == s` 2-insn fallback without `mov x16`,
//! - loop hoisting of `StackAddr` and invariant 64-bit literal-pool `LoadConst`
//!   (including across cold panic blocks).

mod common;

use common::narrow::{compile, count};
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

/// Compiles a function that may contain cold external calls (e.g. panic stubs)
/// whose relocations are never reached on non-panicking inputs.
fn compile_allow_relocs(ir: &str) -> Vec<u32> {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run(w: &[u32], cases: impl IntoIterator<Item = ([u64; 4], u64)>) {
    let jit = common::guards::Jit::new(w);
    for (args, want) in cases {
        assert_eq!(jit.call(args), want, "{args:x?}: {w:08x?}");
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run(_: &[u32], _: impl IntoIterator<Item = ([u64; 4], u64)>) {}

/// `madd`/`mul` (32-bit or 64-bit): bits [30:21] = 0b0011011000, bit 15 = 0.
fn is_mul_or_madd(w: u32) -> bool {
    (w & 0x7fe0_8000) == 0x1b00_0000
}

/// `umaddl`/`umull`: `0x9ba0_0000` with `Ra == 31` (`umull`).
fn is_umull(w: u32) -> bool {
    (w & 0xffe0_fc00) == 0x9ba0_7c00
}

/// `smaddl`/`smull`: `0x9b20_0000` with `Ra == 31` (`smull`).
fn is_smull(w: u32) -> bool {
    (w & 0xffe0_fc00) == 0x9b20_7c00
}

/// `mov x16, xN` (`orr x16, xzr, xN`).
fn is_mov_x16_from_gpr(w: u32) -> bool {
    (w & 0xffe0_ffff) == 0xaa00_03f0
}

/// `bfm` (64-bit or 32-bit, includes `bfi`/`bfxil`).
fn is_bfm(w: u32) -> bool {
    (w & 0x7f80_0000) == 0x3300_0000
}

/// `add xD, sp, #imm` (`sf=1, op=0, S=0, 100010, rn=31`, `rd != 31`).
fn is_add_from_sp(w: u32) -> bool {
    (w & 0xff80_03e0) == 0x9100_03e0 && (w & 31) != 31
}

/// `ldr xT, [pc, #imm]` (64-bit PC-relative literal pool load).
fn is_ldr_literal_x(w: u32) -> bool {
    (w & 0xff00_0000) == 0x5800_0000
}

#[test]
fn small_const_multiply_strength_reduces_i64_and_i32_without_mul() {
    let inputs_64: &[u64] = &[
        0,
        1,
        2,
        7,
        0x1234_5678_9abc_def0,
        i64::MAX as u64,
        i64::MIN as u64,
        u64::MAX,
        u64::MAX - 5,
    ];
    for &c in &[3i64, 5, 6, 7, 9, 10, 12, 15, 24, 25, 27, 40, 45, -3, -7, -15] {
        let src = format!(
            "func @f(i64) -> i64 export {{\n\
             block0(x: i64):\n\
               k = iconst.i64 {c}\n\
               r = imul x, k\n\
               return r\n\
             }}"
        );
        let w = compile(&src);
        assert_eq!(count(&w, is_mul_or_madd), 0, "i64 * {c} should strength-reduce without mul: {w:08x?}");
        run(&w, inputs_64.iter().map(|&x| ([x, 0, 0, 0], x.wrapping_mul(c as u64))));
    }

    let inputs_32: &[u32] = &[0, 1, 2, 7, 0x1234_5678, i32::MAX as u32, i32::MIN as u32, u32::MAX];
    for &c in &[3i32, 5, 6, 7, 9, 10, 12, 15, 24, 25, 40, -3, -7] {
        let src = format!(
            "func @f(i32) -> i32 export {{\n\
             block0(x: i32):\n\
               k = iconst.i32 {c}\n\
               r = imul x, k\n\
               return r\n\
             }}"
        );
        let w = compile(&src);
        assert_eq!(count(&w, is_mul_or_madd), 0, "i32 * {c} should strength-reduce without mul: {w:08x?}");
        run(
            &w,
            inputs_32
                .iter()
                .map(|&x| ([0xdead_beef_0000_0000 | (x as u64), 0, 0, 0], x.wrapping_mul(c as u32) as u64)),
        );
    }

    // `imul.i32 x, 1` followed by `uext.i64` must zero-extend the upper 32 bits
    // even when the incoming ABI argument has dirty upper bits.
    let w_one = compile(
        "func @f(i32) -> i64 export {
block0(x: i32):
  k = iconst.i32 1
  r = imul x, k
  z = uext.i64 r
  return z
}",
    );
    assert_eq!(count(&w_one, is_mul_or_madd), 0, "i32 * 1 should not emit mul: {w_one:08x?}");
    run(
        &w_one,
        inputs_32
            .iter()
            .map(|&x| ([0xdead_beef_0000_0000 | (x as u64), 0, 0, 0], x as u64)),
    );
}

#[test]
fn widening_32x32_to_64_lowers_directly_to_umull_and_smull() {
    // Unsigned: `uext(a) * uext(b)` -> `umull`.
    let w_u = compile(
        "func @f(i32, i32) -> i64 export {
block0(a: i32, b: i32):
  ae = uext.i64 a
  be = uext.i64 b
  r = imul ae, be
  return r
}",
    );
    assert_eq!(count(&w_u, is_umull), 1, "expected umull: {w_u:08x?}");
    assert_eq!(count(&w_u, is_mul_or_madd), 0, "unexpected mul: {w_u:08x?}");
    let vals_u: &[u32] = &[0, 1, 2, 0x7fff_ffff, 0x8000_0000, u32::MAX];
    let mut cases = Vec::new();
    for &a in vals_u {
        for &b in vals_u {
            // Pass dirty high 32 bits to prove `umull` ignores upper bits of x0/x1.
            cases.push((
                [0xface_b00c_0000_0000 | (a as u64), 0xdead_beef_0000_0000 | (b as u64), 0, 0],
                (a as u64) * (b as u64),
            ));
        }
    }
    run(&w_u, cases);

    // Unsigned self-square: `let x = uext(a); x * x` -> `umull`.
    let w_sq = compile(
        "func @f(i32) -> i64 export {
block0(a: i32):
  ae = uext.i64 a
  r = imul ae, ae
  return r
}",
    );
    assert_eq!(count(&w_sq, is_umull), 1, "expected umull for self-square: {w_sq:08x?}");
    run(
        &w_sq,
        vals_u
            .iter()
            .map(|&a| ([0xbeef_cafe_0000_0000 | (a as u64), 0, 0, 0], (a as u64) * (a as u64))),
    );

    // Unsigned with 32-bit constant: `uext(a) * 0x9e3779b1` -> `umull`.
    let w_uc = compile(
        "func @f(i32) -> i64 export {
block0(a: i32):
  ae = uext.i64 a
  k = iconst.i64 2654435761
  r = imul ae, k
  return r
}",
    );
    assert_eq!(count(&w_uc, is_umull), 1, "expected umull with u32 const: {w_uc:08x?}");
    run(
        &w_uc,
        vals_u
            .iter()
            .map(|&a| ([0x1122_3344_0000_0000 | (a as u64), 0, 0, 0], (a as u64) * 2_654_435_761u64)),
    );

    // Signed: `sext(a) * sext(b)` -> `smull`.
    let w_s = compile(
        "func @f(i32, i32) -> i64 export {
block0(a: i32, b: i32):
  ae = sext.i64 a
  be = sext.i64 b
  r = imul ae, be
  return r
}",
    );
    assert_eq!(count(&w_s, is_smull), 1, "expected smull: {w_s:08x?}");
    assert_eq!(count(&w_s, is_mul_or_madd), 0, "unexpected mul: {w_s:08x?}");
    let vals_s: &[i32] = &[i32::MIN, -1000, -1, 0, 1, 1000, i32::MAX];
    let mut scases = Vec::new();
    for &a in vals_s {
        for &b in vals_s {
            scases.push((
                [0x5555_aaaa_0000_0000 | (a as u32 as u64), 0xaaaa_5555_0000_0000 | (b as u32 as u64), 0, 0],
                ((a as i64) * (b as i64)) as u64,
            ));
        }
    }
    run(&w_s, scases);
}

#[test]
fn bfi_avoids_scratch_shuffle_for_chunk_meta_bitpacking() {
    // 1. Dead-base in return reg (`x0`): `(c & 31) | (r << 5)` coalesces `d == b`
    //    and emits a single 1-insn `bfi x0, x1, #5, #59` (0 `mov`s!).
    let w_coalesced = compile(
        "func @f(i64, i64) -> i64 export {
block0(c: i64, r: i64):
  k31 = iconst.i64 31
  k5 = iconst.i64 5
  lo = band c, k31
  hi = ishl r, k5
  out = bor lo, hi
  return out
}",
    );
    assert_eq!(count(&w_coalesced, is_bfm), 1, "expected 1-insn bfi: {w_coalesced:08x?}");
    assert_eq!(w_coalesced.len(), 2, "expected only `bfi` + `ret`: {w_coalesced:08x?}");

    // 2. Return reg forced to `src` (`d == s`, `d != b`): emits 2-insn
    //    `and x16, x1, #31; orr x0, x16, x0, lsl #5` with ZERO `mov`s (instead of
    //    3-insn `mov x16, x0; mov x0, x1; bfi x0, x16, #5, #59`).
    let w_swap = compile(
        "func @f(i64, i64) -> i64 export {
block0(r: i64, c: i64):
  k31 = iconst.i64 31
  k5 = iconst.i64 5
  lo = band c, k31
  hi = ishl r, k5
  out = bor lo, hi
  return out
}",
    );
    assert_eq!(count(&w_swap, is_mov_x16_from_gpr), 0, "unexpected mov x16: {w_swap:08x?}");
    assert_eq!(w_swap.len(), 3, "expected 2-insn `and + orr lsl` + `ret`: {w_swap:08x?}");
    run(
        &w_swap,
        [(0u64, 0u64), (1, 31), (0x1234, 0xabcd), (u64::MAX, u64::MAX)]
            .into_iter()
            .map(|(r, c)| ([r, c, 0, 0], (c & 31) | (r << 5))),
    );

    // 3. Live-base case (`world_rc_to_chunk_meta`): both `r` and `c` stay live for
    //    chunk index calculation after packing `(c & 31) | (r << 5)`.
    let w_live = compile(
        "func @f(i64, i64) -> i64 export {
block0(r: i64, c: i64):
  k31 = iconst.i64 31
  k5 = iconst.i64 5
  lo = band c, k31
  hi = ishl r, k5
  packed = bor lo, hi
  cr = ushr r, k5
  cc = ushr c, k5
  meta = iadd cr, cc
  out = bxor packed, meta
  return out
}",
    );
    assert_eq!(count(&w_live, is_mov_x16_from_gpr), 0, "bfi must not emit mov x16 shuffle: {w_live:08x?}");
    let mut cases = Vec::new();
    for r in [0u64, 1, 31, 32, 0x1234, u64::MAX] {
        for c in [0u64, 1, 31, 32, 0xabcd, u64::MAX] {
            let packed = (c & 31) | (r << 5);
            let meta = (r >> 5).wrapping_add(c >> 5);
            cases.push(([r, c, 0, 0], packed ^ meta));
        }
    }
    run(&w_live, cases);
}

#[test]
fn hot_loop_hoists_stack_addr_and_wyrand_64bit_consts_past_cold_panic() {
    // Models `move_ants`: a hot loop with a cold bounds-check panic call,
    // repeated indexed accesses into a local stack slot (`ss0`), and WyRand's
    // two 64-bit constants (`0xa0761d6478bd642f`, `0xe7037ed1a0b428db`).
    // Both `StackAddr` (`add reg, sp, #imm`) and the 64-bit literal-pool loads
    // must hoist out of the hot loop body!
    let wy1 = 0xa076_1d64_78bd_642f_u64 as i64;
    let wy2 = 0xe703_7ed1_a0b4_28db_u64 as i64;
    let ir = format!(
        "decl @panic_cold(i64) import noreturn cold
func @f(i64, i64) -> i64 export {{
  ss0 = slot 64 align 8
block0(n: i64, seed: i64):
  arr = stack_addr ss0
  z = iconst.i64 0
  k7 = iconst.i64 7
  store z, arr+0
  store z, arr+8
  store z, arr+16
  store z, arr+24
  store z, arr+32
  store z, arr+40
  store z, arr+48
  store z, arr+56
  jump block1(z, seed, z)
block1(i: i64, rng: i64, acc: i64):
  cond = icmp ult i, n
  brif cond, block2, block4(acc)
block2:
  ok = icmp ult i, n
  brif ok, block3, block5
block3:
  k_wy1 = iconst.i64 {wy1}
  k_wy2 = iconst.i64 {wy2}
  nrng = iadd rng, k_wy1
  t = bxor nrng, k_wy2
  idx = band nrng, k7
  k3 = iconst.i64 3
  off = ishl idx, k3
  p = iadd arr, off
  old = load.i64 p
  nv = iadd old, t
  store nv, p
  idx2 = band t, k7
  off2 = ishl idx2, k3
  p2 = iadd arr, off2
  v2 = load.i64 p2
  nacc = iadd acc, v2
  k1 = iconst.i64 1
  ni = iadd i, k1
  jump block1(ni, nrng, nacc)
block5: cold
  call @panic_cold(i)
  trap
block4(res: i64):
  return res
}}"
    );
    let w = compile_allow_relocs(&ir);
    // Find the backward branch closing the hot loop (`b`/`b.cc`/`cbz`/`cbnz`/`tbz`/`tbnz` with negative offset).
    let back_idx = w
        .iter()
        .enumerate()
        .find_map(|(idx, &insn)| {
            // Unconditional `b` (0x1400_0000): signed imm26.
            if (insn & 0xfc00_0000) == 0x1400_0000 {
                let imm = ((insn & 0x03ff_ffff) as i32) << 6 >> 6;
                if imm < 0 {
                    return Some((idx, (idx as isize + imm as isize) as usize));
                }
            }
            // Conditional `b.cc` / `cbz` / `cbnz` (signed imm19 at [23:5]).
            if (insn & 0xff00_0010) == 0x5400_0000 || (insn & 0x7e00_0000) == 0x3400_0000 {
                let imm = (((insn >> 5) & 0x7ffff) as i32) << 13 >> 13;
                if imm < 0 {
                    return Some((idx, (idx as isize + imm as isize) as usize));
                }
            }
            None
        })
        .expect("expected a backward branch for the hot loop");
    let loop_body = &w[back_idx.1..=back_idx.0];
    assert_eq!(
        count(loop_body, is_add_from_sp),
        0,
        "StackAddr `add reg, sp, #imm` must be hoisted out of the hot loop:\nloop={loop_body:08x?}\nfull={w:08x?}"
    );
    assert_eq!(
        count(loop_body, is_ldr_literal_x),
        0,
        "64-bit WyRand literal-pool loads must be hoisted out of the hot loop:\nloop={loop_body:08x?}\nfull={w:08x?}"
    );

    // Execute the compiled code and compare with a Rust reference model.
    let model = |n: u64, mut rng: u64| -> u64 {
        let mut arr = [0u64; 8];
        let mut acc = 0u64;
        for _ in 0..n {
            rng = rng.wrapping_add(0xa076_1d64_78bd_642f);
            let t = rng ^ 0xe703_7ed1_a0b4_28db;
            let idx = (rng & 7) as usize;
            arr[idx] = arr[idx].wrapping_add(t);
            let idx2 = (t & 7) as usize;
            acc = acc.wrapping_add(arr[idx2]);
        }
        acc
    };
    run(
        &w,
        [(0, 42), (1, 42), (5, 12345), (32, 0x9e37_79b9)]
            .into_iter()
            .map(|(n, s)| ([n, s, 0, 0], model(n, s))),
    );
}

#[test]
fn stride2_interleaved_f32_deinterleave_and_interleave_uses_uzp_and_zip() {
    // Models the deinterleave (uzp1/uzp2) + planar rotation + interleave (zip1/zip2)
    // sequence emitted by `loop_vectorize` for stride-2 f32 loads and stores.
    let ir = r#"
func @f(i64, i64, i64, i64) -> i64 export {
block0(x_p: i64, cos_p: i64, sin_p: i64, out_p: i64):
  raw0 = load.v128 x_p
  raw1 = load.v128 x_p+16
  x0 = shuffle raw0, raw1, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
  x1 = shuffle raw0, raw1, [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31]
  c = load.v128 cos_p
  s = load.v128 sin_p
  t0 = vfmul.f32x4 c, x0
  t1 = vfmul.f32x4 s, x1
  r0 = vfsub.f32x4 t0, t1
  t2 = vfmul.f32x4 s, x0
  t3 = vfmul.f32x4 c, x1
  r1 = vfadd.f32x4 t2, t3
  lo = shuffle r0, r1, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  hi = shuffle r0, r1, [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31]
  store lo, out_p
  store hi, out_p+16
  z = iconst.i64 0
  return z
}
"#;
    let w = compile(ir);
    // AdvSIMD Permute (Q=1, size=10 for .4s): 0x4e80_0800 | (opcode << 12)
    // uzp1 = 0b001 (0x4e80_1800), zip1 = 0b011 (0x4e80_3800),
    // uzp2 = 0b101 (0x4e80_5800), zip2 = 0b111 (0x4e80_7800).
    let is_perm_4s = |opc: u32| move |insn: u32| (insn & 0xffe0_fc00) == (0x4e80_0800 | (opc << 12));
    assert_eq!(count(&w, is_perm_4s(0b001)), 1, "expected 1 uzp1.4s: {w:08x?}");
    assert_eq!(count(&w, is_perm_4s(0b101)), 1, "expected 1 uzp2.4s: {w:08x?}");
    assert_eq!(count(&w, is_perm_4s(0b011)), 1, "expected 1 zip1.4s: {w:08x?}");
    assert_eq!(count(&w, is_perm_4s(0b111)), 1, "expected 1 zip2.4s: {w:08x?}");

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let x: [f32; 8] = [-0.0, f32::from_bits(1), 1.5, -2.25, 3.0, 4.0, -5.5, 6.25];
        let cos: [f32; 4] = [1.0, 0.0, 0.6, -0.8];
        let sin: [f32; 4] = [0.0, 1.0, 0.8, 0.6];
        let mut out = [0.0f32; 8];
        let jit = common::guards::Jit::new(&w);
        assert_eq!(
            jit.call([x.as_ptr() as u64, cos.as_ptr() as u64, sin.as_ptr() as u64, out.as_mut_ptr() as u64]),
            0
        );
        for i in 0..4 {
            let exp0 = cos[i] * x[2 * i] - sin[i] * x[2 * i + 1];
            let exp1 = sin[i] * x[2 * i] + cos[i] * x[2 * i + 1];
            assert_eq!(out[2 * i].to_bits(), exp0.to_bits(), "even lane {i} bit mismatch");
            assert_eq!(out[2 * i + 1].to_bits(), exp1.to_bits(), "odd lane {i} bit mismatch");
        }
    }
}
