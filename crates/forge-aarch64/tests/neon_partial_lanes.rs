//! Exact-width lane memory transfers and bounded variable shift counts.
mod common;
use common::narrow::{compile, count};

#[test]
fn partial_load() {
    for (ty, shape, ldr) in [
        ("i16", "i16x8", 0x7d40_0000),
        ("i32", "i32x4", 0xbd40_0000),
        ("i64", "i64x2", 0xfd40_0000),
    ] {
        let source = format!(
            "func @f(i64, i64) export {{
block0(p: i64, q: i64):
  z = vconst 0, 0
  x = load.{ty} notrap p
  v = insertlane.{shape} z, x, 0
  store v, q
  return
}}"
        );
        let positive = compile(&source);
        assert_eq!(
            count(&positive, |w| w & 0xffc0_0000 == ldr),
            1,
            "{positive:08x?}"
        );
        for negative in [
            source.replace("vconst 0, 0", "vconst 1, 2"),
            source.replace("z, x, 0", "z, x, 1"),
            source.replace("notrap p", "volatile p"),
            source.replace("  store v, q", "  store x, q+16\n  store v, q"),
            source.replace("  v = insertlane", "  store x, p\n  v = insertlane"),
        ] {
            let code = compile(&negative);
            assert_eq!(
                count(&code, |w| w & 0xffc0_0000 == ldr),
                0,
                "{negative}\n{code:08x?}"
            );
        }
    }
}

#[test]
fn partial_store() {
    for (shape, str) in [
        ("i16x8", 0x7d00_0000),
        ("i32x4", 0xbd00_0000),
        ("i64x2", 0xfd00_0000),
    ] {
        let source = format!(
            "func @f(v128, i64) export {{
block0(x: v128, q: i64):
  v = extractlane.{shape} x, 0
  store v, q
  return
}}"
        );
        let positive = compile(&source);
        assert_eq!(
            count(&positive, |w| w & 0xffc0_0000 == str),
            1,
            "{positive:08x?}"
        );
        for negative in [
            source.replace("x, 0", "x, 1"),
            source.replace("store v", "store volatile v"),
            source.replace("  return", "  store v, q+16\n  return"),
        ] {
            let code = compile(&negative);
            assert_eq!(
                count(&code, |w| w & 0xffc0_0000 == str),
                0,
                "{negative}\n{code:08x?}"
            );
        }
    }
}
#[test]
fn bounded_shift_mask() {
    for (shape, mask) in [
        ("i8x16", 0x0303030303030303u64),
        ("i16x8", 0x0003000300030003),
        ("i32x4", 0x0000000300000003),
        ("i64x2", 3),
    ] {
        let source = format!(
            "func @f(v128, v128) -> v128 export {{
block0(a: v128, b: v128):
  m = vconst {mask:#x}, {mask:#x}
  k = vband.{shape} b, m
  r = vushr.{shape} a, k
  return r
}}"
        );
        let positive = compile(&source);
        let and = |w| w & 0xffe0_fc00 == 0x4e20_1c00;
        assert_eq!(count(&positive, and), 1, "{positive:08x?}");
        let negative = compile(&source.replace(
            &format!("{mask:#x}, {mask:#x}"),
            "0xffffffffffffffff, 0xffffffffffffffff",
        ));
        assert!(count(&negative, and) >= 1, "{negative:08x?}");
    }
}

fn assert_direct_store(code: &[u32], str: u32) {
    assert_eq!(count(code, |w| w & 0xffc0_0000 == str), 1, "{code:08x?}");
    // FMOV Wd, Sn and FMOV Xd, Dn would copy the result into a GPR.
    let fmov = |w| matches!(w & 0xffff_fc00, 0x1e26_0000 | 0x9e66_0000);
    assert_eq!(count(code, fmov), 0, "{code:08x?}");
}

#[test]
fn store_integer_reduction_from_simd_register() {
    for (shape, op, str) in [
        ("i16x8", "iadd", 0x7d00_0000),
        ("i32x4", "iadd", 0xbd00_0000),
        ("i64x2", "iadd", 0xfd00_0000),
        ("i16x8", "smin", 0x7d00_0000),
        ("i16x8", "umin", 0x7d00_0000),
        ("i32x4", "smax", 0xbd00_0000),
        ("i32x4", "umax", 0xbd00_0000),
    ] {
        let src = format!(
            "func @f(v128, i64) export {{
block0(x: v128, q: i64):
  v = vreduce_{op}.{shape} x
  store v, q
  return
}}"
        );
        assert_direct_store(&compile(&src), str);
        for other in [
            src.replace("store v", "store volatile v"),
            src.replace("  return", "  store v, q+16\n  return"),
            src.replace("  store v", "  store q, q+16\n  store v"),
        ] {
            assert_eq!(
                count(&compile(&other), |w| w & 0xffc0_0000 == str),
                0,
                "{other}"
            );
        }
    }
}

#[test]
fn store_unsigned_byte_sum_directly_from_uaddlv() {
    let code = compile(
        "func @f(v128, i64) export {
block0(x: v128, q: i64):
  mask = vconst 0xff00ff00ff00ff, 0xff00ff00ff00ff
  by = vconst 0x8000800080008, 0x8000800080008
  even = vband.i16x8 x, mask
  odd = vushr.i16x8 x, by
  pairs = viadd.i16x8 even, odd
  sum = vreduce_iadd.i16x8 pairs
  store sum, q
  return
}",
    );
    assert_eq!(
        count(&code, |w| w & !0x3ff == 0x6e30_3800),
        1,
        "{code:08x?}"
    );
    assert_direct_store(&code, 0x7d00_0000);
}

#[test]
fn reduction_store_keeps_scalar_fallbacks() {
    let src = "func @f(v128, i64, i64) export {
  sig0 = (i64) -> i64
block0(x: v128, q: i64, fp: i64):
  v = vreduce_iadd.i16x8 x
  p = call_indirect sig0, fp(q)
  store v, p
  return
}";
    // Do not keep the vector live across a call.
    assert_eq!(count(&compile(src), |w| w & 0xffc0_0000 == 0x7d00_0000), 0);
    let plain = src.replace(
        "  p = call_indirect sig0, fp(q)\n  store v, p",
        "  store v, q",
    );
    let max = compile(&plain.replace("iadd.i16x8", "smax.i64x2"));
    assert_eq!(count(&max, |w| w & 0xffc0_0000 == 0xf900_0000), 1);
    let byte = compile(&plain.replace("iadd.i16x8", "umax.i8x16"));
    assert_eq!(count(&byte, |w| w & 0xffc0_0000 == 0x3900_0000), 1);
}
