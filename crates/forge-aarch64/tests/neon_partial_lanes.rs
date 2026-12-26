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
