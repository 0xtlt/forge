//! `FORGE_NO_NARROW_PEEPHOLE=1` turns the narrow-operation cleanups off:
//! the `uxtb` stays, the zero stores stay bytes, the `and` stays tested
//! by `cbnz`. (A test binary of its own: the knob is read once.)

mod common;

use common::narrow::*;

#[test]
fn the_knob_keeps_extensions_byte_stores_and_cbz() {
    // SAFETY: the only test of this binary, before any code is compiled.
    unsafe { std::env::set_var("FORGE_NO_NARROW_PEEPHOLE", "1") };
    // A digit used after its range check: extended for the check (the
    // masked byte is not known to be one) and again after it.
    let w = compile(
        "func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 255
  v2 = band v0, v1
  v3 = trunc.i8 v2
  v4 = iconst.i8 208
  v5 = iadd v3, v4
  v6 = iconst.i8 9
  v7 = icmp ule v5, v6
  brif v7, block1, block2
block1:
  v8 = uext.i64 v5
  return v8
block2:
  v9 = iconst.i64 99
  return v9
}",
    );
    assert_eq!(count(&w, is_uxtb), 2, "{w:08x?}");
    let w = compile(
        "func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i8 0
  store v1, v0
  store v1, v0+1
  store v1, v0+2
  store v1, v0+3
  v2 = iconst.i64 0
  return v2
}",
    );
    assert_eq!(zero_stores(&w), vec![1, 1, 1, 1], "{w:08x?}");
    let w = compile(
        "func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = band v0, v1
  brif v2, block1, block2
block1:
  return v2
block2:
  v3 = iconst.i64 7
  return v3
}",
    );
    assert_eq!((count(&w, is_tbz), count(&w, is_cbz)), (0, 1), "{w:08x?}");
}
