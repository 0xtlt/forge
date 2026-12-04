//! `FORGE_NO_POW2_SWITCH=1` keeps a switch on powers of two on the value. (A
//! test binary of its own: the knob is read once.)

mod common;

use common::narrow::*;

#[test]
fn the_knob_keeps_the_switch_on_the_value() {
    // SAFETY: the only test of this binary, before any code is compiled.
    unsafe { std::env::set_var("FORGE_NO_POW2_SWITCH", "1") };
    let w = compile(
        "func @f(i64) -> i64 export {
block0(n: i64):
  c = trunc.i32 n
  one = iconst.i32 1
  bit = ishl one, c
  switch bit, block1 [1: block2, 2: block3, 4: block4, 8: block5, 16: block6]
block1:
  d = iconst.i64 99
  return d
block2:
  a = iconst.i64 10
  return a
block3:
  b = iconst.i64 11
  return b
block4:
  e = iconst.i64 12
  return e
block5:
  g = iconst.i64 13
  return g
block6:
  h = iconst.i64 14
  return h
}",
    );
    assert_eq!(count(&w, is_and_imm), 0, "{w:08x?}");
}
