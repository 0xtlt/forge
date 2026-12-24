//! Lane-wise vector rotates (`vrotl` / `vrotr`) lower to NEON instructions on
//! every integer lane width (constant uniform, per-lane constant, and dynamic).

mod common;

use common::narrow::compile;

#[test]
fn vector_rotates_lower_on_every_lane_width() {
    for (shape, lane, k) in [("i8x16", "i8", 3), ("i16x8", "i16", 5), ("i32x4", "i32", 13), ("i64x2", "i64", 19)] {
        for op in ["vrotl", "vrotr"] {
            // Uniform constant rotate -> shl + ushr + orr.
            let ir_const = format!(
                "func @f(v128) -> v128 export {{\nblock0(x: v128):\n  k = iconst.{lane} {k}\n  s = splat.{shape} k\n  r = {op}.{shape} x, s\n  return r\n}}\n"
            );
            let words = compile(&ir_const);
            assert!(!words.is_empty(), "{op}.{shape} const");

            // Zero constant rotate -> identity.
            let ir_zero = format!(
                "func @f(v128) -> v128 export {{\nblock0(x: v128):\n  k = iconst.{lane} 0\n  s = splat.{shape} k\n  r = {op}.{shape} x, s\n  return r\n}}\n"
            );
            let words_z = compile(&ir_zero);
            assert!(!words_z.is_empty(), "{op}.{shape} zero");

            // Per-lane constant rotate (including a zero lane).
            let ir_per_lane = format!(
                "func @f(v128) -> v128 export {{\nblock0(x: v128):\n  c = vconst 0x0001020304050607, 0x08090a0b0c0d0e0f\n  r = {op}.{shape} x, c\n  return r\n}}\n"
            );
            let words_p = compile(&ir_per_lane);
            assert!(!words_p.is_empty(), "{op}.{shape} per-lane const");

            // Dynamic per-lane rotate.
            let ir_var = format!(
                "func @f(v128, v128) -> v128 export {{\nblock0(x: v128, c: v128):\n  r = {op}.{shape} x, c\n  return r\n}}\n"
            );
            let words_v = compile(&ir_var);
            assert!(!words_v.is_empty(), "{op}.{shape} dynamic");
        }
    }
}
