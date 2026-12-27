//! Regression tests for high-half and by-element NEON selection.

mod common;

use common::narrow::{compile, count};

#[test]
fn high_half_float_widening() {
    let words = compile("decl @__forge_a64_raw_0e617800_Dn_v128v128(v128) -> v128 import
func @f(v128) -> v128 export {
block0(a: v128):
  x = extractlane.f64x2 a, 1
  v = splat.f64x2 x
  r = call @__forge_a64_raw_0e617800_Dn_v128v128(v)
  return r
}");
    assert_eq!(count(&words, |w| w & 0xffff_fc00 == 0x4e61_7800), 1, "{words:08x?}");
}

#[test]
fn lane_fused_ops_keep_order_and_encode_all_indices() {
    for (shape, vector_op, width, lanes) in [
        ("f32x4", "4e20cc00", 32, 4),
        ("f64x2", "4e60cc00", 64, 2),
    ] {
        let name = format!("__forge_a64_raw_{vector_op}_Dnmt_v128v128v128v128");
        for lane in 0..lanes {
            for neg in [false, true] {
                let negate = if neg { format!("  n = vfneg.{shape} a\n") } else { String::new() };
                let a = if neg { "n" } else { "a" };
                let words = compile(&format!("decl @{name}(v128, v128, v128) -> v128 import
func @f(v128, v128, v128) -> v128 export {{
block0(acc: v128, a: v128, x: v128):
  k = extractlane.{shape} x, {lane}
  s = splat.{shape} k
{negate}  r = call @{name}({a}, s, acc)
  return r
}}"));
                let lane_bits = if width == 64 { 1 << 22 | lane << 11 } else { (lane & 1) << 21 | (lane >> 1) << 11 };
                let op = 0x4f80_1000 | u32::from(neg) << 14 | lane_bits;
                assert_eq!(count(&words, |w| w & 0xffe0_fc00 == op), 1, "{words:08x?}");
            }
        }
    }
}

#[test]
fn widening_absdiff_reads_high_halves() {
    let words = compile("decl @__forge_a64_raw_2e207400_Dnm_v128v128v128(v128, v128) -> v128 import
func @f(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  x = extractlane.f64x2 a, 1
  y = extractlane.f64x2 b, 1
  sx = splat.f64x2 x
  sy = splat.f64x2 y
  d = call @__forge_a64_raw_2e207400_Dnm_v128v128v128(sx, sy)
  l = extractlane.f64x2 d, 0
  s = splat.f64x2 l
  z = vconst 0, 0
  r = shuffle s, z, [0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23]
  return r
}");
    assert_eq!(count(&words, |w| w & 0xffe0_fc00 == 0x6e20_7000), 1, "{words:08x?}");
}

#[test]
fn narrow_high_preserves_the_accumulator_low_half() {
    for (decl, narrow, op) in [
        ("", "shuffle b, b, [0,1,4,5,8,9,12,13,16,17,20,21,24,25,28,29]", 0x4e61_2800),
        (
            "decl @__forge_a64_raw_0e614800_Dn_v128v128(v128) -> v128 import\n",
            "call @__forge_a64_raw_0e614800_Dn_v128v128(b)",
            0x4e61_4800,
        ),
    ] {
        let words = compile(&format!("{decl}func @f(f64, v128) -> v128 export {{
block0(a: f64, b: v128):
  l = splat.f64x2 a
  n = {narrow}
  h0 = extractlane.f64x2 n, 0
  h = splat.f64x2 h0
  r = shuffle l, h, [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]
  return r
}}"));
        assert_eq!(count(&words, |w| w & 0xffff_fc00 == op), 1, "{words:08x?}");
    }
}

#[test]
fn narrow_saturation_does_not_cross_effects() {
    let words = compile("decl @__forge_a64_raw_0e614800_Dn_v128v128(v128) -> v128 import
func @f(f64, v128, i64) -> v128 export {
block0(a: f64, b: v128, p: i64):
  l = splat.f64x2 a
  n = call @__forge_a64_raw_0e614800_Dn_v128v128(b)
  store b, p
  h0 = extractlane.f64x2 n, 0
  h = splat.f64x2 h0
  r = shuffle l, h, [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]
  return r
}");
    assert_eq!(count(&words, |w| w & 0xffff_fc00 == 0x0e61_4800), 1, "{words:08x?}");
    assert_eq!(count(&words, |w| w & 0xffff_fc00 == 0x4e61_4800), 0, "{words:08x?}");
}

#[test]
fn shared_lane_splat_keeps_vector_fma() {
    let words = compile("decl @__forge_a64_raw_4e20cc00_Dnmt_v128v128v128v128(v128, v128, v128) -> v128 import
func @f(v128, v128, v128, i64) -> v128 export {
block0(a: v128, b: v128, c: v128, p: i64):
  k = extractlane.f32x4 c, 1
  s = splat.f32x4 k
  store s, p
  r = call @__forge_a64_raw_4e20cc00_Dnmt_v128v128v128v128(b, s, a)
  return r
}");
    assert_eq!(count(&words, |w| w & 0xffe0_fc00 == 0x4e20_cc00), 1, "{words:08x?}");
    assert_eq!(count(&words, |w| w & 0xffc0_f400 == 0x4f80_1000), 0, "{words:08x?}");
}

#[test]
fn ir_scalar_fma_and_vfma_encodings_and_fneg_fusion() {
    // Scalar fmadd/fmsub/fnmsub/fnmadd (mask out Rm[20:16], Ra[14:10], Rn[9:5], Rd[4:0]).
    let scalar_mask = 0xffe0_8000;
    for (ty, base) in [("f32", 0x1f00_0000u32), ("f64", 0x1f40_0000u32)] {
        for (body, op_bits) in [
            ("  r = fma a, b, c", 0u32),
            (&format!("  na = fneg.{ty} a\n  r = fma na, b, c"), 1 << 15),
            (&format!("  nc = fneg.{ty} c\n  r = fma a, b, nc"), (1 << 21) | (1 << 15)),
            (&format!("  nb = fneg.{ty} b\n  nc = fneg.{ty} c\n  r = fma a, nb, nc"), 1 << 21),
        ] {
            let words = compile(&format!(
                "func @f({ty}, {ty}, {ty}) -> {ty} export {{\nblock0(a: {ty}, b: {ty}, c: {ty}):\n{body}\n  return r\n}}"
            ));
            let want = base | op_bits;
            assert_eq!(count(&words, |w| w & scalar_mask == want), 1, "{ty} {body}: {words:08x?}");
        }
    }

    // Vector NEON fmla/fmls (.4s and .2d) and by-element fmla/fmls.
    for (shape, base, width, lanes) in [("f32x4", 0x4e20_cc00u32, 32u32, 4u32), ("f64x2", 0x4e60_cc00u32, 64u32, 2u32)]
    {
        let words = compile(&format!(
            "func @f(v128, v128, v128) -> v128 export {{\nblock0(a: v128, b: v128, c: v128):\n  r = vfma.{shape} a, b, c\n  return r\n}}"
        ));
        assert_eq!(count(&words, |w| w & 0xffe0_fc00 == base), 1, "{shape} fmla: {words:08x?}");

        let words_neg = compile(&format!(
            "func @f(v128, v128, v128) -> v128 export {{\nblock0(a: v128, b: v128, c: v128):\n  na = vfneg.{shape} a\n  r = vfma.{shape} na, b, c\n  return r\n}}"
        ));
        assert_eq!(count(&words_neg, |w| w & 0xffe0_fc00 == (base | (1 << 23))), 1, "{shape} fmls: {words_neg:08x?}");

        for lane in 0..lanes {
            let words_elem = compile(&format!(
                "func @f(v128, v128, v128) -> v128 export {{\nblock0(a: v128, x: v128, acc: v128):\n  k = extractlane.{shape} x, {lane}\n  s = splat.{shape} k\n  r = vfma.{shape} a, s, acc\n  return r\n}}"
            ));
            let lane_bits =
                if width == 64 { (1 << 22) | (lane << 11) } else { ((lane & 1) << 21) | ((lane >> 1) << 11) };
            let want = 0x4f80_1000 | lane_bits;
            assert_eq!(
                count(&words_elem, |w| w & 0xffe0_fc00 == want),
                1,
                "{shape} elem lane {lane}: {words_elem:08x?}"
            );
        }

        // `never_snan` knows `vfma` results are already quiet: `vfmin` of two
        // `vfma` values emits a single `fminnm` with no quieting `fminnm v, v, v`.
        let words_min = compile(&format!(
            "func @f(v128, v128, v128) -> v128 export {{\nblock0(a: v128, b: v128, c: v128):\n  x = vfma.{shape} a, b, c\n  y = vfma.{shape} b, c, a\n  r = vfmin.{shape} x, y\n  return r\n}}"
        ));
        let fminnm = if width == 64 { 0x4ee0_c400 } else { 0x4ea0_c400 };
        assert_eq!(count(&words_min, |w| w & 0xffe0_fc00 == fminnm), 1, "{shape} never_snan fminnm: {words_min:08x?}");
    }
}
