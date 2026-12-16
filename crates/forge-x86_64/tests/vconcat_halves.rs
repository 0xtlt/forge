//! A `vconcat` of 128-bit halves of 256-bit values, at least one of them a
//! high half, is one `vperm2i128` (`vperm2f128` with AVX only) instead of
//! a `vextracti128` and a `vinserti128`.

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

/// The immediates of the register-to-register VEX.256.66.0F3A instructions
/// with opcode `op` in `code`.
fn vex_0f3a_imms(code: &[u8], op: u8) -> Vec<u8> {
    (3..code.len().saturating_sub(2))
        .filter(|&i| code[i - 3] == 0xC4 && code[i - 2] & 0x1F == 0x03 && code[i - 1] & 0x07 == 0x05 && code[i] == op && code[i + 1] >= 0xC0)
        .map(|i| code[i + 2])
        .collect()
}

#[test]
fn halves_of_wide_values_concatenate_with_one_lane_permute() {
    // Selector: bits 0-1 pick the low lane (0, 1: first source; 2, 3: second),
    // bits 4-5 the high lane.
    for (lo, hi, imm) in [("vhalf.hi a", "vhalf.hi b", 0x31u8), ("vhalf.lo a", "vhalf.hi b", 0x30), ("vhalf.hi a", "vhalf.lo b", 0x21)] {
        for (feature, op, other) in [("avx2", 0x46u8, 0x06u8), ("avx", 0x06, 0x46)] {
            let ir = format!(
                "func @f(v256, v256) -> v256 export target_features \"{feature}\" {{\nblock0(a: v256, b: v256):\n  x = {lo}\n  y = {hi}\n  z = vconcat x, y\n  return z\n}}\n"
            );
            let code = compile(&ir);
            assert_eq!(vex_0f3a_imms(&code, op), [imm], "{feature} {lo} {hi}: {code:02x?}");
            assert!(vex_0f3a_imms(&code, other).is_empty(), "{feature} {lo} {hi}: {code:02x?}");
            // No vextracti128/vextractf128 (0x39/0x19) nor insert (0x38/0x18).
            for op in [0x39, 0x19, 0x38, 0x18] {
                assert!(vex_0f3a_imms(&code, op).is_empty(), "{feature} {lo} {hi} {op:#x}: {code:02x?}");
            }
        }
    }
}

#[test]
fn stride2_interleaved_f32_shuffles_lower_cleanly_on_sse2_and_avx2() {
    let sse2 = r#"
func @f(i64, i64) export {
block0(src: i64, dst: i64):
  raw0 = load.v128 src
  raw1 = load.v128 src+16
  ev = shuffle raw0, raw1, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
  od = shuffle raw0, raw1, [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31]
  lo = shuffle ev, od, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  hi = shuffle ev, od, [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31]
  store lo, dst
  store hi, dst+16
  return
}
"#;
    let code_sse2 = compile(sse2);
    assert!(!code_sse2.is_empty());

    let avx2 = r#"
func @f(i64, i64) export target_features "avx2" {
block0(src: i64, dst: i64):
  v0 = load.v256 src
  v1 = load.v256 src+32
  q0 = vhalf.lo v0
  q1 = vhalf.hi v0
  q2 = vhalf.lo v1
  q3 = vhalf.hi v1
  ev_lo = shuffle q0, q1, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
  ev_hi = shuffle q2, q3, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]
  ev = vconcat ev_lo, ev_hi
  od_lo = shuffle q0, q1, [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31]
  od_hi = shuffle q2, q3, [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31]
  od = vconcat od_lo, od_hi
  el = vhalf.lo ev
  eh = vhalf.hi ev
  ol = vhalf.lo od
  oh = vhalf.hi od
  o0 = shuffle el, ol, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  o1 = shuffle el, ol, [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31]
  o2 = shuffle eh, oh, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  o3 = shuffle eh, oh, [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31]
  w0 = vconcat o0, o1
  w1 = vconcat o2, o3
  store w0, dst
  store w1, dst+32
  return
}
"#;
    let code_avx2 = compile(avx2);
    assert!(!code_avx2.is_empty());
}
