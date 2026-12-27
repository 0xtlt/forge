//! Tests for AArch64 NEON lowering of algebraic FP ops (`fadd_fast`,
//! `fsub_fast`, `fmul_fast`), `fmla`/`fmls` contraction, pairwise `faddp`
//! reduction for `vreduce_fadd_fast`, and 4-accumulator dot-product codegen.

mod common;

use common::narrow::{compile, count};
use forge_aarch64::Aarch64Isa;
use forge_codegen::{CodegenContext, TargetIsa, Triple};

const FMLA_4S: u32 = 0x4E20_CC00;
const FMLA_2D: u32 = 0x4E60_CC00;
const FMLS_4S: u32 = 0x4EA0_CC00;
const FMLS_2D: u32 = 0x4EE0_CC00;
const THREE_SAME_MASK: u32 = 0xFFE0_FC00;
// Vector `faddp vd.4s, vn.4s, vm.4s`: 0110_1110_001_Rm_11010_1_Rn_Rd = 0x6E20_D400
const FADDP_4S: u32 = 0x6E20_D400;
// Scalar `faddp sd, vn.2s`: 0111_1110_0011_0000_1101_10_Rn_Rd = 0x7E30_D800
const FADDP_S_2S: u32 = 0x7E30_D800;
// Scalar `fadd sd, sn, sm`: 0001_1110_001_Rm_0010_10_Rn_Rd = 0x1E20_2800
const SCALAR_FADD_S: u32 = 0x1E20_2800;

fn compile_o3(ir: &str) -> Vec<u32> {
    let mut m = forge_ir::parse::parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    m.decls.aarch64 = true;
    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = Aarch64Isa::new(Triple::parse("aarch64-unknown-linux-gnu").unwrap());
    let mut ctx = CodegenContext::default();
    let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap();
    cf.code
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

#[test]
fn neon_fmla_and_fmls_contract_only_when_both_ops_are_algebraic() {
    for (shape, add_op, want_enc) in [
        ("f32x4", "vfadd_fast", FMLA_4S),
        ("f64x2", "vfadd_fast", FMLA_2D),
        ("f32x4", "vfsub_fast", FMLS_4S),
        ("f64x2", "vfsub_fast", FMLS_2D),
    ] {
        let ir = format!(
            "func @f(v128, v128, v128) -> v128 export {{\n\
             block0(acc: v128, x: v128, y: v128):\n\
               p = vfmul_fast.{shape} x, y\n\
               r = {add_op}.{shape} acc, p\n\
               return r\n}}\n"
        );
        let words = compile(&ir);
        assert_eq!(
            count(&words, |w| w & THREE_SAME_MASK == want_enc),
            1,
            "{shape} {add_op}: {words:08x?}"
        );
    }

    // Self-square `acc + x * x` must also contract cleanly to a single `fmla.4s`.
    let sq = compile(
        "func @f(v128, v128) -> v128 export {\n\
         block0(acc: v128, x: v128):\n\
           p = vfmul_fast.f32x4 x, x\n\
           r = vfadd_fast.f32x4 acc, p\n\
           return r\n}\n",
    );
    assert_eq!(
        count(&sq, |w| w & THREE_SAME_MASK == FMLA_4S),
        1,
        "{sq:08x?}"
    );

    // Strict `vfmul` + `vfadd_fast`/`vfsub_fast` or `vfmul_fast` + strict
    // `vfadd`/`vfsub` must NOT contract into `fmla`/`fmls`.
    for (mul_op, add_op, bad_enc) in [
        ("vfmul", "vfadd_fast", FMLA_4S),
        ("vfmul_fast", "vfadd", FMLA_4S),
        ("vfmul", "vfsub_fast", FMLS_4S),
        ("vfmul_fast", "vfsub", FMLS_4S),
    ] {
        let ir = format!(
            "func @f(v128, v128, v128) -> v128 export {{\n\
             block0(acc: v128, x: v128, y: v128):\n\
               p = {mul_op}.f32x4 x, y\n\
               r = {add_op}.f32x4 acc, p\n\
               return r\n}}\n"
        );
        let words = compile(&ir);
        assert_eq!(
            count(&words, |w| w & THREE_SAME_MASK == bad_enc),
            0,
            "{mul_op}+{add_op}: {words:08x?}"
        );
    }

    // Multi-use `vfmul_fast` must NOT contract into `fmla`.
    let multi = compile(
        "func @f(v128, v128, v128, v128) -> v128 export {\n\
         block0(acc0: v128, acc1: v128, x: v128, y: v128):\n\
           p = vfmul_fast.f32x4 x, y\n\
           r0 = vfadd_fast.f32x4 acc0, p\n\
           r1 = vfadd_fast.f32x4 acc1, p\n\
           r = vfadd_fast.f32x4 r0, r1\n\
           return r\n}\n",
    );
    assert_eq!(
        count(&multi, |w| w & THREE_SAME_MASK == FMLA_4S),
        0,
        "multi-use vfmul_fast: {multi:08x?}"
    );
}

#[test]
fn vreduce_fadd_fast_uses_pairwise_faddp_while_strict_keeps_ordered_fadd() {
    let fast = compile(
        "func @f(v128) -> f32 export {\n\
         block0(v: v128):\n\
           r = vreduce_fadd_fast.f32x4 v\n\
           return r\n}\n",
    );
    assert_eq!(
        count(&fast, |w| w & THREE_SAME_MASK == FADDP_4S),
        1,
        "expected vector faddp.4s: {fast:08x?}"
    );
    assert_eq!(
        count(&fast, |w| w & 0xFFFF_FC00 == FADDP_S_2S),
        1,
        "expected scalar faddp s, v.2s: {fast:08x?}"
    );
    assert_eq!(
        count(&fast, |w| w & THREE_SAME_MASK == SCALAR_FADD_S),
        0,
        "unexpected scalar fadd: {fast:08x?}"
    );

    let strict = compile(
        "func @f(v128) -> f32 export {\n\
         block0(v: v128):\n\
           r = vreduce_fadd.f32x4 v\n\
           return r\n}\n",
    );
    assert_eq!(
        count(&strict, |w| w & THREE_SAME_MASK == FADDP_4S),
        0,
        "strict must not use vector faddp.4s: {strict:08x?}"
    );
    assert_eq!(
        count(&strict, |w| w & THREE_SAME_MASK == SCALAR_FADD_S),
        2,
        "strict must keep 2 scalar fadds: {strict:08x?}"
    );
}

#[test]
fn aarch64_dot_product_emits_four_independent_fmla_accumulators() {
    for (ty, shift, fmla_enc) in [("f32", 2, FMLA_4S), ("f64", 3, FMLA_2D)] {
        let ir = format!(
            r#"
func @dot(i64, i64, i64) -> {ty} export {{
block0(pa: i64, pb: i64, n: i64):
  z = iconst.i64 0
  init = fconst.{ty} 0x0
  jump block1(z, init)
block1(i: i64, acc: {ty}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  sh = iconst.i64 {shift}
  off = ishl i, sh
  xa = iadd pa, off
  xb = iadd pb, off
  x = load.{ty} notrap xa
  y = load.{ty} notrap xb
  p = fmul_fast x, y
  acc2 = fadd_fast acc, p
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  return acc
}}
"#
        );
        let words = compile_o3(&ir);
        let fmlas: Vec<u32> = words
            .iter()
            .copied()
            .filter(|w| w & THREE_SAME_MASK == fmla_enc)
            .collect();
        // 4 in the 4x hot loop + 1 in the 1x vector tail loop.
        assert!(
            fmlas.len() >= 4,
            "{ty}: expected >= 4 fmla instructions, got {}: {words:08x?}",
            fmlas.len()
        );
        let dest_regs: std::collections::BTreeSet<u32> = fmlas.iter().map(|w| w & 0x1F).collect();
        assert!(
            dest_regs.len() >= 4,
            "{ty}: expected >= 4 distinct accumulator registers, got {dest_regs:?}"
        );
    }
}
