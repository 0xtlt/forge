//! Tests for x86-64 lowering of algebraic FP ops (`fadd_fast`, `fsub_fast`,
//! `fmul_fast`), FMA3 contraction (`vfmadd231ps`/`vfmadd231pd`/`vfmsub231*`/
//! `vfnmadd231*`), tree horizontal `vreduce_fadd_fast`, and 4-accumulator
//! AVX2+FMA vector dot-product codegen.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple};
use forge_x86_64::X64Isa;

fn compile_ir(ir: &str) -> CompiledFunction {
    let mut m =
        forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e}\n{ir}"));
    m.decls.x86_64 = true;
    let (_, f) = m.defined_funcs().next().expect("no defined function");
    let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let mut ctx = CodegenContext::default();
    isa.compile_function(&m.decls, f, &mut ctx).unwrap()
}

/// Disassembles `code` as x86-64 Intel syntax when an x86-64 assembler and
/// disassembler are available on the host. Uses `clang --target=x86_64-unknown-linux-gnu`
/// so arm64 hosts (macOS/Linux) assemble x86-64 bytes instead of host AArch64,
/// and returns `None` unless the disassembler confirms x86-64 output.
fn disasm_x86_64(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-algfp-{tag}.s"));
    let o = dir.join(format!("x64-algfp-{tag}.o"));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in code.chunks(16) {
        let list = chunk
            .iter()
            .map(|b| format!("{b:#04x}"))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let mut cc_ok = Command::new("clang")
        .args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"])
        .arg(&s)
        .arg("-o")
        .arg(&o)
        .output()
        .ok()
        .is_some_and(|out| out.status.success());
    if !cc_ok && cfg!(target_arch = "x86_64") {
        cc_ok = Command::new("cc")
            .args(["-c", "-x", "assembler"])
            .arg(&s)
            .arg("-o")
            .arg(&o)
            .output()
            .ok()
            .is_some_and(|out| out.status.success());
    }
    let _ = std::fs::remove_file(&s);
    if !cc_ok {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let mut out = None;
    for tool in ["objdump", "llvm-objdump"] {
        if let Ok(od) = Command::new(tool)
            .args(["-d", "-M", "intel"])
            .arg(&o)
            .output()
            && od.status.success()
        {
            let text = String::from_utf8_lossy(&od.stdout).to_ascii_lowercase();
            if text.contains("x86-64") || text.contains("x86_64") {
                out = Some(text);
                break;
            }
        }
    }
    let _ = std::fs::remove_file(&o);
    out
}

/// Counts 3-byte VEX FMA3 instructions matching opcode `opc` (`0xB8` = vfmadd231ps/pd,
/// `0xB9` = vfmadd231ss/sd, `0xBA` = vfmsub231ps/pd, `0xBC` = vfnmadd231ps/pd)
/// with the requested `w` (`false` = f32, `true` = f64) and `l` (`false` = 128/scalar, `true` = 256).
fn count_vex_fma(code: &[u8], opc: u8, w: bool, l: bool) -> usize {
    // 3-byte VEX prefix: 0xC4, [RXB 00010 (map 0F38 = 2)], [W vvvv L 01 (pp=66)], opcode
    code.windows(4)
        .filter(|win| {
            win[0] == 0xC4
                && (win[1] & 0x1F) == 0x02
                && (win[2] & 0x03) == 0x01
                && ((win[2] >> 7) != 0) == w
                && (((win[2] >> 2) & 1) != 0) == l
                && win[3] == opc
        })
        .count()
}

#[test]
fn fma_contraction_fuses_algebraic_mul_add_sub_and_respects_gating() {
    // 256-bit and 128-bit FMA3 contraction for f32 and f64.
    let cases = [
        (
            "vfmadd_f32x8",
            "v256",
            "f32x8",
            "vfadd_fast",
            false,
            0xB8u8,
            false,
            true,
            "vfmadd231ps",
        ),
        (
            "vfmadd_f64x4",
            "v256",
            "f64x4",
            "vfadd_fast",
            false,
            0xB8u8,
            true,
            true,
            "vfmadd231pd",
        ),
        (
            "vfmadd_f32x4",
            "v128",
            "f32x4",
            "vfadd_fast",
            false,
            0xB8u8,
            false,
            false,
            "vfmadd231ps",
        ),
        (
            "vfmadd_f64x2",
            "v128",
            "f64x2",
            "vfadd_fast",
            false,
            0xB8u8,
            true,
            false,
            "vfmadd231pd",
        ),
        (
            "vfnmadd_f32x8",
            "v256",
            "f32x8",
            "vfsub_fast",
            false,
            0xBCu8,
            false,
            true,
            "vfnmadd231ps",
        ),
        (
            "vfmsub_f32x8",
            "v256",
            "f32x8",
            "vfsub_fast",
            true,
            0xBAu8,
            false,
            true,
            "vfmsub231ps",
        ),
    ];
    for (tag, vty, shape, add_op, mul_lhs, opc, w, l, mnem) in cases {
        let combine = if mul_lhs {
            format!("  r = {add_op}.{shape} p, acc\n")
        } else {
            format!("  r = {add_op}.{shape} acc, p\n")
        };
        let ir = format!(
            "func @f({vty}, {vty}, {vty}) -> {vty} export target_features \"avx2,fma\" {{\n\
             block0(acc: {vty}, x: {vty}, y: {vty}):\n\
               p = vfmul_fast.{shape} x, y\n\
             {combine}  return r\n}}\n"
        );
        let cf = compile_ir(&ir);
        assert!(
            count_vex_fma(&cf.code, opc, w, l) >= 1,
            "{tag}: expected VEX FMA3 opcode {opc:#x} (w={w}, l={l}), bytes={:02x?}",
            cf.code
        );
        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            assert!(asm.contains(mnem), "{tag}: expected `{mnem}` in:\n{asm}");
            assert!(
                !asm.contains("vmulps") && !asm.contains("vmulpd"),
                "{tag}: stray mul:\n{asm}"
            );
        }
    }

    // Self-square `acc + x * x` contracts cleanly into a single `vfmadd231ps`.
    let sq_cf = compile_ir(
        "func @f(v256, v256) -> v256 export target_features \"avx2,fma\" {\n\
         block0(acc: v256, x: v256):\n\
           p = vfmul_fast.f32x8 x, x\n\
           r = vfadd_fast.f32x8 acc, p\n\
           return r\n}\n",
    );
    assert!(count_vex_fma(&sq_cf.code, 0xB8, false, true) >= 1);

    // Scalar FMA3 contraction for f32 and f64.
    for (tag, ty, w, mnem) in [
        ("ss", "f32", false, "vfmadd231ss"),
        ("sd", "f64", true, "vfmadd231sd"),
    ] {
        let ir = format!(
            "func @f({ty}, {ty}, {ty}) -> {ty} export target_features \"avx2,fma\" {{\n\
             block0(acc: {ty}, x: {ty}, y: {ty}):\n\
               p = fmul_fast x, y\n\
               r = fadd_fast acc, p\n\
               return r\n}}\n"
        );
        let cf = compile_ir(&ir);
        assert!(
            count_vex_fma(&cf.code, 0xB9, w, false) >= 1,
            "{tag}: bytes={:02x?}",
            cf.code
        );
        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            assert!(asm.contains(mnem), "{tag}: expected `{mnem}` in:\n{asm}");
        }
    }

    // Strict IEEE `vfmul` + `vfadd_fast`/`vfsub_fast` or `vfmul_fast` + strict
    // `vfadd`/`vfsub` MUST NOT contract into FMA.
    for (tag, mul_op, add_op, add_mnem) in [
        ("strict_mul_add", "vfmul", "vfadd_fast", "vaddps"),
        ("strict_add", "vfmul_fast", "vfadd", "vaddps"),
        ("strict_mul_sub", "vfmul", "vfsub_fast", "vsubps"),
        ("strict_sub", "vfmul_fast", "vfsub", "vsubps"),
    ] {
        let ir = format!(
            "func @f(v256, v256, v256) -> v256 export target_features \"avx2,fma\" {{\n\
             block0(acc: v256, x: v256, y: v256):\n\
               p = {mul_op}.f32x8 x, y\n\
               r = {add_op}.f32x8 acc, p\n\
               return r\n}}\n"
        );
        let cf = compile_ir(&ir);
        for opc in [0xB8u8, 0xBA, 0xBC] {
            assert_eq!(
                count_vex_fma(&cf.code, opc, false, true),
                0,
                "{tag}: must not emit FMA {opc:#x}"
            );
        }
        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            assert!(
                !asm.contains("vfmadd") && !asm.contains("vfmsub") && !asm.contains("vfnmadd"),
                "{tag}: unexpected FMA:\n{asm}"
            );
            assert!(
                asm.contains("vmulps") && asm.contains(add_mnem),
                "{tag}:\n{asm}"
            );
        }
    }

    // Scalar mixed strict/fast `fadd`/`fsub` MUST NOT contract into scalar FMA3.
    for (tag, mul_op, add_op, add_mnem) in [
        ("scalar_strict_mul_add", "fmul", "fadd_fast", "vaddss"),
        ("scalar_strict_add", "fmul_fast", "fadd", "vaddss"),
        ("scalar_strict_mul_sub", "fmul", "fsub_fast", "vsubss"),
        ("scalar_strict_sub", "fmul_fast", "fsub", "vsubss"),
        ("scalar_both_strict_add", "fmul", "fadd", "vaddss"),
        ("scalar_both_strict_sub", "fmul", "fsub", "vsubss"),
    ] {
        let ir = format!(
            "func @f(f32, f32, f32) -> f32 export target_features \"avx2,fma\" {{\n\
             block0(acc: f32, x: f32, y: f32):\n\
               p = {mul_op} x, y\n\
               r = {add_op} acc, p\n\
               return r\n}}\n"
        );
        let cf = compile_ir(&ir);
        for opc in [0xB9u8, 0xBB, 0xBD] {
            assert_eq!(
                count_vex_fma(&cf.code, opc, false, false),
                0,
                "{tag}: must not emit scalar FMA {opc:#x}"
            );
        }
        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            assert!(
                !asm.contains("vfmadd") && !asm.contains("vfmsub") && !asm.contains("vfnmadd"),
                "{tag}: unexpected FMA:\n{asm}"
            );
            assert!(
                asm.contains("vmulss") && asm.contains(add_mnem),
                "{tag}:\n{asm}"
            );
        }
    }

    // Multi-use `fmul_fast` / `vfmul_fast` MUST NOT contract (the product is shared).
    let multi_vec_cf = compile_ir(
        "func @f(v256, v256, v256, v256) -> v256 export target_features \"avx2,fma\" {\n\
         block0(acc0: v256, acc1: v256, x: v256, y: v256):\n\
           p = vfmul_fast.f32x8 x, y\n\
           r0 = vfadd_fast.f32x8 acc0, p\n\
           r1 = vfadd_fast.f32x8 acc1, p\n\
           r = vfadd_fast.f32x8 r0, r1\n\
           return r\n}\n",
    );
    assert_eq!(
        count_vex_fma(&multi_vec_cf.code, 0xB8, false, true),
        0,
        "multi-use vfmul_fast must not contract"
    );
    if let Some(asm) = disasm_x86_64("multi_vec", &multi_vec_cf.code) {
        assert!(
            !asm.contains("vfmadd"),
            "multi-use vfmul_fast contracted:\n{asm}"
        );
        assert!(asm.contains("vmulps"), "expected vmulps:\n{asm}");
    }

    let multi_scalar_cf = compile_ir(
        "func @f(f32, f32, f32, f32) -> f32 export target_features \"avx2,fma\" {\n\
         block0(acc0: f32, acc1: f32, x: f32, y: f32):\n\
           p = fmul_fast x, y\n\
           r0 = fadd_fast acc0, p\n\
           r1 = fadd_fast acc1, p\n\
           r = fadd_fast r0, r1\n\
           return r\n}\n",
    );
    assert_eq!(
        count_vex_fma(&multi_scalar_cf.code, 0xB9, false, false),
        0,
        "multi-use fmul_fast must not contract"
    );
    if let Some(asm) = disasm_x86_64("multi_scalar", &multi_scalar_cf.code) {
        assert!(
            !asm.contains("vfmadd"),
            "multi-use fmul_fast contracted:\n{asm}"
        );
        assert!(asm.contains("vmulss"), "expected vmulss:\n{asm}");
    }

    // Without `+fma`, `vfmul_fast` + `vfadd_fast` lowers cleanly to `vmulps` + `vaddps`.
    let no_fma_ir = r#"
func @f(v256, v256, v256) -> v256 export target_features "avx2" {
block0(acc: v256, x: v256, y: v256):
  p = vfmul_fast.f32x8 x, y
  r = vfadd_fast.f32x8 acc, p
  return r
}
"#;
    let cf = compile_ir(no_fma_ir);
    assert_eq!(count_vex_fma(&cf.code, 0xB8, false, true), 0);
    if let Some(asm) = disasm_x86_64("no_fma", &cf.code) {
        assert!(!asm.contains("vfmadd"), "{asm}");
        assert!(asm.contains("vmulps") && asm.contains("vaddps"), "{asm}");
    }
}

#[test]
fn vreduce_fadd_fast_uses_tree_reduction_and_four_acc_dot_loop_keeps_four_ymms() {
    // Tree reduction for `vreduce_fadd_fast.f32x8` avoids scalar `vaddss`.
    let fast_red = compile_ir(
        "func @f(v256) -> f32 export target_features \"avx2\" {\n\
         block0(v: v256):\n\
           r = vreduce_fadd_fast.f32x8 v\n\
           return r\n}\n",
    );
    if let Some(asm) = disasm_x86_64("vred_fast", &fast_red.code) {
        assert!(
            !asm.contains("vaddss"),
            "vreduce_fadd_fast must use vector tree adds:\n{asm}"
        );
        assert!(
            asm.contains("vaddps"),
            "expected vaddps in tree reduction:\n{asm}"
        );
    }

    // 4-accumulator AVX2+FMA loop lowered directly: 4 distinct ymm accumulators with vfmadd231ps/pd.
    for (tag, ty, shape, w, fma_mnem, scalar_add_mnem) in [
        ("loop_f32", "f32", "f32x8", false, "vfmadd231ps", "vaddss"),
        ("loop_f64", "f64", "f64x4", true, "vfmadd231pd", "vaddsd"),
    ] {
        let ir = format!(
            r#"
func @dot4(i64, i64, i64) -> {ty} export target_features "avx2,fma" {{
block0(pa: i64, pb: i64, end: i64):
  z0 = vconst 0, 0
  zv = vconcat z0, z0
  jump block1(pa, pb, zv, zv, zv, zv)
block1(a: i64, b: i64, acc0: v256, acc1: v256, acc2: v256, acc3: v256):
  x0 = load.v256 notrap a
  x1 = load.v256 notrap a+32
  x2 = load.v256 notrap a+64
  x3 = load.v256 notrap a+96
  y0 = load.v256 notrap b
  y1 = load.v256 notrap b+32
  y2 = load.v256 notrap b+64
  y3 = load.v256 notrap b+96
  p0 = vfmul_fast.{shape} x0, y0
  p1 = vfmul_fast.{shape} x1, y1
  p2 = vfmul_fast.{shape} x2, y2
  p3 = vfmul_fast.{shape} x3, y3
  n0 = vfadd_fast.{shape} acc0, p0
  n1 = vfadd_fast.{shape} acc1, p1
  n2 = vfadd_fast.{shape} acc2, p2
  n3 = vfadd_fast.{shape} acc3, p3
  step = iconst.i64 128
  an = iadd a, step
  bn = iadd b, step
  more = icmp ult an, end
  brif more, block1(an, bn, n0, n1, n2, n3), block2(n0, n1, n2, n3)
block2(r0: v256, r1: v256, r2: v256, r3: v256):
  s01 = vfadd_fast.{shape} r0, r1
  s23 = vfadd_fast.{shape} r2, r3
  s = vfadd_fast.{shape} s01, s23
  out = vreduce_fadd_fast.{shape} s
  return out
}}
"#
        );
        let cf = compile_ir(&ir);
        assert_eq!(
            count_vex_fma(&cf.code, 0xB8, w, true),
            4,
            "{tag}: expected 4 YMM FMAs"
        );
        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            let lines: Vec<&str> = asm.lines().collect();
            let fma_indices: Vec<usize> = lines
                .iter()
                .enumerate()
                .filter_map(|(idx, l)| l.contains(fma_mnem).then_some(idx))
                .collect();
            assert_eq!(
                fma_indices.len(),
                4,
                "{tag}: expected 4 `{fma_mnem}`:\n{asm}"
            );
            let mut dest_ymms = std::collections::BTreeSet::new();
            for &idx in &fma_indices {
                if let Some(after) = lines[idx].split(fma_mnem).nth(1)
                    && let Some(dst) = after.trim().split(',').next()
                {
                    dest_ymms.insert(dst.trim().to_string());
                }
            }
            assert_eq!(
                dest_ymms.len(),
                4,
                "{tag}: expected 4 distinct ymm accumulators:\n{asm}"
            );
            for &l in &lines[fma_indices[0]..=fma_indices[3]] {
                assert!(
                    !l.contains(scalar_add_mnem)
                        && !l.contains("vextractf128")
                        && !l.contains("vextracti128"),
                    "{tag}: unexpected scalar/extract inside hot loop `{l}`:\n{asm}"
                );
            }
        }
    }
}
