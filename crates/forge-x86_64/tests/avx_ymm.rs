//! Tests for x86-64 Phase 2B: YMM register allocation (4-unit slots),
//! 32-byte unaligned spills, SysV & Win64 V256 ABI, `vzeroupper` placement,
//! VEX.128 re-encoding in AVX functions, and `+avx` feature gating.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, TargetIsa, Triple, UnwindInfo};
use forge_x86_64::X64Isa;

const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];

fn compile(triple: &str, ir: &str) -> Result<CompiledFunction, CodegenError> {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().expect("no defined function in IR");
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    isa.compile_function(&m.decls, f, &mut ctx)
}

fn compile_named(triple: &str, ir: &str, name: &str) -> Result<CompiledFunction, CodegenError> {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).expect("function not found");
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    isa.compile_function(&m.decls, f, &mut ctx)
}

/// Disassembles `code` as x86-64 Intel syntax using `clang` + `objdump` when available.
fn disasm_x86_64(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-avx-{tag}.s"));
    let o = dir.join(format!("x64-avx-{tag}.o"));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let cc = Command::new("clang")
        .args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"])
        .arg(&s)
        .arg("-o")
        .arg(&o)
        .output()
        .ok()?;
    let _ = std::fs::remove_file(&s);
    if !cc.status.success() {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let od = Command::new("objdump").args(["-d", "-M", "intel"]).arg(&o).output().ok()?;
    let _ = std::fs::remove_file(&o);
    if !od.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&od.stdout).into_owned())
}

fn count_vzeroupper(code: &[u8]) -> usize {
    code.windows(3).filter(|w| *w == VZEROUPPER).count()
}

#[test]
fn feature_gating_rejects_v256_without_avx_and_accepts_with_avx() {
    let body_templates = [
        "func @p(v256) -> v256 export{feat} {\nblock0(v0: v256):\n  return v0\n}\n",
        "func @c(v128) -> v128 export{feat} {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
        "func @w(i32) -> i32 export{feat} {\nblock0(v0: i32):\n  v1 = splat.i32x8 v0\n  v2 = viadd.i32x8 v1, v1\n  v3 = extractlane.i32x8 v2, 7\n  return v3\n}\n",
        "func @m(i64) export{feat} {\nblock0(p: i64):\n  v0 = load.v256 p\n  store v0, p\n  return\n}\n",
    ];
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        for tmpl in body_templates {
            let no_avx = tmpl.replace("{feat}", "");
            let err = compile(triple, &no_avx).unwrap_err();
            assert!(matches!(err, CodegenError::Unsupported(_)), "{triple}: expected Unsupported, got {err:?}");

            for feat in [" target_features \"avx\"", " target_features \"avx2\""] {
                let with_avx = tmpl.replace("{feat}", feat);
                let cf = compile(triple, &with_avx).unwrap_or_else(|e| panic!("{triple}{feat}: unexpected error {e:?}"));
                assert!(!cf.code.is_empty());
            }
        }
    }
}

#[test]
fn spill_20_live_v256_across_call_sysv_and_win64() {
    // 20 live v256 values loaded before a call and accumulated after the call:
    // exceeds all 15/14 allocatable YMM registers AND forces spills across the call.
    let mut ir = String::from("decl @barrier() import\nfunc @spill20(i64, i64) export target_features \"avx2\" {\nblock0(src: i64, dst: i64):\n");
    for i in 0..20 {
        let off = i * 32;
        writeln!(ir, "  v{i} = load.v256 src+{off}").unwrap();
    }
    writeln!(ir, "  call @barrier()").unwrap();
    writeln!(ir, "  a0 = viadd.i32x8 v0, v1").unwrap();
    for i in 2..20 {
        let prev = i - 2;
        let cur = i - 1;
        writeln!(ir, "  a{cur} = viadd.i32x8 a{prev}, v{i}").unwrap();
    }
    writeln!(ir, "  store a18, dst\n  return\n}}").unwrap();

    for (tag, triple) in [("sysv-spill20", "x86_64-unknown-linux-gnu"), ("win64-spill20", "x86_64-pc-windows-msvc")] {
        let cf = compile(triple, &ir).unwrap_or_else(|e| panic!("{triple}: {e:?}"));
        assert!(!cf.code.is_empty());
        // Must emit vzeroupper before `call @barrier()` and before `return`.
        assert!(count_vzeroupper(&cf.code) >= 2, "{triple}: expected vzeroupper before call and ret");

        if triple.contains("windows") {
            // Win64 frame must have a valid UNWIND_INFO record and must NOT realign RSP.
            assert!(
                matches!(cf.unwind, UnwindInfo::WindowsX64 { ref record, .. } if !record.is_empty()),
                "Win64 spill function must emit WindowsX64 unwind info"
            );
        }

        if let Some(asm) = disasm_x86_64(tag, &cf.code) {
            assert!(!asm.contains("<bad>"), "{triple}: invalid instruction in disassembly:\n{asm}");
            // Must contain unaligned 32-byte stack spills (`vmovups` with `ymmword ptr [rbp` or `[rsp`).
            let has_ymm_stack_spill = asm.lines().any(|l| {
                (l.contains("vmovups") || l.contains("vmovdqu"))
                    && l.contains("ymmword ptr")
                    && (l.contains("[rbp") || l.contains("[rsp"))
            });
            assert!(has_ymm_stack_spill, "{triple}: expected unaligned 32B stack spill in:\n{asm}");
            // NEVER aligned `vmovaps` / `vmovdqa` to/from memory!
            let has_aligned_mem = asm
                .lines()
                .any(|l| (l.contains("vmovaps") || l.contains("vmovdqa")) && l.contains("ptr"));
            assert!(!has_aligned_mem, "{triple}: forbidden aligned vector memory access in:\n{asm}");
            if triple.contains("windows") {
                // Win64 frames cannot be realigned: no `and rsp, ...`.
                assert!(
                    !asm.lines().any(|l| l.contains("and") && l.contains("rsp")),
                    "Win64 frame must not realign rsp:\n{asm}"
                );
            }
        }
    }
}

#[test]
fn win64_xmm6_to_14_partial_save_and_v256_byref_abi() {
    // A Win64 AVX function with >6 live v256 values (uses xmm6..14 between calls,
    // which must be saved/restored 128-bit in prologue/epilogue AND spilled across
    // the call since upper 128 bits are volatile on Win64) and passes a v256 by ref.
    let ir = r#"
decl @consume_v256(v256) -> v256 import
func @win64_abi_test(v256, i64) -> v256 export target_features "avx2" {
block0(a: v256, p: i64):
  v0 = load.v256 p
  v1 = load.v256 p+32
  v2 = load.v256 p+64
  v3 = load.v256 p+96
  v4 = load.v256 p+128
  v5 = load.v256 p+160
  v6 = load.v256 p+192
  v7 = load.v256 p+224
  r = call @consume_v256(a)
  s0 = viadd.i32x8 v0, v1
  s1 = viadd.i32x8 v2, v3
  s2 = viadd.i32x8 v4, v5
  s3 = viadd.i32x8 v6, v7
  s4 = viadd.i32x8 s0, s1
  s5 = viadd.i32x8 s2, s3
  s6 = viadd.i32x8 s4, s5
  out = viadd.i32x8 s6, r
  return out
}
"#;
    let cf = compile("x86_64-pc-windows-msvc", ir).unwrap();
    // Returning v256 skips vzeroupper on ret, while calling @consume_v256 on Win64
    // passes v256 by pointer in rcx (not ymm), so it emits vzeroupper before the call.
    assert_eq!(count_vzeroupper(&cf.code), 1, "expected exactly 1 vzeroupper (before Win64 call, skipped on v256 ret)");

    if let UnwindInfo::WindowsX64 { ref record, .. } = cf.unwind {
        // Check for at least one UWOP_SAVE_XMM128 (op code 8) in the unwind record.
        let count = record[2] as usize;
        let mut i = 0;
        let mut saw_xmm_save = false;
        while i < count {
            let op = record[4 + 2 * i + 1] & 0x0f;
            let info = record[4 + 2 * i + 1] >> 4;
            match op {
                8 => {
                    assert!((6..=15).contains(&info), "unexpected saved xmm{info}");
                    saw_xmm_save = true;
                    i += 2;
                }
                9 => {
                    saw_xmm_save = true;
                    i += 3;
                }
                1 => i += if info == 0 { 2 } else { 3 },
                _ => i += 1,
            }
        }
        assert!(saw_xmm_save, "expected Win64 UWOP_SAVE_XMM128 for xmm6..15 in {record:02x?}");
    } else {
        panic!("expected WindowsX64 unwind info");
    }

    if let Some(asm) = disasm_x86_64("win64-byref", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid instruction:\n{asm}");
        // 48-byte temporary aligned via `and <reg>, -0x20` (32-byte alignment without realigning rsp).
        assert!(
            asm.lines().any(|l| l.contains("and") && (l.contains("-0x20") || l.contains("0xffffffffffffffe0"))),
            "expected `and reg, -32` for Win64 by-ref v256 temp:\n{asm}"
        );
        assert!(
            !asm.lines().any(|l| l.contains("and") && l.contains("rsp")),
            "Win64 frame must not realign rsp:\n{asm}"
        );
        assert!(
            !asm.lines().any(|l| (l.contains("vmovaps") || l.contains("vmovdqa")) && l.contains("ptr")),
            "forbidden aligned stack spill/load:\n{asm}"
        );
    }
}

#[test]
fn sysv_stack_v256_args_align_to_32_bytes() {
    // 10 v256 args on SysV: first 8 in ymm0..ymm7, last 2 on 32-byte aligned stack slots.
    let ir = r#"
decl @many(v256, v256, v256, v256, v256, v256, v256, v256, v256, v256) -> v256 import
func @caller(v256) -> v256 export target_features "avx" {
block0(v: v256):
  r = call @many(v, v, v, v, v, v, v, v, v, v)
  return r
}
"#;
    let cf = compile("x86_64-unknown-linux-gnu", ir).unwrap();
    // SysV call passes v256 in ymm0..ymm7 and function returns v256 in ymm0:
    // both skip vzeroupper!
    assert_eq!(count_vzeroupper(&cf.code), 0, "SysV v256 call and v256 return must skip vzeroupper");
    if let Some(asm) = disasm_x86_64("sysv-many-v256", &cf.code) {
        assert!(!asm.contains("<bad>"), "invalid instruction:\n{asm}");
        assert!(
            asm.lines().any(|l| l.contains("and") && l.contains("rsp") && (l.contains("-0x20") || l.contains("0xffffffffffffffe0"))),
            "SysV outgoing 32-byte stack args must realign rsp to 32:\n{asm}"
        );
    }
}

#[test]
fn vzeroupper_emission_and_skip_rules() {
    let sysv = "x86_64-unknown-linux-gnu";

    // 1. AVX function with L=1 ops returning non-V256 (i32) -> emits vzeroupper before ret.
    let ret_i32 = r#"
func @ret_i32(i64) -> i32 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  x = extractlane.i32x8 v, 5
  return x
}
"#;
    let cf = compile(sysv, ret_i32).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 1, "L=1 AVX function returning i32 must emit vzeroupper");

    // 2. AVX function with L=1 ops returning V256 -> SKIPS vzeroupper before ret.
    let ret_v256 = r#"
func @ret_v256(i64) -> v256 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  return v
}
"#;
    let cf = compile(sysv, ret_v256).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "returning v256 in ymm0 must skip vzeroupper");

    // 3. AVX function with L=1 ops calling a scalar function AND a non-tail indirect function ->
    //    emits vzeroupper before call, before call_indirect, and before ret.
    let calls = r#"
decl @ext() import
func @with_calls(i64, i64) export target_features "avx" {
  sig0 = ()
block0(p: i64, fp: i64):
  v = load.v256 p
  store v, p+32
  call @ext()
  call_indirect sig0, fp()
  store v, p+64
  return
}
"#;
    let cf = compile(sysv, calls).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 3, "expected vzeroupper before call, call_indirect, and ret");

    // 3b. Tail call_indirect without V256 args -> emits vzeroupper before indirect jmp (no ret).
    let tail_ind = r#"
func @tail_ind(i64, i64) export target_features "avx" {
  sig0 = ()
block0(p: i64, fp: i64):
  v = load.v256 p
  store v, p+32
  call_indirect sig0, fp()
  return
}
"#;
    let cf = compile(sysv, tail_ind).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 1, "expected vzeroupper before indirect tail jmp");

    // 4. Tail call without V256 args in ymm -> emits vzeroupper before jmp.
    let tail_scalar = r#"
decl @tail_target(i32) -> i32 import
func @tail_scalar(i64) -> i32 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  x = extractlane.i32x8 v, 6
  r = call @tail_target(x)
  return r
}
"#;
    let cf = compile(sysv, tail_scalar).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 1, "tail call with scalar args after L=1 ops must emit vzeroupper");

    // 5. Tail call passing V256 in ymm (SysV) -> SKIPS vzeroupper!
    let tail_v256 = r#"
decl @tail_ymm(v256) -> i32 import
func @tail_ymm_caller(i64) -> i32 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  r = call @tail_ymm(v)
  return r
}
"#;
    let cf = compile(sysv, tail_v256).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "SysV tail call passing v256 in ymm must skip vzeroupper");

    // 5b. Inline asm inside an L=1 AVX function -> NEVER emits vzeroupper for asm!.
    let inline_asm_v256 = r#"
decl @__forge_x86_asm_90() import
func @with_inline_asm(i64) -> v256 export target_features "avx" {
block0(p: i64):
  v = load.v256 p
  call @__forge_x86_asm_90()
  return v
}
"#;
    let cf = compile(sysv, inline_asm_v256).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "inline asm! must never emit vzeroupper");

    // 6. Non-AVX function -> NEVER emits vzeroupper.
    let non_avx = r#"
decl @ext() import
func @plain_sse(i64) -> v128 export {
block0(p: i64):
  v = load.v128 p
  call @ext()
  return v
}
"#;
    let cf = compile(sysv, non_avx).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "non-AVX function must never emit vzeroupper");

    // 7. AVX function using ONLY 128-bit / scalar ops (L=0 only) -> NO vzeroupper,
    //    AND all SSE instructions are VEX.128 re-encoded!
    let avx_128_only = r#"
func @avx_v128_only(v128, v128, f64, f64) -> v128 export target_features "avx" {
block0(a: v128, b: v128, x: f64, y: f64):
  s = viadd.i32x4 a, b
  f = fadd x, y
  t = insertlane.f64x2 s, f, 0
  return t
}
"#;
    let cf = compile(sysv, avx_128_only).unwrap();
    assert_eq!(count_vzeroupper(&cf.code), 0, "L=0-only AVX function must not emit vzeroupper");
    if let Some(asm) = disasm_x86_64("avx-v128-only", &cf.code) {
        assert!(asm.contains("vpaddd"), "expected VEX.128 vpaddd:\n{asm}");
        assert!(asm.contains("vaddsd"), "expected VEX.128 vaddsd:\n{asm}");
        assert!(asm.contains("vmovsd"), "expected VEX.128 vmovsd:\n{asm}");
    }
}

#[test]
fn vconcat_vconst_uses_32byte_literal_pool() {
    let ir = r#"
func @const256() -> v256 export target_features "avx" {
block0:
  lo = vconst 0x1111222233334444, 0x5555666677778888
  hi = vconst 0x9999aaaabbbbcccc, 0xddddeeeeffff0000
  v = vconcat lo, hi
  return v
}
"#;
    let cf = compile_named("x86_64-unknown-linux-gnu", ir, "const256").unwrap();
    assert_eq!(cf.align, 32, "32-byte literal pool requires 32-byte function alignment");
    let expected: [u8; 32] = [
        0x44, 0x44, 0x33, 0x33, 0x22, 0x22, 0x11, 0x11,
        0x88, 0x88, 0x77, 0x77, 0x66, 0x66, 0x55, 0x55,
        0xcc, 0xcc, 0xbb, 0xbb, 0xaa, 0xaa, 0x99, 0x99,
        0x00, 0x00, 0xff, 0xff, 0xee, 0xee, 0xdd, 0xdd,
    ];
    let pos = cf.code.windows(32).position(|w| w == expected).expect("32-byte literal not found in code");
    assert_eq!(pos % 32, 0, "32-byte literal at {pos} is not 32-byte aligned");
    // Returning v256 in ymm0 skips vzeroupper.
    assert_eq!(count_vzeroupper(&cf.code[..pos]), 0);
}

#[test]
fn v256_core_ops_compile_cleanly_under_avx_and_avx2() {
    let ir_tmpl = r#"
func @v256_ops(v256, v256, v128, i32, f32) -> i32 export target_features "{feat}" {
block0(a: v256, b: v256, lo128: v128, s: i32, sf: f32):
  c = vconcat lo128, lo128
  hi = vhalf.hi a
  lo = vhalf.lo b
  rebuilt = vconcat lo, hi
  sp_i = splat.i32x8 s
  sp_f = splat.f32x8 sf
  sum_i = viadd.i32x8 rebuilt, sp_i
  xor_v = vbxor.i32x8 sum_i, c
  and_v = vband.i32x8 xor_v, b
  fsum = vfadd.f32x8 sp_f, a
  mask = vicmp.i32x8 eq and_v, sum_i
  sel = vselect mask, sum_i, fsum
  bm = vbitmask.i32x8 mask
  red = vreduce_iadd.i32x8 sel
  lane = extractlane.i32x8 sel, 5
  ins = insertlane.i32x8 sel, lane, 6
  lane6 = extractlane.i32x8 ins, 6
  t0 = iadd bm, red
  t1 = iadd t0, lane6
  return t1
}
"#;
    for (tag, triple) in [("sysv", "x86_64-unknown-linux-gnu"), ("win64", "x86_64-pc-windows-msvc")] {
        for feat in ["avx", "avx2"] {
            let ir = ir_tmpl.replace("{feat}", feat);
            let cf = compile(triple, &ir).unwrap_or_else(|e| panic!("{triple} {feat}: {e:?}"));
            assert!(count_vzeroupper(&cf.code) >= 1, "{triple} {feat}: expected vzeroupper before scalar return");
            if let Some(asm) = disasm_x86_64(&format!("ops-{tag}-{feat}"), &cf.code) {
                assert!(!asm.contains("<bad>"), "{triple} {feat}: invalid instruction:\n{asm}");
            }
        }
    }
}
