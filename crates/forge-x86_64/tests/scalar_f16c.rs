//! Tests for hardware F16C lowering of scalar `f16` conversions on x86-64:
//!
//! - With `+f16c` (or `+avx512f`, which implies it), scalar `f16 -> f32` and
//!   `f32 -> f16` conversions (including promoted scalar `f16` arithmetic) emit
//!   128-bit VEX `vcvtph2ps` and `vcvtps2ph ..., 0`, do not emit the software
//!   branching helper, do not clobber `rax`/`rcx`/`rdx`, and do not trigger
//!   `vzeroupper`.
//! - Without `+f16c` (including `+avx2,+fma`), the software `F16Cvt` routine
//!   remains unchanged.
//! - `f64 -> f16` (`DToH`) stays software even with `+f16c` to avoid double
//!   rounding.
//! - On x86-64 hosts with hardware F16C, differential execution tests compare
//!   software vs hardware across all 65,536 `f16` bit patterns, boundary and
//!   tie-adjacent `f32` values, dirty upper XMM lanes (signaling NaNs in lanes
//!   1..3), non-default MXCSR rounding modes, `f64 -> f16` double-rounding
//!   traps, scalar arithmetic, and live `rax`/`rcx`/`rdx` preservation.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod common;

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple, UnwindInfo};
use forge_x86_64::X64Isa;

const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];

fn compile_for(triple: &str, ir: &str) -> CompiledFunction {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().expect("no defined function in IR");
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap_or_else(|e| panic!("{triple}: {e:?}\n{ir}"));
    assert!(cf.relocs.is_empty(), "{triple}: unexpected relocs");
    cf
}

fn compile(ir: &str) -> CompiledFunction {
    compile_for("x86_64-unknown-linux-gnu", ir)
}

/// Counts 128-bit VEX `vcvtph2ps xmm, xmm` (`C4 <rxb|02> 79 13 <modrm>`).
fn count_vcvtph2ps_128(code: &[u8]) -> usize {
    code.windows(5)
        .filter(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && w[2] == 0x79 && w[3] == 0x13 && (w[4] & 0xC0) == 0xC0)
        .count()
}

/// Counts 128-bit VEX `vcvtps2ph xmm, xmm, imm8` (`C4 <rxb|03> 79 1D <modrm> <imm>`).
fn count_vcvtps2ph_128(code: &[u8]) -> usize {
    code.windows(6)
        .filter(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x03 && w[2] == 0x79 && w[3] == 0x1D && (w[4] & 0xC0) == 0xC0)
        .count()
}

/// Counts 128-bit VEX `vcvtps2ph xmm, xmm, 0x00`.
fn count_vcvtps2ph_128_rn(code: &[u8]) -> usize {
    code.windows(6)
        .filter(|w| {
            w[0] == 0xC4
                && (w[1] & 0x1F) == 0x03
                && w[2] == 0x79
                && w[3] == 0x1D
                && (w[4] & 0xC0) == 0xC0
                && w[5] == 0x00
        })
        .count()
}

fn count_bytes(code: &[u8], needle: &[u8]) -> usize {
    code.windows(needle.len()).filter(|w| *w == needle).count()
}

/// Disassembles `code` with `clang` + `objdump` when available on the host.
fn disasm_x86_64(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let pid = std::process::id();
    let s = dir.join(format!("x64-scalar-f16c-{tag}-{pid}.s"));
    let o = dir.join(format!("x64-scalar-f16c-{tag}-{pid}.o"));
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
    Some(String::from_utf8_lossy(&od.stdout).to_ascii_lowercase())
}

#[test]
fn scalar_f16c_emits_single_vex_instructions_and_no_software_helper() {
    let promote_ir = |feat: &str| {
        format!("func @h2s(f16) -> f32 export{feat} {{\nblock0(x: f16):\n  r = fpromote.f32 x\n  return r\n}}\n")
    };
    let demote_ir = |feat: &str| {
        format!("func @s2h(f32) -> f16 export{feat} {{\nblock0(x: f32):\n  r = fdemote.f16 x\n  return r\n}}\n")
    };
    let add_ir = |feat: &str| {
        format!("func @hadd(f16, f16) -> f16 export{feat} {{\nblock0(a: f16, b: f16):\n  r = fadd a, b\n  return r\n}}\n")
    };
    let mul_ir = |feat: &str| {
        format!("func @hmul(f16, f16) -> f16 export{feat} {{\nblock0(a: f16, b: f16):\n  r = fmul a, b\n  return r\n}}\n")
    };

    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        for feat in [" target_features \"f16c\"", " target_features \"avx512f\"", " target_features \"avx512f,avx512vl\""] {
            // f16 -> f32: exact `vcvtph2ps xmm0, xmm0; ret`
            let h2s = compile_for(triple, &promote_ir(feat));
            assert_eq!(h2s.code, [0xC4, 0xE2, 0x79, 0x13, 0xC0, 0xC3], "{triple}{feat} h2s: {:02x?}", h2s.code);
            assert_eq!(count_bytes(&h2s.code, &VZEROUPPER), 0, "{triple}{feat}: 128-bit F16C must not emit vzeroupper");

            // f32 -> f16: exact `vcvtps2ph xmm0, xmm0, 0; ret`
            let s2h = compile_for(triple, &demote_ir(feat));
            assert_eq!(s2h.code, [0xC4, 0xE3, 0x79, 0x1D, 0xC0, 0x00, 0xC3], "{triple}{feat} s2h: {:02x?}", s2h.code);
            assert_eq!(count_bytes(&s2h.code, &VZEROUPPER), 0, "{triple}{feat}: 128-bit F16C must not emit vzeroupper");

            // Scalar f16 add/mul: 2x vcvtph2ps + vaddss/vmulss + 1x vcvtps2ph (imm 0) + ret.
            for (tag, ir) in [("hadd", add_ir(feat)), ("hmul", mul_ir(feat))] {
                let cf = compile_for(triple, &ir);
                assert_eq!(count_vcvtph2ps_128(&cf.code), 2, "{triple}{feat} {tag}: {:02x?}", cf.code);
                assert_eq!(count_vcvtps2ph_128_rn(&cf.code), 1, "{triple}{feat} {tag}: {:02x?}", cf.code);
                assert_eq!(count_bytes(&cf.code, &VZEROUPPER), 0, "{triple}{feat} {tag}: unexpected vzeroupper");
                // No software helper (`bsr` = `0F BD`, or large branching routine).
                assert_eq!(count_bytes(&cf.code, &[0x0F, 0xBD]), 0, "{triple}{feat} {tag}: emitted software bsr");
                assert!(cf.code.len() <= 32, "{triple}{feat} {tag}: expected compact code, got {} bytes", cf.code.len());
                if triple.contains("windows") {
                    assert!(matches!(cf.unwind, UnwindInfo::None), "{triple}{feat} {tag}: frameless leaf needs no Win64 unwind record");
                }
            }
        }
    }

    if let Some(asm) = disasm_x86_64("hadd", &compile(&add_ir(" target_features \"f16c\"")).code) {
        assert_eq!(asm.matches("vcvtph2ps").count(), 2, "{asm}");
        assert_eq!(asm.matches("vcvtps2ph").count(), 1, "{asm}");
        assert!(asm.contains("vaddss"), "{asm}");
    }

    // Without f16c (both baseline and +avx2,+fma): must keep the software helper.
    for feat in ["", " target_features \"avx2,fma\""] {
        let h2s = compile(&promote_ir(feat));
        assert_eq!(count_vcvtph2ps_128(&h2s.code), 0, "feat={feat}: must not emit vcvtph2ps: {:02x?}", h2s.code);
        assert_eq!(count_bytes(&h2s.code, &[0x0F, 0xBD]), 1, "feat={feat}: expected software bsr in HToS");
        assert!(h2s.code.len() >= 80, "feat={feat}: expected software HToS routine, got {} bytes", h2s.code.len());

        let s2h = compile(&demote_ir(feat));
        assert_eq!(count_vcvtps2ph_128(&s2h.code), 0, "feat={feat}: must not emit vcvtps2ph: {:02x?}", s2h.code);
        assert!(s2h.code.len() >= 100, "feat={feat}: expected software SToH routine, got {} bytes", s2h.code.len());

        let hadd = compile(&add_ir(feat));
        assert_eq!(count_vcvtph2ps_128(&hadd.code), 0, "feat={feat}: must not emit vcvtph2ps");
        assert_eq!(count_vcvtps2ph_128(&hadd.code), 0, "feat={feat}: must not emit vcvtps2ph");
        assert!(hadd.code.len() >= 250, "feat={feat}: expected 3x software routines, got {} bytes", hadd.code.len());
    }
}

#[test]
fn scalar_f16c_does_not_clobber_rax_rcx_rdx() {
    // Keep 6 live integer values across f16 promote + add + mul + demote so
    // any RAX/RCX/RDX clobber forces moves/spills or callee-saved pushes.
    // On SysV: params arrive in rdi, rsi, rdx, rcx, r8, r9; a leaf function
    // with no clobbers needs zero callee-saved pushes and no stack frame.
    let make_ir = |feat: &str| {
        format!(
            r#"func @keep_gprs(i64, i64, i64, i64, f16, f16, ptr) -> i64 export{feat} {{
block0(a: i64, b: i64, c: i64, d: i64, x: f16, y: f16, out: ptr):
  t0 = iadd a, b
  t1 = isub c, d
  t2 = imul a, c
  s = fadd x, y
  p = fmul s, x
  store.f16 p, out
  u0 = iadd t0, t1
  u1 = bxor u0, t2
  u2 = iadd u1, d
  u3 = iadd u2, c
  return u3
}}
"#
        )
    };

    let hw = compile(&make_ir(" target_features \"f16c\""));
    let sw = compile(&make_ir(""));

    assert_eq!(count_vcvtph2ps_128(&hw.code), 4, "hw: {:02x?}", hw.code);
    assert_eq!(count_vcvtps2ph_128_rn(&hw.code), 2, "hw: {:02x?}", hw.code);
    // Hardware F16C leaf needs no callee-saved GPR saves (`push rbp` = 0x55,
    // `push rbx` = 0x53, `push r12..r15` = 0x41 0x54..0x57).
    assert!(!matches!(hw.code[0], 0x53 | 0x55), "expected leaf without prologue push, got {:02x?}", hw.code);
    assert!(
        !(hw.code.len() >= 2 && hw.code[0] == 0x41 && matches!(hw.code[1], 0x54..=0x57)),
        "expected leaf without r12..r15 push, got {:02x?}",
        hw.code
    );
    assert!(hw.code.len() < 120, "expected compact leaf without clobber spills, got {} bytes", hw.code.len());
    assert!(sw.code.len() > hw.code.len() * 4, "sw ({} B) should be much larger than hw ({} B)", sw.code.len(), hw.code.len());

    if let Some(asm) = disasm_x86_64("keep-gprs", &hw.code) {
        assert!(!asm.contains("push"), "expected no callee-saved pushes:\n{asm}");
        assert!(!asm.contains("rsp"), "expected no stack spills:\n{asm}");
    }
}

#[test]
fn f64_to_f16_stays_software_even_with_f16c() {
    let ir = r#"func @d2h(f64) -> f16 export target_features "f16c" {
block0(x: f64):
  r = fdemote.f16 x
  return r
}
"#;
    let cf = compile(ir);
    assert_eq!(count_vcvtps2ph_128(&cf.code), 0, "DToH must not emit vcvtps2ph: {:02x?}", cf.code);
    assert_eq!(count_vcvtph2ps_128(&cf.code), 0, "DToH must not emit vcvtph2ps: {:02x?}", cf.code);
    assert!(cf.code.len() >= 100, "DToH must emit exact single-rounded software routine, got {} bytes", cf.code.len());
}

#[test]
fn scalar_f16c_coexists_with_avx512vl_upper_xmm_registers() {
    // Exercise a function with AVX-512VL enabled (`upper::enabled == true`) that
    // mixes v512 vectors and scalar f16 conversions, verifying scalar f16 regs
    // stay in xmm0..xmm14 and never reach VEX encoding with xmm16..xmm31.
    let ir = r#"func @mixed(v512, v512, f16, f16, ptr) -> v512 export target_features "avx512f,avx512vl" {
block0(v0: v512, v1: v512, a: f16, b: f16, out: ptr):
  s = fadd a, b
  p = fmul s, a
  store.f16 p, out
  r = viadd.i64x8 v0, v1
  return r
}
"#;
    let cf = compile(ir);
    assert_eq!(count_vcvtph2ps_128(&cf.code), 4, "mixed: {:02x?}", cf.code);
    assert_eq!(count_vcvtps2ph_128_rn(&cf.code), 2, "mixed: {:02x?}", cf.code);
}

/// Differential execution test on x86-64 hosts with hardware F16C:
/// compiles software (`-f16c`) and hardware (`+f16c`) versions of scalar `f16`
/// conversions, arithmetic, `DToH`, and live-GPR preservation, then runs them
/// natively and compares results bit-for-bit.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn differential_software_vs_hardware_f16c_execution() {
    if !std::is_x86_feature_detected!("f16c") {
        eprintln!("host CPU lacks f16c; skipping hardware execution differential test");
        return;
    }

    let make_funcs = |prefix: &str, feat: &str| {
        vec![
            (
                format!("{prefix}_h2s"),
                format!("func @{prefix}_h2s(f16) -> f32 export{feat} {{\nblock0(x: f16):\n  r = fpromote.f32 x\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_s2h"),
                format!("func @{prefix}_s2h(f32) -> f16 export{feat} {{\nblock0(x: f32):\n  r = fdemote.f16 x\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_d2h"),
                format!("func @{prefix}_d2h(f64) -> f16 export{feat} {{\nblock0(x: f64):\n  r = fdemote.f16 x\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_h2d"),
                format!("func @{prefix}_h2d(f16) -> f64 export{feat} {{\nblock0(x: f16):\n  r = fpromote.f64 x\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_add"),
                format!("func @{prefix}_add(f16, f16) -> f16 export{feat} {{\nblock0(a: f16, b: f16):\n  r = fadd a, b\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_sub"),
                format!("func @{prefix}_sub(f16, f16) -> f16 export{feat} {{\nblock0(a: f16, b: f16):\n  r = fsub a, b\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_mul"),
                format!("func @{prefix}_mul(f16, f16) -> f16 export{feat} {{\nblock0(a: f16, b: f16):\n  r = fmul a, b\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_div"),
                format!("func @{prefix}_div(f16, f16) -> f16 export{feat} {{\nblock0(a: f16, b: f16):\n  r = fdiv a, b\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_sqrt"),
                format!("func @{prefix}_sqrt(f16) -> f16 export{feat} {{\nblock0(x: f16):\n  r = sqrt.f16 x\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_min"),
                format!("func @{prefix}_min(f16, f16) -> f16 export{feat} {{\nblock0(a: f16, b: f16):\n  r = fmin a, b\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_max"),
                format!("func @{prefix}_max(f16, f16) -> f16 export{feat} {{\nblock0(a: f16, b: f16):\n  r = fmax a, b\n  return r\n}}\n"),
            ),
            (
                format!("{prefix}_keep_gprs"),
                format!(
                    r#"func @{prefix}_keep_gprs(i64, i64, i64, i64, f16, f16, ptr) -> i64 export{feat} {{
block0(a: i64, b: i64, c: i64, d: i64, x: f16, y: f16, out: ptr):
  t0 = iadd a, b
  t1 = isub c, d
  t2 = imul a, c
  s = fadd x, y
  p = fmul s, x
  store.f16 p, out
  u0 = iadd t0, t1
  u1 = bxor u0, t2
  u2 = iadd u1, d
  u3 = iadd u2, c
  return u3
}}
"#
                ),
            ),
        ]
    };

    let mut asm = String::from(".text\n");
    for (prefix, feat) in [("sw", ""), ("hw", " target_features \"f16c\"")] {
        for (sym, ir) in make_funcs(prefix, feat) {
            let cf = compile(&ir);
            let bytes: Vec<_> = common::image(&cf).iter().map(|b| b.to_string()).collect();
            writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
        }
    }

    // Trampolines that pack signaling NaNs / garbage into the upper lanes of
    // xmm0 before jumping to the compiled functions, verifying that 128-bit
    // F16C instructions neither fault nor let upper lanes corrupt lane 0.
    asm.push_str(
        r#"
.globl call_h2s_dirty
.p2align 4
call_h2s_dirty:
  # rdi = u16 input bits, rsi = target function pointer
  # xmm0 = [rdi, 0x7c01 (sNaN), 0xffff (qNaN), 0x7c00 (+inf), ...]
  movabsq $0x7c00ffff7c010000, %rax
  movzwl %di, %edi
  orq %rdi, %rax
  movq %rax, %xmm0
  punpcklqdq %xmm0, %xmm0
  jmp *%rsi

.globl call_s2h_dirty
.p2align 4
call_s2h_dirty:
  # edi = u32 input bits, rsi = target function pointer
  # xmm0 = [edi, 0x7f800001 (sNaN), 0x7f7fffff (FLT_MAX), 0x00000001 (subnormal)]
  movl $0x7f800001, %eax
  shlq $32, %rax
  movl %edi, %edi
  orq %rdi, %rax
  movq %rax, %xmm0
  movabsq $0x000000017f7fffff, %rcx
  movq %rcx, %xmm1
  punpcklqdq %xmm1, %xmm0
  call *%rsi
  movd %xmm0, %eax
  movzwl %ax, %eax
  ret
"#,
    );

    let c_driver = r#"
#include <fenv.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern float sw_h2s(_Float16);
extern float hw_h2s(_Float16);
extern _Float16 sw_s2h(float);
extern _Float16 hw_s2h(float);
extern _Float16 sw_d2h(double);
extern _Float16 hw_d2h(double);
extern double sw_h2d(_Float16);
extern double hw_h2d(_Float16);
extern _Float16 sw_add(_Float16, _Float16);
extern _Float16 hw_add(_Float16, _Float16);
extern _Float16 sw_sub(_Float16, _Float16);
extern _Float16 hw_sub(_Float16, _Float16);
extern _Float16 sw_mul(_Float16, _Float16);
extern _Float16 hw_mul(_Float16, _Float16);
extern _Float16 sw_div(_Float16, _Float16);
extern _Float16 hw_div(_Float16, _Float16);
extern _Float16 sw_sqrt(_Float16);
extern _Float16 hw_sqrt(_Float16);
extern _Float16 sw_min(_Float16, _Float16);
extern _Float16 hw_min(_Float16, _Float16);
extern _Float16 sw_max(_Float16, _Float16);
extern _Float16 hw_max(_Float16, _Float16);
extern uint64_t sw_keep_gprs(uint64_t, uint64_t, uint64_t, uint64_t, _Float16, _Float16, uint16_t *);
extern uint64_t hw_keep_gprs(uint64_t, uint64_t, uint64_t, uint64_t, _Float16, _Float16, uint16_t *);

extern float call_h2s_dirty(uint16_t bits, void *fn);
extern uint16_t call_s2h_dirty(uint32_t bits, void *fn);

static inline _Float16 bits_f16(uint16_t b) { _Float16 h; memcpy(&h, &b, 2); return h; }
static inline uint16_t f16_bits(_Float16 h) { uint16_t b; memcpy(&b, &h, 2); return b; }
static inline float bits_f32(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static inline uint32_t f32_bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static inline double bits_f64(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }
static inline uint64_t f64_bits(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }

static int fail(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

int main(void) {
    // 1. Exhaustive HToS over all 65,536 f16 bit patterns (including dirty upper XMM lanes).
    for (uint32_t raw = 0; raw < 65536; raw++) {
        uint16_t b = (uint16_t)raw;
        _Float16 h = bits_f16(b);
        uint32_t sw = f32_bits(sw_h2s(h));
        uint32_t hw = f32_bits(hw_h2s(h));
        uint32_t hw_dirty = f32_bits(call_h2s_dirty(b, (void *)hw_h2s));
        int is_snan = ((b & 0x7fffu) > 0x7c00u) && ((b & 0x0200u) == 0);
        uint32_t want_hw = is_snan ? (sw | 0x00400000u) : sw;
        if (hw != want_hw || hw_dirty != want_hw) {
            fprintf(stderr, "FAIL h2s %04x: sw=%08x hw=%08x dirty=%08x want=%08x\n", b, sw, hw, hw_dirty, want_hw);
            return 1;
        }
        // Also verify fpromote.f64 agrees (with quieted sNaN on hw).
        uint64_t swd = f64_bits(sw_h2d(h));
        uint64_t hwd = f64_bits(hw_h2d(h));
        uint64_t want_hwd = is_snan ? (swd | 0x0008000000000000ull) : swd;
        if (hwd != want_hwd) {
            fprintf(stderr, "FAIL h2d %04x: sw=%016llx hw=%016llx want=%016llx\n",
                    b, (unsigned long long)swd, (unsigned long long)hwd, (unsigned long long)want_hwd);
            return 1;
        }
    }

    // 2. Boundary f32 -> f16 cases (normals, subnormals, +-0, +-inf, qNaN, sNaN,
    //    ties-to-even, subnormal-to-normal, underflow, overflow).
    uint32_t s2h_inputs[] = {
        0x00000000u, 0x80000000u,
        0x00000001u, 0x80000001u,
        0x32ffffffu, 0x33000000u, 0x33000001u, 0x33800000u,
        0xb2ffffffu, 0xb3000000u, 0xb3000001u, 0xb3800000u,
        0x33ffffffu, 0x34000000u, 0x34000001u, // subnormal ties
        0x387fdfffu, 0x387fe000u, 0x387fe001u, 0x38800000u, // subnormal -> normal boundary
        0xb87fdfffu, 0xb87fe000u, 0xb87fe001u, 0xb8800000u,
        0x3f800fffu, 0x3f801000u, 0x3f801001u, // 1.0 + half-ULP (tie to even -> 0x3c00)
        0x3f802fffu, 0x3f803000u, 0x3f803001u, // 1.0 + 1.5 ULP (tie to even -> 0x3c02)
        0xbf800fffu, 0xbf801000u, 0xbf801001u,
        0xbf802fffu, 0xbf803000u, 0xbf803001u,
        0x477fefffu, 0x477ff000u, 0x477ff001u, 0x47800000u, // overflow boundary 65520
        0xc77fefffu, 0xc77ff000u, 0xc77ff001u, 0xc7800000u,
        0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
        0x7f800001u, 0xff800001u, // sNaNs
        0x7f802000u, 0x7fbfffffu, // sNaNs with payload
        0x7fc00000u, 0xffc00000u, 0x7fffffffu, 0xffffffffu, // qNaNs
    };
    for (size_t i = 0; i < sizeof(s2h_inputs) / sizeof(s2h_inputs[0]); i++) {
        uint32_t x = s2h_inputs[i];
        uint16_t sw = f16_bits(sw_s2h(bits_f32(x)));
        uint16_t hw = f16_bits(hw_s2h(bits_f32(x)));
        uint16_t dirty = call_s2h_dirty(x, (void *)hw_s2h);
        if (hw != sw || dirty != sw) {
            fprintf(stderr, "FAIL s2h[%zu] %08x: sw=%04x hw=%04x dirty=%04x\n", i, x, sw, hw, dirty);
            return 1;
        }
    }

    // 3. 100,000 pseudo-random and tie-adjacent f32 -> f16 values.
    uint32_t rng = 0x12345678u;
    for (uint32_t i = 0; i < 100000; i++) {
        rng = rng * 1664525u + 1013904223u;
        uint32_t x;
        if ((i & 1u) == 0) {
            // Tie-adjacent around an f16 value.
            uint32_t base = f32_bits(hw_h2s(bits_f16((uint16_t)rng)));
            x = base + 0x1000u - 1u + (rng >> 30);
        } else {
            x = rng;
        }
        uint16_t sw = f16_bits(sw_s2h(bits_f32(x)));
        uint16_t hw = f16_bits(hw_s2h(bits_f32(x)));
        if (hw != sw) {
            fprintf(stderr, "FAIL s2h rand %08x: sw=%04x hw=%04x\n", x, sw, hw);
            return 1;
        }
    }

    // 4. Non-default MXCSR rounding modes: imm8=0x00 must guarantee RN-even regardless of MXCSR.
    int modes[] = { FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO, FE_TONEAREST };
    for (size_t m = 0; m < sizeof(modes) / sizeof(modes[0]); m++) {
        fesetround(modes[m]);
        for (size_t i = 0; i < sizeof(s2h_inputs) / sizeof(s2h_inputs[0]); i++) {
            uint32_t x = s2h_inputs[i];
            uint16_t sw = f16_bits(sw_s2h(bits_f32(x)));
            uint16_t hw = f16_bits(hw_s2h(bits_f32(x)));
            if (hw != sw) {
                fesetround(FE_TONEAREST);
                fprintf(stderr, "FAIL s2h mode=%d %08x: sw=%04x hw=%04x\n", modes[m], x, sw, hw);
                return 1;
            }
        }
    }
    fesetround(FE_TONEAREST);

    // 5. f64 -> f16 (DToH) exact single-rounding boundaries under +f16c (must avoid double rounding!).
    struct { uint64_t in; uint16_t want; } d2h_cases[] = {
        {0x0000000000000000ull, 0x0000}, {0x8000000000000000ull, 0x8000},
        {0x3e5fffffffffffffull, 0x0000}, {0x3e60000000000000ull, 0x0000}, {0x3e60000000000001ull, 0x0001},
        {0x3f0ffbffffffffffull, 0x03ff}, {0x3f0ffc0000000000ull, 0x0400},
        // Double-rounding traps:
        {0x3ff001ffffffffffull, 0x3c00}, {0x3ff0020000000000ull, 0x3c00}, {0x3ff0020000000001ull, 0x3c01},
        {0x3ff005ffffffffffull, 0x3c01}, // via f32 would round to 1.0+3*2^-11 then 0x3c02!
        {0x3ff0060000000000ull, 0x3c02}, {0x3ff0060000000001ull, 0x3c02},
        {0x40effdffffffffffull, 0x7bff}, // via f32 would round to 65520.0 then +inf (0x7c00)!
        {0x40effe0000000000ull, 0x7c00},
        {0xc0effdffffffffffull, 0xfbff}, {0xc0effe0000000000ull, 0xfc00},
        {0x7ff0000000000000ull, 0x7c00}, {0xfff0000000000000ull, 0xfc00},
        {0x7ff0000000000001ull, 0x7e00}, {0x7ff8040000000000ull, 0x7e01},
    };
    for (size_t i = 0; i < sizeof(d2h_cases) / sizeof(d2h_cases[0]); i++) {
        uint16_t sw = f16_bits(sw_d2h(bits_f64(d2h_cases[i].in)));
        uint16_t hw = f16_bits(hw_d2h(bits_f64(d2h_cases[i].in)));
        if (sw != d2h_cases[i].want || hw != d2h_cases[i].want) {
            fprintf(stderr, "FAIL d2h[%zu] %016llx: sw=%04x hw=%04x want=%04x\n",
                    i, (unsigned long long)d2h_cases[i].in, sw, hw, d2h_cases[i].want);
            return 1;
        }
    }

    // 6. Scalar f16 arithmetic differential test.
    uint16_t vals[] = {
        0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3555, 0x3c00,
        0xbc00, 0x4000, 0x4400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7c01
    };
    size_t nv = sizeof(vals) / sizeof(vals[0]);
    for (size_t i = 0; i < nv; i++) {
        _Float16 a = bits_f16(vals[i]);
        uint16_t sw_sq = f16_bits(sw_sqrt(a));
        uint16_t hw_sq = f16_bits(hw_sqrt(a));
        if (sw_sq != hw_sq) {
            fprintf(stderr, "FAIL sqrt %04x: sw=%04x hw=%04x\n", vals[i], sw_sq, hw_sq);
            return 1;
        }
        for (size_t j = 0; j < nv; j++) {
            _Float16 b = bits_f16(vals[j]);
            if (f16_bits(sw_add(a, b)) != f16_bits(hw_add(a, b))) return fail("add mismatch");
            if (f16_bits(sw_sub(a, b)) != f16_bits(hw_sub(a, b))) return fail("sub mismatch");
            if (f16_bits(sw_mul(a, b)) != f16_bits(hw_mul(a, b))) return fail("mul mismatch");
            if (f16_bits(sw_div(a, b)) != f16_bits(hw_div(a, b))) return fail("div mismatch");
            if (f16_bits(sw_min(a, b)) != f16_bits(hw_min(a, b))) return fail("min mismatch");
            if (f16_bits(sw_max(a, b)) != f16_bits(hw_max(a, b))) return fail("max mismatch");
        }
    }

    // 7. Live GPR preservation across scalar F16C ops.
    uint16_t sw_out = 0, hw_out = 0;
    uint64_t sw_g = sw_keep_gprs(17, 29, 101, 43, bits_f16(0x3c00), bits_f16(0x4000), &sw_out);
    uint64_t hw_g = hw_keep_gprs(17, 29, 101, 43, bits_f16(0x3c00), bits_f16(0x4000), &hw_out);
    if (sw_g != hw_g || sw_out != hw_out || hw_out != 0x4200) {
        fprintf(stderr, "FAIL keep_gprs: sw=(%llu, %04x) hw=(%llu, %04x)\n",
                (unsigned long long)sw_g, sw_out, (unsigned long long)hw_g, hw_out);
        return 1;
    }

    puts("ok");
    return 0;
}
"#;

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let pid = std::process::id();
    let s_path = dir.join(format!("x64-scalar-f16c-diff-{pid}.s"));
    let c_path = dir.join(format!("x64-scalar-f16c-diff-{pid}.c"));
    let exe_path = dir.join(format!("x64-scalar-f16c-diff-{pid}.exe"));
    std::fs::write(&s_path, asm).unwrap();
    std::fs::write(&c_path, c_driver).unwrap();
    let cc = Command::new("cc")
        .args(["-O2", "-w"])
        .arg(&s_path)
        .arg(&c_path)
        .args(["-lm", "-o"])
        .arg(&exe_path)
        .output()
        .expect("cc failed to spawn");
    assert!(
        cc.status.success(),
        "failed to compile differential test:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&exe_path).output().expect("failed to run differential binary");
    for f in [&s_path, &c_path, &exe_path] {
        let _ = std::fs::remove_file(f);
    }
    assert!(
        run.status.success() && run.stdout == b"ok\n",
        "differential test failed ({}):\nstdout: {}\nstderr: {}",
        run.status,
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}
