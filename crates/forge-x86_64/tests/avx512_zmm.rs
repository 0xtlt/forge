//! Tests for the AVX-512 `zmm` data path: `v512` values in `zmm0..zmm14`,
//! 64-byte spills, 512-bit constants, `vconcat` / `vhalf`, lane-wise
//! integer and float operations, the SysV and Win64 `__m512` conventions,
//! `vzeroupper`, and the `avx512f` gate.
//!
//! Every function is also read back by `llvm-objdump` (when there is one,
//! with `clang` to wrap the bytes in an object): no instruction may fail to
//! decode, and every EVEX instruction must be EVEX.512.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, TargetIsa, Triple, UnwindInfo};
use forge_x86_64::X64Isa;

const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];

const SYSV: &str = "x86_64-unknown-linux-gnu";
const DARWIN: &str = "x86_64-apple-darwin";
const WIN64: &str = "x86_64-pc-windows-msvc";

/// The foundation alone: byte and word lanes go through 256-bit halves.
const F: &str = "target_features \"avx512f\"";
/// The usual server set.
const FULL: &str = "target_features \"avx512f,avx512vl,avx512bw,avx512dq\"";

fn compile(triple: &str, ir: &str) -> Result<CompiledFunction, CodegenError> {
    compile_named(triple, ir, None)
}

fn compile_named(triple: &str, ir: &str, name: Option<&str>) -> Result<CompiledFunction, CodegenError> {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().find(|(_, f)| name.is_none_or(|n| f.name == n)).expect("no such function in IR");
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    isa.compile_function(&m.decls, f, &mut ctx)
}

fn ok(triple: &str, ir: &str) -> CompiledFunction {
    compile(triple, ir).unwrap_or_else(|e| panic!("{triple}: {e:?}\n{ir}"))
}

fn count_vzeroupper(code: &[u8]) -> usize {
    code.windows(3).filter(|w| *w == VZEROUPPER).count()
}

// --------------------------------------------------------------- disassembly

/// One decoded instruction.
struct Line {
    addr: u64,
    bytes: Vec<u8>,
    /// Mnemonic and operands, lower case, single spaces.
    text: String,
}

/// `llvm-objdump`: `$LLVM_OBJDUMP`, the one on `PATH`, or the one of the
/// toolchain's `llvm-tools` component.
fn objdump() -> Option<PathBuf> {
    let runs = |p: &Path| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success());
    if let Some(p) = std::env::var_os("LLVM_OBJDUMP").map(PathBuf::from) {
        return runs(&p).then_some(p);
    }
    let on_path = PathBuf::from("llvm-objdump");
    if runs(&on_path) {
        return Some(on_path);
    }
    let out = Command::new("rustc").arg("--print").arg("sysroot").current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
    let sysroot = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    std::fs::read_dir(sysroot.join("lib/rustlib"))
        .ok()?
        .filter_map(|e| Some(e.ok()?.path().join("bin").join(format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX))))
        .find(|p| runs(p))
}

/// The instructions of `cf`, up to its literal pool, or `None` without
/// `clang` or `llvm-objdump`.
///
/// The pool follows the code; it starts at the lowest address an
/// instruction reads RIP-relative, so the lines from there on are data.
fn disasm(tag: &str, cf: &CompiledFunction) -> Option<Vec<Line>> {
    let objdump = objdump()?;
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (s, o) = (dir.join(format!("zmm-{tag}.s")), dir.join(format!("zmm-{tag}.o")));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in cf.code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let cc = Command::new("clang").args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"]).arg(&s).arg("-o").arg(&o).output();
    let _ = std::fs::remove_file(&s);
    if !cc.is_ok_and(|c| c.status.success()) {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let out = Command::new(objdump)
        .args(["-d", "--x86-asm-syntax=intel", "--mattr=+avx512f,+avx512vl,+avx512bw,+avx512dq,+avx512ifma,+vpclmulqdq"])
        .arg(&o)
        .output()
        .expect("llvm-objdump ran a moment ago");
    let _ = std::fs::remove_file(&o);
    assert!(out.status.success(), "llvm-objdump failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
    let mut lines = Vec::new();
    let mut pool = u64::MAX;
    for line in text.lines() {
        let Some((addr, rest)) = line.split_once(':') else { continue };
        let Ok(addr) = u64::from_str_radix(addr.trim(), 16) else { continue };
        let (raw, inst) = rest.split_once('\t').unwrap_or((rest, ""));
        let bytes: Vec<u8> = raw.split_whitespace().map_while(|b| u8::from_str_radix(b, 16).ok()).collect();
        let inst = inst.split('#').next().unwrap().split_whitespace().collect::<Vec<_>>().join(" ");
        // `[rip + 0x16]`: the target is the end of the instruction plus that.
        if let Some((_, d)) = inst.split_once("[rip ") {
            let (sign, d) = d.split_at(1);
            let disp = d.trim().strip_prefix("0x").and_then(|d| i64::from_str_radix(d.split(']').next()?, 16).ok());
            if let Some(disp) = disp {
                let end = (addr + bytes.len() as u64) as i64;
                pool = pool.min((if sign == "-" { end - disp } else { end + disp }) as u64);
            }
        }
        lines.push(Line { addr, bytes, text: inst });
    }
    lines.retain(|l| l.addr < pool);
    Some(lines)
}

/// Every instruction decodes, and every EVEX one is EVEX.512 (`L'L` = 2 in
/// its third payload byte). Returns how many EVEX instructions there are.
fn assert_clean(tag: &str, lines: &[Line]) -> usize {
    let listing = || lines.iter().map(|l| format!("{:4x}: {}", l.addr, l.text)).collect::<Vec<_>>().join("\n");
    for l in lines {
        assert!(!l.text.is_empty() && !l.text.contains("<unknown>") && !l.text.contains("(bad)"), "{tag}: undecodable instruction at {:#x}:\n{}", l.addr, listing());
    }
    let evex: Vec<_> = lines.iter().filter(|l| l.bytes.first() == Some(&0x62)).collect();
    for l in &evex {
        assert_eq!((l.bytes[3] >> 5) & 3, 2, "{tag}: EVEX instruction not EVEX.512 at {:#x}: {}\n{}", l.addr, l.text, listing());
    }
    evex.len()
}

fn listing(lines: &[Line]) -> String {
    lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n")
}

fn has(lines: &[Line], mnemonic: &str, operands: &str) -> bool {
    lines.iter().any(|l| l.text.split(' ').next() == Some(mnemonic) && l.text.contains(operands))
}

/// Checks the disassembly of `cf` and that it contains every
/// `(mnemonic, operand text)` of `want`.
fn expect(tag: &str, cf: &CompiledFunction, want: &[(&str, &str)]) -> Option<Vec<Line>> {
    let lines = disasm(tag, cf)?;
    assert_clean(tag, &lines);
    for (m, opd) in want {
        assert!(has(&lines, m, opd), "{tag}: expected `{m} ..{opd}..` in:\n{}", listing(&lines));
    }
    Some(lines)
}

// --------------------------------------------------------------- tests

/// Without `avx512f` every function that touches a `v512` is a clean
/// `Unsupported` naming the feature, never EVEX code; with it, it compiles.
#[test]
fn v512_needs_avx512f_on_every_abi() {
    let templates = [
        "func @p(v512) -> v512 export {feat} {\nblock0(v0: v512):\n  return v0\n}\n",
        "func @w(i32) -> i32 export {feat} {\nblock0(v0: i32):\n  v1 = splat.i32x16 v0\n  v2 = viadd.i32x16 v1, v1\n  v3 = extractlane.i32x16 v2, 15\n  return v3\n}\n",
        "func @m(i64) export {feat} {\nblock0(p: i64):\n  v0 = load.v512 p\n  store v0, p+64\n  return\n}\n",
        "func @c(i64) -> f64 export {feat} {\nblock0(p: i64):\n  a = load.v256 p\n  b = vconcat a, a\n  c = vfadd.f64x8 b, b\n  d = vreduce_fadd.f64x8 c\n  return d\n}\n",
    ];
    for triple in [SYSV, DARWIN, WIN64] {
        for tmpl in templates {
            for feat in ["target_features \"avx2\"", "target_features \"avx2,fma,f16c,bmi2\""] {
                let src = tmpl.replace("{feat}", feat);
                match compile(triple, &src) {
                    Err(CodegenError::Unsupported(why)) => assert!(why.contains("avx512f"), "{triple} {feat}: {why}"),
                    other => panic!("{triple} {feat}: expected Unsupported, got {other:?}\n{src}"),
                }
            }
            for feat in [F, FULL] {
                let src = tmpl.replace("{feat}", feat);
                let cf = ok(triple, &src);
                expect(&format!("gate-{}", triple.split('-').nth(2).unwrap()), &cf, &[]);
            }
        }
    }
}

/// Loads, stores and register moves are `vmovdqu64` / `vmovaps` on `zmm`,
/// and a function that touched a `zmm` clears the upper halves before it
/// returns.
#[test]
fn zmm_loads_stores_and_moves() {
    let ir = format!(
        "func @copy(i64, i64) export {F} {{\nblock0(src: i64, dst: i64):\n  a = load.v512 src\n  b = load.v512 src+64\n  store b, dst\n  store a, dst+64\n  return\n}}\n"
    );
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        assert_eq!(count_vzeroupper(&cf.code), 1, "{triple}: one vzeroupper, before ret");
        expect("copy", &cf, &[("vmovdqu64", "zmmword ptr"), ("vmovdqu64", "+ 0x40]")]);
    }
}

/// 20 `v512` live across a call: more than the 15 allocatable `zmm`, and
/// none survives the call in a register. Spills are 64-byte unaligned
/// `vmovups` on the 16-byte aligned stack, never an aligned access, and the
/// Win64 frame is not realigned.
#[test]
fn twenty_live_v512_spill_64_bytes_across_a_call() {
    let mut ir = format!("decl @barrier() import\nfunc @spill20(i64, i64) export {F} {{\nblock0(src: i64, dst: i64):\n");
    for i in 0..20 {
        writeln!(ir, "  v{i} = load.v512 src+{}", i * 64).unwrap();
    }
    writeln!(ir, "  call @barrier()\n  a0 = viadd.i32x16 v0, v1").unwrap();
    for i in 2..20 {
        writeln!(ir, "  a{} = viadd.i32x16 a{}, v{i}", i - 1, i - 2).unwrap();
    }
    writeln!(ir, "  store a18, dst\n  return\n}}").unwrap();

    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        assert!(count_vzeroupper(&cf.code) >= 2, "{triple}: vzeroupper before the call and the return");
        if triple == WIN64 {
            assert!(matches!(cf.unwind, UnwindInfo::WindowsX64 { ref record, .. } if !record.is_empty()), "Win64 unwind info");
        }
        let Some(lines) = expect("spill20", &cf, &[("vpaddd", "zmm")]) else { continue };
        let spills: Vec<_> = lines
            .iter()
            .filter(|l| l.text.starts_with("vmovups") && l.text.contains("zmmword ptr") && (l.text.contains("[rsp") || l.text.contains("[rbp")))
            .collect();
        assert!(spills.len() >= 10, "{triple}: expected 64-byte spills and reloads:\n{}", listing(&lines));
        let aligned = lines.iter().any(|l| (l.text.starts_with("vmovaps") || l.text.starts_with("vmovdqa")) && l.text.contains("ptr"));
        assert!(!aligned, "{triple}: aligned vector memory access:\n{}", listing(&lines));
        if triple == WIN64 {
            assert!(!lines.iter().any(|l| l.text.starts_with("and") && l.text.contains("rsp")), "Win64 rsp realigned:\n{}", listing(&lines));
        }
    }
}

/// Register pressure alone (no call): 18 values live at once still compile
/// on both ABIs, through `zmm` spills.
#[test]
fn pressure_beyond_fifteen_zmm_without_calls() {
    let mut ir = format!("func @press(i64) export {FULL} {{\nblock0(p: i64):\n");
    for i in 0..18 {
        writeln!(ir, "  v{i} = load.v512 p+{}", i * 64).unwrap();
    }
    for i in 0..18 {
        writeln!(ir, "  w{i} = vfmul.f32x16 v{i}, v{}", (i + 1) % 18).unwrap();
    }
    for i in 0..18 {
        writeln!(ir, "  store w{i}, p+{}", 2048 + i * 64).unwrap();
    }
    writeln!(ir, "  return\n}}").unwrap();
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        let Some(lines) = expect("press", &cf, &[("vmulps", "zmm")]) else { continue };
        assert!(
            lines.iter().any(|l| l.text.starts_with("vmovups") && l.text.contains("zmmword ptr")),
            "{triple}: expected a zmm spill:\n{}",
            listing(&lines)
        );
    }
}

/// `vconcat` is one `vinserti64x4`; the high half one `vextracti64x4`; the
/// low half no instruction; a quarter one `vextracti32x4`.
#[test]
fn vconcat_and_vhalf() {
    let cat = format!("func @cat(v256, v256) -> v512 export {F} {{\nblock0(a: v256, b: v256):\n  c = vconcat a, b\n  return c\n}}\n");
    let cf = ok(SYSV, &cat);
    assert_eq!(count_vzeroupper(&cf.code), 0, "v512 return in zmm0 keeps the upper halves");
    expect("cat", &cf, &[("vinserti64x4", "zmm0, zmm0, ymm1, 0x1")]);

    let hi = format!("func @hi(v512) -> v256 export {F} {{\nblock0(a: v512):\n  h = vhalf.hi a\n  return h\n}}\n");
    let cf = ok(SYSV, &hi);
    expect("hi", &cf, &[("vextracti64x4", "ymm0, zmm0, 0x1")]);

    let lo = format!("func @lo(v512) -> v256 export {F} {{\nblock0(a: v512):\n  h = vhalf.lo a\n  return h\n}}\n");
    let cf = ok(SYSV, &lo);
    if let Some(lines) = disasm("lo", &cf) {
        assert_clean("lo", &lines);
        assert!(!lines.iter().any(|l| l.text.contains("zmm")), "the low half is the register itself:\n{}", listing(&lines));
    }

    let q = format!("func @q(v512) -> v128 export {F} {{\nblock0(a: v512):\n  h = vhalf.hi a\n  q = vhalf.hi h\n  return q\n}}\n");
    let cf = ok(SYSV, &q);
    expect("quarter", &cf, &[("vextracti32x4", "xmm0, zmm0, 0x3")]);
}

/// 512-bit constants: zero and all-ones without memory, a repeated 16-byte
/// pattern as one `vbroadcasti32x4`, anything else a 64-byte literal.
#[test]
fn v512_constants() {
    let splat = |c: i64, shape: &str| {
        format!(
            "func @k(i64) export {F} {{\nblock0(p: i64):\n  c = iconst.i32 {c}\n  v = splat.{shape} c\n  store v, p\n  return\n}}\n"
        )
    };
    let cf = ok(SYSV, &splat(0, "i32x16"));
    expect("zero", &cf, &[("vpxord", "zmm")]);
    let cf = ok(SYSV, &splat(-1, "i32x16"));
    expect("ones", &cf, &[("vpternlogd", "0xff")]);
    let cf = ok(SYSV, &splat(7, "i32x16"));
    expect("bcast", &cf, &[("vbroadcasti32x4", "xmmword ptr [rip")]);

    let full = format!(
        "func @k(i64) export {F} {{\nblock0(p: i64):\n  a = vconst 0x0706050403020100, 0x0f0e0d0c0b0a0908\n  b = vconst 0x1716151413121110, 0x1f1e1d1c1b1a1918\n  c = vconst 0x2726252423222120, 0x2f2e2d2c2b2a2928\n  d = vconst 0x3736353433323130, 0x3f3e3d3c3b3a3938\n  ab = vconcat a, b\n  cd = vconcat c, d\n  v = vconcat ab, cd\n  store v, p\n  return\n}}\n"
    );
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &full);
        let literal: Vec<u8> = (0..64).collect();
        let at = cf.code.windows(64).position(|w| w == literal.as_slice()).expect("the 64-byte literal is in the pool");
        assert_eq!(at % 64, 0, "{triple}: the literal is 64-byte aligned in the function");
        assert!(cf.align >= 64, "{triple}: the function is 64-byte aligned for its literal");
        expect("literal", &cf, &[("vmovdqu64", "zmmword ptr [rip")]);
    }
}

/// The lane-wise operations are single EVEX.512 instructions with the
/// features they need.
#[test]
fn lane_wise_integer_and_float_ops() {
    let ops = [
        ("viadd.i32x16", "vpaddd"),
        ("viadd.i8x64", "vpaddb"),
        ("visub.i64x8", "vpsubq"),
        ("visub.i16x32", "vpsubw"),
        ("vimul.i32x16", "vpmulld"),
        ("vimul.i16x32", "vpmullw"),
        ("vimul.i64x8", "vpmullq"),
        ("vband.i64x8", "vpandq"),
        ("vbor.i32x16", "vporq"),
        ("vbxor.i8x64", "vpxorq"),
        ("vsmin.i32x16", "vpminsd"),
        ("vumax.i64x8", "vpmaxuq"),
        ("vsmax.i8x64", "vpmaxsb"),
        ("vfadd.f32x16", "vaddps"),
        ("vfsub.f64x8", "vsubpd"),
        ("vfmul.f32x16", "vmulps"),
        ("vfdiv.f64x8", "vdivpd"),
    ];
    let mut ir = format!("func @ops(i64) export {FULL} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n");
    for (i, (op, _)) in ops.iter().enumerate() {
        writeln!(ir, "  r{i} = {op} a, b\n  store r{i}, p+{}", 128 + 64 * i).unwrap();
    }
    let n = ops.len();
    writeln!(ir, "  s = vsqrt.f32x16 a\n  store s, p+{}", 128 + 64 * n).unwrap();
    writeln!(ir, "  k = iconst.i32 3\n  ks = splat.i32x16 k\n  t = vsshr.i32x16 a, ks\n  store t, p+{}", 192 + 64 * n).unwrap();
    writeln!(ir, "  u = vishl.i64x8 a, b\n  store u, p+{}", 256 + 64 * n).unwrap();
    writeln!(ir, "  x = vbnot.i64x8 a\n  y = vband.i64x8 x, b\n  store y, p+{}", 320 + 64 * n).unwrap();
    writeln!(ir, "  return\n}}").unwrap();

    let mut want: Vec<(&str, &str)> = ops.iter().map(|&(_, m)| (m, "zmm")).collect();
    want.extend([("vsqrtps", "zmm"), ("vpsrad", "zmm"), ("vpsllvq", "zmm"), ("vpandnq", "zmm")]);
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        expect("ops", &cf, &want);
    }
}

/// With AVX512F alone, byte and word lanes split into two 256-bit halves
/// and the 64-bit multiply is built from `vpmuludq`; the result is joined
/// with `vinserti64x4`. No instruction needs a feature the function lacks.
#[test]
fn foundation_only_falls_back_without_bw_and_dq() {
    let ir = format!(
        "func @f(i64) export {F} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = viadd.i8x64 a, b\n  store c, p+128\n  d = vimul.i64x8 a, b\n  store d, p+192\n  e = vicmp.i16x32 eq a, b\n  store e, p+256\n  return\n}}\n"
    );
    let cf = ok(SYSV, &ir);
    let Some(lines) = expect("f-only", &cf, &[("vpaddb", "ymm"), ("vinserti64x4", "zmm"), ("vpmuludq", "zmm"), ("vpcmpeqw", "ymm")]) else {
        return;
    };
    for bw_dq in ["vpmullq", "vpmovm2", "vpaddb zmm", "vpcmpw", "vpcmpeqw zmm"] {
        assert!(!lines.iter().any(|l| l.text.contains(bw_dq)), "`{bw_dq}` needs AVX512BW/DQ:\n{}", listing(&lines));
    }
}

/// Compares go through `k1` and back to a vector, `vselect` is one
/// `vpternlogq`, `vbitmask` a mask move to a general register.
#[test]
fn compares_selects_and_bitmasks() {
    let body = |feat: &str| {
        format!(
            "func @c(i64) -> i32 export {feat} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  m = vicmp.i32x16 slt a, b\n  store m, p+128\n  f = vfcmp.f64x8 lt a, b\n  store f, p+192\n  s = vselect m, a, b\n  store s, p+256\n  k = vbitmask.i32x16 a\n  return k\n}}\n"
        )
    };
    let cf = ok(SYSV, &body(FULL));
    expect(
        "cmp-full",
        &cf,
        &[("vpcmpltd", "k1, zmm"), ("vpmovm2d", "zmm"), ("vcmpltpd", "k1, zmm"), ("vpternlogq", "0xca"), ("vpmovd2m", "k1, zmm"), ("kmovw", "k1")],
    );
    let cf = ok(SYSV, &body(F));
    expect("cmp-f", &cf, &[("vpcmpltd", "k1, zmm"), ("vpternlogd", "{k1} {z}"), ("vcmpltpd", "k1, zmm"), ("kmovw", "k1")]);
}

/// Lanes and reductions read the 128-bit quarter that holds them.
#[test]
fn lanes_and_reductions() {
    let ir = format!(
        "func @l(i64, i32) -> i32 export {F} {{\nblock0(p: i64, x: i32):\n  a = load.v512 p\n  e = extractlane.i32x16 a, 13\n  b = insertlane.i32x16 a, x, 6\n  store b, p+64\n  s = vreduce_iadd.i32x16 a\n  t = iadd.i32 e, s\n  return t\n}}\n"
    );
    let cf = ok(SYSV, &ir);
    expect("lanes", &cf, &[("vextracti32x4", "0x3"), ("vpextrd", "0x1"), ("vinserti32x4", "0x1")]);
}

/// SysV: the first eight `__m512` in `zmm0..zmm7`, the rest on 64-byte
/// aligned stack slots, the result in `zmm0`. Neither the call nor the
/// return clears the upper halves.
#[test]
fn sysv_m512_in_zmm0_to_7_and_on_the_stack() {
    let ir = format!(
        "decl @many(v512, v512, v512, v512, v512, v512, v512, v512, v512, v512) -> v512 import\nfunc @caller(v512) -> v512 export {F} {{\nblock0(v: v512):\n  r = call @many(v, v, v, v, v, v, v, v, v, v)\n  return r\n}}\n"
    );
    let cf = ok(SYSV, &ir);
    assert_eq!(count_vzeroupper(&cf.code), 0, "v512 in zmm on the call and the return");
    if let Some(lines) = expect("sysv-many", &cf, &[("vmovdqu64", "zmmword ptr [rsp + 0x40]")]) {
        assert!(
            lines.iter().any(|l| l.text.starts_with("and rsp") && (l.text.contains("-0x40") || l.text.contains("0xffffffffffffffc0"))),
            "outgoing v512 stack arguments realign rsp to 64:\n{}",
            listing(&lines)
        );
    }

    // The callee reads its ninth and tenth from the caller's frame.
    let callee = format!(
        "func @callee(v512, v512, v512, v512, v512, v512, v512, v512, v512, v512) -> v512 export {F} {{\nblock0(a0: v512, a1: v512, a2: v512, a3: v512, a4: v512, a5: v512, a6: v512, a7: v512, a8: v512, a9: v512):\n  x = vbxor.i64x8 a0, a8\n  y = vbxor.i64x8 x, a9\n  z = vbxor.i64x8 y, a7\n  return z\n}}\n"
    );
    let cf = ok(SYSV, &callee);
    assert_eq!(count_vzeroupper(&cf.code), 0);
    expect("sysv-callee", &cf, &[("vpxorq", "zmm0"), ("vpternlogq", "0x96")]);
}

/// Win64: an `__m512` argument goes by reference to a 64-byte aligned
/// copy, the result comes back in `zmm0`, and `xmm6..xmm15` are saved.
#[test]
fn win64_m512_by_reference_and_in_zmm0() {
    let ir = format!(
        "decl @consume(v512) -> v512 import\nfunc @w(v512, i64) -> v512 export {F} {{\nblock0(a: v512, p: i64):\n  v0 = load.v512 p\n  v1 = load.v512 p+64\n  v2 = load.v512 p+128\n  v3 = load.v512 p+192\n  v4 = load.v512 p+256\n  v5 = load.v512 p+320\n  v6 = load.v512 p+384\n  v7 = load.v512 p+448\n  r = call @consume(a)\n  s0 = viadd.i32x16 v0, v1\n  s1 = viadd.i32x16 v2, v3\n  s2 = viadd.i32x16 v4, v5\n  s3 = viadd.i32x16 v6, v7\n  s4 = viadd.i32x16 s0, s1\n  s5 = viadd.i32x16 s2, s3\n  s6 = viadd.i32x16 s4, s5\n  out = viadd.i32x16 s6, r\n  return out\n}}\n"
    );
    let cf = ok(WIN64, &ir);
    // The argument is passed in memory, so the call clears the upper halves;
    // the v512 result in zmm0 does not.
    assert_eq!(count_vzeroupper(&cf.code), 1, "vzeroupper before the by-reference call only");
    let UnwindInfo::WindowsX64 { ref record, .. } = cf.unwind else { panic!("expected WindowsX64 unwind info") };
    let count = record[2] as usize;
    let (mut i, mut saw_xmm) = (0, false);
    while i < count {
        let (op, info) = (record[4 + 2 * i + 1] & 0x0f, record[4 + 2 * i + 1] >> 4);
        match op {
            8 => {
                assert!((6..=15).contains(&info), "unexpected saved xmm{info}");
                saw_xmm = true;
                i += 2;
            }
            9 => {
                saw_xmm = true;
                i += 3;
            }
            1 => i += if info == 0 { 2 } else { 3 },
            _ => i += 1,
        }
    }
    assert!(saw_xmm, "expected UWOP_SAVE_XMM128 for xmm6..15 in {record:02x?}");
    if let Some(lines) = expect("win64-byref", &cf, &[("vmovdqu64", "zmmword ptr [rdx]")]) {
        assert!(
            lines.iter().any(|l| l.text.starts_with("and") && !l.text.contains("rsp") && (l.text.contains("-0x40") || l.text.contains("0xffffffffffffffc0"))),
            "a 64-byte aligned copy for the by-reference argument:\n{}",
            listing(&lines)
        );
        assert!(!lines.iter().any(|l| l.text.starts_with("and") && l.text.contains("rsp")), "Win64 rsp realigned:\n{}", listing(&lines));
    }

    // The callee side: the argument is read through its pointer.
    let callee = format!("func @id(v512) -> v512 export {F} {{\nblock0(a: v512):\n  b = viadd.i64x8 a, a\n  return b\n}}\n");
    let cf = ok(WIN64, &callee);
    assert_eq!(count_vzeroupper(&cf.code), 0);
    expect("win64-callee", &cf, &[("vmovdqu64", "zmmword ptr [rcx]"), ("vpaddq", "zmm0")]);
}

/// A 512-bit vector after `...` has no SysV convention (LLVM passes it in
/// memory, GCC refuses it): a clean ABI error. Win64 passes it by reference.
#[test]
fn variadic_v512_is_an_abi_error_on_sysv() {
    let ir = format!(
        "decl @vf(i64, ... v512) import\nfunc @c(i64) export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  call @vf(p, v)\n  return\n}}\n"
    );
    for triple in [SYSV, DARWIN] {
        match compile(triple, &ir) {
            Err(CodegenError::Abi(why)) => assert!(why.contains("512"), "{triple}: {why}"),
            other => panic!("{triple}: expected an ABI error, got {other:?}"),
        }
    }
    ok(WIN64, &ir);
}

/// `vzeroupper` after `zmm` code: before a return that is not a `v512`,
/// before a call that takes none in a register, and never otherwise.
#[test]
fn vzeroupper_around_zmm_code() {
    let ret_i32 = format!(
        "func @r(i64) -> i32 export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  x = extractlane.i32x16 v, 1\n  return x\n}}\n"
    );
    assert_eq!(count_vzeroupper(&ok(SYSV, &ret_i32).code), 1);

    let ret_v512 = format!("func @r(i64) -> v512 export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  return v\n}}\n");
    assert_eq!(count_vzeroupper(&ok(SYSV, &ret_v512).code), 0);

    let calls = format!(
        "decl @ext() import\nfunc @c(i64) export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  store v, p+64\n  call @ext()\n  store v, p+128\n  return\n}}\n"
    );
    assert_eq!(count_vzeroupper(&ok(SYSV, &calls).code), 2, "before the call and the return");

    // A v512 call result is in zmm0: the function touched zmm even if it
    // never names one.
    let call_ret = format!(
        "decl @get() -> v512 import\nfunc @c(i64) -> i32 export {F} {{\nblock0(p: i64):\n  v = call @get()\n  store v, p\n  return 0\n}}\n"
    );
    let src = call_ret.replace("return 0", "z = iconst.i32 0\n  return z");
    assert!(count_vzeroupper(&ok(SYSV, &src).code) >= 1, "vzeroupper before returning after a v512 call");

    // A function without zmm code is unchanged.
    let scalar = "func @s(i64) -> i64 export target_features \"avx512f\" {\nblock0(p: i64):\n  return p\n}\n";
    assert_eq!(count_vzeroupper(&ok(SYSV, scalar).code), 0);
}

/// `v512` values cross blocks as parameters and round-trip a 64-byte
/// aligned stack slot.
#[test]
fn v512_through_blocks_and_slots() {
    let ir = format!(
        "func @b(i64, i32) export {F} {{\n  ss0 = slot 64 align 64\nblock0(p: i64, n: i32):\n  a = load.v512 p\n  b = load.v512 p+64\n  z = iconst.i32 0\n  c = icmp ne n, z\n  brif c, block1(a), block2(b)\nblock1(x: v512):\n  y = viadd.i64x8 x, a\n  jump block2(y)\nblock2(w: v512):\n  q = stack_addr ss0\n  store w, q\n  r = load.v512 q\n  store r, p+128\n  return\n}}\n"
    );
    for triple in [SYSV, WIN64] {
        let cf = ok(triple, &ir);
        assert!(count_vzeroupper(&cf.code) >= 1, "{triple}: vzeroupper before ret");
        expect("blocks", &cf, &[("vpaddq", "zmm"), ("vmovdqu64", "zmmword ptr")]);
    }
}

/// The AVX-512 pseudo-ops that take or produce an opmask: the mask goes
/// through `k1` only (`kmov` in, the masked instruction, `kmov` out), a
/// constant zero source is the `{z}` form, a register source the merge
/// form, and masked loads and stores are the fault-suppressing `vmovdqu*`.
#[test]
fn evex_mask_pseudo_ops_use_k1_and_their_masked_forms() {
    let ir = format!(
        r#"decl @__forge_x86_vpcompressd_512(v512, v512, i16) -> v512 import
decl @__forge_x86_vpexpandq_512(v512, v512, i8) -> v512 import
decl @__forge_x86_vpblendmb_512(i64, v512, v512) -> v512 import
decl @__forge_x86_vpcmpub_mask_512_6(v512, v512) -> i64 import
decl @__forge_x86_vpcmpd_mask_512_1(v512, v512) -> i16 import
decl @__forge_x86_vpmovsdb_512(v512, v128, i16) -> v128 import
decl @__forge_x86_vpmovqw_512(v512, v128, i8) -> v128 import
decl @__forge_x86_maskload_epi32_512(i64, i16, v512) -> v512 import
decl @__forge_x86_maskload_epi8_512(i64, i64, v512) -> v512 import
decl @__forge_x86_maskstore_epi16_512(i64, i32, v512) import
decl @__forge_x86_vpternlogq_512_150(v512, v512, v512) -> v512 import
decl @__forge_x86_vpermi2d_512(v512, v512, v512) -> v512 import
decl @__forge_x86_vpermvarw_512(v512, v512) -> v512 import
func @masks(i64, i64, i16, i8) -> i64 export {FULL} {{
block0(p: i64, m64: i64, m16: i16, m8: i8):
  a = load.v512 p
  b = load.v512 p+64
  z128 = vconst 0, 0
  z256 = vconcat z128, z128
  zero = vconcat z256, z256
  c0 = call @__forge_x86_vpcompressd_512(a, b, m16)
  c1 = call @__forge_x86_vpcompressd_512(b, zero, m16)
  e0 = call @__forge_x86_vpexpandq_512(c0, c1, m8)
  bl = call @__forge_x86_vpblendmb_512(m64, e0, a)
  k = call @__forge_x86_vpcmpub_mask_512_6(bl, b)
  kd = call @__forge_x86_vpcmpd_mask_512_1(a, bl)
  n0 = call @__forge_x86_vpmovsdb_512(bl, z128, kd)
  x = load.v128 p+128
  n1 = call @__forge_x86_vpmovqw_512(a, x, m8)
  store n0, p+192
  store n1, p+208
  l0 = call @__forge_x86_maskload_epi32_512(p, m16, zero)
  l1 = call @__forge_x86_maskload_epi8_512(p, m64, a)
  t = call @__forge_x86_vpternlogq_512_150(l0, l1, bl)
  pi = call @__forge_x86_vpermi2d_512(t, b, a)
  pw = call @__forge_x86_vpermvarw_512(pi, b)
  m32 = trunc.i32 m64
  call @__forge_x86_maskstore_epi16_512(p, m32, pw)
  r = iadd k, m64
  return r
}}
"#
    );
    let cf = ok(SYSV, &ir);
    let Some(lines) = expect(
        "masks",
        &cf,
        &[
            ("kmovw", "k1, "),
            ("kmovq", "k1, "),
            ("kmovd", "k1, "),
            ("kmovq", ", k1"),
            ("kmovw", ", k1"),
            ("vpcompressd", "{k1}, zmm"),
            ("vpcompressd", "{k1} {z}, zmm"),
            ("vpexpandq", "{k1}, zmm"),
            ("vpblendmb", "{k1}, zmm"),
            ("vpcmpnleub", "k1, zmm"),
            ("vpcmpltd", "k1, zmm"),
            ("vpmovsdb", "{k1} {z}, zmm"),
            ("vpmovqw", "{k1}, zmm"),
            ("vmovdqu32", "{k1} {z}, zmmword ptr"),
            ("vmovdqu8", "{k1}, zmmword ptr"),
            ("vmovdqu16", "zmmword ptr [rdi] {k1}, zmm"),
            ("vpternlogq", ", 0x96"),
            ("vpermi2d", "zmm"),
            ("vpermw", "zmm"),
        ],
    ) else {
        return;
    };
    // `k1` is the only opmask: no other is named, and every masked
    // instruction is preceded by the `kmov` that sets it.
    for l in &lines {
        for k in ["k0", "k2", "k3", "k4", "k5", "k6", "k7"] {
            assert!(!l.text.split([' ', ',', '{', '}']).any(|w| w == k), "masks: {k} in `{}`:\n{}", l.text, listing(&lines));
        }
    }

    // Without AVX512BW the byte and word forms are rejected, never emitted.
    let f_only = ir.replace(FULL, F);
    match compile(SYSV, &f_only) {
        Err(CodegenError::Unsupported(_)) => {}
        other => panic!("expected Unsupported without avx512bw, got {other:?}"),
    }
}

/// The 128- and 256-bit forms need AVX512VL, and are EVEX.128 / EVEX.256.
#[test]
fn evex_vl_pseudo_ops_need_avx512vl() {
    let ir = |feat: &str| {
        format!(
            r#"decl @__forge_x86_vpermi2w_256(v256, v256, v256) -> v256 import
decl @__forge_x86_vprolq_128_13(v128) -> v128 import
decl @__forge_x86_vpcmpq_mask_256_4(v256, v256) -> i8 import
func @vl(i64) -> i8 export {feat} {{
block0(p: i64):
  a = load.v256 p
  b = load.v256 p+32
  c = call @__forge_x86_vpermi2w_256(a, b, a)
  store c, p+64
  x = load.v128 p
  y = call @__forge_x86_vprolq_128_13(x)
  store y, p+96
  k = call @__forge_x86_vpcmpq_mask_256_4(a, b)
  return k
}}
"#
        )
    };
    match compile(SYSV, &ir("target_features \"avx512f,avx512bw,avx512dq\"")) {
        Err(CodegenError::Unsupported(_)) => {}
        other => panic!("expected Unsupported without avx512vl, got {other:?}"),
    }
    let cf = ok(SYSV, &ir(FULL));
    let Some(lines) = disasm("vl", &cf) else { return };
    for (m, opd) in [("vpermi2w", "ymm"), ("vprolq", "xmm"), ("vpcmpneqq", "k1, ymm"), ("kmovb", ", k1")] {
        assert!(has(&lines, m, opd), "vl: expected `{m} ..{opd}..` in:\n{}", listing(&lines));
    }
}

/// The bitmask of a 512-bit compare is the compare's opmask: `vpcmp` or
/// `vcmpp*` into `k1`, then `kmov`, with no mask vector in between.
#[test]
fn bitmask_of_a_compare_is_one_masked_compare() {
    let ir = format!(
        "func @c(i64) -> i64 export {FULL} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  m = vicmp.i8x64 ugt a, b\n  k = vbitmask.i8x64 m\n  f = vfcmp.f32x16 ge a, b\n  kf = vbitmask.i32x16 f\n  kf64 = uext.i64 kf\n  q = vicmp.i64x8 ne a, b\n  kq = vbitmask.i64x8 q\n  kq64 = uext.i64 kq\n  r0 = iadd k, kf64\n  r = iadd r0, kq64\n  return r\n}}\n"
    );
    let cf = ok(SYSV, &ir);
    let Some(lines) = expect(
        "cmpmask",
        &cf,
        &[("vpcmpnleub", "k1, zmm"), ("kmovq", ", k1"), ("vcmpleps", "k1, zmm"), ("vpcmpneqq", "k1, zmm"), ("kmovw", ", k1")],
    ) else {
        return;
    };
    for l in &lines {
        assert!(!l.text.contains("2m ") && !l.text.starts_with("vpmovm2"), "cmpmask: no mask vector: {}\n{}", l.text, listing(&lines));
    }
}

/// A masked load or store whose lane mask is `vpblendm*(k, 0, !0)` (what
/// `simd_select_bitmask(k, !0, 0)` is, the way `stdarch` builds the masks
/// of `_mm512_mask_loadu_*`) reads `k` itself: no blend and no `vpmov*2m`,
/// just `kmov k1, k` and the fault-suppressing masked move.
#[test]
fn masked_moves_read_the_integer_mask_of_a_blended_lane_mask() {
    let ir = format!(
        r#"decl @__forge_x86_vpblendmd_512(i16, v512, v512) -> v512 import
decl @__forge_x86_vpblendmb_512(i64, v512, v512) -> v512 import
decl @__forge_x86_maskload_epi32_512(i64, i32, v512) -> v512 import
decl @__forge_x86_maskstore_epi8_512(i64, i64, v512) import
func @ml(i64, i16, i64) export {FULL} {{
block0(p: i64, k: i16, kb: i64):
  z128 = vconst 0, 0
  z256 = vconcat z128, z128
  zero = vconcat z256, z256
  o128 = vconst -1, -1
  o256 = vconcat o128, o128
  ones = vconcat o256, o256
  md = call @__forge_x86_vpblendmd_512(k, zero, ones)
  kd = vbitmask.i32x16 md
  src = load.v512 p+64
  v = call @__forge_x86_maskload_epi32_512(p, kd, src)
  mb = call @__forge_x86_vpblendmb_512(kb, zero, ones)
  kq = vbitmask.i8x64 mb
  call @__forge_x86_maskstore_epi8_512(p, kq, v)
  return
}}
"#
    );
    let cf = ok(SYSV, &ir);
    let Some(lines) = expect(
        "blendmask",
        &cf,
        &[("kmovw", "k1, "), ("vmovdqu32", "{k1}, zmmword ptr"), ("kmovq", "k1, "), ("vmovdqu8", "zmmword ptr [rdi] {k1}, zmm")],
    ) else {
        return;
    };
    for l in &lines {
        assert!(
            !l.text.starts_with("vpblendm") && !l.text.contains("2m ") && !l.text.starts_with("vpmovm2"),
            "blendmask: the lane mask vector is never built: {}\n{}",
            l.text,
            listing(&lines)
        );
    }
}

/// `a ^ b ^ c` is one `vpternlogq $0x96` at 512 bits, and at 128 and 256
/// bits with AVX512VL (the fold loop of `crc32fast` and `crc-fast`). An
/// inner `xor` with another use stays a `vpxorq`, and without AVX512VL the
/// narrower forms stay `VEX` `vpxor`s.
#[test]
fn three_way_xor_is_one_vpternlogq() {
    let ir = |feat: &str| {
        format!(
            "func @x3(i64) export {feat} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n  t = vbxor.i64x8 a, b\n  r = vbxor.i64x8 c, t\n  store r, p\n  return\n}}\n"
        )
    };
    for feat in [F, FULL] {
        let cf = ok(SYSV, &ir(feat));
        if let Some(lines) = expect("xor3-512", &cf, &[("vpternlogq", "0x96")]) {
            assert!(!has(&lines, "vpxorq", "zmm"), "xor3-512: one instruction:\n{}", listing(&lines));
        }
    }

    // The inner xor is used twice: it is computed once, the outer one too.
    let shared = format!(
        "func @x2(i64) export {F} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n  t = vbxor.i32x16 a, b\n  r = vbxor.i32x16 t, c\n  store r, p\n  store t, p+64\n  return\n}}\n"
    );
    let cf = ok(SYSV, &shared);
    if let Some(lines) = expect("xor3-shared", &cf, &[("vpxorq", "zmm")]) {
        assert!(!has(&lines, "vpternlogq", "zmm"), "xor3-shared:\n{}", listing(&lines));
        assert_eq!(lines.iter().filter(|l| l.text.starts_with("vpxorq")).count(), 2, "xor3-shared:\n{}", listing(&lines));
    }

    // 128 and 256 bits: EVEX with AVX512VL, two VEX xors without.
    let narrow = |feat: &str| {
        format!(
            "func @n(i64) export {feat} {{\nblock0(p: i64):\n  a = load.v256 p\n  b = load.v256 p+32\n  c = load.v256 p+64\n  t = vbxor.i64x4 a, b\n  r = vbxor.i64x4 t, c\n  store r, p\n  x = load.v128 p+96\n  y = load.v128 p+112\n  z = load.v128 p+128\n  u = vbxor.i32x4 x, y\n  w = vbxor.i32x4 z, u\n  store w, p+96\n  return\n}}\n"
        )
    };
    let cf = ok(SYSV, &narrow(FULL));
    if let Some(lines) = disasm("xor3-vl", &cf) {
        for opd in ["ymm", "xmm"] {
            assert!(has(&lines, "vpternlogq", opd), "xor3-vl: `vpternlogq {opd}` in:\n{}", listing(&lines));
        }
        assert!(!lines.iter().any(|l| l.text.starts_with("vpxor")), "xor3-vl:\n{}", listing(&lines));
    }
    for feat in [F, "target_features \"avx2\""] {
        let cf = ok(SYSV, &narrow(feat));
        if let Some(lines) = disasm("xor3-novl", &cf) {
            assert!(!lines.iter().any(|l| l.bytes.first() == Some(&0x62)), "xor3-novl {feat}: no EVEX:\n{}", listing(&lines));
            assert_eq!(lines.iter().filter(|l| l.text.starts_with("vpxor")).count(), 4, "xor3-novl {feat}:\n{}", listing(&lines));
        }
    }
}

/// `vpmadd52{l,h}uq` is one EVEX instruction at every width with
/// AVX512IFMA (and AVX512VL below 512 bits), `vpclmulqdq zmm` one with
/// VPCLMULQDQ and AVX512F; each is a clean error without its features.
#[test]
fn ifma_and_vpclmulqdq_zmm_need_their_features() {
    let wide = |feat: &str| {
        format!(
            r#"decl @__forge_x86_vpmadd52luq_512(v512, v512, v512) -> v512 import
decl @__forge_x86_vpmadd52huq_512(v512, v512, v512) -> v512 import
func @ifma512(i64) export {feat} {{
block0(p: i64):
  a = load.v512 p
  b = load.v512 p+64
  c = load.v512 p+128
  l = call @__forge_x86_vpmadd52luq_512(a, b, c)
  h = call @__forge_x86_vpmadd52huq_512(l, b, c)
  store h, p
  return
}}
"#
        )
    };
    let cf = ok(SYSV, &wide("target_features \"avx512ifma\""));
    expect("ifma512", &cf, &[("vpmadd52luq", "zmm"), ("vpmadd52huq", "zmm")]);
    for feat in ["target_features \"avx512f,avx512vl,avx512bw,avx512dq\"", F] {
        match compile(SYSV, &wide(feat)) {
            Err(CodegenError::Unsupported(why)) => assert!(why.contains("vpmadd52"), "{feat}: {why}"),
            other => panic!("{feat}: expected Unsupported without avx512ifma, got {other:?}"),
        }
    }

    let vl = |feat: &str| {
        format!(
            r#"decl @__forge_x86_vpmadd52luq_256(v256, v256, v256) -> v256 import
decl @__forge_x86_vpmadd52huq_128(v128, v128, v128) -> v128 import
func @ifmavl(i64) export {feat} {{
block0(p: i64):
  a = load.v256 p
  b = load.v256 p+32
  c = load.v256 p+64
  l = call @__forge_x86_vpmadd52luq_256(a, b, c)
  store l, p
  x = load.v128 p+96
  y = load.v128 p+112
  z = load.v128 p+128
  h = call @__forge_x86_vpmadd52huq_128(x, y, z)
  store h, p+96
  return
}}
"#
        )
    };
    let cf = ok(SYSV, &vl("target_features \"avx512ifma,avx512vl\""));
    if let Some(lines) = disasm("ifmavl", &cf) {
        assert!(has(&lines, "vpmadd52luq", "ymm") && has(&lines, "vpmadd52huq", "xmm"), "ifmavl:\n{}", listing(&lines));
        assert!(!lines.iter().any(|l| l.text.contains("zmm") || l.text.contains(" k")), "ifmavl: no zmm, no opmask:\n{}", listing(&lines));
    }
    for feat in ["target_features \"avx512ifma\"", FULL, "target_features \"avx2,avxifma\""] {
        assert!(matches!(compile(SYSV, &vl(feat)), Err(CodegenError::Unsupported(_))), "{feat}: needs avx512ifma and avx512vl");
    }

    let clmul = |feat: &str| {
        format!(
            r#"decl @__forge_x86_vpclmulqdq_512_0(v512, v512) -> v512 import
decl @__forge_x86_vpclmulqdq_512_17(v512, v512) -> v512 import
func @clmul(i64) export {feat} {{
block0(p: i64):
  a = load.v512 p
  b = load.v512 p+64
  lo = call @__forge_x86_vpclmulqdq_512_0(a, b)
  hi = call @__forge_x86_vpclmulqdq_512_17(a, b)
  r = vbxor.i64x8 lo, hi
  store r, p
  return
}}
"#
        )
    };
    let cf = ok(SYSV, &clmul("target_features \"avx512f,vpclmulqdq\""));
    if let Some(lines) = expect("clmul512", &cf, &[("vpxorq", "zmm")]) {
        let ops: Vec<&str> = lines.iter().filter(|l| l.text.starts_with("vpclmulqdq zmm")).map(|l| l.text.as_str()).collect();
        assert_eq!(ops.len(), 2, "clmul512:\n{}", listing(&lines));
        assert!(ops.iter().any(|t| t.ends_with(", 0x0")) && ops.iter().any(|t| t.ends_with(", 0x11")), "{ops:?}");
    }
    match compile(SYSV, &clmul(FULL)) {
        Err(CodegenError::Unsupported(why)) => assert!(why.contains("vpclmulqdq"), "{why}"),
        other => panic!("expected Unsupported without vpclmulqdq, got {other:?}"),
    }
}
