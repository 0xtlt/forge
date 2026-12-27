//! Encoding, disassembly, spill-free codegen, and native execution differential
//! tests against `forge-interp` for x86-64 SIMD unary ops (`FToSSat`, `FToUSat`,
//! `SToF`, `UToF`, `Popcnt`, `Clz`, `Bitrev`, `Round`, 512-bit rounding) and
//! 512-bit / 256-bit `VReduce` tree reductions.

#[cfg(target_arch = "x86_64")]
mod common;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use forge_codegen::{CodegenContext, CompiledFunction, TargetIsa, Triple};
use forge_x86_64::X64Isa;

const SYSV: &str = "x86_64-unknown-linux-gnu";
const WIN64: &str = "x86_64-pc-windows-msvc";
#[cfg(target_arch = "x86_64")]
const HOST: &str = if cfg!(windows) { WIN64 } else { SYSV };
const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];

fn compile(triple: &str, ir: &str) -> CompiledFunction {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().expect("no function");
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap_or_else(|e| panic!("{triple}: {e:?}\n{ir}"));
    assert!(cf.relocs.is_empty(), "{triple}: unexpected relocs");
    cf
}

fn count_vzeroupper(code: &[u8]) -> usize {
    code.windows(3).filter(|w| *w == VZEROUPPER).count()
}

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

fn disasm(tag: &str, cf: &CompiledFunction) -> Option<Vec<String>> {
    let od = objdump()?;
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (s, o) = (dir.join(format!("simd-uv-{tag}.s")), dir.join(format!("simd-uv-{tag}.o")));
    let mut src = String::from(".text\n.globl fn_start\nfn_start:\n");
    for chunk in cf.code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(src, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &src).ok()?;
    let cc = Command::new("clang")
        .args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"])
        .arg(&s)
        .arg("-o")
        .arg(&o)
        .output();
    let _ = std::fs::remove_file(&s);
    if !cc.is_ok_and(|c| c.status.success()) {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let out = Command::new(od)
        .args([
            "-d",
            "--x86-asm-syntax=intel",
            "--mattr=+avx512f,+avx512vl,+avx512bw,+avx512dq,+avx512cd,+avx512vpopcntdq",
        ])
        .arg(&o)
        .output()
        .ok()?;
    let _ = std::fs::remove_file(&o);
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
    let mut lines = Vec::new();
    for line in text.lines() {
        let Some((addr, rest)) = line.split_once(':') else { continue };
        // A Windows drive letter in the file header can also be a hex digit.
        if !rest.starts_with(char::is_whitespace) || u64::from_str_radix(addr.trim(), 16).is_err() {
            continue;
        }
        let (_, inst) = rest.split_once('\t').unwrap_or((rest, ""));
        let inst = inst.split('#').next().unwrap().split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(!inst.is_empty() && !inst.contains("<unknown>") && !inst.contains("(bad)"), "{tag}: undecodable: {inst}\n{text}");
        lines.push(inst);
    }
    Some(lines)
}

fn has_stack_spill(lines: &[String]) -> bool {
    lines.iter().any(|l| l.contains("[rsp") || l.contains("[rbp"))
}

fn has_mnemonic(lines: &[String], mnemonic: &str) -> bool {
    lines.iter().any(|l| l.split(' ').next() == Some(mnemonic))
}

#[test]
fn v512_vreduce_disassembles_cleanly_without_scalar_loop_or_spills() {
    let cases: &[(&str, &str, &str, &str)] = &[
        ("iadd", "i8x64", "i8", "vpsadbw"),
        ("smin", "i8x64", "i8", "vpminsb"),
        ("smax", "i8x64", "i8", "vpmaxsb"),
        ("umin", "i8x64", "i8", "vpminub"),
        ("umax", "i8x64", "i8", "vpmaxub"),
        ("iadd", "i16x32", "i16", "vpaddw"),
        ("smin", "i16x32", "i16", "vpminsw"),
        ("smax", "i16x32", "i16", "vpmaxsw"),
        ("umin", "i16x32", "i16", "vphminposuw"),
        ("umax", "i16x32", "i16", "vpmaxuw"),
        ("iadd", "i32x16", "i32", "vpaddd"),
        ("smin", "i32x16", "i32", "vpminsd"),
        ("smax", "i32x16", "i32", "vpmaxsd"),
        ("umin", "i32x16", "i32", "vpminud"),
        ("umax", "i32x16", "i32", "vpmaxud"),
        ("iadd", "i64x8", "i64", "vpaddq"),
        ("smin", "i64x8", "i64", "vpminsq"),
        ("smax", "i64x8", "i64", "vpmaxsq"),
        ("umin", "i64x8", "i64", "vpminuq"),
        ("umax", "i64x8", "i64", "vpmaxuq"),
        ("fadd_fast", "f32x16", "f32", "vaddps"),
        ("fmin", "f32x16", "f32", "vminps"),
        ("fmax", "f32x16", "f32", "vmaxps"),
        ("fadd_fast", "f64x8", "f64", "vaddpd"),
        ("fmin", "f64x8", "f64", "vminpd"),
        ("fmax", "f64x8", "f64", "vmaxpd"),
    ];
    for &(op, shape, ret, want) in cases {
        for feat in ["avx512f", "avx512f,avx512vl,avx512bw,avx512dq"] {
            let ir = format!(
                "func @red(v512) -> {ret} export target_features \"{feat}\" {{\nblock0(a: v512):\n  r = vreduce_{op}.{shape} a\n  return r\n}}\n"
            );
            for triple in [SYSV, WIN64] {
                let cf = compile(triple, &ir);
                assert!(count_vzeroupper(&cf.code) >= 1, "{triple} {op}.{shape} ({feat})");
                if triple == SYSV
                    && let Some(lines) = disasm(&format!("vred-{op}-{shape}-{}", feat.len()), &cf)
                {
                    assert!(!has_stack_spill(&lines), "{op}.{shape} ({feat}) spilled:\n{}", lines.join("\n"));
                    assert!(has_mnemonic(&lines, "vextracti64x4"), "{op}.{shape} ({feat}):\n{}", lines.join("\n"));
                    assert!(has_mnemonic(&lines, want), "{op}.{shape} ({feat}): missing `{want}`:\n{}", lines.join("\n"));
                    let pextr = lines.iter().filter(|l| l.starts_with("vpextr") || l.starts_with("pextr")).count();
                    assert!(pextr <= 1, "{op}.{shape} ({feat}): scalar extract loop ({pextr}):\n{}", lines.join("\n"));
                }
            }
        }
    }
}

#[test]
fn vunary_disassembles_cleanly_without_spills_on_all_feature_tiers() {
    let cases: &[(&str, &str, &str, &str, &str)] = &[
        ("vftos_sat", "i32x4", "v128", "", "cvttps2dq"),
        ("vftos_sat", "i32x4", "v128", "avx2", "vcvttps2dq"),
        ("vftos_sat", "i32x8", "v256", "avx", "vcvttps2dq"),
        ("vftos_sat", "i32x8", "v256", "avx2", "vcvttps2dq"),
        ("vftos_sat", "i32x16", "v512", "avx512f", "vcvttps2dq"),
        ("vftou_sat", "i32x4", "v128", "", "cvttps2dq"),
        ("vftou_sat", "i32x4", "v128", "avx2", "vcvttps2dq"),
        ("vftou_sat", "i32x4", "v128", "avx512f,avx512vl", "vcvttps2udq"),
        ("vftou_sat", "i32x8", "v256", "avx", "vcvttps2dq"),
        ("vftou_sat", "i32x8", "v256", "avx2", "vcvttps2dq"),
        ("vftou_sat", "i32x8", "v256", "avx512f,avx512vl", "vcvttps2udq"),
        ("vftou_sat", "i32x16", "v512", "avx512f", "vcvttps2udq"),
        ("vftos_sat", "i64x2", "v128", "avx512dq,avx512vl", "vcvttpd2qq"),
        ("vftos_sat", "i64x4", "v256", "avx512dq,avx512vl", "vcvttpd2qq"),
        ("vftos_sat", "i64x8", "v512", "avx512dq", "vcvttpd2qq"),
        ("vftou_sat", "i64x2", "v128", "avx512dq,avx512vl", "vcvttpd2uqq"),
        ("vftou_sat", "i64x4", "v256", "avx512dq,avx512vl", "vcvttpd2uqq"),
        ("vftou_sat", "i64x8", "v512", "avx512dq", "vcvttpd2uqq"),
        ("vstof", "f64x2", "v128", "avx512dq,avx512vl", "vcvtqq2pd"),
        ("vstof", "f64x4", "v256", "avx512dq,avx512vl", "vcvtqq2pd"),
        ("vutof", "f64x2", "v128", "avx512dq,avx512vl", "vcvtuqq2pd"),
        ("vutof", "f64x4", "v256", "avx512dq,avx512vl", "vcvtuqq2pd"),
        ("vutof", "f32x4", "v128", "avx512f,avx512vl", "vcvtudq2ps"),
        ("vutof", "f32x8", "v256", "avx512f,avx512vl", "vcvtudq2ps"),
        ("vpopcnt", "i8x16", "v128", "", "pshufb"),
        ("vpopcnt", "i8x16", "v128", "avx2", "vpshufb"),
        ("vbitrev", "i8x16", "v128", "", "pshufb"),
        ("vclz", "i8x16", "v128", "", "pshufb"),
        ("vclz", "i16x8", "v128", "", "pshufb"),
        ("vclz", "i32x4", "v128", "", "pshufb"),
        ("vclz", "i32x4", "v128", "avx512cd,avx512vl", "vplzcntd"),
        ("vround", "f32x4", "v128", "", "roundps"),
        ("vround", "f64x2", "v128", "", "roundpd"),
        ("vround", "f32x8", "v256", "avx", "vroundps"),
        ("vround", "f64x4", "v256", "avx", "vroundpd"),
        ("vround", "f32x16", "v512", "avx512f", "vrndscaleps"),
        ("vround", "f64x8", "v512", "avx512f", "vrndscalepd"),
        ("vfloor", "f32x16", "v512", "avx512f", "vrndscaleps"),
        ("vceil", "f64x8", "v512", "avx512f", "vrndscalepd"),
    ];
    for (idx, &(op, shape, ty, feat, want)) in cases.iter().enumerate() {
        let attr = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
        let ir = format!("func @u({ty}) -> {ty} export{attr} {{\nblock0(a: {ty}):\n  r = {op}.{shape} a\n  return r\n}}\n");
        for triple in [SYSV, WIN64] {
            let cf = compile(triple, &ir);
            if triple == SYSV {
                // 128-bit EVEX-VL instructions (including `vpternlogq xmm`) must not
                // spuriously emit `vzeroupper`.
                if ty == "v128" {
                    assert_eq!(count_vzeroupper(&cf.code), 0, "{op}.{shape} ({feat}) emitted spurious vzeroupper");
                }
                if let Some(lines) = disasm(&format!("vun-{idx}"), &cf) {
                    assert!(!has_stack_spill(&lines), "{op}.{shape} ({feat}) spilled:\n{}", lines.join("\n"));
                    assert!(has_mnemonic(&lines, want), "{op}.{shape} ({feat}): missing `{want}`:\n{}", lines.join("\n"));
                }
            }
        }
    }
}

#[test]
fn avx512_high_pressure_unary_and_vreduce_encode_cleanly_with_upper_regs() {
    let mut body = String::new();
    for i in 0..18 {
        writeln!(body, "  v{i} = load.v512 p+{}", i * 64).unwrap();
    }
    writeln!(body, "  s0 = vftos_sat.i32x16 v0").unwrap();
    writeln!(body, "  u0 = vftou_sat.i32x16 v1").unwrap();
    writeln!(body, "  s1 = vftos_sat.i64x8 v2").unwrap();
    writeln!(body, "  u1 = vftou_sat.i64x8 v3").unwrap();
    writeln!(body, "  r0 = vround.f32x16 v4").unwrap();
    writeln!(body, "  f0 = vfloor.f64x8 v5").unwrap();
    writeln!(body, "  acc0 = viadd.i32x16 s0, u0").unwrap();
    writeln!(body, "  acc1 = viadd.i64x8 s1, u1").unwrap();
    writeln!(body, "  acc2 = vbxor.i64x8 acc0, acc1").unwrap();
    writeln!(body, "  acc3 = vbxor.i64x8 acc2, r0").unwrap();
    writeln!(body, "  acc4 = vbxor.i64x8 acc3, f0").unwrap();
    for i in 6..18 {
        writeln!(body, "  acc{} = viadd.i64x8 acc{}, v{i}", i - 1, i - 2).unwrap();
    }
    writeln!(body, "  red = vreduce_smin.i64x8 acc16").unwrap();
    writeln!(body, "  store acc16, p+2048").unwrap();
    writeln!(body, "  return red").unwrap();
    let ir = format!(
        "func @stress(i64) -> i64 export target_features \"avx512f,avx512vl,avx512bw,avx512dq,avx512cd\" {{\nblock0(p: i64):\n{body}}}\n"
    );
    for triple in [SYSV, WIN64] {
        let cf = compile(triple, &ir);
        if triple == SYSV
            && let Some(lines) = disasm("v512-stress", &cf)
        {
            assert!(has_mnemonic(&lines, "vcvttps2dq"), "{}", lines.join("\n"));
            assert!(has_mnemonic(&lines, "vcvttps2udq"), "{}", lines.join("\n"));
            assert!(has_mnemonic(&lines, "vcvttpd2qq"), "{}", lines.join("\n"));
            assert!(has_mnemonic(&lines, "vcvttpd2uqq"), "{}", lines.join("\n"));
            assert!(has_mnemonic(&lines, "vrndscaleps"), "{}", lines.join("\n"));
            assert!(has_mnemonic(&lines, "vrndscalepd"), "{}", lines.join("\n"));
            assert!(has_mnemonic(&lines, "vpminsq"), "{}", lines.join("\n"));
        }
    }
}

#[test]
#[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
fn native_differential_ftos_and_ftou_sat_matches_forge_interp() {
    #[cfg(target_arch = "x86_64")]
    native::run_fto_sat();
    #[cfg(not(target_arch = "x86_64"))]
    panic!("x86-64 only");
}

#[test]
#[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
fn native_differential_popcnt_clz_bitrev_matches_forge_interp() {
    #[cfg(target_arch = "x86_64")]
    native::run_bit_ops();
    #[cfg(not(target_arch = "x86_64"))]
    panic!("x86-64 only");
}

#[test]
#[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
fn native_differential_stof_utof_round_and_vreduce_matches_forge_interp() {
    #[cfg(target_arch = "x86_64")]
    native::run_misc_and_reduce();
    #[cfg(not(target_arch = "x86_64"))]
    panic!("x86-64 only");
}

#[cfg(target_arch = "x86_64")]
mod native {
    use super::*;
    use forge_interp::eval;
    use forge_ir::{BinaryOp, UnaryOp, VecShape};

    type VecKernel = unsafe extern "C" fn(*const u8, *mut u8);
    type ReduceKernel = unsafe extern "C" fn(*const u8) -> u64;

    fn has_features(feat: &str) -> bool {
        for f in feat.split(',').filter(|s| !s.is_empty()) {
            let ok = match f {
                "avx" => std::arch::is_x86_feature_detected!("avx"),
                "avx2" => std::arch::is_x86_feature_detected!("avx2"),
                "avx512f" => std::arch::is_x86_feature_detected!("avx512f"),
                "avx512vl" => std::arch::is_x86_feature_detected!("avx512vl"),
                "avx512bw" => std::arch::is_x86_feature_detected!("avx512bw"),
                "avx512dq" => std::arch::is_x86_feature_detected!("avx512dq"),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        true
    }

    fn map_code<F>(cf: &CompiledFunction) -> F {
        let image = common::image(cf);
        let at = pages::new(image.len());
        unsafe {
            at.copy_from_nonoverlapping(image.as_ptr(), image.len());
            pages::protect(at, image.len(), pages::READ_EXECUTE);
            std::mem::transmute_copy(&at)
        }
    }

    fn compile_vunary_kernel(op: &str, shape: VecShape, feat: &str) -> VecKernel {
        let ty = shape.vec_type().name();
        let attr = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
        let ir = format!(
            "func @k(i64, i64) export{attr} {{\nblock0(src: i64, dst: i64):\n  x = load.{ty} src\n  r = {op}.{shape} x\n  store r, dst\n  return\n}}\n"
        );
        let cf = compile(HOST, &ir);
        map_code(&cf)
    }

    fn compile_vreduce_kernel(op: &str, shape: VecShape, feat: &str) -> ReduceKernel {
        let ty = shape.vec_type().name();
        let lt = shape.lane_ty();
        let attr = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
        let convert = match lt {
            forge_ir::Type::I8 | forge_ir::Type::I16 | forge_ir::Type::I32 => "  out = uext.i64 r\n  return out\n",
            forge_ir::Type::I64 => "  return r\n",
            forge_ir::Type::F32 => "  b = bitcast.i32 r\n  out = uext.i64 b\n  return out\n",
            forge_ir::Type::F64 => "  out = bitcast.i64 r\n  return out\n",
            _ => unreachable!(),
        };
        let ir = format!(
            "func @k(i64) -> i64 export{attr} {{\nblock0(src: i64):\n  x = load.{ty} src\n  r = vreduce_{op}.{shape} x\n{convert}}}\n"
        );
        let cf = compile(HOST, &ir);
        map_code(&cf)
    }

    fn eval_unary_bytes(op: UnaryOp, shape: VecShape, input: &[u8]) -> Vec<u8> {
        let mut words = [0u128; 4];
        for (i, chunk) in input.as_chunks::<16>().0.iter().enumerate() {
            words[i] = u128::from_le_bytes(*chunk);
        }
        let out_words = eval::vunary_wide(op, shape, words);
        let mut out = vec![0u8; input.len()];
        for (i, chunk) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            *chunk = out_words[i].to_le_bytes();
        }
        out
    }

    fn eval_reduce_bytes(op: BinaryOp, shape: VecShape, input: &[u8]) -> u64 {
        let mut words = [0u128; 4];
        for (i, chunk) in input.as_chunks::<16>().0.iter().enumerate() {
            words[i] = u128::from_le_bytes(*chunk);
        }
        eval::vreduce_wide(op, shape, words) as u64
    }

    fn run_vunary_check(op_name: &str, op: UnaryOp, shape: VecShape, feat: &str, inputs: &[Vec<u8>]) {
        if !has_features(feat) {
            return;
        }
        let k = compile_vunary_kernel(op_name, shape, feat);
        let len = (shape.bits() / 8) as usize;
        let mut got = vec![0u8; len];
        for (idx, inp) in inputs.iter().enumerate() {
            assert_eq!(inp.len(), len);
            got.fill(0xA5);
            unsafe { k(inp.as_ptr(), got.as_mut_ptr()) };
            let want = eval_unary_bytes(op, shape, inp);
            assert_eq!(
                got, want,
                "{op_name}.{shape} ({feat}) case {idx} mismatch:\n  in:   {inp:02x?}\n  got:  {got:02x?}\n  want: {want:02x?}"
            );
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    fn pack_u32s(vals: &[u32], lanes: usize) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for start in (0..vals.len()).step_by(lanes) {
            let mut buf = Vec::with_capacity(lanes * 4);
            for i in 0..lanes {
                let v = vals[(start + i) % vals.len()];
                buf.extend_from_slice(&v.to_le_bytes());
            }
            out.push(buf);
        }
        out
    }

    fn pack_u64s(vals: &[u64], lanes: usize) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for start in (0..vals.len()).step_by(lanes) {
            let mut buf = Vec::with_capacity(lanes * 8);
            for i in 0..lanes {
                let v = vals[(start + i) % vals.len()];
                buf.extend_from_slice(&v.to_le_bytes());
            }
            out.push(buf);
        }
        out
    }

    #[test]
    fn native_v512_unary_and_reductions_match_interpreter() {
        use BinaryOp::*;
        use UnaryOp::*;
        use VecShape::*;

        eval::set_x86_nans(true);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut inputs = vec![vec![0; 64], vec![0xff; 64]];
        for _ in 0..128 {
            inputs.push((0..8).flat_map(|_| rng.next_u64().to_le_bytes()).collect());
        }
        // Distinct signaling NaNs and signed zeros in opposite halves.
        inputs.push((1..=16).flat_map(|i| (0x7f80_0000u32 + i).to_le_bytes()).collect());
        inputs.push((1..=8).flat_map(|i| (0x7ff0_0000_0000_0000u64 + i).to_le_bytes()).collect());
        let mut zeros = vec![0; 64];
        zeros[63] = 0x80;
        inputs.push(zeros);
        // Rounding boundaries and cancellation that distinguishes an ordered sum.
        inputs.extend(pack_u32s(&[0x3eff_ffff, 0x3f00_0000, 0xbf00_0000, 0x4b80_0000, 0x3f80_0000, 0xcb80_0000], 16));
        inputs.extend(pack_u64s(&[0x3fdf_ffff_ffff_ffff, 0.5f64.to_bits(), (-0.5f64).to_bits(), 1e30f64.to_bits(), 1f64.to_bits(), (-1e30f64).to_bits()], 8));
        for feat in ["avx512f", "avx512f,avx512vl,avx512bw,avx512dq"] {
            if !has_features(feat) {
                continue;
            }
            for shape in [I32x16, I64x8] {
                for op in [FToSSat, FToUSat] {
                    run_vunary_check(&format!("v{}", op.name()), op, shape, feat, &inputs);
                }
            }
            for shape in [F32x16, F64x8] {
                for op in [SToF, UToF, Floor, Ceil, FTrunc, Nearest, Round] {
                    run_vunary_check(&format!("v{}", op.name()), op, shape, feat, &inputs);
                }
            }
            for shape in [I8x64, I16x32, I32x16, I64x8, F32x16, F64x8] {
                let ops = if shape.is_float() { &[Fmin, Fmax, Fadd][..] } else { &[Iadd, Smin, Smax, Umin, Umax][..] };
                for &op in ops {
                    let k = compile_vreduce_kernel(op.name(), shape, feat);
                    for (i, input) in inputs.iter().enumerate() {
                        let got = unsafe { k(input.as_ptr()) };
                        let want = eval_reduce_bytes(op, shape, input);
                        assert_eq!(got, want, "vreduce_{}.{shape} ({feat}) case {i}", op.name());
                    }
                }
            }
            eprintln!("checked 512-bit unary operations and reductions on {} inputs each ({feat})", inputs.len());
        }
    }

    pub fn run_fto_sat() {
        let mut f32_vals: Vec<u32> = vec![
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            1,                       // +min subnormal
            0x8000_0001,             // -min subnormal
            0x007f_ffff,             // +max subnormal
            0x807f_ffff,             // -max subnormal
            0.25f32.to_bits(),
            (-0.25f32).to_bits(),
            0.5f32.to_bits(),
            (-0.5f32).to_bits(),
            0.99999994f32.to_bits(),
            (-0.99999994f32).to_bits(),
            1.0f32.to_bits(),
            (-1.0f32).to_bits(),
            1.5f32.to_bits(),
            (-1.5f32).to_bits(),
            1.9999999f32.to_bits(),
            (-1.9999999f32).to_bits(),
            42.75f32.to_bits(),
            (-42.75f32).to_bits(),
            (-2147483904.0f32).to_bits(), // -2^31 - 256
            (-2147483648.0f32).to_bits(), // -2^31 (exact i32::MIN)
            (-2147483520.0f32).to_bits(), // -2^31 + 128
            2147483392.0f32.to_bits(),    // 2^31 - 256
            2147483520.0f32.to_bits(),    // 2^31 - 128 (max f32 < 2^31)
            2147483648.0f32.to_bits(),    // 2^31 (exact)
            2147483904.0f32.to_bits(),    // 2^31 + 256
            3000000000.0f32.to_bits(),
            4294966784.0f32.to_bits(),    // 2^32 - 512
            4294967040.0f32.to_bits(),    // 2^32 - 256 (max f32 < 2^32)
            4294967296.0f32.to_bits(),    // 2^32 (exact)
            4294967808.0f32.to_bits(),    // 2^32 + 512
            f32::MAX.to_bits(),
            f32::MIN.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            0x7fc0_0000, // +qNaN
            0xffc0_0000, // -qNaN
            0x7fc0_1234, // +qNaN payload
            0xffde_ad00, // -qNaN payload
            0x7f80_0001, // +sNaN
            0xff80_0001, // -sNaN
        ];
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..2048 {
            f32_vals.push(rng.next_u64() as u32);
        }
        let f32x4_inputs = pack_u32s(&f32_vals, 4);
        let f32x8_inputs = pack_u32s(&f32_vals, 8);
        for (op_name, op) in [("vftos_sat", UnaryOp::FToSSat), ("vftou_sat", UnaryOp::FToUSat)] {
            for feat in ["", "avx", "avx2"] {
                run_vunary_check(op_name, op, VecShape::I32x4, feat, &f32x4_inputs);
            }
            for feat in ["avx", "avx2"] {
                run_vunary_check(op_name, op, VecShape::I32x8, feat, &f32x8_inputs);
            }
        }

        let mut f64_vals: Vec<u64> = vec![
            0.0f64.to_bits(),
            (-0.0f64).to_bits(),
            1,
            0x8000_0000_0000_0001,
            0.5f64.to_bits(),
            (-0.5f64).to_bits(),
            0.9999999999999999f64.to_bits(),
            (-0.9999999999999999f64).to_bits(),
            1.0f64.to_bits(),
            (-1.0f64).to_bits(),
            (-9223372036854777856.0f64).to_bits(), // -2^63 - 2048
            (-9223372036854775808.0f64).to_bits(), // -2^63
            (-9223372036854774784.0f64).to_bits(), // -2^63 + 1024
            9223372036854774784.0f64.to_bits(),    // 2^63 - 1024
            9223372036854775808.0f64.to_bits(),    // 2^63
            9223372036854777856.0f64.to_bits(),    // 2^63 + 2048
            18446744073709549568.0f64.to_bits(),   // 2^64 - 2048
            18446744073709551616.0f64.to_bits(),   // 2^64
            18446744073709555712.0f64.to_bits(),   // 2^64 + 4096
            f64::MAX.to_bits(),
            f64::MIN.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            0x7ff8_0000_0000_0000,
            0xfff8_0000_0000_0000,
            0x7ff0_0000_0000_0001,
            0xfff0_0000_0000_0001,
        ];
        for _ in 0..512 {
            f64_vals.push(rng.next_u64());
        }
        let f64x2_inputs = pack_u64s(&f64_vals, 2);
        let f64x4_inputs = pack_u64s(&f64_vals, 4);
        for (op_name, op) in [("vftos_sat", UnaryOp::FToSSat), ("vftou_sat", UnaryOp::FToUSat)] {
            for feat in ["", "avx"] {
                run_vunary_check(op_name, op, VecShape::I64x2, feat, &f64x2_inputs);
            }
            for feat in ["avx", "avx2"] {
                run_vunary_check(op_name, op, VecShape::I64x4, feat, &f64x4_inputs);
            }
        }
    }

    pub fn run_bit_ops() {
        // Exhaustive over all 256 byte values (16 vectors x 16 bytes) for Popcnt, Bitrev, Clz.i8x16.
        let byte_inputs: Vec<Vec<u8>> = (0..16u8)
            .map(|row| (0..16u8).map(|col| row * 16 + col).collect())
            .collect();
        for feat in ["", "avx", "avx2"] {
            run_vunary_check("vpopcnt", UnaryOp::Popcnt, VecShape::I8x16, feat, &byte_inputs);
            run_vunary_check("vbitrev", UnaryOp::Bitrev, VecShape::I8x16, feat, &byte_inputs);
            run_vunary_check("vclz", UnaryOp::Clz, VecShape::I8x16, feat, &byte_inputs);
        }

        // Exhaustive over all 65,536 u16 values for Clz.i16x8.
        let word_inputs: Vec<Vec<u8>> = (0..8192u32)
            .map(|chunk| {
                let mut buf = Vec::with_capacity(16);
                for lane in 0..8u32 {
                    let v = (chunk * 8 + lane) as u16;
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                buf
            })
            .collect();
        for feat in ["", "avx"] {
            run_vunary_check("vclz", UnaryOp::Clz, VecShape::I16x8, feat, &word_inputs);
        }

        // Exhaustive bit-boundary sweep + random u32 values for Clz.i32x4.
        let mut u32_vals = vec![0u32, u32::MAX, 0x0000_00FF, 0x0000_0100, 0x0000_FFFF, 0x0001_0000, 0x7FFF_FFFF, 0x8000_0000];
        for bit in 0..32u32 {
            let p = 1u32 << bit;
            u32_vals.push(p);
            u32_vals.push(p.wrapping_sub(1));
            u32_vals.push(p.wrapping_add(1));
            u32_vals.push(p | (p >> 1));
            u32_vals.push(!p);
        }
        let mut rng = Rng(0x1234_5678_9abc_def0);
        for _ in 0..1024 {
            let v = rng.next_u64() as u32;
            let sh = (rng.next_u64() % 32) as u32;
            u32_vals.push(v >> sh);
        }
        let dword_inputs = pack_u32s(&u32_vals, 4);
        for feat in ["", "avx", "avx2"] {
            run_vunary_check("vclz", UnaryOp::Clz, VecShape::I32x4, feat, &dword_inputs);
        }
    }

    pub fn run_misc_and_reduce() {
        eval::set_x86_nans(true);

        // SToF / UToF on i64x2 -> f64x2 and i64x4 -> f64x4.
        let i64_vals: Vec<u64> = vec![
            0,
            1,
            u64::MAX,
            i64::MIN as u64,
            i64::MAX as u64,
            (1u64 << 53) - 1,
            1u64 << 53,
            (1u64 << 53) + 1,
            (1u64 << 53) + 2,
            (1u64 << 53) + 3,
            (1u64 << 63) + 1,
            (1u64 << 63) + 1024,
            (1u64 << 63) + 1025,
            u64::MAX - 1024,
            u64::MAX - 1023,
            (-((1i64 << 53) + 1)) as u64,
        ];
        let q2 = pack_u64s(&i64_vals, 2);
        let q4 = pack_u64s(&i64_vals, 4);
        for (op_name, op) in [("vstof", UnaryOp::SToF), ("vutof", UnaryOp::UToF)] {
            for feat in ["", "avx"] {
                run_vunary_check(op_name, op, VecShape::F64x2, feat, &q2);
            }
            for feat in ["avx", "avx2"] {
                run_vunary_check(op_name, op, VecShape::F64x4, feat, &q4);
            }
        }

        // Packed Round (half-away-from-zero) across f32x4/f32x8 and f64x2/f64x4.
        let r32_vals: Vec<u32> = vec![
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            0x3eff_ffff, // 0.5 - 1ulp
            0xbeff_ffff, // -(0.5 - 1ulp)
            0.5f32.to_bits(),
            (-0.5f32).to_bits(),
            0.50000006f32.to_bits(),
            (-0.50000006f32).to_bits(),
            1.5f32.to_bits(),
            (-1.5f32).to_bits(),
            2.5f32.to_bits(),
            (-2.5f32).to_bits(),
            8388607.5f32.to_bits(),
            (-8388607.5f32).to_bits(),
            8388608.0f32.to_bits(),
            (-8388608.0f32).to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            0x7fc0_0042,
            0xff80_0007,
        ];
        let r64_vals: Vec<u64> = vec![
            0.0f64.to_bits(),
            (-0.0f64).to_bits(),
            0x3fdf_ffff_ffff_ffff,
            0xbfdf_ffff_ffff_ffff,
            0.5f64.to_bits(),
            (-0.5f64).to_bits(),
            1.5f64.to_bits(),
            (-1.5f64).to_bits(),
            2.5f64.to_bits(),
            (-2.5f64).to_bits(),
            4503599627370495.5f64.to_bits(),
            (-4503599627370495.5f64).to_bits(),
            4503599627370496.0f64.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            0x7ff8_0000_0000_0042,
            0xfff0_0000_0000_0007,
        ];
        let r32x4 = pack_u32s(&r32_vals, 4);
        let r32x8 = pack_u32s(&r32_vals, 8);
        let r64x2 = pack_u64s(&r64_vals, 2);
        let r64x4 = pack_u64s(&r64_vals, 4);
        for feat in ["", "avx"] {
            run_vunary_check("vround", UnaryOp::Round, VecShape::F32x4, feat, &r32x4);
            run_vunary_check("vround", UnaryOp::Round, VecShape::F64x2, feat, &r64x2);
        }
        for feat in ["avx", "avx2"] {
            run_vunary_check("vround", UnaryOp::Round, VecShape::F32x8, feat, &r32x8);
            run_vunary_check("vround", UnaryOp::Round, VecShape::F64x4, feat, &r64x4);
        }

        // VReduce umin.i16x16 (exercises AVX2 PHMINPOSUW in vreduce_tree) and fmin/fmax NaN/zero rules.
        if has_features("avx2") {
            let k_umin = compile_vreduce_kernel("umin", VecShape::I16x16, "avx2");
            for min_lane in 0..16usize {
                for &(base, low) in &[(0xffffu16, 0u16), (0x8000, 0x7fff), (0x9000, 0x8001), (1000, 42)] {
                    let mut buf = [0u8; 32];
                    for i in 0..16 {
                        let v = if i == min_lane { low } else { base.wrapping_sub(i as u16) };
                        buf[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
                    }
                    let got = unsafe { k_umin(buf.as_ptr()) };
                    let want = eval_reduce_bytes(BinaryOp::Umin, VecShape::I16x16, &buf);
                    assert_eq!(got, want, "vreduce_umin.i16x16 min_lane={min_lane} base={base} low={low}");
                }
            }

            // fmin / fmax on f32x8 with all-NaN (distinct payloads/signaling), single non-NaN, and +/-0.0.
            for (op_name, op) in [("fmin", BinaryOp::Fmin), ("fmax", BinaryOp::Fmax)] {
                let k = compile_vreduce_kernel(op_name, VecShape::F32x8, "avx2");
                let cases: [[u32; 8]; 5] = [
                    // All NaN with distinct signaling payloads: leftmost quieted must win.
                    [0x7f80_0001, 0xff80_0002, 0x7fc0_0003, 0xffc0_0004, 0x7f80_0005, 0x7fc0_0006, 0xff80_0007, 0x7fc0_0008],
                    // Single finite lane at the end among NaNs.
                    [0x7fc0_0001, 0xff80_0002, 0x7fc0_0003, 0xffc0_0004, 0x7f80_0005, 0x7fc0_0006, 0xff80_0007, (-0.0f32).to_bits()],
                    // Signed zero ordering (-0.0 < +0.0) across halves.
                    [0.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), (-0.0f32).to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits()],
                    [(-0.0f32).to_bits(), 0.0f32.to_bits(), 0x7fc0_0001, 0.0f32.to_bits(), 0.0f32.to_bits(), 0xff80_0009, 0.0f32.to_bits(), 0.0f32.to_bits()],
                    [1.5f32.to_bits(), (-3.25f32).to_bits(), 0x7fc0_0001, 100.0f32.to_bits(), (-100.0f32).to_bits(), 0.0f32.to_bits(), (-0.0f32).to_bits(), 42.0f32.to_bits()],
                ];
                for (ci, lanes) in cases.iter().enumerate() {
                    let mut buf = [0u8; 32];
                    for (i, &w) in lanes.iter().enumerate() {
                        buf[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    let got = unsafe { k(buf.as_ptr()) };
                    let want = eval_reduce_bytes(op, VecShape::F32x8, &buf);
                    assert_eq!(got, want, "vreduce_{op_name}.f32x8 case {ci}: got {got:#x}, want {want:#x}");
                }
            }
        }
    }

    #[cfg(unix)]
    mod pages {
        use std::ffi::c_void;

        pub const READ_EXECUTE: i32 = 5;

        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        }

        pub fn new(len: usize) -> *mut u8 {
            let map_anon = if cfg!(target_os = "linux") { 0x20 } else { 0x1000 };
            let at = unsafe { mmap(std::ptr::null_mut(), len, 3, 2 | map_anon, -1, 0) };
            assert!(at.addr() != usize::MAX, "mmap: {}", std::io::Error::last_os_error());
            at.cast()
        }

        pub unsafe fn protect(at: *mut u8, len: usize, access: i32) {
            let failed = unsafe { mprotect(at.cast(), len, access) };
            assert_eq!(failed, 0, "mprotect: {}", std::io::Error::last_os_error());
        }
    }

    #[cfg(windows)]
    mod pages {
        use std::ffi::c_void;

        pub const READ_EXECUTE: u32 = 0x20;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut c_void, len: usize, kind: u32, access: u32) -> *mut c_void;
            fn VirtualProtect(addr: *mut c_void, len: usize, access: u32, old: *mut u32) -> i32;
        }

        pub fn new(len: usize) -> *mut u8 {
            let at = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 0x04) };
            assert!(!at.is_null(), "VirtualAlloc: {}", std::io::Error::last_os_error());
            at.cast()
        }

        pub unsafe fn protect(at: *mut u8, len: usize, access: u32) {
            let mut old = 0;
            let done = unsafe { VirtualProtect(at.cast(), len, access, &mut old) };
            assert!(done != 0, "VirtualProtect: {}", std::io::Error::last_os_error());
        }
    }
}
