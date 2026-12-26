//! Encoding, lowering, feature-gating, `vzeroupper`, and disassembly tests for
//! native x86-64 AVX-VNNI (`vpdp{busd,busds,wssd,wssds}`) and GFNI
//! (`gf2p8mulb`, `gf2p8affineqb`, `gf2p8affineinvqb`) instructions.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, Reg, TargetIsa, Triple};
use forge_x86_64::X64Isa;
use forge_x86_64::X86Features;
use forge_x86_64::emit::encode_inst_with;
use forge_x86_64::encode::VecLen;
use forge_x86_64::evex;
use forge_x86_64::inst::{MInst, VnniOp, sse};
use forge_x86_64::regs::{simd, xmm};

const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];
const SYSV: &str = "x86_64-unknown-linux-gnu";

fn x(n: u8) -> Reg {
    Reg::preg(xmm(n))
}

fn z(n: u8) -> Reg {
    Reg::preg(simd(n))
}

fn compile(triple: &str, ir: &str) -> Result<CompiledFunction, CodegenError> {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().expect("no function in IR");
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

fn disasm(tag: &str, code: &[u8]) -> Option<Vec<String>> {
    let objdump = objdump()?;
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (s, o) = (dir.join(format!("vg-{tag}.s")), dir.join(format!("vg-{tag}.o")));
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
        .output();
    let _ = std::fs::remove_file(&s);
    if !cc.is_ok_and(|c| c.status.success()) {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let out = Command::new(objdump)
        .args(["-d", "--x86-asm-syntax=intel", "--mattr=+avxvnni,+gfni,+avx512f,+avx512vl"])
        .arg(&o)
        .output()
        .expect("llvm-objdump ran a moment ago");
    let _ = std::fs::remove_file(&o);
    assert!(out.status.success(), "llvm-objdump failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
    let mut lines = Vec::new();
    for line in text.lines() {
        let Some((addr, rest)) = line.split_once(':') else { continue };
        // Skip `D:\...: file format` headers: a Windows drive letter can be a hex digit.
        if !rest.starts_with([' ', '\t']) || u64::from_str_radix(addr.trim(), 16).is_err() {
            continue;
        }
        let (_, inst) = rest.split_once('\t').unwrap_or((rest, ""));
        let inst = inst.split('#').next().unwrap().split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            !inst.is_empty() && !inst.contains("<unknown>") && !inst.contains("(bad)"),
            "{tag}: undecodable instruction `{inst}` in:\n{text}"
        );
        lines.push(inst);
    }
    Some(lines)
}

/// Assembles Intel-syntax `asm` with `clang` and compares the resulting `.text`
/// bytes against `got`. Returns early if `clang` is unavailable.
fn assert_matches_clang(tag: &str, cases: &[(Vec<u8>, String)]) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (s, o) = (dir.join(format!("vg-asm-{tag}.s")), dir.join(format!("vg-asm-{tag}.o")));
    let mut src = String::from(".intel_syntax noprefix\n.text\n");
    for (i, (_, asm)) in cases.iter().enumerate() {
        writeln!(src, ".globl c_{i}\nc_{i}:\n\t{asm}").unwrap();
    }
    writeln!(src, ".globl c_end\nc_end:").unwrap();
    std::fs::write(&s, &src).unwrap();
    let cc = Command::new("clang")
        .args(["--target=x86_64-unknown-linux-gnu", "-c", "-x", "assembler"])
        .arg(&s)
        .arg("-o")
        .arg(&o)
        .output();
    let _ = std::fs::remove_file(&s);
    let Ok(cc) = cc else {
        let _ = std::fs::remove_file(&o);
        return;
    };
    assert!(cc.status.success(), "{tag}: clang failed: {}", String::from_utf8_lossy(&cc.stderr));
    let raw = std::fs::read(&o).unwrap();
    let _ = std::fs::remove_file(&o);

    use object::{Object, ObjectSection, ObjectSymbol};
    let obj = object::File::parse(&*raw).unwrap();
    let text = obj.section_by_name(".text").unwrap().data().unwrap();
    let mut offs = vec![0usize; cases.len() + 1];
    for sym in obj.symbols() {
        let Ok(name) = sym.name() else { continue };
        if name == "c_end" {
            offs[cases.len()] = sym.address() as usize;
        } else if let Some(rest) = name.strip_prefix("c_")
            && let Ok(i) = rest.parse::<usize>()
            && i < cases.len()
        {
            offs[i] = sym.address() as usize;
        }
    }
    for (i, (got, asm)) in cases.iter().enumerate() {
        let want = &text[offs[i]..offs[i + 1]];
        assert_eq!(got.as_slice(), want, "{tag} case {i} (`{asm}`): Forge {got:02x?} != clang {want:02x?}");
    }
}

#[test]
fn avx_vnni_exact_bytes_and_clang_parity() {
    let feat = X86Features::from_names(["avxvnni"]);
    let ops = [
        (VnniOp::Busd, "vpdpbusd", 0x50u8),
        (VnniOp::Busds, "vpdpbusds", 0x51u8),
        (VnniOp::Wssd, "vpdpwssd", 0x52u8),
        (VnniOp::Wssds, "vpdpwssds", 0x53u8),
    ];
    let mut cases = Vec::new();
    for (op, mnem, opc) in ops {
        for (wide, pfx) in [(false, "xmm"), (true, "ymm")] {
            let l_bit = u8::from(wide) << 2;
            // Low registers: xmm0/ymm0, xmm1/ymm1, xmm2/ymm2
            let lo = encode_inst_with(
                &MInst::VexDot { op, wide, rd: x(0), ra: x(0), rb: x(1), rc: x(2) },
                false,
                feat,
                wide,
            )
            .unwrap();
            assert_eq!(lo, [0xC4, 0xE2, 0x71 | l_bit, opc, 0xC2], "{mnem} {pfx} low");
            cases.push((lo, format!("{{vex}} {mnem} {pfx}0, {pfx}1, {pfx}2")));

            // High registers: xmm8/ymm8, xmm9/ymm9, xmm10/ymm10
            let hi = encode_inst_with(
                &MInst::VexDot { op, wide, rd: x(8), ra: x(8), rb: x(9), rc: x(10) },
                false,
                feat,
                wide,
            )
            .unwrap();
            assert_eq!(hi, [0xC4, 0x42, 0x31 | l_bit, opc, 0xC2], "{mnem} {pfx} high");
            cases.push((hi, format!("{{vex}} {mnem} {pfx}8, {pfx}9, {pfx}10")));

            // Mixed registers: xmm14/ymm14, xmm3/ymm3, xmm12/ymm12
            let mix = encode_inst_with(
                &MInst::VexDot { op, wide, rd: x(14), ra: x(14), rb: x(3), rc: x(12) },
                false,
                feat,
                wide,
            )
            .unwrap();
            cases.push((mix, format!("{{vex}} {mnem} {pfx}14, {pfx}3, {pfx}12")));

            // Non-matching destination (unaliased copy before dot product)
            let copy = encode_inst_with(
                &MInst::VexDot { op, wide, rd: x(5), ra: x(0), rb: x(1), rc: x(2) },
                false,
                feat,
                wide,
            )
            .unwrap();
            cases.push((copy, format!("vmovaps {pfx}5, {pfx}0; {{vex}} {mnem} {pfx}5, {pfx}1, {pfx}2")));

            // Aliased destination (rd == rn or rd == rm) uses scratch xmm15/ymm15.
            // Compare the dot-product instruction bytes directly with clang and
            // verify the full 3-instruction sequence via llvm-objdump. The copy
            // back uses the 0x29 opcode, whose VEX prefix is a byte shorter.
            for (dst_reg, rn_reg, rm_reg) in [(1, 1, 2), (2, 1, 2)] {
                let alias = encode_inst_with(
                    &MInst::VexDot { op, wide, rd: x(dst_reg), ra: x(0), rb: x(rn_reg), rc: x(rm_reg) },
                    false,
                    feat,
                    wide,
                )
                .unwrap();
                assert_eq!(alias.len(), 13);
                cases.push((alias[4..9].to_vec(), format!("{{vex}} {mnem} {pfx}15, {pfx}{rn_reg}, {pfx}{rm_reg}")));
                if let Some(lines) = disasm(&format!("alias-{mnem}-{pfx}-{dst_reg}"), &alias) {
                    assert_eq!(
                        lines,
                        [
                            format!("vmovaps {pfx}15, {pfx}0"),
                            format!("{{vex}} {mnem} {pfx}15, {pfx}{rn_reg}, {pfx}{rm_reg}"),
                            format!("vmovaps {pfx}{dst_reg}, {pfx}15"),
                        ]
                    );
                }
            }
        }
    }
    assert_matches_clang("avx-vnni", &cases);
}

#[test]
fn gfni_exact_bytes_across_sse_vex128_vex256_and_evex512() {
    let gfni_only = X86Features::from_names(["gfni"]);
    let gfni_avx = X86Features::from_names(["gfni", "avx"]);
    let gfni_512 = X86Features::from_names(["gfni", "avx512f"]);
    let mut cases = Vec::new();

    // 1. 128-bit legacy SSE (`+gfni`, no `avx`): REX.W=0, destructive 2-operand.
    for (rd, rm) in [(0u8, 1u8), (8, 9), (3, 14), (12, 2)] {
        let mul = encode_inst_with(
            &MInst::VAlu { op: sse::GF2P8MULB, comm: true, rd: x(rd), rn: x(rd), rm: x(rm) },
            false,
            gfni_only,
            false,
        )
        .unwrap();
        if (rd, rm) == (0, 1) {
            assert_eq!(mul, [0x66, 0x0F, 0x38, 0xCF, 0xC1]);
        } else if (rd, rm) == (8, 9) {
            assert_eq!(mul, [0x66, 0x45, 0x0F, 0x38, 0xCF, 0xC1]);
        }
        cases.push((mul, format!("gf2p8mulb xmm{rd}, xmm{rm}")));

        for (op, mnem, opc, imm) in [
            (sse::GF2P8AFFINEQB, "gf2p8affineqb", 0xCEu8, 0x63u8),
            (sse::GF2P8AFFINEINVQB, "gf2p8affineinvqb", 0xCFu8, 0xA5u8),
        ] {
            let aff = encode_inst_with(
                &MInst::VAluImm { op, rd: x(rd), rn: x(rd), rm: x(rm), imm },
                false,
                gfni_only,
                false,
            )
            .unwrap();
            if (rd, rm) == (0, 1) {
                assert_eq!(aff, [0x66, 0x0F, 0x3A, opc, 0xC1, imm]);
            } else if (rd, rm) == (8, 9) {
                assert_eq!(aff, [0x66, 0x45, 0x0F, 0x3A, opc, 0xC1, imm]);
            }
            cases.push((aff, format!("{mnem} xmm{rd}, xmm{rm}, {imm:#x}")));
        }
    }
    // Legacy SSE aliasing cases: mulb commutes (`rd == rm`), affine uses scratch.
    let mul_comm = encode_inst_with(
        &MInst::VAlu { op: sse::GF2P8MULB, comm: true, rd: x(1), rn: x(0), rm: x(1) },
        false,
        gfni_only,
        false,
    )
    .unwrap();
    cases.push((mul_comm, "gf2p8mulb xmm1, xmm0".into()));
    let aff_alias = encode_inst_with(
        &MInst::VAluImm { op: sse::GF2P8AFFINEQB, rd: x(1), rn: x(0), rm: x(1), imm: 0x63 },
        false,
        gfni_only,
        false,
    )
    .unwrap();
    cases.push((aff_alias, "movaps xmm15, xmm0; gf2p8affineqb xmm15, xmm1, 0x63; movaps xmm1, xmm15".into()));

    // 2. 128-bit VEX (`+gfni,+avx`): W=0 for mulb, W=1 for affine/affineinv, L=0.
    for (rd, rn, rm) in [(0u8, 1u8, 2u8), (8, 9, 10), (14, 3, 12)] {
        let mul = encode_inst_with(
            &MInst::VAlu { op: sse::GF2P8MULB, comm: true, rd: x(rd), rn: x(rn), rm: x(rm) },
            false,
            gfni_avx,
            false,
        )
        .unwrap();
        if (rd, rn, rm) == (0, 1, 2) {
            assert_eq!(mul, [0xC4, 0xE2, 0x71, 0xCF, 0xC2]);
        } else if (rd, rn, rm) == (8, 9, 10) {
            assert_eq!(mul, [0xC4, 0x42, 0x31, 0xCF, 0xC2]);
        }
        cases.push((mul, format!("{{vex}} vgf2p8mulb xmm{rd}, xmm{rn}, xmm{rm}")));

        for (op, mnem, opc, imm) in [
            (sse::GF2P8AFFINEQB, "vgf2p8affineqb", 0xCEu8, 0x63u8),
            (sse::GF2P8AFFINEINVQB, "vgf2p8affineinvqb", 0xCFu8, 0x5Au8),
        ] {
            let aff = encode_inst_with(
                &MInst::VAluImm { op, rd: x(rd), rn: x(rn), rm: x(rm), imm },
                false,
                gfni_avx,
                false,
            )
            .unwrap();
            if (rd, rn, rm) == (0, 1, 2) {
                assert_eq!(aff, [0xC4, 0xE3, 0xF1, opc, 0xC2, imm]);
            } else if (rd, rn, rm) == (8, 9, 10) {
                assert_eq!(aff, [0xC4, 0x43, 0xB1, opc, 0xC2, imm]);
            }
            cases.push((aff, format!("{{vex}} {mnem} xmm{rd}, xmm{rn}, xmm{rm}, {imm:#x}")));
        }
    }

    // 3. 256-bit VEX (`+gfni,+avx`): W=0 for mulb, W=1 for affine/affineinv, L=1.
    for (rd, rn, rm) in [(0u8, 1u8, 2u8), (8, 9, 10), (14, 3, 12)] {
        let mul = encode_inst_with(
            &MInst::VexAlu256 { op: sse::GF2P8MULB, rd: x(rd), rn: x(rn), rm: x(rm) },
            false,
            gfni_avx,
            true,
        )
        .unwrap();
        if (rd, rn, rm) == (0, 1, 2) {
            assert_eq!(mul, [0xC4, 0xE2, 0x75, 0xCF, 0xC2]);
        } else if (rd, rn, rm) == (8, 9, 10) {
            assert_eq!(mul, [0xC4, 0x42, 0x35, 0xCF, 0xC2]);
        }
        cases.push((mul, format!("{{vex}} vgf2p8mulb ymm{rd}, ymm{rn}, ymm{rm}")));

        for (op, mnem, opc, imm) in [
            (sse::GF2P8AFFINEQB, "vgf2p8affineqb", 0xCEu8, 0x1Fu8),
            (sse::GF2P8AFFINEINVQB, "vgf2p8affineinvqb", 0xCFu8, 0xA5u8),
        ] {
            let aff = encode_inst_with(
                &MInst::VexAluImm256 { op, rd: x(rd), rn: x(rn), rm: x(rm), imm },
                false,
                gfni_avx,
                true,
            )
            .unwrap();
            if (rd, rn, rm) == (0, 1, 2) {
                assert_eq!(aff, [0xC4, 0xE3, 0xF5, opc, 0xC2, imm]);
            } else if (rd, rn, rm) == (8, 9, 10) {
                assert_eq!(aff, [0xC4, 0x43, 0xB5, opc, 0xC2, imm]);
            }
            cases.push((aff, format!("{{vex}} {mnem} ymm{rd}, ymm{rn}, ymm{rm}, {imm:#x}")));
        }
    }

    // 4. 512-bit EVEX (`+gfni,+avx512f`), including upper `zmm16..31`.
    for (rd, rn, rm) in [(0u8, 1u8, 2u8), (8, 9, 10), (16, 17, 18), (31, 20, 29)] {
        let mul = encode_inst_with(
            &MInst::Evex { op: &evex::VGF2P8MULB, ll: VecLen::L512, rd: z(rd), rn: z(rn), rm: z(rm), imm: 0 },
            false,
            gfni_512,
            true,
        )
        .unwrap();
        if (rd, rn, rm) == (0, 1, 2) {
            assert_eq!(mul, [0x62, 0xF2, 0x75, 0x48, 0xCF, 0xC2]);
        } else if (rd, rn, rm) == (16, 17, 18) {
            assert_eq!(mul, [0x62, 0xA2, 0x75, 0x40, 0xCF, 0xC2]);
        }
        cases.push((mul, format!("vgf2p8mulb zmm{rd}, zmm{rn}, zmm{rm}")));

        for (op, mnem, opc, imm) in [
            (&evex::VGF2P8AFFINEQB, "vgf2p8affineqb", 0xCEu8, 0x3Cu8),
            (&evex::VGF2P8AFFINEINVQB, "vgf2p8affineinvqb", 0xCFu8, 0x5Au8),
        ] {
            let aff = encode_inst_with(
                &MInst::Evex { op, ll: VecLen::L512, rd: z(rd), rn: z(rn), rm: z(rm), imm },
                false,
                gfni_512,
                true,
            )
            .unwrap();
            if (rd, rn, rm) == (0, 1, 2) {
                assert_eq!(aff, [0x62, 0xF3, 0xF5, 0x48, opc, 0xC2, imm]);
            } else if (rd, rn, rm) == (16, 17, 18) {
                assert_eq!(aff, [0x62, 0xA3, 0xF5, 0x40, opc, 0xC2, imm]);
            }
            cases.push((aff, format!("{mnem} zmm{rd}, zmm{rn}, zmm{rm}, {imm:#x}")));
        }
    }

    assert_matches_clang("gfni-all", &cases);
}

#[test]
fn compiled_avx_vnni_functions_disassemble_cleanly_and_manage_vzeroupper() {
    let ir128 = r#"
decl @__forge_x86_vpdpbusd_avx_128(v128, v128, v128) -> v128 import
decl @__forge_x86_vpdpbusds_avx_128(v128, v128, v128) -> v128 import
decl @__forge_x86_vpdpwssd_avx_128(v128, v128, v128) -> v128 import
decl @__forge_x86_vpdpwssds_avx_128(v128, v128, v128) -> v128 import
func @vnni128(v128, v128, v128) -> v128 export target_features "avxvnni" {
block0(acc: v128, a: v128, b: v128):
  r0 = call @__forge_x86_vpdpbusd_avx_128(acc, a, b)
  r1 = call @__forge_x86_vpdpbusds_avx_128(r0, a, b)
  r2 = call @__forge_x86_vpdpwssd_avx_128(r1, a, b)
  r3 = call @__forge_x86_vpdpwssds_avx_128(r2, a, b)
  return r3
}
"#;
    let cf128 = ok(SYSV, ir128);
    assert_eq!(count_vzeroupper(&cf128.code), 0, "128-bit AVX-VNNI must not emit vzeroupper");
    if let Some(lines) = disasm("vnni128", &cf128.code) {
        let joined = lines.join("\n");
        for mnem in ["vpdpbusd xmm", "vpdpbusds xmm", "vpdpwssd xmm", "vpdpwssds xmm"] {
            assert!(joined.contains(mnem), "missing `{mnem}` in:\n{joined}");
        }
    }

    let ir256 = r#"
decl @__forge_x86_vpdpbusd_avx_256(v256, v256, v256) -> v256 import
decl @__forge_x86_vpdpbusds_avx_256(v256, v256, v256) -> v256 import
decl @__forge_x86_vpdpwssd_avx_256(v256, v256, v256) -> v256 import
decl @__forge_x86_vpdpwssds_avx_256(v256, v256, v256) -> v256 import
func @vnni256(i64, i64, i64) -> i32 export target_features "avxvnni" {
block0(ps: i64, pa: i64, pb: i64):
  acc = load.v256 ps
  a = load.v256 pa
  b = load.v256 pb
  r0 = call @__forge_x86_vpdpbusd_avx_256(acc, a, b)
  r1 = call @__forge_x86_vpdpbusds_avx_256(r0, a, b)
  r2 = call @__forge_x86_vpdpwssd_avx_256(r1, a, b)
  r3 = call @__forge_x86_vpdpwssds_avx_256(r2, a, b)
  store r3, ps
  lane = extractlane.i32x8 r3, 0
  return lane
}
"#;
    let cf256 = ok(SYSV, ir256);
    assert_eq!(count_vzeroupper(&cf256.code), 1, "256-bit AVX-VNNI returning scalar must emit vzeroupper");
    if let Some(lines) = disasm("vnni256", &cf256.code) {
        let joined = lines.join("\n");
        for mnem in ["vpdpbusd ymm", "vpdpbusds ymm", "vpdpwssd ymm", "vpdpwssds ymm", "vzeroupper"] {
            assert!(joined.contains(mnem), "missing `{mnem}` in:\n{joined}");
        }
    }

    // AVX2 alone must reject AVX-VNNI pseudo-ops cleanly.
    let no_vnni = ir256.replace("target_features \"avxvnni\"", "target_features \"avx2\"");
    assert!(matches!(compile(SYSV, &no_vnni), Err(CodegenError::Unsupported(_))));
}

#[test]
fn compiled_gfni_functions_cover_sse_vex_evex_vzeroupper_and_upper_zmms() {
    // 1. Legacy SSE (+gfni only, no avx): no VEX prefix, no vzeroupper.
    let ir_sse = r#"
decl @__forge_x86_gf2p8mulb_128(v128, v128) -> v128 import
decl @__forge_x86_gf2p8affineqb_128_99(v128, v128) -> v128 import
decl @__forge_x86_gf2p8affineinvqb_128_165(v128, v128) -> v128 import
func @gfni_sse(v128, v128) -> v128 export target_features "gfni" {
block0(a: v128, b: v128):
  r0 = call @__forge_x86_gf2p8mulb_128(a, b)
  r1 = call @__forge_x86_gf2p8affineqb_128_99(r0, b)
  r2 = call @__forge_x86_gf2p8affineinvqb_128_165(r1, b)
  return r2
}
"#;
    let cf_sse = ok(SYSV, ir_sse);
    assert_eq!(count_vzeroupper(&cf_sse.code), 0);
    if let Some(lines) = disasm("gfni-sse", &cf_sse.code) {
        let joined = lines.join("\n");
        for mnem in ["gf2p8mulb xmm", "gf2p8affineqb xmm", "gf2p8affineinvqb xmm"] {
            assert!(joined.contains(mnem), "missing `{mnem}` in:\n{joined}");
        }
        assert!(!joined.contains("vgf2p8"), "unexpected VEX gfni without avx:\n{joined}");
    }

    // 2. VEX.128 (+gfni,+avx): re-encoded as VEX.128, no vzeroupper.
    let ir_vex128 = ir_sse.replace("target_features \"gfni\"", "target_features \"gfni,avx\"");
    let cf_vex128 = ok(SYSV, &ir_vex128);
    assert_eq!(count_vzeroupper(&cf_vex128.code), 0, "128-bit VEX GFNI must not emit vzeroupper");
    if let Some(lines) = disasm("gfni-vex128", &cf_vex128.code) {
        let joined = lines.join("\n");
        for mnem in ["vgf2p8mulb xmm", "vgf2p8affineqb xmm", "vgf2p8affineinvqb xmm"] {
            assert!(joined.contains(mnem), "missing `{mnem}` in:\n{joined}");
        }
    }

    // 3. VEX.256 (+gfni,+avx): emits ymm forms and vzeroupper before scalar return.
    let ir_vex256 = r#"
decl @__forge_x86_gf2p8mulb_256(v256, v256) -> v256 import
decl @__forge_x86_gf2p8affineqb_256_31(v256, v256) -> v256 import
decl @__forge_x86_gf2p8affineinvqb_256_90(v256, v256) -> v256 import
func @gfni_vex256(i64, i64) -> i32 export target_features "gfni,avx" {
block0(pa: i64, pb: i64):
  a = load.v256 pa
  b = load.v256 pb
  r0 = call @__forge_x86_gf2p8mulb_256(a, b)
  r1 = call @__forge_x86_gf2p8affineqb_256_31(r0, b)
  r2 = call @__forge_x86_gf2p8affineinvqb_256_90(r1, b)
  store r2, pa
  lane = extractlane.i32x8 r2, 0
  return lane
}
"#;
    let cf_vex256 = ok(SYSV, ir_vex256);
    assert_eq!(count_vzeroupper(&cf_vex256.code), 1, "256-bit GFNI returning scalar must emit vzeroupper");
    if let Some(lines) = disasm("gfni-vex256", &cf_vex256.code) {
        let joined = lines.join("\n");
        for mnem in ["vgf2p8mulb ymm", "vgf2p8affineqb ymm", "vgf2p8affineinvqb ymm", "vzeroupper"] {
            assert!(joined.contains(mnem), "missing `{mnem}` in:\n{joined}");
        }
    }

    // 4. EVEX.512 (+gfni,+avx512f): emits zmm forms and vzeroupper before scalar return.
    let ir_evex512 = r#"
decl @__forge_x86_gf2p8mulb_512(v512, v512) -> v512 import
decl @__forge_x86_gf2p8affineqb_512_60(v512, v512) -> v512 import
decl @__forge_x86_gf2p8affineinvqb_512_90(v512, v512) -> v512 import
func @gfni_evex512(i64, i64) -> i64 export target_features "gfni,avx512f" {
block0(pa: i64, pb: i64):
  a = load.v512 pa
  b = load.v512 pb
  r0 = call @__forge_x86_gf2p8mulb_512(a, b)
  r1 = call @__forge_x86_gf2p8affineqb_512_60(r0, b)
  r2 = call @__forge_x86_gf2p8affineinvqb_512_90(r1, b)
  store r2, pa
  lo = vhalf.lo r2
  lo128 = vhalf.lo lo
  out = extractlane.i64x2 lo128, 0
  return out
}
"#;
    let cf_evex512 = ok(SYSV, ir_evex512);
    assert_eq!(count_vzeroupper(&cf_evex512.code), 1, "512-bit GFNI returning scalar must emit vzeroupper");
    if let Some(lines) = disasm("gfni-evex512", &cf_evex512.code) {
        let joined = lines.join("\n");
        for mnem in ["vgf2p8mulb zmm", "vgf2p8affineqb zmm", "vgf2p8affineinvqb zmm", "vzeroupper"] {
            assert!(joined.contains(mnem), "missing `{mnem}` in:\n{joined}");
        }
    }

    // 5. High register pressure on 512-bit GFNI (+gfni,+avx512f,+avx512vl) uses upper zmm16..31 cleanly.
    let mut ir_upper = String::from(
        "decl @__forge_x86_gf2p8mulb_512(v512, v512) -> v512 import\n\
         decl @__forge_x86_gf2p8affineqb_512_99(v512, v512) -> v512 import\n\
         func @gfni_upper(i64, i64) export target_features \"gfni,avx512f,avx512vl\" {\n\
         block0(pa: i64, pb: i64):\n\
           m = load.v512 pb\n",
    );
    for i in 0..18 {
        writeln!(ir_upper, "  v{i} = load.v512 pa+{}", i * 64).unwrap();
    }
    for i in 0..18 {
        writeln!(ir_upper, "  t{i} = call @__forge_x86_gf2p8mulb_512(v{i}, m)").unwrap();
    }
    for i in 0..18 {
        writeln!(ir_upper, "  u{i} = call @__forge_x86_gf2p8affineqb_512_99(t{i}, m)").unwrap();
    }
    for i in 0..18 {
        writeln!(ir_upper, "  store u{i}, pa+{}", i * 64).unwrap();
    }
    ir_upper.push_str("  return\n}\n");
    let cf_upper = ok(SYSV, &ir_upper);
    if let Some(lines) = disasm("gfni-upper", &cf_upper.code) {
        let has_upper_gfni = lines.iter().any(|l| {
            (l.starts_with("vgf2p8mulb ") || l.starts_with("vgf2p8affineqb "))
                && (16..32).any(|r| l.contains(&format!("zmm{r}")))
        });
        assert!(has_upper_gfni, "expected upper zmm16..31 in GFNI EVEX instructions:\n{}", lines.join("\n"));
    }

    // 6. Strict feature gating: missing `gfni`, missing `avx`, or missing `avx512f` must fail cleanly.
    let no_gfni_128 = ir_sse.replace("target_features \"gfni\"", "target_features \"avx2\"");
    assert!(matches!(compile(SYSV, &no_gfni_128), Err(CodegenError::Unsupported(_))));
    let no_avx_256 = ir_vex256.replace("target_features \"gfni,avx\"", "target_features \"gfni\"");
    assert!(matches!(compile(SYSV, &no_avx_256), Err(CodegenError::Unsupported(_))));
    let no_gfni_512 = ir_evex512.replace("target_features \"gfni,avx512f\"", "target_features \"avx512f\"");
    assert!(matches!(compile(SYSV, &no_gfni_512), Err(CodegenError::Unsupported(_))));
    let no_512 = ir_evex512.replace("target_features \"gfni,avx512f\"", "target_features \"gfni,avx2\"");
    assert!(matches!(compile(SYSV, &no_512), Err(CodegenError::Unsupported(_))));
}
