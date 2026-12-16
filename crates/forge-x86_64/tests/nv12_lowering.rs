//! Assembly checks for the NV12 -> UYVX AVX2 row kernel shape from issue
//! #1438: loads fold into `vpmovzxbd`/`vpmovzxwd` memory operands, the
//! redundant `vmovddup` of a load+splat disappears, and
//! `vpermd(vconcat(x, x), low-half indices)` skips the `vinserti128`.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, Triple};

const ROW_KERNEL: &str = r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
decl @__forge_x86_vpermd_256(v256, v256) -> v256 import
func @row(i64, i64, i64, i64) export target_features "avx2" {
block0(y: i64, uv: i64, out: i64, width_d2: i64):
  two = iconst.i64 2
  blocks = ushr width_d2, two
  zero = iconst.i64 0
  idx0 = vconst 0x0, 0x100000001
  idx1 = vconst 0x200000002, 0x300000003
  dup = vconcat idx0, idx1
  sh0 = vconst 0x800000008, 0x800000008
  sh8 = vconcat sh0, sh0
  jump block1(zero)
block1(i: i64):
  c = icmp ugt blocks, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  i1 = iadd i, one
  three = iconst.i64 3
  off = ishl i, three
  yp = iadd y, off
  yl = load.f64 notrap yp
  ys = splat.f64x2 yl
  l = call @__forge_x86_vpmovzxbd_256(ys)
  uvp = iadd uv, off
  uvl = load.f64 notrap uvp
  uvs = splat.f64x2 uvl
  z = vconst 0, 0
  w = shuffle uvs, z, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]
  wc = vconcat w, w
  p = call @__forge_x86_vpermd_256(wc, dup)
  sh = vishl.i32x8 p, sh8
  r = vbor.i32x8 l, sh
  five = iconst.i64 5
  o32 = ishl i, five
  op = iadd out, o32
  store r, op
  jump block1(i1)
block3:
  return
}
"#;

/// A load feeding two splats cannot be folded into either widening; the
/// splat's duplicate (`vmovddup`) and both register-source `vpmovzxbd`s stay.
const MULTI_USE_LOAD: &str = r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
func @row(i64) -> v256 export target_features "avx2" {
block0(p: i64):
  yl = load.f64 notrap p
  ys = splat.f64x2 yl
  a = call @__forge_x86_vpmovzxbd_256(ys)
  b = call @__forge_x86_vpmovzxbd_256(ys)
  r = vbor.i32x8 a, b
  return r
}
"#;

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, f) = module.defined_funcs().next().expect("no function");
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, f, &mut Default::default())
        .unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// Disassembles raw x86-64 machine code via clang + a disassembler on PATH.
fn disasm(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-nv12-{tag}.s"));
    let o = dir.join(format!("x64-nv12-{tag}.o"));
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
    let od = Command::new("llvm-objdump")
        .args(["-d", "--x86-asm-syntax=intel", "--no-show-raw-insn"])
        .arg(&o)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .or_else(|| {
            Command::new("objdump")
                .args(["-d", "-M", "intel"])
                .arg(&o)
                .output()
                .ok()
                .filter(|out| out.status.success())
        })?;
    let _ = std::fs::remove_file(&o);
    Some(String::from_utf8_lossy(&od.stdout).to_ascii_lowercase())
}

fn inst_lines(dis: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = dis
        .lines()
        .map(str::trim)
        .filter(|l| l.contains(':') && !l.starts_with("disassembly") && !l.ends_with(":"))
        .collect();
    // Stop at the function's `ret`; anything after is padding the test
    // assembler laid down for alignment.
    if let Some(end) = lines.iter().position(|l| l.ends_with("ret")) {
        lines.truncate(end + 1);
    }
    lines
}

#[test]
fn nv12_row_folds_loads_and_skips_vinserti128() {
    let cf = compile(ROW_KERNEL);
    assert!(!cf.code.is_empty());
    let Some(dis) = disasm("row", &cf.code) else { return };
    let lines = inst_lines(&dis);
    let has = |needle: &str| lines.iter().any(|l| l.contains(needle));
    assert!(has("vpmovzxbd"), "missing vpmovzxbd:\n{dis}");
    assert!(has("vpmovzxwd"), "missing vpmovzxwd:\n{dis}");
    // Both widenings read a runtime pointer, not a stack slot or literal.
    for op in ["vpmovzxbd", "vpmovzxwd"] {
        let line = lines.iter().find(|l| l.contains(op)).unwrap();
        assert!(line.contains("qword ptr [r") && !line.contains("rsp"), "{op} source: {line}");
        assert!(line.contains("ymm") || line.contains("xmm"), "{op}: {line}");
    }
    assert!(!has("vmovddup"), "redundant splat duplicate:\n{dis}");
    assert!(!has("vmovsd"), "separate 8-byte load was not folded:\n{dis}");
    assert!(!has("vinserti128"), "vconcat was not eliminated:\n{dis}");
    assert!(has("vpermd"), "vpermd missing:\n{dis}");
    // The hot loop stays compact: the old 17-instruction body is now ~11.
    let insns = lines.iter().filter(|l| !l.contains("nop") && !l.contains("int3")).count();
    assert!(insns <= 22, "row kernel is {insns} instructions:\n{dis}");
}

#[test]
fn nv12_multi_use_load_is_not_folded() {
    let cf = compile(MULTI_USE_LOAD);
    let Some(dis) = disasm("multi", &cf.code) else { return };
    let lines = inst_lines(&dis);
    let widen: Vec<_> = lines.iter().filter(|l| l.contains("vpmovzxbd")).collect();
    assert_eq!(widen.len(), 2, "both widens stay register-source:\n{dis}");
    for line in widen {
        assert!(!line.contains("qword ptr ["), "multi-use load folded: {line}");
    }
    assert!(lines.iter().any(|l| l.contains("vmovddup")), "splat stays:\n{dis}");
}
