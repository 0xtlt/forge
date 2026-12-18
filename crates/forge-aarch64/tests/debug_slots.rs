use forge_aarch64::Aarch64Isa;
use forge_codegen::{CodegenContext, CompiledFunction, DebugFrameBase, TargetIsa, Triple};
use forge_ir::{DebugFunc, DebugInfo, DebugTypeKind, DebugVar};

const DARWIN: &str = "aarch64-apple-darwin";
const LINUX: &str = "aarch64-unknown-linux-gnu";
const WIN_ARM64: &str = "aarch64-pc-windows-msvc";

fn attach_debug_vars(m: &mut forge_ir::Module, func_name: &str, slots: &[u32]) {
    let fid = m.decls.func_by_name(func_name).unwrap();
    let dbg = m.decls.debug.get_or_insert_with(|| {
        Box::new(DebugInfo {
            producer: "test".into(),
            name: "u".into(),
            comp_dir: "/".into(),
            files: vec!["t.rs".into()],
            funcs: Vec::new(),
            vars: Vec::new(),
            ..Default::default()
        })
    });
    dbg.funcs.push(DebugFunc {
        func: fid,
        name: func_name.into(),
        linkage_name: func_name.into(),
        file: 0,
        line: 1,
    });
    for &s in slots {
        dbg.vars.push(DebugVar {
            func: fid,
            name: format!("v{s}"),
            type_name: "i64".into(),
            type_size: 8,
            type_kind: DebugTypeKind::Signed,
            file: 0,
            line: 2,
            arg: s == 0,
            slot: Some(s),
            offset: 0,
        });
    }
    dbg.vars.sort_by_key(|v| v.func);
}

fn compile_fn(m: &forge_ir::Module, name: &str, triple: &str, fast: bool) -> CompiledFunction {
    let fid = m.decls.func_by_name(name).unwrap();
    let f = m.body(fid).unwrap();
    let isa = Aarch64Isa::new(Triple::parse(triple).unwrap());
    let mut ctx = CodegenContext::default();
    ctx.fast = fast;
    isa.compile_function(&m.decls, f, &mut ctx).unwrap()
}

/// Parses an AArch64 prologue emitted by Forge and returns
/// `(has_frame, frame_and_cs_bytes, locals_bytes)` where:
/// - `frame_and_cs_bytes = 16 + cs_size` (from the pre-indexed `stp ..., [sp, #-N]!`)
/// - `locals_bytes` is the total subtracted from `sp` after `add x29, sp, #cs`.
fn parse_arm64_prologue(code: &[u8]) -> (bool, i64, i64) {
    let words: Vec<u32> = code
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    if words.is_empty() {
        return (false, 0, 0);
    }
    // Pre-indexed STP (GPR or FPR): bits [30:22] == 0b010100110 (GPR 64) or 0b010110110 (FPR 64)
    // with rn == 31 (sp) and negative imm7.
    let w0 = words[0];
    let is_stp_pre = ((w0 & 0x7fc0_0000) == 0x2980_0000 || (w0 & 0x7fc0_0000) == 0x2d80_0000)
        && ((w0 >> 5) & 31) == 31;
    if !is_stp_pre {
        return (false, 0, 0);
    }
    let imm7 = ((w0 >> 15) & 0x7f) as i32;
    let simm7 = (imm7 << 25) >> 25;
    let frame_and_cs = -(simm7 as i64) * 8;
    // Scan past `add x29, sp, #cs` (0x9100_03fd | (cs << 10))
    let mut i = 1;
    while i < words.len() {
        let w = words[i];
        i += 1;
        if (w & 0xffc0_03ff) == 0x9100_03fd {
            break;
        }
    }
    // Sum subsequent `sub sp, sp, #imm` (including 4K/16K probe steps and skipped `str xzr, [sp]`).
    let mut locals = 0i64;
    while i < words.len() {
        let w = words[i];
        // `sub sp, sp, #imm12[, lsl #12]` => 0xd100_03ff (sh=0) or 0xd140_03ff (sh=1)
        if (w & 0xff80_03ff) == 0xd100_03ff {
            let imm12 = ((w >> 10) & 0xfff) as i64;
            let sh = (w >> 22) & 1;
            locals += if sh == 1 { imm12 << 12 } else { imm12 };
            i += 1;
        } else if w == 0xf900_03ff {
            // `str xzr, [sp]` stack probe
            i += 1;
        } else {
            break;
        }
    }
    (true, frame_and_cs, locals)
}

#[test]
fn darwin_and_linux_leaf_nonleaf_and_large_frame_offsets() {
    let ir = r#"
decl @ext(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 import
func @leaf(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  v1 = iconst.i64 7
  store v1, p1
  a = load.i64 p0
  b = load.i64 p1
  r = iadd a, b
  return r
}
func @non_leaf(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a0: i64, a1: i64, a2: i64, a3: i64):
  p0 = stack_addr ss0
  store a0, p0
  p1 = stack_addr ss1
  store a1, p1
  c = call @ext(a0, a1, a2, a3, a0, a1, a2, a3, a0)
  v0 = load.i64 p0
  v1 = load.i64 p1
  s = iadd v0, v1
  t = iadd s, a2
  u = iadd t, a3
  r = iadd u, c
  return r
}
func @large_frame(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 20000 align 8
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  store v0, p1
  a = load.i64 p0
  b = load.i64 p1
  r = iadd a, b
  return r
}
"#;
    for triple in [DARWIN, LINUX] {
        for fast in [false, true] {
            let mut m = forge_ir::parse::parse_module(ir).unwrap();
            attach_debug_vars(&mut m, "leaf", &[0, 1]);
            attach_debug_vars(&mut m, "non_leaf", &[0, 1]);
            attach_debug_vars(&mut m, "large_frame", &[0, 1]);

            // Leaf
            let cf = compile_fn(&m, "leaf", triple, fast);
            let (has_frame, frame_cs, locals) = parse_arm64_prologue(&cf.code);
            assert!(has_frame, "{triple} fast={fast}: leaf with locals establishes frame");
            assert_eq!(cf.debug_frame_base, DebugFrameBase::Cfa);
            let cfa_dist = frame_cs + locals;
            let mut sp_offs: Vec<i64> = cf.debug_slots.iter().map(|&(_, o)| o + cfa_dist).collect();
            sp_offs.sort();
            assert_eq!(sp_offs, [0, 8], "{triple} fast={fast}: frame_cs={frame_cs} locals={locals}");

            // Non-leaf with callee-saved regs + 9th outgoing stack arg (16 bytes outgoing area)
            let nl = compile_fn(&m, "non_leaf", triple, fast);
            let (nl_frame, nl_fcs, nl_locals) = parse_arm64_prologue(&nl.code);
            assert!(nl_frame);
            assert!(nl_fcs > 16, "{triple} fast={fast}: expected callee-saved pair, frame_cs={nl_fcs}");
            assert_eq!(nl.debug_frame_base, DebugFrameBase::Cfa);
            let nl_cfa_dist = nl_fcs + nl_locals;
            for &(slot, off) in &nl.debug_slots {
                let sp_off = off + nl_cfa_dist;
                assert!(
                    (16..nl_locals).contains(&sp_off),
                    "{triple} fast={fast}: slot {slot} sp_off={sp_off} must sit above 16B outgoing arg area (locals={nl_locals})"
                );
            }

            // Large frame (> 16 KiB with probes)
            let lf = compile_fn(&m, "large_frame", triple, fast);
            let (lf_frame, lf_fcs, lf_locals) = parse_arm64_prologue(&lf.code);
            assert!(lf_frame);
            assert!(lf_locals >= 20008, "{triple} fast={fast}: lf_locals={lf_locals}");
            assert_eq!(lf.debug_frame_base, DebugFrameBase::Cfa);
            let lf_cfa_dist = lf_fcs + lf_locals;
            for &(slot, off) in &lf.debug_slots {
                let sp_off = off + lf_cfa_dist;
                assert!(
                    (0..lf_locals).contains(&sp_off),
                    "{triple} fast={fast}: slot {slot} sp_off={sp_off} outside 0..{lf_locals}"
                );
            }
        }
    }
}

#[test]
fn realigned_frame_uses_stack_pointer_base() {
    let ir = r#"
func @aligned(i64) -> i64 export {
  ss0 = slot 32 align 32
block0(v0: i64):
  p0 = stack_addr ss0
  store v0, p0
  r = load.i64 p0
  return r
}
"#;
    let mut m = forge_ir::parse::parse_module(ir).unwrap();
    attach_debug_vars(&mut m, "aligned", &[0]);
    let cf = compile_fn(&m, "aligned", DARWIN, true);
    assert_eq!(cf.debug_frame_base, DebugFrameBase::StackPointer);
    assert_eq!(cf.debug_slots, vec![(0, 0)]);
}

#[test]
fn windows_arm64_msvc_uses_fp_relative_offsets() {
    let ir = r#"
decl @ext(i64) -> i64 import
func @win_arm(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a0: i64, a1: i64):
  p0 = stack_addr ss0
  store a0, p0
  p1 = stack_addr ss1
  store a1, p1
  c = call @ext(a0)
  v0 = load.i64 p0
  v1 = load.i64 p1
  s = iadd v0, v1
  r = iadd s, c
  return r
}
"#;
    let mut m = forge_ir::parse::parse_module(ir).unwrap();
    attach_debug_vars(&mut m, "win_arm", &[0, 1]);
    let cf = compile_fn(&m, "win_arm", WIN_ARM64, true);
    let (has_frame, frame_cs, locals) = parse_arm64_prologue(&cf.code);
    assert!(has_frame);
    assert_eq!(cf.debug_frame_base, DebugFrameBase::FramePointer);
    // x29 sits at sp + locals + cs_size, where cs_size = frame_cs - 16.
    let fp_dist = (frame_cs - 16) + locals;
    let mut sp_offs: Vec<i64> = cf.debug_slots.iter().map(|&(_, o)| o + fp_dist).collect();
    sp_offs.sort();
    assert_eq!(sp_offs, [0, 8], "frame_cs={frame_cs} locals={locals}");
}

#[test]
fn fast_o0_big_frame_still_shares_slots_when_other_fn_has_debug_vars() {
    let mut ir = String::from(
        "func @has_dbg(i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(v0: i64):\n  p = stack_addr ss0\n  store v0, p\n  r = load.i64 p\n  return r\n}\n",
    );
    ir.push_str("func @big_frame(i64) -> i64 export {\n");
    for i in 0..8 {
        ir.push_str(&format!("  ss{i} = slot 1024 align 8\n"));
    }
    ir.push_str("block0(v0: i64):\n");
    for i in 0..8 {
        ir.push_str(&format!(
            "  p{i} = stack_addr ss{i}\n  lifetime_start ss{i}\n  store v0, p{i}\n  l{i} = load.i64 p{i}\n  lifetime_end ss{i}\n"
        ));
    }
    ir.push_str("  r = iadd l0, l7\n  return r\n}\n");

    let mut m = forge_ir::parse::parse_module(&ir).unwrap();
    attach_debug_vars(&mut m, "has_dbg", &[0]);
    let big = compile_fn(&m, "big_frame", DARWIN, true);
    let (_, _, locals) = parse_arm64_prologue(&big.code);
    assert!(
        locals <= 1100,
        "big_frame locals must stay ~1024 B via slot coloring, got {locals} B"
    );
    assert!(big.debug_slots.is_empty());
}
