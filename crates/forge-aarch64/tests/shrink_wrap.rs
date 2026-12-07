//! Machine-level shrink-wrapping tests for AArch64.

use forge_codegen::{CompiledFunction, Triple, UnwindInfo};

fn compile(ir: &str, triple: &str) -> (forge_ir::Module, forge_ir::FuncId, CompiledFunction) {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (id, body) = module.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    let cf = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    (module, id, cf)
}

fn words(cf: &CompiledFunction) -> Vec<u32> {
    cf.code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// `stp ..., [sp, #-N]!` (64-bit GP or FP pre-index store pair to SP).
fn is_prologue_stp(w: u32) -> bool {
    // GP stp pre-index: 1010_1001_10xx_xxxx_xxxx_xxxx_11111_xxxxx
    // FP stp pre-index: 0110_1101_10xx_xxxx_xxxx_xxxx_11111_xxxxx
    let base_is_sp = (w >> 5) & 0x1f == 31;
    let is_gp_stp_pre = (w & 0xffc0_0000) == 0xa980_0000;
    let is_fp_stp_pre = (w & 0xffc0_0000) == 0x6d80_0000;
    base_is_sp && (is_gp_stp_pre || is_fp_stp_pre)
}

const RET: u32 = 0xd65f_03c0;

const EARLY_RET_IR: &str = r#"
decl @slow(i64, i64) -> i64 import
func @bloom(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, bloom: i64):
  brif bloom, block_body, block_ret
block_ret:
  z = iconst.i64 0
  return z
block_body:
  r1 = call @slow(a, b)
  r2 = call @slow(r1, a)
  s = iadd r2, b
  return s
}
"#;

#[test]
fn early_return_emits_before_prologue_with_zero_stp() {
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        let (_, _, cf) = compile(EARLY_RET_IR, triple);
        let UnwindInfo::CompactUnwindAt { encoding, prologue_offset } = cf.unwind else {
            panic!("{triple}: expected CompactUnwindAt, got {:?}", cf.unwind);
        };
        assert_eq!(encoding & 0x0f00_0000, 0x0400_0000, "{triple}: FRAME mode expected");
        assert!(prologue_offset > 0 && prologue_offset % 4 == 0, "{triple}: bad prologue_offset {prologue_offset}");

        let ws = words(&cf);
        let pro_idx = (prologue_offset / 4) as usize;
        assert!(is_prologue_stp(ws[pro_idx]), "{triple}: expected stp at prologue_offset {prologue_offset}, got {:#x}", ws[pro_idx]);
        // Pre-prologue region must contain ZERO stp instructions and at least one bare `ret`.
        let pre = &ws[..pro_idx];
        assert!(pre.iter().all(|&w| !is_prologue_stp(w)), "{triple}: stp found before prologue: {pre:x?}");
        assert!(pre.contains(&RET), "{triple}: expected bare ret before prologue: {pre:x?}");
    }
}

#[test]
fn chained_guards_defer_prologue_past_both_early_exits() {
    let ir = r#"
decl @slow(i64, i64) -> i64 import
func @two_guards(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64):
  brif a, block1, block_r0
block_r0:
  z = iconst.i64 0
  return z
block1:
  brif b, block_body, block_r1
block_r1:
  one = iconst.i64 1
  return one
block_body:
  r1 = call @slow(a, c)
  r2 = call @slow(r1, b)
  s = iadd r2, c
  return s
}
"#;
    let (_, _, cf) = compile(ir, "aarch64-apple-darwin");
    let UnwindInfo::CompactUnwindAt { prologue_offset, .. } = cf.unwind else {
        panic!("expected CompactUnwindAt, got {:?}", cf.unwind);
    };
    let ws = words(&cf);
    let pro_idx = (prologue_offset / 4) as usize;
    assert!(is_prologue_stp(ws[pro_idx]));
    let ret_count = ws[..pro_idx].iter().filter(|&&w| w == RET).count();
    assert_eq!(ret_count, 2, "expected 2 early returns before prologue, got {ret_count}: {:x?}", &ws[..pro_idx]);
}

#[test]
fn shared_return_block_clones_early_ret_and_preserves_body_epilogue() {
    let ir = r#"
decl @slow(i64) -> i64 import
func @shared_ret(i64, i64) export {
block0(a: i64, b: i64):
  brif a, block_body, block_done
block_body:
  r = call @slow(b)
  store r, a
  jump block_done
block_done:
  return
}
"#;
    let (_, _, cf) = compile(ir, "aarch64-apple-darwin");
    let UnwindInfo::CompactUnwindAt { prologue_offset, .. } = cf.unwind else {
        panic!("expected CompactUnwindAt, got {:?}", cf.unwind);
    };
    let ws = words(&cf);
    let pro_idx = (prologue_offset / 4) as usize;
    assert!(is_prologue_stp(ws[pro_idx]));
    // Both pre-prologue (bare ret) and post-prologue (epilogue + ret) must have `ret`.
    assert!(ws[..pro_idx].contains(&RET), "missing pre-prologue ret");
    assert!(ws[pro_idx..].contains(&RET), "missing post-prologue ret");
}

#[test]
fn loop_header_after_early_exit_does_not_reexecute_prologue() {
    let ir = r#"
decl @work(i64) -> i64 import
func @loop_guard(i64, i64) -> i64 export {
block0(n: i64, acc: i64):
  z = iconst.i64 0
  brif n, block_loop(z, acc), block_ret
block_ret:
  return acc
block_loop(i: i64, sum: i64):
  v = call @work(i)
  ns = iadd sum, v
  one = iconst.i64 1
  ni = iadd i, one
  more = icmp ult ni, n
  brif more, block_loop(ni, ns), block_exit
block_exit:
  return ns
}
"#;
    let (_, _, cf) = compile(ir, "aarch64-apple-darwin");
    let UnwindInfo::CompactUnwindAt { prologue_offset, .. } = cf.unwind else {
        panic!("expected CompactUnwindAt, got {:?}", cf.unwind);
    };
    let ws = words(&cf);
    let pro_idx = (prologue_offset / 4) as usize;
    assert!(is_prologue_stp(ws[pro_idx]));
    // Verify no branch in the post-prologue body jumps to `prologue_offset` or earlier.
    for (idx, &w) in ws.iter().enumerate().skip(pro_idx + 1) {
        // Conditional branch `b.cond`: 0101_0100_imm19_0_cond
        if (w & 0xff00_0010) == 0x5400_0000 {
            let imm19 = ((w >> 5) & 0x7ffff) as i32;
            let disp = (imm19 << 13) >> 13;
            let target = (idx as isize + disp as isize) as usize;
            assert!(target > pro_idx, "loop branch at idx {idx} targets {target} <= prologue {pro_idx}");
        }
    }
}

#[test]
fn windows_arm64_and_entry_slot_skip_shrink_wrapping() {
    // Windows ARM64 SEH requires prologue at offset 0.
    let (_, _, win_cf) = compile(EARLY_RET_IR, "aarch64-pc-windows-msvc");
    assert!(matches!(win_cf.unwind, UnwindInfo::WindowsArm64 { .. }), "got {:?}", win_cf.unwind);
    assert!(is_prologue_stp(words(&win_cf)[0]), "Win64 ARM64 must keep prologue at offset 0");

    // Entry touching a stack slot must not shrink-wrap.
    let slot_ir = r#"
decl @slow(i64) -> i64 import
func @uses_slot(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  store x, p
  brif x, block_body, block_ret
block_ret:
  v = load.i64 p
  return v
block_body:
  r = call @slow(x)
  return r
}
"#;
    let (_, _, slot_cf) = compile(slot_ir, "aarch64-apple-darwin");
    assert!(matches!(slot_cf.unwind, UnwindInfo::CompactUnwind(_)), "entry using stack slot must not shrink-wrap: {:?}", slot_cf.unwind);
    assert!(is_prologue_stp(words(&slot_cf)[0]));
}

#[test]
fn guard_load_live_across_call_redirects_to_scratch_temp() {
    let ir = r#"
decl @work(i64, i64) -> i64 import
func @len_guard(i64, i64) -> i64 export {
block0(ptr: i64, acc: i64):
  len = load.i64 ptr
  one = iconst.i64 1
  many = icmp ugt len, one
  brif many, block_body, block_ret
block_ret:
  z = iconst.i64 0
  return z
block_body:
  r = call @work(ptr, acc)
  s = iadd r, len
  return s
}
"#;
    let (_, _, cf) = compile(ir, "aarch64-apple-darwin");
    let UnwindInfo::CompactUnwindAt { prologue_offset, .. } = cf.unwind else {
        panic!("expected guard load live across call to shrink-wrap, got {:?}", cf.unwind);
    };
    let ws = words(&cf);
    let pro_idx = (prologue_offset / 4) as usize;
    assert!(is_prologue_stp(ws[pro_idx]));
    assert!(ws[..pro_idx].iter().all(|&w| !is_prologue_stp(w)));
    assert!(ws[..pro_idx].contains(&RET));
}
