//! Indirect sibling tail call (`call_indirect` in tail position) codegen tests
//! across Darwin, Linux, and Windows ARM64 targets.

use forge_codegen::{CodegenContext, CompiledFunction, Triple, UnwindInfo};
use forge_ir::parse::parse_module;

fn compile(triple: &str, ir: &str, name: &str) -> CompiledFunction {
    let m = parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
    let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap()
}

fn words(cf: &CompiledFunction) -> Vec<u32> {
    cf.code.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

fn is_br(w: u32) -> bool {
    w & 0xffff_fc1f == 0xd61f_0000
}

fn is_blr(w: u32) -> bool {
    w & 0xffff_fc1f == 0xd63f_0000
}

#[test]
fn leaf_indirect_tail_call_all_aarch64_platforms() {
    let ir = r#"
func @dispatch(i64, i64, i64) -> i8 zext export {
  sig0 = (i64, i64, i64) -> i8 zext
block0(ip: i64, sp: i64, acc: i64):
  k = iconst.i64 8
  next_ip = iadd ip, k
  fp = load.i64 next_ip
  r = call_indirect sig0, fp(next_ip, sp, acc)
  nn = nonnull.i8 r
  return nn
}
"#;
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let cf = compile(triple, ir, "dispatch");
        let w = words(&cf);
        assert!(w.iter().copied().any(is_br), "{triple}: expected br xN: {w:#x?}");
        assert!(!w.iter().copied().any(is_blr), "{triple}: unexpected blr xN: {w:#x?}");
    }
}

#[test]
fn callee_saved_target_preserved_across_epilogue_via_x16() {
    // `fp` is live across an earlier call, so regalloc places it in a
    // callee-saved register (x19..x28); emission must copy it into x16 before
    // `restore_frame()` and emit `br x16` (0xd61f_0200).
    let ir = r#"
decl @helper(i64) -> i64 import
func @saved_target(i64, i64) -> i64 export {
  ss0 = slot 4096 align 16
  sig0 = (i64, i64) -> i64
block0(fp: i64, x: i64):
  z = iconst.i64 0
  c = icmp eq x, z
  brif c, block1, block2
block1:
  p = stack_addr ss0
  store x, p
  return z
block2:
  y = call @helper(x)
  r = call_indirect sig0, fp(y, x)
  return r
}
"#;
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let cf = compile(triple, ir, "saved_target");
        let w = words(&cf);
        assert!(w.contains(&0xd61f_0200), "{triple}: expected br x16 after restore_frame: {w:#x?}");
        assert!(!w.iter().copied().any(is_blr), "{triple}: unexpected blr: {w:#x?}");
        if triple == "aarch64-pc-windows-msvc" {
            let UnwindInfo::WindowsArm64 { epilogues, .. } = &cf.unwind else {
                panic!("expected WindowsArm64 unwind info");
            };
            assert!(epilogues.len() >= 2, "expected both return and tail-call epilogues recorded: {epilogues:?}");
        }
    }
}

#[test]
fn escaping_stack_addr_prevents_indirect_tail_call() {
    let ir = r#"
func @escapes(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  sig0 = (i64, i64) -> i64
block0(fp: i64, x: i64):
  p = stack_addr ss0
  store x, p
  r = call_indirect sig0, fp(p, x)
  return r
}
"#;
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let cf = compile(triple, ir, "escapes");
        let w = words(&cf);
        assert!(w.iter().copied().any(is_blr), "{triple}: escaping stack_addr must keep blr: {w:#x?}");
        assert!(!w.iter().copied().any(is_br), "{triple}: escaping stack_addr must not emit br: {w:#x?}");
    }
}
