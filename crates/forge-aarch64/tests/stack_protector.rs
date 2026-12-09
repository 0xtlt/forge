//! Stack protector (`stack_protector` function attribute): the shape of
//! the canary code. Execution tests (normal returns, and an overflow that
//! must end in `__stack_chk_fail`) are in `crates/forge/tests/e2e_stack_protector.rs`.

use forge_codegen::{CodegenContext, CompiledFunction, LibCall, RelocKind, RelocTarget, Triple};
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

fn relocs_to(cf: &CompiledFunction, lc: LibCall) -> Vec<RelocKind> {
    cf.relocs.iter().filter(|r| r.target == RelocTarget::LibCall(lc)).map(|r| r.kind).collect()
}

/// `str xt, [sp, #imm]` offsets (unsigned-offset form).
fn sp_stores(cf: &CompiledFunction) -> Vec<u32> {
    words(cf).into_iter().filter(|w| w & 0xffc0_03e0 == 0xf900_03e0).map(|w| (w >> 10 & 0xfff) * 8).collect()
}

/// A 32-byte byte buffer handed to a callee, and a call in tail position.
fn buffer_ir(mode: &str) -> String {
    format!(
        "decl @fill(i64, i64) import
decl @g(i64) -> i64 import
func @buf(i64) -> i64 export {{
  stack_protector {mode}
  ss0 = slot 32 align 1
block0(v0: i64):
  v1 = stack_addr ss0
  call @fill(v1, v0)
  v2 = call @g(v0)
  return v2
}}
"
    )
}

#[test]
fn darwin_canary_sits_above_the_buffer_and_is_checked_before_return() {
    let cf = compile("aarch64-apple-darwin", &buffer_ir("strong"), "buf");
    // Prologue and epilogue each load ___stack_chk_guard through the GOT.
    let guard = relocs_to(&cf, LibCall::StackChkGuard);
    assert_eq!(guard, [RelocKind::Arm64GotPage21, RelocKind::Arm64GotPageOff12, RelocKind::Arm64GotPage21, RelocKind::Arm64GotPageOff12]);
    // One cold call of the failure handler, a `bl`.
    let fail: Vec<_> = cf.relocs.iter().filter(|r| r.target == RelocTarget::LibCall(LibCall::StackChkFail)).collect();
    assert_eq!(fail.len(), 1);
    assert_eq!(fail[0].kind, RelocKind::Arm64Call26);
    let w = words(&cf);
    assert_eq!(w[fail[0].offset as usize / 4] & 0xfc00_0000, 0x9400_0000, "bl __stack_chk_fail");
    // The canary is stored right above the 32-byte buffer (sp + 0..32).
    assert_eq!(sp_stores(&cf), [32]);
    // `b.ne` to the failure call.
    let bne = w.iter().position(|&x| x & 0xff00_001f == 0x5400_0001).expect("b.ne");
    let imm19 = ((w[bne] >> 5 & 0x7ffff) << 13) as i32 >> 13;
    assert_eq!((bne as i32 + imm19) * 4, fail[0].offset as i32);
    assert!(w.contains(&0xd65f_03c0), "ret");
}

#[test]
fn protection_turns_tail_calls_into_calls() {
    let ir = |mode: &str| format!("decl @g(i64) -> i64 import\nfunc @t(i64) -> i64 export {{\n  stack_protector {mode}\nblock0(v0: i64):\n  v1 = call @g(v0)\n  return v1\n}}\n");
    let call_word = |cf: &CompiledFunction| {
        let r = cf.relocs.iter().find(|r| matches!(r.target, RelocTarget::Func(id) if id.0 == 0)).unwrap();
        words(cf)[r.offset as usize / 4] & 0xfc00_0000
    };
    assert_eq!(call_word(&compile("aarch64-apple-darwin", &ir("none"), "t")), 0x1400_0000, "b g");
    let cf = compile("aarch64-apple-darwin", &ir("all"), "t");
    assert_eq!(call_word(&cf), 0x9400_0000, "bl g: the canary is checked after it returns");
    assert_eq!(relocs_to(&cf, LibCall::StackChkFail).len(), 1);
}

#[test]
fn protection_turns_indirect_tail_calls_into_calls() {
    let ir = |mode: &str| {
        format!(
            "func @t(i64, i64) -> i64 export {{\n  stack_protector {mode}\n  sig0 = (i64) -> i64\nblock0(fp: i64, x: i64):\n  v1 = call_indirect sig0, fp(x)\n  return v1\n}}\n"
        )
    };
    let unprot = compile("aarch64-apple-darwin", &ir("none"), "t");
    assert!(words(&unprot).iter().any(|&w| w & 0xffff_fc1f == 0xd61f_0000), "unprotected should emit br");
    assert!(!words(&unprot).iter().any(|&w| w & 0xffff_fc1f == 0xd63f_0000), "unprotected should not emit blr");
    let prot = compile("aarch64-apple-darwin", &ir("all"), "t");
    assert!(words(&prot).iter().any(|&w| w & 0xffff_fc1f == 0xd63f_0000), "protected must emit blr so canary runs");
    assert!(!words(&prot).iter().any(|&w| w & 0xffff_fc1f == 0xd61f_0000), "protected must not emit br");
    assert_eq!(relocs_to(&prot, LibCall::StackChkFail).len(), 1);
}

#[test]
fn linux_uses_the_got_guard_and_windows_the_security_cookie() {
    let linux = compile("aarch64-unknown-linux-gnu", &buffer_ir("all"), "buf");
    assert_eq!(relocs_to(&linux, LibCall::StackChkGuard).len(), 4);
    assert!(relocs_to(&linux, LibCall::StackChkGuard).iter().all(|k| matches!(k, RelocKind::Arm64GotPage21 | RelocKind::Arm64GotPageOff12)));
    assert_eq!(relocs_to(&linux, LibCall::StackChkFail), [RelocKind::Arm64Call26]);

    let win = compile("aarch64-pc-windows-msvc", &buffer_ir("all"), "buf");
    assert!(relocs_to(&win, LibCall::StackChkGuard).is_empty());
    let cookie = relocs_to(&win, LibCall::SecurityCookie);
    assert!(!cookie.is_empty() && cookie.iter().all(|k| !matches!(k, RelocKind::Arm64GotPage21 | RelocKind::Arm64GotPageOff12)));
    assert_eq!(relocs_to(&win, LibCall::SecurityCheckCookie), [RelocKind::Arm64Call26]);
    assert!(relocs_to(&win, LibCall::StackChkFail).is_empty());
}

#[test]
fn modes_select_functions() {
    let protected = |ir: &str, name: &str| !relocs_to(&compile("aarch64-apple-darwin", ir, name), LibCall::StackChkFail).is_empty();
    assert!(!protected(&buffer_ir("none"), "buf"));
    assert!(protected(&buffer_ir("basic"), "buf"));
    assert!(protected(&buffer_ir("strong"), "buf"));
    // `basic` wants a byte buffer; `strong` takes any stack slot.
    let word_slot = |mode: &str| {
        format!(
            "decl @fill(i64, i64) import
func @w(i64) -> i64 export {{
  stack_protector {mode}
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  call @fill(v1, v0)
  v2 = load.i64 v1
  return v2
}}
"
        )
    };
    assert!(!protected(&word_slot("basic"), "w"));
    assert!(protected(&word_slot("strong"), "w"));
    // `all` also protects a leaf without stack slots (which then gets a
    // frame for its canary).
    let leaf = |mode: &str| format!("func @leaf(i64) -> i64 export {{\n  stack_protector {mode}\nblock0(v0: i64):\n  v1 = iadd v0, v0\n  return v1\n}}\n");
    assert!(!protected(&leaf("strong"), "leaf"));
    let cf = compile("aarch64-apple-darwin", &leaf("all"), "leaf");
    assert_eq!(relocs_to(&cf, LibCall::StackChkFail).len(), 1);
    assert_eq!(words(&cf)[0], 0xa9bf_7bfd, "stp x29, x30, [sp, #-16]!");
    // Unprotected, the same leaf has no frame at all.
    let plain = compile("aarch64-apple-darwin", &leaf("none"), "leaf");
    assert!(plain.relocs.is_empty());
    assert_eq!(words(&plain).len(), 2);
}

#[test]
fn every_return_is_checked() {
    let ir = "func @pick(i64) -> i64 export {
  stack_protector all
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = icmp slt v0, v1
  brif v2, block1, block2
block1:
  v3 = iconst.i64 1
  return v3
block2:
  return v0
}
";
    let cf = compile("aarch64-apple-darwin", ir, "pick");
    // Prologue + one guard load per return (each two GOT relocations),
    // whatever the backend merges afterwards.
    assert!(relocs_to(&cf, LibCall::StackChkGuard).len() >= 4);
    assert_eq!(relocs_to(&cf, LibCall::StackChkFail).len(), 1, "one shared failure block");
}
