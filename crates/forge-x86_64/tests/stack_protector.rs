//! Stack protector (`stack_protector` function attribute): the shape of
//! the canary code. Execution tests (normal returns, and an overflow that
//! must end in `__stack_chk_fail`) are in `crates/forge/tests/e2e_stack_protector.rs`
//! (x86-64 under Rosetta 2 on Apple silicon).

use forge_codegen::{CodegenContext, CompiledFunction, LibCall, RelocKind, RelocTarget, Triple};
use forge_ir::parse::parse_module;

fn compile(triple: &str, ir: &str, name: &str) -> CompiledFunction {
    let m = parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap()
}

fn relocs_to(cf: &CompiledFunction, lc: LibCall) -> Vec<RelocKind> {
    cf.relocs.iter().filter(|r| r.target == RelocTarget::LibCall(lc)).map(|r| r.kind).collect()
}

/// Positions of `mov r64, qword ptr fs:[0x28]`.
fn fs_guard_loads(code: &[u8]) -> Vec<usize> {
    (0..code.len().saturating_sub(8))
        .filter(|&i| {
            code[i] == 0x64
                && code[i + 1] & 0xfb == 0x48
                && code[i + 2] == 0x8b
                && code[i + 3] & 0xc7 == 0x04
                && code[i + 4] == 0x25
                && code[i + 5..i + 9] == [0x28, 0, 0, 0]
        })
        .collect()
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

/// The opcode byte before a rel32 call/jump field: `0xe8` (call) or
/// `0xe9` (jmp), also for `call`/`jmp [rip + target@GOTPCREL]`.
fn branch_opcode(cf: &CompiledFunction, target: RelocTarget) -> Vec<u8> {
    cf.relocs
        .iter()
        .filter(|r| r.target == target)
        .filter_map(|r| {
            let at = r.offset as usize;
            match (r.kind, &cf.code[at - 2..at]) {
                (RelocKind::X86CallPc32, &[_, op]) => Some(op),
                (RelocKind::X86GotPcRel32, &[0xff, 0x15]) => Some(0xe8),
                (RelocKind::X86GotPcRel32, &[0xff, 0x25]) => Some(0xe9),
                _ => None,
            }
        })
        .collect()
}

#[test]
fn linux_reads_the_guard_from_the_thread_control_block() {
    let cf = compile("x86_64-unknown-linux-gnu", &buffer_ir("strong"), "buf");
    assert_eq!(fs_guard_loads(&cf.code).len(), 2, "prologue and epilogue load %fs:0x28");
    assert!(relocs_to(&cf, LibCall::StackChkGuard).is_empty());
    assert_eq!(branch_opcode(&cf, RelocTarget::LibCall(LibCall::StackChkFail)), [0xe8], "call __stack_chk_fail");
    // The canary is stored with `mov [rbp - d8], r` right above the buffer:
    // the frame holds the buffer (32 bytes) and the canary; the canary is
    // the slot closest to rbp.
    let store = cf
        .code
        .windows(4)
        .position(|w| w[0] & 0xfb == 0x48 && w[1] == 0x89 && w[2] & 0xc7 == 0x45)
        .expect("mov [rbp + d8], r64");
    let canary = cf.code[store + 3] as i8;
    let buffer = cf.code.windows(4).find(|w| w[0] & 0xfb == 0x48 && w[1] == 0x8d && w[2] & 0xc7 == 0x45).expect("lea r64, [rbp + d8]")[3] as i8;
    assert!(canary >= buffer + 32, "canary at rbp{canary} above the buffer at rbp{buffer}");
    assert!(canary < 0);
}

#[test]
fn darwin_loads_the_guard_through_the_got() {
    let cf = compile("x86_64-apple-darwin", &buffer_ir("all"), "buf");
    assert!(fs_guard_loads(&cf.code).is_empty());
    assert_eq!(relocs_to(&cf, LibCall::StackChkGuard), [RelocKind::X86GotPcRel32, RelocKind::X86GotPcRel32]);
    assert_eq!(branch_opcode(&cf, RelocTarget::LibCall(LibCall::StackChkFail)), [0xe8]);
}

#[test]
fn windows_msvc_uses_the_security_cookie() {
    let cf = compile("x86_64-pc-windows-msvc", &buffer_ir("all"), "buf");
    assert!(fs_guard_loads(&cf.code).is_empty());
    assert_eq!(relocs_to(&cf, LibCall::SecurityCookie), [RelocKind::X86PcRel32, RelocKind::X86PcRel32]);
    assert_eq!(branch_opcode(&cf, RelocTarget::LibCall(LibCall::SecurityCheckCookie)), [0xe8]);
    assert!(relocs_to(&cf, LibCall::StackChkFail).is_empty());
    // MinGW: `__stack_chk_guard` / `__stack_chk_fail` from its runtime.
    let gnu = compile("x86_64-pc-windows-gnu", &buffer_ir("all"), "buf");
    assert_eq!(relocs_to(&gnu, LibCall::StackChkGuard), [RelocKind::X86PcRel32, RelocKind::X86PcRel32]);
    assert_eq!(branch_opcode(&gnu, RelocTarget::LibCall(LibCall::StackChkFail)), [0xe8]);
}

#[test]
fn unprotected_functions_are_unchanged() {
    let cf = compile("x86_64-unknown-linux-gnu", &buffer_ir("none"), "buf");
    assert!(fs_guard_loads(&cf.code).is_empty());
    assert!(cf.relocs.iter().all(|r| !matches!(r.target, RelocTarget::LibCall(_))));
}

#[test]
fn protection_turns_tail_calls_into_calls() {
    let ir = |mode: &str| format!("decl @g(i64) -> i64 import\nfunc @t(i64) -> i64 export {{\n  stack_protector {mode}\nblock0(v0: i64):\n  v1 = call @g(v0)\n  return v1\n}}\n");
    let g = RelocTarget::Func(forge_ir::FuncId(0));
    assert_eq!(branch_opcode(&compile("x86_64-unknown-linux-gnu", &ir("none"), "t"), g), [0xe9], "jmp g");
    let cf = compile("x86_64-unknown-linux-gnu", &ir("all"), "t");
    assert_eq!(branch_opcode(&cf, g), [0xe8], "call g: the canary is checked after it returns");
    assert_eq!(fs_guard_loads(&cf.code).len(), 2);
}

#[test]
fn protection_turns_indirect_tail_calls_into_calls() {
    let ir = |mode: &str| {
        format!(
            "func @t(i64, i64) -> i64 export {{\n  stack_protector {mode}\n  sig0 = (i64) -> i64\nblock0(fp: i64, x: i64):\n  v1 = call_indirect sig0, fp(x)\n  return v1\n}}\n"
        )
    };
    let has_ff_modrm = |code: &[u8], reg_op: u8| {
        code.windows(2).any(|w| w[0] == 0xff && (w[1] & 0xf8) == (0xc0 | (reg_op << 3)))
    };
    let unprot = compile("x86_64-unknown-linux-gnu", &ir("none"), "t");
    assert!(has_ff_modrm(&unprot.code, 4), "unprotected should emit jmp *%r: {:02x?}", unprot.code);
    assert!(!has_ff_modrm(&unprot.code, 2), "unprotected should not emit call *%r: {:02x?}", unprot.code);
    let prot = compile("x86_64-unknown-linux-gnu", &ir("all"), "t");
    assert!(has_ff_modrm(&prot.code, 2), "protected must emit call *%r so canary runs: {:02x?}", prot.code);
    assert!(!has_ff_modrm(&prot.code, 4), "protected must not emit jmp *%r: {:02x?}", prot.code);
    assert_eq!(fs_guard_loads(&prot.code).len(), 2);
}
