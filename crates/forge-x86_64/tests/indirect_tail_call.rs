//! Indirect sibling tail call (`call_indirect` in tail position) codegen tests
//! across SysV and Win64 targets.

use forge_codegen::{CodegenContext, CompiledFunction, Triple};
use forge_ir::parse::parse_module;

fn compile(triple: &str, ir: &str, name: &str) -> CompiledFunction {
    let m = parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap()
}

/// True if `code` contains an indirect `jmp *%r64` (`FF /4`, mod=11).
fn has_jmp_reg(code: &[u8]) -> bool {
    code.windows(2).any(|w| w[0] == 0xff && (w[1] & 0xf8) == 0xe0)
}

/// True if `code` contains an indirect `call *%r64` (`FF /2`, mod=11).
fn has_call_reg(code: &[u8]) -> bool {
    code.windows(2).any(|w| w[0] == 0xff && (w[1] & 0xf8) == 0xd0)
}

/// True if `code` ends with `jmp *%r11` (`41 FF E3` on SysV or `49 FF E3` on Win64).
fn ends_with_jmp_r11(code: &[u8]) -> bool {
    code.len() >= 3 && (code[code.len() - 3] == 0x41 || code[code.len() - 3] == 0x49)
        && code[code.len() - 2] == 0xff
        && code[code.len() - 1] == 0xe3
}

/// True if `code` ends with Win64 `rex64 jmp *%r` (`48/49 FF E0..E7`).
fn ends_with_win64_jmp_reg(code: &[u8]) -> bool {
    code.len() >= 3
        && (code[code.len() - 3] == 0x48 || code[code.len() - 3] == 0x49)
        && code[code.len() - 2] == 0xff
        && (code[code.len() - 1] & 0xf8) == 0xe0
}

#[test]
fn leaf_indirect_tail_call_sysv_and_win64() {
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
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
        let cf = compile(triple, ir, "dispatch");
        assert!(has_jmp_reg(&cf.code), "{triple}: expected jmp *%r: {:02x?}", cf.code);
        assert!(!has_call_reg(&cf.code), "{triple}: unexpected call *%r: {:02x?}", cf.code);
    }

    let win = compile("x86_64-pc-windows-msvc", ir, "dispatch");
    assert!(ends_with_win64_jmp_reg(&win.code), "win64: expected rex64 jmp *%r: {:02x?}", win.code);
    assert!(!has_call_reg(&win.code), "win64: unexpected call *%r: {:02x?}", win.code);
}

#[test]
fn callee_saved_target_preserved_across_epilogue_via_r11() {
    // `fp` is live across an earlier call, so regalloc places it in a
    // callee-saved register; emission must copy it to `r11` before `epilogue()`
    // restores callee-saved registers and emit `jmp *%r11`.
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
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let cf = compile(triple, ir, "saved_target");
        assert!(has_jmp_reg(&cf.code), "{triple}: expected jmp *%r: {:02x?}", cf.code);
        assert!(!has_call_reg(&cf.code), "{triple}: unexpected call *%r: {:02x?}", cf.code);
        assert!(ends_with_jmp_r11(&cf.code), "{triple}: callee-saved target should be copied to r11 before epilogue: {:02x?}", cf.code);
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
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
        let cf = compile(triple, ir, "escapes");
        assert!(has_call_reg(&cf.code), "{triple}: escaping stack_addr must keep call *%r: {:02x?}", cf.code);
        assert!(!has_jmp_reg(&cf.code), "{triple}: escaping stack_addr must not emit jmp *%r: {:02x?}", cf.code);
    }
}

#[test]
fn win64_v128_arg_rejects_indirect_tail_call() {
    let ir = r#"
func @v128_tail(i64, v128) -> v128 export {
  sig0 = (v128) -> v128
block0(fp: i64, v: v128):
  r = call_indirect sig0, fp(v)
  return r
}
"#;
    let win = compile("x86_64-pc-windows-msvc", ir, "v128_tail");
    assert!(has_call_reg(&win.code), "win64 v128 indirect call must not tail-call: {:02x?}", win.code);
    assert!(!has_jmp_reg(&win.code), "win64 v128 indirect call must not emit jmp *%r: {:02x?}", win.code);
}
