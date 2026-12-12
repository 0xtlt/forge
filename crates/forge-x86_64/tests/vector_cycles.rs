//! Parallel-move cycles of vectors on x86-64: through the SSE scratch
//! register, not a spill slot.

use forge_codegen::{CompiledFunction, Triple};

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

fn count(code: &[u8], bytes: &[u8]) -> usize {
    code.windows(bytes.len()).filter(|w| *w == bytes).count()
}

/// Two vectors that trade places on every iteration (a loop-carried
/// swap), then a difference that tells them apart.
const SWAP: &str = r#"
func @swap(v128, v128, i64) -> v128 export {
block0(a: v128, b: v128, n: i64):
  z = iconst.i64 0
  jump block1(z, a, b)
block1(i: i64, x: v128, y: v128):
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, y, x), block2
block2:
  r = visub.i32x4 x, y
  return r
}
"#;

#[test]
fn vector_swap_rotates_through_the_sse_scratch_register() {
    let code = compile(SWAP).code;
    // No frame and no spill: no `movups`/`movaps` store, no `sub rsp`.
    assert_eq!(count(&code, &[0x0f, 0x11]) + count(&code, &[0x0f, 0x29]), 0, "vector store: {code:02x?}");
    assert_eq!(count(&code, &[0x48, 0x83, 0xec]), 0, "sub rsp: {code:02x?}");
    // `movaps xmm15, x` (REX.R) and `movaps y, xmm15` (REX.B).
    assert!(count(&code, &[0x44, 0x0f, 0x28]) >= 1, "save to xmm15: {code:02x?}");
    assert!(count(&code, &[0x41, 0x0f, 0x28]) >= 1, "restore from xmm15: {code:02x?}");
}
