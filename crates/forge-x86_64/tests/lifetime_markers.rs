//! Lifetime markers lower to nothing: a marked body compiles to the same code as the unmarked one.

use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

const MARKED: &str = r#"
decl @use(ptr) import

func @f(i64) export {
  ss0 = slot 4096 align 8
  ss1 = slot 64 align 16
block0(n: i64):
  lifetime_start ss0
  p = stack_addr ss0
  call @use(p)
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  lifetime_start ss1
  q = stack_addr ss1
  call @use(q)
  lifetime_end ss1
  one = iconst.i64 1
  j = iadd i, one
  c = icmp ult j, n
  brif c, block1(j), block2
block2:
  call @use(p)
  lifetime_end ss0
  return
}
"#;

fn code(triple: &str, ir: &str) -> Vec<u8> {
    let m = parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap().code
}

#[test]
fn lifetime_markers_emit_no_code() {
    let unmarked: String = MARKED.lines().filter(|l| !l.trim_start().starts_with("lifetime_")).map(|l| format!("{l}\n")).collect();
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
        assert_eq!(code(triple, MARKED), code(triple, &unmarked), "{triple}");
    }
}
