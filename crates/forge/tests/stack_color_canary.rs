//! `-Z stack-protector=basic` after stack coloring: a byte buffer keeps its canary when it shares storage or sits beside a word slot.

use forge_codegen::{CodegenContext, LibCall, RelocTarget, Triple};
use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;

fn ir(extra: &str) -> String {
    format!(
        r#"
decl @use(ptr) import
func @f() export {{
  stack_protector basic
  ss0 = slot 4096 align 1
  ss1 = slot 4096 align 8
  ss2 = slot 4096 align 1
block0:
  lifetime_start ss0
  a = stack_addr ss0
  call @use(a)
  lifetime_end ss0
  lifetime_start ss1
  b = stack_addr ss1
  call @use(b)
  lifetime_end ss1
{extra}
  return
}}
"#
    )
}

fn checks_canary(src: &str) -> bool {
    let mut m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    forge_opt::optimize_module(&mut m, forge_opt::OptLevel::O3);
    verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == "f").unwrap();
    assert!(f.layout_insts().all(|(_, i)| !f.inst(i).is_lifetime_marker()), "markers left after O3");
    assert!(forge_codegen::stack_protect::needs_canary(f));
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    cf.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::StackChkFail))
}

#[test]
fn basic_buffer_beside_a_disjoint_word_slot_keeps_its_canary() {
    assert!(checks_canary(&ir("")));
}

#[test]
fn colored_basic_buffers_keep_their_canary() {
    assert!(checks_canary(&ir("  lifetime_start ss2\n  c = stack_addr ss2\n  call @use(c)\n  lifetime_end ss2")));
}
