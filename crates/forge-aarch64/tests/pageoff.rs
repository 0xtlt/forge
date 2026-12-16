use forge_codegen::{CodegenContext, RelocKind, Triple};
use forge_ir::parse::parse_module;

#[test]
fn page_offset_load_respects_access_alignment() {
    for (align, offset, folded) in [(8, 8, true), (8, 1, false), (1, 0, false)] {
        let ir = format!(
            "data @buf local data align {align} zero 24\n\
             func @get() -> i64 export {{\nblock0:\n  v0 = symbol_addr @buf\n  v1 = load.i64 v0+{offset}\n  return v1\n}}"
        );
        let m = parse_module(&ir).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
        let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
        let reloc = cf.relocs.iter().find(|r| r.kind == RelocKind::Arm64PageOff12).unwrap();
        let at = reloc.offset as usize;
        let w = u32::from_le_bytes(cf.code[at..at + 4].try_into().unwrap());
        assert_eq!(w & 0xffc0_0000 == 0xf940_0000, folded);
        assert_eq!(reloc.addend, if folded { offset } else { 0 });
    }
}
