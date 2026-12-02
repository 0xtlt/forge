//! Functions compiled from IR and the instructions to count in them
//! (shared by `narrow_peephole.rs` and `narrow_peephole_off.rs`).

use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

/// The machine code of the single function of `ir`, as words.
pub fn compile(ir: &str) -> Vec<u32> {
    let m = parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    assert!(cf.relocs.is_empty(), "the code must run as it is: {ir}");
    cf.code.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

/// `uxtb w, w` (`ubfm w, w, #0, #7`).
pub fn is_uxtb(w: u32) -> bool {
    w & 0xffff_fc00 == 0x5300_1c00
}

/// `uxth w, w` (`ubfm w, w, #0, #15`).
pub fn is_uxth(w: u32) -> bool {
    w & 0xffff_fc00 == 0x5300_3c00
}

/// `tbz` / `tbnz`.
pub fn is_tbz(w: u32) -> bool {
    w & 0x7e00_0000 == 0x3600_0000
}

/// `cbz` / `cbnz`.
pub fn is_cbz(w: u32) -> bool {
    w & 0x7e00_0000 == 0x3400_0000
}

/// `and w/x, w/x, #imm` (not `ands`).
pub fn is_and_imm(w: u32) -> bool {
    w & 0x7f80_0000 == 0x1200_0000
}

/// The bytes a store of the zero register writes (`strb`/`strh`/`str`,
/// scaled or unscaled, or `stp` of two), if `w` is one.
pub fn zero_store_bytes(w: u32) -> Option<u32> {
    if w & 31 != 31 {
        return None;
    }
    let scaled = w & 0x3fc0_0000 == 0x3900_0000;
    let unscaled = w & 0x3fe0_0c00 == 0x3800_0000;
    if scaled || unscaled {
        return Some(1 << (w >> 30));
    }
    // stp (signed offset) of wzr, wzr / xzr, xzr.
    if w & 0x7fc0_0000 == 0x2900_0000 && (w >> 10) & 31 == 31 {
        return Some(if w >> 31 == 1 { 16 } else { 8 });
    }
    None
}

pub fn count(w: &[u32], f: impl Fn(u32) -> bool) -> usize {
    w.iter().filter(|&&w| f(w)).count()
}

pub fn zero_stores(w: &[u32]) -> Vec<u32> {
    w.iter().filter_map(|&w| zero_store_bytes(w)).collect()
}
