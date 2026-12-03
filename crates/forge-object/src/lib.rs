//! # forge-object
//!
//! Writes relocatable object files from compiled functions and data
//! declarations. The entry point ([`write_object`]) is format-agnostic;
//! each binary format has its own module (Mach-O, ELF, COFF).
//!
//! Symbol names in Forge IR are C-level names (what rustc's `symbol_name`
//! returns); the writer adds the platform prefix (`_` on Mach-O).

use forge_codegen::{BinaryFormat, CompiledFunction, Triple};
use forge_ir::{FuncId, ModuleDecls};

mod coff;
mod dwarf;
mod elf;
mod fold;
mod local_names;
mod macho;
mod symbols;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectError(pub String);

impl std::fmt::Display for ObjectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "object writer: {}", self.0)
    }
}
impl std::error::Error for ObjectError {}

#[derive(Clone, Debug, Default)]
pub struct ObjectOptions {
    /// Emit unwind tables (compact unwind on Mach-O, `.eh_frame` on ELF,
    /// `.pdata` / `.xdata` on COFF).
    pub unwind_info: bool,
    /// Identical code folding: functions with the same machine code share
    /// one body, and identical anonymous constants one copy (Mach-O and
    /// ELF; off for unoptimized builds, where every function keeps its own
    /// code).
    pub fold_identical: bool,
}

/// Cleanup-only tables contain a byte header and ULEB128 fields. Keep the
/// usual word alignment for tables that reference catch types.
fn lsda_align(table: &[u8]) -> u64 {
    if table.starts_with(&[0xff, 0xff, 0x01]) { 1 } else { 4 }
}

/// Writes an object file for `triple` containing the compiled `funcs` and
/// every data object defined in `decls`. Functions declared in `decls` but
/// not present in `funcs` become undefined (imported) symbols.
pub fn write_object(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    if !matches!(triple.format, BinaryFormat::Elf | BinaryFormat::Wasm)
        && (decls.funcs.iter().any(|f| f.linkage == forge_ir::Linkage::WeakImport)
            || decls.datas.iter().any(|d| d.linkage == forge_ir::Linkage::WeakImport))
    {
        return Err(ObjectError(format!("weak imports require ELF or Wasm (target format {:?})", triple.format)));
    }
    match triple.format {
        BinaryFormat::MachO => macho::write(triple, decls, funcs, opts),
        BinaryFormat::Elf => elf::write(triple, decls, funcs, opts),
        BinaryFormat::Coff => coff::write(triple, decls, funcs, opts),
        BinaryFormat::Wasm => forge_wasm::object::write(triple, decls, funcs).map_err(ObjectError),
    }
}
