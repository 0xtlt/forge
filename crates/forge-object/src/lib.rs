//! # forge-object
//!
//! Writes relocatable object files from compiled functions and data
//! declarations. The entry point ([`write_object`]) is format-agnostic;
//! each binary format has its own module (Mach-O, ELF, COFF).
//!
//! Symbol names in Forge IR are C-level names (what rustc's `symbol_name`
//! returns); the writer adds the platform prefix (`_` on Mach-O), except
//! for verbatim names prefixed with `\x01` (LLVM/rustc `#[link_name = "\u{1}..."]`),
//! which emit the suffix literally without a platform prefix.

use forge_codegen::{BinaryFormat, CompiledFunction, RelocKind, RelocTarget, Triple};
use forge_ir::{FuncId, ModuleDecls};

mod codeview;
mod coff;
mod dwarf;
mod elf;
pub use elf::neutralize_unlinked_addrsig as neutralize_unlinked_elf_addrsig;
mod fold;
mod local_names;
mod macho;
mod symbols;

/// Splits a Forge IR symbol name into `(raw_name, is_verbatim)`.
///
/// Rust/LLVM marks verbatim object symbol names (such as `bindgen`'s
/// `#[link_name = "\u{1}__ZN..."]` on Mach-O or `"\u{1}_ZN..."` on ELF) with
/// a leading `\x01` byte. The marker is never part of the emitted object
/// symbol name, and suppresses the platform leading underscore on Mach-O.
#[inline]
pub(crate) fn parse_symbol_name(name: &str) -> (&str, bool) {
    match name.strip_prefix('\x01') {
        Some(raw) => (raw, true),
        None => (name, false),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectError(pub String);

impl std::fmt::Display for ObjectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "object writer: {}", self.0)
    }
}
impl std::error::Error for ObjectError {}

#[derive(Clone, Debug)]
pub struct ObjectOptions {
    /// Emit unwind tables (compact unwind on Mach-O, `.eh_frame` on ELF,
    /// `.pdata` / `.xdata` on COFF).
    pub unwind_info: bool,
    /// Identical code folding: functions with the same machine code share
    /// one body, and identical anonymous constants one copy (Mach-O,
    /// ELF, AMD64 COFF and WebAssembly; off for unoptimized builds, where
    /// every function keeps its own code).
    pub fold_identical: bool,
    /// Static relocation model (`-Crelocation-model=static`): relocated
    /// read-only data on ELF lives in `.rodata` rather than `.data.rel.ro`,
    /// since no dynamic relocations are applied at load time.
    pub static_reloc: bool,
    /// `-Zno-unique-section-names` (ELF): functions and data objects keep
    /// one section each, but the sections take the plain names (`.text`,
    /// `.rodata`, ...) rather than `.text.<name>`, which shrinks the section
    /// name table. Cold functions go to `.text.unlikely.`, as with LLVM.
    pub no_unique_section_names: bool,
    /// `-Zfunction-sections` (on unless disabled): every function and data
    /// object gets a section of its own, so `--gc-sections` and ICF work per
    /// symbol. Off, they share one section per kind (`.text`, `.rodata`,
    /// ...), as LLVM lays them out without `-ffunction-sections`. Mach-O is
    /// unaffected: subsections via symbols delimit functions in one
    /// `__text` either way.
    pub function_sections: bool,
}

impl Default for ObjectOptions {
    fn default() -> Self {
        ObjectOptions {
            unwind_info: false,
            fold_identical: false,
            static_reloc: false,
            no_unique_section_names: false,
            function_sections: true,
        }
    }
}

/// Cleanup-only tables contain a byte header and ULEB128 fields. Keep the
/// usual word alignment for tables that reference catch types.
fn lsda_align(table: &[u8]) -> u64 {
    if table.starts_with(&[0xff, 0xff, 0x01]) { 1 } else { 4 }
}

/// Pads an x86-64 executable section to `align` bytes with `int3` (`0xCC`) so
/// gaps between functions in a shared `.text` section never decode as
/// zero-byte `add [rax], al`.
pub(crate) fn pad_x86_text(obj: &mut object::write::Object<'_>, sec: object::write::SectionId, align: u64) {
    const INT3: [u8; 64] = [0xCC; 64];
    let align = align.max(1) as usize;
    let rem = obj.section_mut(sec).data().len() % align;
    if rem != 0 {
        let mut pad = align - rem;
        while pad > 0 {
            let chunk = pad.min(INT3.len());
            obj.append_section_data(sec, &INT3[..chunk], 1);
            pad -= chunk;
        }
    }
}

/// Writes an object file for `triple` containing the compiled `funcs` and
/// every data object defined in `decls`. Function declarations absent from
/// `funcs` become undefined (imported) symbols only when referenced;
/// unreferenced imports are not emitted.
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
    if triple.format != BinaryFormat::Wasm {
        check_bounds(triple, decls, funcs)?;
    }
    match triple.format {
        BinaryFormat::MachO => macho::write(triple, decls, funcs, opts),
        BinaryFormat::Elf => elf::write(triple, decls, funcs, opts),
        BinaryFormat::Coff => coff::write(triple, decls, funcs, opts),
        #[cfg(not(feature = "wasm"))]
        BinaryFormat::Wasm => Err(ObjectError("WebAssembly objects: forge-object was built without its `wasm` feature".into())),
        #[cfg(feature = "wasm")]
        BinaryFormat::Wasm => {
            let (fcanon, dcanon) = if opts.fold_identical {
                let tags = forge_wasm::object::func_type_tags(decls, funcs).map_err(ObjectError)?;
                fold::fold_identical_tagged(decls, funcs, true, &tags)
            } else {
                (Vec::new(), Vec::new())
            };
            let folding = opts.fold_identical.then_some(forge_wasm::object::Folding { funcs: &fcanon, datas: &dcanon });
            forge_wasm::object::write(triple, decls, funcs, folding).map_err(ObjectError)
        }
    }
}

/// Rejects input that would make a writer index out of bounds (and panic),
/// or emit an object whose relocations patch bytes outside their section:
/// function and data ids must name declarations, and every relocated field
/// must lie inside its function's code or its data object's bytes.
fn check_bounds(triple: &Triple, decls: &ModuleDecls, funcs: &[(FuncId, CompiledFunction)]) -> Result<(), ObjectError> {
    let func_ok = |f: FuncId| f.index() < decls.funcs.len();
    let data_ok = |d: forge_ir::DataId| d.index() < decls.datas.len();
    let inside = |offset: u32, width: u64, len: usize| u64::from(offset) + width <= len as u64;
    for (id, cf) in funcs {
        if !func_ok(*id) {
            return Err(ObjectError(format!("compiled function {} is not declared", id.index())));
        }
        let name = &decls.func(*id).name;
        for table in &cf.jump_tables {
            if triple.format != BinaryFormat::Elf || triple.arch != forge_codegen::Arch::X86_64 {
                return Err(ObjectError(format!("{name}: out-of-line jump tables require x86-64 ELF")));
            }
            if !inside(table.lea, 4, cf.code.len()) || table.targets.iter().any(|&t| !inside(t, 1, cf.code.len())) {
                return Err(ObjectError(format!("{name}: jump table reference outside the function")));
            }
        }
        for r in &cf.relocs {
            let width = if r.kind == RelocKind::Abs64 { 8 } else { 4 };
            if !inside(r.offset, width, cf.code.len()) {
                return Err(ObjectError(format!("{name}: relocation at {:#x} is outside the function ({} bytes)", r.offset, cf.code.len())));
            }
            let target_ok = match r.target {
                RelocTarget::Func(f) => func_ok(f),
                RelocTarget::Data(d) => data_ok(d),
                _ => true,
            };
            if !target_ok {
                return Err(ObjectError(format!("{name}: relocation at {:#x} names an undeclared symbol", r.offset)));
            }
        }
    }
    for d in &decls.datas {
        for r in &d.relocs {
            if !inside(r.offset, 8, d.bytes.len()) {
                return Err(ObjectError(format!("{}: relocation at {:#x} is outside the data ({} bytes)", d.name, r.offset, d.bytes.len())));
            }
            let target_ok = match r.target {
                forge_ir::Symbol::Func(f) => func_ok(f),
                forge_ir::Symbol::Data(t) => data_ok(t),
            };
            if !target_ok {
                return Err(ObjectError(format!("{}: relocation at {:#x} names an undeclared symbol", d.name, r.offset)));
            }
        }
    }
    for alias in &decls.data_aliases {
        if !data_ok(alias.target) {
            return Err(ObjectError(format!("{}: data alias names an undeclared target", alias.name)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod wasm_tests {
    use super::*;

    /// (section id, payload) of every section of a Wasm module.
    fn sections(b: &[u8]) -> Vec<(u8, &[u8])> {
        let uleb = |i: &mut usize| {
            let (mut v, mut shift) = (0u32, 0);
            loop {
                let byte = b[*i];
                *i += 1;
                v |= u32::from(byte & 0x7F) << shift;
                if byte & 0x80 == 0 {
                    return v as usize;
                }
                shift += 7;
            }
        };
        let mut out = Vec::new();
        let mut i = 8;
        while i < b.len() {
            let id = b[i];
            i += 1;
            let n = uleb(&mut i);
            out.push((id, &b[i..i + n]));
            i += n;
        }
        out
    }

    fn count(b: &[u8], id: u8) -> u8 {
        sections(b).iter().find(|s| s.0 == id).map_or(0, |s| s.1[0])
    }

    #[test]
    fn wasm_identical_functions_and_constants_fold() {
        let ir = r#"ptr32
data @__forge_alloc.0 local rodata align 1 = "hi\00"
data @__forge_alloc.1 local rodata align 1 = "hi\00"
func @a(i32) -> i32 local noinline {
block0(x: i32):
  p = symbol_addr @__forge_alloc.0
  c = load.i8 p
  d = uext.i32 c
  r = iadd x, d
  return r
}
func @b(i32) -> i32 local noinline {
block0(x: i32):
  p = symbol_addr @__forge_alloc.1
  c = load.i8 p
  d = uext.i32 c
  r = iadd x, d
  return r
}
func @c(i32) -> i32 export {
block0(x: i32):
  p = symbol_addr @__forge_alloc.1
  c = load.i8 p
  d = uext.i32 c
  r = iadd x, d
  return r
}
func @wide(i32) -> i64 local noinline {
block0(x: i32):
  p = symbol_addr @__forge_alloc.0
  c = load.i8 p
  d = uext.i32 c
  r = iadd x, d
  w = uext.i64 r
  return w
}
func @main(i32) -> i32 export {
block0(x: i32):
  y = call @a(x)
  z = call @b(y)
  w = call @c(z)
  v = call @wide(w)
  t = trunc.i32 v
  return t
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
        let funcs: Vec<_> = m.defined_funcs().map(|(id, f)| (id, forge_wasm::lower::compile_function(&m.decls, f).unwrap())).collect();
        let write = |fold| write_object(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: false, fold_identical: fold, ..Default::default() }).unwrap();
        let (plain, folded) = (write(false), write(true));
        // `a`, `b` and `c` are one body (`c` an alias symbol of it), and
        // the two constants one segment; `wide` differs by its type only.
        assert_eq!((count(&plain, 10), count(&plain, 11)), (5, 2));
        assert_eq!((count(&folded, 10), count(&folded, 11)), (3, 1));
        assert!(folded.len() < plain.len());
        // The exported alias keeps its name.
        assert!(folded.windows(2).any(|w| w == [1, b'c']));
    }
}
