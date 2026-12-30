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
mod constants;
mod coff;
mod dwarf;
mod elf;
mod relro;
pub use relro::coalesce_elf_relro;
pub use elf::neutralize_unlinked_addrsig as neutralize_unlinked_elf_addrsig;
mod fold;
pub use fold::share_bodies;
mod local_names;
mod macho;
mod payload;
mod retention;
pub use payload::read_ir_payload;
mod symbols;

/// Minimum work-item count before dispatching parallel object-emission tasks.
pub(crate) const PAR_THRESHOLD: usize = 256;

#[cfg(test)]
thread_local! {
    static FORCE_SINGLE_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Number of worker threads to use for `items` independent object-emission work
/// items (returns `1` below `threshold` or when running single-threaded).
#[inline]
pub(crate) fn parallel_limit(items: usize, threshold: usize) -> usize {
    #[cfg(test)]
    if FORCE_SINGLE_THREAD.with(|f| f.get()) {
        return 1;
    }
    if items < threshold {
        return 1;
    }
    let lim = forge_ir::threads::limit();
    if lim <= 1 {
        return 1;
    }
    lim.min((items / (threshold / 2).max(1)).max(1))
}

/// Runs `f(chunk_idx, start..end)` across chunks of `0..total` in parallel
/// using Forge's worker pool, returning chunk outputs in deterministic chunk
/// order.
pub(crate) fn par_chunks<T: Send>(
    total: usize,
    chunk_size: usize,
    threads: usize,
    f: impl Fn(usize, std::ops::Range<usize>) -> T + Sync,
) -> Vec<T> {
    let chunk_size = chunk_size.max(1);
    let num_chunks = total.div_ceil(chunk_size);
    let slots: Vec<std::sync::Mutex<Option<T>>> = (0..num_chunks).map(|_| std::sync::Mutex::new(None)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    forge_ir::threads::run(threads.min(num_chunks), || {
        loop {
            let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if c >= num_chunks {
                break;
            }
            let start = c * chunk_size;
            let end = (start + chunk_size).min(total);
            let val = f(c, start..end);
            *slots[c].lock().unwrap() = Some(val);
        }
    });
    slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect()
}

#[cfg(test)]
pub(crate) fn with_single_thread<R>(f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCE_SINGLE_THREAD.with(|c| c.set(self.0));
        }
    }
    let prev = FORCE_SINGLE_THREAD.with(|c| c.replace(true));
    let _g = Guard(prev);
    f()
}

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
    /// Every function keeps its own body, whatever `fold_identical` says,
    /// so that a backtrace names the function that was called. Identical
    /// constants still fold.
    pub keep_functions: bool,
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
    /// Without `function_sections` (ELF): definitions that a link with
    /// `--gc-sections` keeps or drops together share their sections, rather
    /// than all the definitions of the object. The link drops as much code as
    /// with `function_sections`. The sections have the plain names.
    pub section_groups: bool,
    /// Explicit function placement takes precedence over hot/cold splitting.
    pub function_section_names: std::collections::BTreeMap<String, String>,
    /// Bytes to carry in a section of the object that is never loaded and
    /// that the linker leaves out of the image: the module in a serialized
    /// form, for tools that optimize across objects. [`read_ir_payload`]
    /// gives them back. Not supported for WebAssembly.
    /// `ld -r` concatenates these sections without framing, so a payload must be self-delimiting.
    pub ir_payload: Option<Vec<u8>>,
}

impl Default for ObjectOptions {
    fn default() -> Self {
        ObjectOptions {
            unwind_info: false,
            fold_identical: false,
            keep_functions: false,
            static_reloc: false,
            no_unique_section_names: false,
            function_sections: true,
            section_groups: false,
            function_section_names: Default::default(),
            ir_payload: None,
        }
    }
}

/// Cleanup-only tables contain a byte header and ULEB128 fields. Keep the
/// usual word alignment for tables that reference catch types.
fn lsda_align(table: &[u8]) -> u64 {
    if table.starts_with(&[0xff, 0xff, 0x01]) { 1 } else { 4 }
}

/// Minimum function alignment in bytes for `arch`.
///
/// x86-64 instructions are variable-length and byte-aligned, so size-optimized
/// functions (`-Os`/`-Oz`) can align to 1 byte (matching LLVM). Fixed-width
/// instruction sets such as AArch64 require at least 4-byte alignment.
#[inline]
pub(crate) fn min_func_align(arch: object::Architecture) -> u32 {
    match arch {
        object::Architecture::X86_64 => 1,
        _ => 4,
    }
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

/// Validates `decls` and `funcs` before invoking a format-specific writer.
fn validate_object_inputs(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
) -> Result<(), ObjectError> {
    if triple.format == BinaryFormat::Coff
        && (decls.funcs.iter().any(|f| f.linkage == forge_ir::Linkage::WeakImport)
            || decls.datas.iter().any(|d| d.linkage == forge_ir::Linkage::WeakImport))
    {
        return Err(ObjectError(format!("weak imports require ELF, Mach-O or Wasm (target format {:?})", triple.format)));
    }
    // The optimizer drops those bodies: no object may define the symbol.
    if let Some(f) = decls.funcs.iter().find(|f| f.linkage.is_available_externally()) {
        return Err(ObjectError(format!("available_externally function {} reached the object writer", f.name)));
    }
    if triple.format != BinaryFormat::Wasm {
        check_bounds(triple, decls, funcs)?;
    }
    for (i, d) in decls
        .datas
        .iter()
        .enumerate()
        .filter(|(_, d)| d.kind == forge_ir::DataKind::Common)
    {
        if !d.is_valid_common()
            || !matches!(triple.format, BinaryFormat::MachO | BinaryFormat::Elf)
            || (triple.format == BinaryFormat::MachO && d.align > (1 << 15))
            || decls.data_aliases.iter().any(|a| a.target.index() == i)
        {
            return Err(ObjectError(format!(
                "invalid common storage for {}",
                d.name
            )));
        }
    }
    Ok(())
}

fn write_wasm(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    if opts.ir_payload.is_some() {
        return Err(ObjectError("an IR payload requires ELF, Mach-O or COFF".into()));
    }
    let (fcanon, dcanon) = if opts.fold_identical {
        let tags = forge_wasm::object::func_type_tags(decls, funcs).map_err(ObjectError)?;
        let data_aligns: Vec<u32> = decls.datas.iter().map(|d| d.align).collect();
        fold::fold_identical_tagged(decls, funcs, true, opts.keep_functions, &tags, &data_aligns)
    } else {
        (Vec::new(), Vec::new())
    };
    let folding = opts.fold_identical.then_some(forge_wasm::object::Folding { funcs: &fcanon, datas: &dcanon });
    forge_wasm::object::write(triple, decls, funcs, folding).map_err(ObjectError)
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
    validate_object_inputs(triple, decls, funcs)?;
    match triple.format {
        BinaryFormat::MachO => macho::write(triple, decls, funcs, opts),
        BinaryFormat::Elf => elf::write(triple, decls, funcs, opts),
        BinaryFormat::Coff => coff::write(triple, decls, funcs, opts),
        BinaryFormat::Wasm => write_wasm(triple, decls, funcs, opts),
    }
}

/// Streams an object file for `triple` directly to `writer` without
/// materializing the full serialized object in memory. Produces byte-for-byte
/// identical output to [`write_object`].
///
/// Callers passing a buffered writer (such as [`std::io::BufWriter`]) are
/// responsible for calling `flush()` after `write_object_to` returns `Ok(())`.
pub fn write_object_to<W: std::io::Write>(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
    writer: &mut W,
) -> Result<(), ObjectError> {
    validate_object_inputs(triple, decls, funcs)?;
    match triple.format {
        BinaryFormat::MachO => macho::write_to(triple, decls, funcs, opts, writer),
        BinaryFormat::Elf => elf::write_to(triple, decls, funcs, opts, writer),
        BinaryFormat::Coff => coff::write_to(triple, decls, funcs, opts, writer),
        BinaryFormat::Wasm => {
            let bytes = write_wasm(triple, decls, funcs, opts)?;
            writer.write_all(&bytes).map_err(|e| ObjectError(e.to_string()))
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
    let check_func_slice = |slice: &[(FuncId, CompiledFunction)]| -> Result<(), ObjectError> {
        for (id, cf) in slice {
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
            for c in &cf.constants {
                if triple.arch != forge_codegen::Arch::X86_64 {
                    return Err(ObjectError(format!("{name}: out-of-line constants require x86-64")));
                }
                if c.bytes.is_empty() || !c.align.is_power_of_two() {
                    return Err(ObjectError(format!("{name}: constant of {} bytes aligned to {}", c.bytes.len(), c.align)));
                }
                if c.refs.iter().any(|&at| !inside(at, 4, cf.code.len())) || c.imm8_refs.iter().any(|&at| !inside(at, 5, cf.code.len())) {
                    return Err(ObjectError(format!("{name}: constant reference outside the function")));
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
        Ok(())
    };
    let threads = parallel_limit(funcs.len(), PAR_THRESHOLD);
    if threads > 1 {
        let chunk_size = (funcs.len() / (threads * 4)).max(64);
        for res in par_chunks(funcs.len(), chunk_size, threads, |_, range| check_func_slice(&funcs[range])) {
            res?;
        }
    } else {
        check_func_slice(funcs)?;
    }
    for d in &decls.datas {
        for r in &d.relocs {
            if !inside(r.offset, u64::from(r.size(8)), d.bytes.len()) {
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
    if !decls.func_aliases.is_empty() {
        let compiled: rustc_hash::FxHashSet<FuncId> = funcs.iter().map(|(id, _)| *id).collect();
        for alias in &decls.func_aliases {
            if !compiled.contains(&alias.target) {
                return Err(ObjectError(format!("{}: function alias names a target this object does not define", alias.name)));
            }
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
        let mut streamed = Vec::new();
        write_object_to(
            &triple,
            &m.decls,
            &funcs,
            &ObjectOptions { unwind_info: false, fold_identical: true, ..Default::default() },
            &mut streamed,
        )
        .unwrap();
        assert_eq!(streamed, folded);
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use forge_codegen::{DebugFrameBase, Reloc, UnwindInfo};
    use forge_ir::{DataKind, DebugFunc, DebugInfo, Linkage, ModuleDecls, Signature, Symbol as IrSymbol};

    struct FailAfter {
        remaining: usize,
    }

    impl std::io::Write for FailAfter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.remaining == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "simulated write failure"));
            }
            let n = buf.len().min(self.remaining);
            self.remaining -= n;
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Tiny chunk writer that forwards one small slice at a time to verify
    /// streaming adapters handle arbitrary write boundaries.
    struct ChunkedVec {
        inner: Vec<u8>,
        max_chunk: usize,
    }

    impl std::io::Write for ChunkedVec {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = buf.len().min(self.max_chunk);
            self.inner.extend_from_slice(&buf[..n]);
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn make_cf(code: Vec<u8>, relocs: Vec<Reloc>, unwind: UnwindInfo, lsda: Vec<u8>, cold: bool) -> CompiledFunction {
        CompiledFunction {
            code,
            relocs,
            align: 16,
            unwind,
            num_insts: 4,
            lsda,
            lines: vec![(0, forge_ir::pack_loc(0, 10, 1))],
            cold,
            debug_frame_base: DebugFrameBase::Cfa,
            debug_slots: Vec::new(),
            debug_slot_ranges: None,
            jump_tables: Vec::new(),
            ..Default::default()
        }
    }

    fn sample_module(
        triple: &Triple,
        include_weak: bool,
        include_addrsig: bool,
        include_lsda: bool,
        debug_funcs: usize,
    ) -> (ModuleDecls, Vec<(FuncId, CompiledFunction)>) {
        let mut decls = ModuleDecls::default();
        let sig = Signature::new(&[], &[]);
        let f_hot = decls.declare_func("hot_fn", sig.clone(), Linkage::Export);
        let f_cold = decls.declare_func("cold_fn", sig.clone(), Linkage::Local);
        let f_dup = decls.declare_func("dup_fn", sig.clone(), Linkage::Local);
        let f_ext = decls.declare_func("ext_callee", sig.clone(), Linkage::Import);
        let f_weak = include_weak.then(|| decls.declare_func("weak_fn", sig.clone(), Linkage::Weak));

        let d_ro = decls.declare_data("static_ro", Linkage::Export, DataKind::ReadOnly);
        let d_anon = decls.declare_data("__forge_alloc.0", Linkage::Local, DataKind::ReadOnly);
        let d_weak = include_weak.then(|| decls.declare_data("weak_data", Linkage::Weak, DataKind::ReadOnly));

        let mut ro_relocs = Vec::new();
        if include_addrsig {
            ro_relocs.push(forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f_hot), addend: 0, rel32: false });
            ro_relocs.push(forge_ir::DataReloc { offset: 8, target: IrSymbol::Func(f_cold), addend: 0, rel32: false });
            ro_relocs.push(forge_ir::DataReloc { offset: 16, target: IrSymbol::Func(f_ext), addend: 0, rel32: false });
            ro_relocs.push(forge_ir::DataReloc { offset: 24, target: IrSymbol::Data(d_ro), addend: 0, rel32: false });
        }
        decls.define_data(d_ro, 8, vec![0u8; 32], ro_relocs);
        decls.define_data(d_anon, 1, b"hello\0".to_vec(), Vec::new());
        if let Some(dw) = d_weak {
            decls.define_data(dw, 4, vec![1, 2, 3, 4], Vec::new());
        }
        if triple.format == BinaryFormat::Elf {
            decls.data_aliases.push(forge_ir::DataAlias {
                name: "static_ro_alias".into(),
                linkage: Linkage::Export,
                target: d_ro,
                offset: 0,
            });
        }

        let (code_hot, code_cold, reloc_hot, unwind_hot, unwind_cold) = match triple.arch {
            forge_codegen::Arch::X86_64 => {
                // `push rbp; mov rbp, rsp; call ext_callee; pop rbp; ret`
                let code = vec![0x55, 0x48, 0x89, 0xe5, 0xe8, 0, 0, 0, 0, 0x5d, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90];
                let cold_code = vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3, 0x90, 0x90];
                let r = Reloc { offset: 5, kind: RelocKind::X86CallPc32, target: RelocTarget::Func(f_ext), addend: 0 };
                let u = if triple.format == BinaryFormat::Coff {
                    UnwindInfo::None
                } else if triple.format == BinaryFormat::MachO && include_lsda {
                    // Forces x86-64 Mach-O `__TEXT,__eh_frame` emission so
                    // `MachoEhFrameStream` patches both `pc_begin` and `lsda`.
                    UnwindInfo::DwarfCfi(vec![0x41, 0x0e, 0x10, 0x86, 0x02])
                } else {
                    UnwindInfo::CompactUnwind(0x0100_0000)
                };
                (code, cold_code, vec![r], u.clone(), u)
            }
            forge_codegen::Arch::Aarch64 => {
                // `bl ext_callee; ret` (little-endian)
                let mut code = Vec::new();
                code.extend_from_slice(&0x9400_0000u32.to_le_bytes());
                code.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
                let cold_code = 0xd65f_03c0u32.to_le_bytes().to_vec();
                let r = Reloc { offset: 0, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(f_ext), addend: 0 };
                let u = if triple.format == BinaryFormat::Coff {
                    UnwindInfo::None
                } else {
                    UnwindInfo::CompactUnwind(0x0200_0000)
                };
                (code, cold_code, vec![r], u.clone(), u)
            }
            _ => unreachable!(),
        };

        let lsda = if include_lsda && triple.format != BinaryFormat::Coff {
            // Minimal valid cleanup-only LSDA header.
            vec![0xff, 0xff, 0x01, 0x00]
        } else {
            Vec::new()
        };

        let mut funcs = vec![
            (f_hot, make_cf(code_hot, reloc_hot, unwind_hot.clone(), lsda, false)),
            (f_cold, make_cf(code_cold.clone(), Vec::new(), unwind_cold.clone(), Vec::new(), true)),
            (f_dup, make_cf(code_cold.clone(), Vec::new(), unwind_cold.clone(), Vec::new(), true)),
        ];
        if let Some(fw) = f_weak {
            funcs.push((fw, make_cf(code_cold, Vec::new(), unwind_cold, Vec::new(), false)));
        }

        if debug_funcs > 0 {
            let mut dfuncs = vec![DebugFunc {
                func: f_hot,
                name: "hot_fn".into(),
                linkage_name: "hot_fn".into(),
                file: 0,
                line: 10,
            }];
            if debug_funcs > 1 {
                dfuncs.push(DebugFunc {
                    func: f_cold,
                    name: "cold_fn".into(),
                    linkage_name: "cold_fn".into(),
                    file: 0,
                    line: 20,
                });
            }
            decls.debug = Some(Box::new(DebugInfo {
                producer: "forge".into(),
                name: "unit.rs".into(),
                comp_dir: "/src".into(),
                files: vec!["unit.rs".into()],
                funcs: dfuncs,
                vars: Vec::new(),
                level: forge_ir::DebugLevel::default(),
            }));
        }

        (decls, funcs)
    }

    #[test]
    fn common_symbols_leave_storage_and_alignment_to_the_linker() {
        use object::{Object as _, ObjectSymbol as _, SymbolFlags};
        let m = forge_ir::parse::parse_module("data @counter export common align 32 zero 64\n")
            .unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let wire = forge_ir::sidecar::encode_binary_module(&m).unwrap();
        let m = forge_ir::sidecar::decode_binary_module(&wire).unwrap();
        let text = forge_ir::print::module_to_string(&m);
        assert!(text.contains("common align 32 zero 64"), "{text}");
        for name in [
            "aarch64-apple-darwin",
            "x86_64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-gnu",
        ] {
            let triple = Triple::parse(name).unwrap();
            let opts = ObjectOptions::default();
            let bytes = write_object(&triple, &m.decls, &[], &opts).unwrap();
            let file = object::File::parse(&*bytes).unwrap();
            let s = file
                .symbols()
                .find(|s| matches!(s.name(), Ok("counter" | "_counter")))
                .unwrap();
            assert!(s.is_global() && !s.is_weak());
            if triple.format == BinaryFormat::MachO {
                assert!(s.is_undefined());
                assert_eq!(s.address(), 64);
                assert!(matches!(s.flags(), SymbolFlags::MachO { n_desc } if n_desc >> 8 == 5));
            } else {
                assert!(s.is_common());
                assert_eq!((s.size(), s.address()), (64, 32));
            }
        }
    }

    #[test]
    fn write_object_to_matches_write_object_for_elf_macho_and_coff() {
        let cases = [
            ("x86_64-unknown-linux-gnu", true, true, true, 0, true),
            ("x86_64-unknown-linux-gnu", true, true, true, 1, true),
            ("x86_64-unknown-linux-gnu", true, true, true, 2, true),
            ("x86_64-unknown-linux-gnu", false, false, false, 2, false),
            ("aarch64-unknown-linux-gnu", true, true, true, 2, true),
            ("aarch64-unknown-linux-gnu", false, false, false, 0, false),
            ("x86_64-apple-darwin", true, true, true, 2, true),
            ("x86_64-apple-darwin", false, false, false, 0, false),
            ("aarch64-apple-darwin", true, true, true, 2, true),
            ("x86_64-pc-windows-msvc", true, true, false, 2, true),
            ("x86_64-pc-windows-msvc", false, false, false, 0, false),
            ("x86_64-pc-windows-gnu", true, true, false, 0, true),
            ("aarch64-pc-windows-msvc", true, true, false, 0, true),
        ];

        for (triple_str, include_weak, include_addrsig, include_lsda, debug_funcs, function_sections) in cases {
            let triple = Triple::parse(triple_str).unwrap();
            let (decls, funcs) = sample_module(&triple, include_weak, include_addrsig, include_lsda, debug_funcs);
            for unwind_info in [true, false] {
                let opts = ObjectOptions {
                    unwind_info,
                    fold_identical: true,
                    function_sections,
                    ..Default::default()
                };
                let expected = write_object(&triple, &decls, &funcs, &opts)
                    .unwrap_or_else(|e| panic!("{triple_str} unwind={unwind_info}: write_object failed: {e}"));

                let mut streamed = Vec::new();
                write_object_to(&triple, &decls, &funcs, &opts, &mut streamed)
                    .unwrap_or_else(|e| panic!("{triple_str} unwind={unwind_info}: write_object_to failed: {e}"));
                assert_eq!(
                    streamed, expected,
                    "{triple_str} weak={include_weak} addrsig={include_addrsig} lsda={include_lsda} dbg={debug_funcs} unwind={unwind_info}: streamed output differed from write_object"
                );

                // Also verify chunked writes across small boundaries.
                let mut chunked = ChunkedVec { inner: Vec::new(), max_chunk: 7 };
                write_object_to(&triple, &decls, &funcs, &opts, &mut chunked).unwrap();
                assert_eq!(chunked.inner, expected, "{triple_str}: chunked streamed output differed");
            }
        }
    }

    #[test]
    fn write_object_to_propagates_io_errors() {
        let targets = [
            ("x86_64-unknown-linux-gnu", true, true, true),
            ("x86_64-apple-darwin", false, false, true),
            ("aarch64-apple-darwin", false, false, false),
            ("x86_64-pc-windows-msvc", true, false, false),
            ("x86_64-pc-windows-msvc", false, false, false),
        ];
        for (triple_str, include_weak, include_addrsig, include_lsda) in targets {
            let triple = Triple::parse(triple_str).unwrap();
            let (decls, funcs) = sample_module(&triple, include_weak, include_addrsig, include_lsda, 1);
            let opts = ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() };
            for limit in [0usize, 16, 64, 256] {
                let mut writer = FailAfter { remaining: limit };
                let err = write_object_to(&triple, &decls, &funcs, &opts, &mut writer)
                    .expect_err("expected I/O error from failing writer");
                assert!(
                    err.0.contains("simulated write failure"),
                    "{triple_str} limit={limit}: unexpected error: {err}"
                );
            }
        }
    }

    #[test]
    fn write_object_to_matches_write_object_for_align1_on_elf_macho_and_coff() {
        let targets = [
            ("x86_64-unknown-linux-gnu", true),
            ("x86_64-unknown-linux-gnu", false),
            ("aarch64-unknown-linux-gnu", true),
            ("x86_64-apple-darwin", true),
            ("aarch64-apple-darwin", true),
            ("x86_64-pc-windows-msvc", true),
            ("x86_64-pc-windows-msvc", false),
            ("x86_64-pc-windows-gnu", true),
            ("aarch64-pc-windows-msvc", true),
        ];

        for (triple_str, function_sections) in targets {
            let triple = Triple::parse(triple_str).unwrap();
            let (decls, mut funcs) = sample_module(&triple, true, true, triple.format != BinaryFormat::Coff, 2);
            for (idx, (_, cf)) in funcs.iter_mut().enumerate() {
                cf.align = 1;
                if triple.arch == forge_codegen::Arch::X86_64 {
                    // Use odd lengths on x86-64 so streaming matches odd offsets too.
                    if idx % 2 == 0 {
                        cf.code.push(0x90);
                    }
                }
            }
            for unwind_info in [true, false] {
                let opts = ObjectOptions {
                    unwind_info,
                    fold_identical: true,
                    function_sections,
                    ..Default::default()
                };
                let expected = write_object(&triple, &decls, &funcs, &opts).unwrap();
                let mut streamed = Vec::new();
                write_object_to(&triple, &decls, &funcs, &opts, &mut streamed).unwrap();
                assert_eq!(
                    streamed, expected,
                    "{triple_str} fs={function_sections} unwind={unwind_info}: align=1 streamed output differed"
                );

                let mut chunked = ChunkedVec { inner: Vec::new(), max_chunk: 5 };
                write_object_to(&triple, &decls, &funcs, &opts, &mut chunked).unwrap();
                assert_eq!(
                    chunked.inner, expected,
                    "{triple_str} fs={function_sections} unwind={unwind_info}: align=1 chunked output differed"
                );
            }
        }
    }
}

#[cfg(test)]
mod determinism_tests {
    use super::*;
    use forge_codegen::{DebugFrameBase, JumpTable, Reloc, UnwindInfo};
    use forge_ir::{DataKind, DataReloc, DebugFunc, DebugInfo, DebugLevel, DebugTypeKind, DebugVar, Linkage, ModuleDecls, Signature, Symbol as IrSymbol};

    /// Builds a synthetic module large enough to exceed `PAR_THRESHOLD` across
    /// ICF, local-name shortening, relocation preparation, unwind generation,
    /// DWARF line/info encoding, and CodeView emission.
    fn large_module(
        triple: &Triple,
        count: usize,
        with_debug: bool,
        with_lsda: bool,
    ) -> (ModuleDecls, Vec<(FuncId, CompiledFunction)>) {
        let mut decls = ModuleDecls::default();
        let sig = Signature::new(&[], &[]);
        let ext = decls.declare_func("ext_callee", sig.clone(), Linkage::Import);

        // Anonymous constants: first half unique (for content_keys & canonical
        // count), second half clustered (for multi-round data ICF folding).
        let mut anon_datas = Vec::with_capacity(count);
        for i in 0..count {
            let d = decls.declare_data(&format!("__forge_alloc.{i}"), Linkage::Local, DataKind::ReadOnly);
            let tag = if i < count / 2 { i } else { i % 16 };
            let mut bytes = vec![0u8; 16];
            bytes[0..4].copy_from_slice(&(tag as u32).to_le_bytes());
            bytes[4..8].copy_from_slice(&((tag % 7) as u32).to_le_bytes());
            let relocs = if i >= count / 2 + 16 && i.is_multiple_of(2) {
                vec![DataReloc {
                    offset: 8,
                    target: IrSymbol::Data(anon_datas[count / 2 + (i % 16)]),
                    addend: 0,
                    rel32: false,
                }]
            } else {
                Vec::new()
            };
            decls.define_data(d, 8, bytes, relocs);
            anon_datas.push(d);
        }

        let mut func_ids = Vec::with_capacity(count);
        for i in 0..count {
            let linkage = match i % 7 {
                0 => Linkage::Export,
                1 => Linkage::Hidden,
                2 if triple.format != BinaryFormat::Coff || triple.is_msvc() => Linkage::Weak,
                _ => Linkage::Local,
            };
            // Mix short names and long mangled local names so `local_names`
            // runs its parallel item-path shortening pass too.
            let name = if linkage == Linkage::Local && i.is_multiple_of(3) {
                format!("_ZN5crate4mod_{0}6detail8worker_{1}17h0123456789abcdefE", i % 11, i)
            } else {
                format!("fn_{i}")
            };
            func_ids.push(decls.declare_func(&name, sig.clone(), linkage));
        }

        let mut funcs = Vec::with_capacity(count);
        let mut dfuncs = Vec::new();
        let mut dvars = Vec::new();
        let unique_half = count / 2;
        for i in 0..count {
            let id = func_ids[i];
            // First half has distinct bodies (> PAR_THRESHOLD) so post-ICF
            // emission stages (relocs, unwind, DWARF, CodeView, local_names)
            // still exceed PAR_THRESHOLD; second half forms repeated clusters
            // and mutual-call chains so ICF runs multi-round refinement.
            let clustered = i >= unique_half;
            let key = if clustered { i % 8 } else { i };
            let cold = if clustered { key.is_multiple_of(4) } else { i.is_multiple_of(11) };
            let variant = key;
            let callee = if clustered && key < 4 {
                // Mutual/chained calls among clustered functions for multi-round ICF.
                let peer = unique_half + ((i - unique_half) ^ 1).min(count - unique_half - 1);
                RelocTarget::Func(func_ids[peer])
            } else if !clustered && i.is_multiple_of(6) {
                RelocTarget::Func(func_ids[(i + 1) % unique_half])
            } else {
                RelocTarget::Func(ext)
            };
            let data_target = if clustered {
                RelocTarget::Data(anon_datas[unique_half + (i % 16)])
            } else {
                RelocTarget::Data(anon_datas[i])
            };

            let (code, relocs, unwind, jump_tables) = match (triple.format, triple.arch) {
                (BinaryFormat::Elf, forge_codegen::Arch::X86_64) => {
                    // `push rbp; mov rbp, rsp; mov eax, imm; call rel32; lea rax, [rip+disp32]; pop rbp; ret`
                    let mut code = vec![
                        0x55, 0x48, 0x89, 0xe5,
                        0xb8, (variant & 0xff) as u8, ((variant >> 8) & 0xff) as u8, 0, 0,
                        0xe8, 0, 0, 0, 0,
                        0x48, 0x8d, 0x05, 0, 0, 0, 0,
                        0x5d, 0xc3, 0x90,
                    ];
                    let mut relocs = vec![
                        Reloc { offset: 10, kind: RelocKind::X86CallPc32, target: callee, addend: 0 },
                        Reloc { offset: 17, kind: RelocKind::X86PcRel32, target: data_target, addend: 0 },
                    ];
                    let mut jts = Vec::new();
                    if !clustered && i.is_multiple_of(19) {
                        // Add a second lea for a jump table.
                        let lea_at = code.len() as u32 + 3;
                        code.extend_from_slice(&[0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3]);
                        jts.push(JumpTable { lea: lea_at, targets: vec![0, 4, 9, 21] });
                    }
                    if !clustered && i.is_multiple_of(17) {
                        // `call [rip + disp32]` to exercise GOT-call detection.
                        let got_at = code.len() as u32 + 2;
                        code.extend_from_slice(&[0xff, 0x15, 0, 0, 0, 0, 0xc3]);
                        relocs.push(Reloc {
                            offset: got_at,
                            kind: RelocKind::X86GotPcRel32,
                            target: RelocTarget::Func(ext),
                            addend: 0,
                        });
                    }
                    let u = if clustered {
                        UnwindInfo::CompactUnwind(0x0101_0001)
                    } else if i.is_multiple_of(9) {
                        UnwindInfo::DwarfCfi(vec![0x41, 0x0e, 0x10, 0x86, 0x02])
                    } else if i.is_multiple_of(5) {
                        UnwindInfo::CompactUnwind(0x0201_0000)
                    } else {
                        UnwindInfo::CompactUnwind(0x0101_0001)
                    };
                    (code, relocs, u, jts)
                }
                (BinaryFormat::Elf, forge_codegen::Arch::Aarch64) => {
                    let mut code = Vec::with_capacity(20);
                    code.extend_from_slice(&(0xd280_0000u32 | (((variant as u32) & 0xffff) << 5)).to_le_bytes()); // movz x0, #variant
                    code.extend_from_slice(&0x9400_0000u32.to_le_bytes()); // bl
                    code.extend_from_slice(&0x9000_0001u32.to_le_bytes()); // adrp x1, sym
                    code.extend_from_slice(&0x9100_0021u32.to_le_bytes()); // add x1, x1, #0
                    code.extend_from_slice(&0xd65f_03c0u32.to_le_bytes()); // ret
                    let relocs = vec![
                        Reloc { offset: 4, kind: RelocKind::Arm64Call26, target: callee, addend: 0 },
                        Reloc { offset: 8, kind: RelocKind::Arm64Page21, target: data_target, addend: 0 },
                        Reloc { offset: 12, kind: RelocKind::Arm64PageOff12, target: data_target, addend: 0 },
                    ];
                    let u = if !clustered && i.is_multiple_of(5) {
                        UnwindInfo::CompactUnwind(0x0200_0000)
                    } else {
                        UnwindInfo::CompactUnwind(0x0400_0001)
                    };
                    (code, relocs, u, Vec::new())
                }
                (BinaryFormat::MachO, forge_codegen::Arch::X86_64) => {
                    let code = vec![
                        0x55, 0x48, 0x89, 0xe5,
                        0xb8, (variant & 0xff) as u8, ((variant >> 8) & 0xff) as u8, 0, 0,
                        0xe8, 0, 0, 0, 0,
                        0x48, 0x8d, 0x05, 0, 0, 0, 0,
                        0x5d, 0xc3, 0x90,
                    ];
                    let relocs = vec![
                        Reloc { offset: 10, kind: RelocKind::X86CallPc32, target: callee, addend: 0 },
                        Reloc { offset: 17, kind: RelocKind::X86PcRel32, target: data_target, addend: 0 },
                    ];
                    let u = if !clustered && i.is_multiple_of(13) {
                        UnwindInfo::DwarfCfi(vec![0x41, 0x0e, 0x10, 0x86, 0x02])
                    } else {
                        UnwindInfo::CompactUnwind(0x0100_0000)
                    };
                    (code, relocs, u, Vec::new())
                }
                (BinaryFormat::MachO, forge_codegen::Arch::Aarch64) => {
                    let mut code = Vec::with_capacity(20);
                    code.extend_from_slice(&(0xd280_0000u32 | (((variant as u32) & 0xffff) << 5)).to_le_bytes());
                    code.extend_from_slice(&0x9400_0000u32.to_le_bytes());
                    code.extend_from_slice(&0x9000_0001u32.to_le_bytes());
                    code.extend_from_slice(&0x9100_0021u32.to_le_bytes());
                    code.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
                    let relocs = vec![
                        Reloc { offset: 4, kind: RelocKind::Arm64Call26, target: callee, addend: 0 },
                        Reloc { offset: 8, kind: RelocKind::Arm64Page21, target: data_target, addend: 0 },
                        Reloc { offset: 12, kind: RelocKind::Arm64PageOff12, target: data_target, addend: 0 },
                    ];
                    let u = if !clustered && i.is_multiple_of(13) {
                        UnwindInfo::DwarfCfi(vec![0x41, 0x0e, 0x10])
                    } else {
                        UnwindInfo::CompactUnwind(0x0400_0001)
                    };
                    (code, relocs, u, Vec::new())
                }
                (BinaryFormat::Coff, forge_codegen::Arch::X86_64) => {
                    let code = vec![
                        0x55, 0x48, 0x89, 0xe5,
                        0xb8, (variant & 0xff) as u8, ((variant >> 8) & 0xff) as u8, 0, 0,
                        0xe8, 0, 0, 0, 0,
                        0x48, 0x8d, 0x05, 0, 0, 0, 0,
                        0x5d, 0xc3, 0x90,
                    ];
                    let relocs = vec![
                        Reloc { offset: 10, kind: RelocKind::X86CallPc32, target: callee, addend: 0 },
                        Reloc { offset: 17, kind: RelocKind::X86PcRel32, target: data_target, addend: 0 },
                    ];
                    let u = UnwindInfo::WindowsX64 {
                        record: vec![1, 4, 1, 0, 1, 0x50, 0, 0],
                        code_len: code.len() as u32,
                        ranges: Vec::new(),
                        cxx: None,
                    };
                    (code, relocs, u, Vec::new())
                }
                (BinaryFormat::Coff, forge_codegen::Arch::Aarch64) => {
                    let mut code = Vec::with_capacity(24);
                    code.extend_from_slice(&(0xd280_0000u32 | (((variant as u32) & 0xffff) << 5)).to_le_bytes());
                    code.extend_from_slice(&0x9400_0000u32.to_le_bytes());
                    code.extend_from_slice(&0x9000_0001u32.to_le_bytes());
                    code.extend_from_slice(&0x9100_0021u32.to_le_bytes());
                    code.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
                    code.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
                    let addend = if i.is_multiple_of(4) { 8 } else { 0 };
                    let relocs = vec![
                        Reloc { offset: 4, kind: RelocKind::Arm64Call26, target: callee, addend: 0 },
                        Reloc { offset: 8, kind: RelocKind::Arm64Page21, target: data_target, addend },
                        Reloc { offset: 12, kind: RelocKind::Arm64PageOff12, target: data_target, addend },
                    ];
                    let u = if !clustered && i.is_multiple_of(3) {
                        UnwindInfo::WindowsArm64 {
                            frame: 0x0400_0001,
                            varargs_home: false,
                            reset_sp: false,
                            epilogues: vec![16].into(),
                        }
                    } else {
                        UnwindInfo::CompactUnwind(0x0400_0000)
                    };
                    (code, relocs, u, Vec::new())
                }
                _ => unreachable!(),
            };

            let lsda = if with_lsda && ((!clustered && i.is_multiple_of(4)) || (clustered && key.is_multiple_of(4))) {
                // Mix shared and distinct cleanup-only LSDAs.
                vec![0xff, 0xff, 0x01, 0x02, (key % 19) as u8, 0x00]
            } else {
                Vec::new()
            };
            let base_line = 10 + (i as u32) * 3;
            let file_idx = (i % 3) as u32;
            let lines = vec![
                (0, forge_ir::pack_loc(file_idx, base_line, 1)),
                (4, forge_ir::pack_loc(file_idx, base_line + 1, 5)),
                (8, forge_ir::pack_loc((file_idx + 1) % 3, base_line + 2, 9)),
            ];
            let debug_slots = if with_debug { vec![(0u32, -8i64), (1u32, -16i64)] } else { Vec::new() };
            funcs.push((
                id,
                CompiledFunction {
                    code,
                    relocs,
                    align: 16,
                    unwind,
                    num_insts: 5,
                    lsda,
                    lines,
                    cold,
                    debug_frame_base: DebugFrameBase::FramePointer,
                    debug_slots,
                    debug_slot_ranges: None,
                    jump_tables,
                    ..Default::default()
                },
            ));

            if with_debug {
                let dname = decls.func(id).name.clone();
                dfuncs.push(DebugFunc {
                    func: id,
                    name: format!("fn_{i}"),
                    linkage_name: dname,
                    file: file_idx,
                    line: base_line,
                });
                if i.is_multiple_of(2) {
                    dvars.push(DebugVar {
                        func: id,
                        name: "arg0".into(),
                        type_name: "i64".into(),
                        type_size: 8,
                        type_kind: DebugTypeKind::Signed,
                        file: file_idx,
                        line: base_line,
                        arg: true,
                        slot: Some(0),
                        offset: 0,
                    });
                    dvars.push(DebugVar {
                        func: id,
                        name: "local1".into(),
                        type_name: "u64".into(),
                        type_size: 8,
                        type_kind: DebugTypeKind::Unsigned,
                        file: file_idx,
                        line: base_line + 1,
                        arg: false,
                        slot: Some(1),
                        offset: 0,
                    });
                }
            }
        }

        if with_debug {
            decls.debug = Some(Box::new(DebugInfo {
                producer: "forge".into(),
                name: "unit.rs".into(),
                comp_dir: "/src".into(),
                files: vec!["unit.rs".into(), "helper.rs".into(), "detail.rs".into()],
                funcs: dfuncs,
                vars: dvars,
                level: DebugLevel::Full,
            }));
        }

        (decls, funcs)
    }

    #[test]
    fn parallel_object_emission_is_byte_for_byte_deterministic() {
        // Above PAR_THRESHOLD (256) so every parallel code path executes.
        const N: usize = 640;
        if std::thread::available_parallelism().map_or(1, |n| n.get()) > 1 && forge_ir::threads::limit() > 1 {
            assert!(parallel_limit(N, PAR_THRESHOLD) > 1);
            assert_eq!(with_single_thread(|| parallel_limit(N, PAR_THRESHOLD)), 1);
        }

        let cases = [
            // (triple, with_debug, with_lsda, function_sections, fold_identical)
            ("x86_64-unknown-linux-gnu", true, true, true, true),
            ("x86_64-unknown-linux-gnu", true, true, false, false),
            ("aarch64-unknown-linux-gnu", true, true, true, true),
            ("aarch64-unknown-linux-gnu", false, false, false, true),
            ("x86_64-apple-darwin", true, true, true, true),
            ("x86_64-apple-darwin", true, false, true, false),
            ("aarch64-apple-darwin", true, true, true, true),
            ("x86_64-pc-windows-msvc", true, false, true, true),
            ("x86_64-pc-windows-gnu", false, true, true, true),
            ("aarch64-pc-windows-msvc", true, false, true, false),
        ];

        for (triple_str, with_debug, with_lsda, function_sections, fold_identical) in cases {
            let triple = Triple::parse(triple_str).unwrap();
            let (decls, funcs) = large_module(&triple, N, with_debug, with_lsda);
            let opts = ObjectOptions {
                unwind_info: true,
                fold_identical,
                function_sections,
                ..Default::default()
            };

            let single = with_single_thread(|| write_object(&triple, &decls, &funcs, &opts))
                .unwrap_or_else(|e| panic!("{triple_str}: single-thread write_object failed: {e}"));
            let multi = write_object(&triple, &decls, &funcs, &opts)
                .unwrap_or_else(|e| panic!("{triple_str}: multi-thread write_object failed: {e}"));
            assert_eq!(
                single, multi,
                "{triple_str} debug={with_debug} lsda={with_lsda} fs={function_sections} fold={fold_identical}: multi-thread object bytes differed from single-thread"
            );

            let mut streamed = Vec::with_capacity(multi.len());
            write_object_to(&triple, &decls, &funcs, &opts, &mut streamed)
                .unwrap_or_else(|e| panic!("{triple_str}: multi-thread write_object_to failed: {e}"));
            assert_eq!(
                streamed, single,
                "{triple_str}: multi-thread write_object_to differed from single-thread write_object"
            );
        }
    }

    #[test]
    fn parallel_icf_and_content_keys_are_deterministic() {
        const N: usize = 768;
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let (decls, funcs) = large_module(&triple, N, false, true);
        let tags: Vec<u32> = funcs.iter().map(|(_, cf)| u32::from(cf.cold)).collect();

        let (single_f, single_d) =
            with_single_thread(|| fold::fold_identical_tagged(&decls, &funcs, true, false, &tags, &[]));
        let (multi_f, multi_d) = fold::fold_identical_tagged(&decls, &funcs, true, false, &tags, &[]);
        assert_eq!(single_f, multi_f, "ICF function canonical map differed");
        assert_eq!(single_d, multi_d, "ICF data canonical map differed");
        // Ensure folding actually folded duplicates in our synthetic fixture.
        assert!(multi_f.iter().enumerate().any(|(i, &c)| c as usize != i));
        assert!(multi_d.iter().enumerate().any(|(i, &c)| c as usize != i));

        let rep_align = fold::data_rep_align(&decls, &single_d);
        let single_keys = with_single_thread(|| fold::content_keys(&decls, &single_d, &rep_align));
        let multi_keys = fold::content_keys(&decls, &multi_d, &rep_align);
        assert_eq!(single_keys, multi_keys, "content_keys differed between 1-thread and N-thread");
        assert!(multi_keys.iter().any(Option::is_some));

        let mut single_shared = funcs.clone();
        let mut multi_shared = funcs;
        with_single_thread(|| share_bodies(&triple, &decls, &mut single_shared));
        share_bodies(&triple, &decls, &mut multi_shared);
        for (a, b) in single_shared.iter().zip(&multi_shared) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.code, b.1.code);
        }
    }
}
