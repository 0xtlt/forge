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

/// Appends `v` in unsigned LEB128 encoding.
pub(crate) fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// Appends `s` as a NUL-terminated string, stripping any embedded NULs.
#[inline]
pub(crate) fn cstr(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    if !bytes.contains(&0) {
        out.extend_from_slice(bytes);
    } else {
        out.extend(bytes.iter().copied().filter(|&b| b != 0));
    }
    out.push(0);
}

/// Maps Forge IR linkage to ELF/Mach-O `(SymbolScope, weak)`.
pub(crate) fn unix_scope_of(l: forge_ir::Linkage) -> (object::SymbolScope, bool) {
    match l {
        forge_ir::Linkage::Export | forge_ir::Linkage::Import => (object::SymbolScope::Dynamic, false),
        forge_ir::Linkage::Hidden => (object::SymbolScope::Linkage, false),
        forge_ir::Linkage::Local => (object::SymbolScope::Compilation, false),
        forge_ir::Linkage::Weak | forge_ir::Linkage::WeakImport => (object::SymbolScope::Dynamic, true),
    }
}

/// Zero-pads a [`object::write::WritableBuffer`] up to `new_len`.
#[inline]
pub(crate) fn pad_writable_zeros(buf: &mut impl object::write::WritableBuffer, new_len: usize) {
    debug_assert!(buf.len() <= new_len);
    while buf.len() < new_len {
        let write_amt = (new_len - buf.len() - 1) % 1024 + 1;
        buf.write_bytes(&[0; 1024][..write_amt]);
    }
}

/// Validates `decls` and `funcs` before invoking a format-specific writer.
fn validate_object_inputs(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
) -> Result<(), ObjectError> {
    if !matches!(triple.format, BinaryFormat::Elf | BinaryFormat::Wasm)
        && (decls.funcs.iter().any(|f| f.linkage == forge_ir::Linkage::WeakImport)
            || decls.datas.iter().any(|d| d.linkage == forge_ir::Linkage::WeakImport))
    {
        return Err(ObjectError(format!("weak imports require ELF or Wasm (target format {:?})", triple.format)));
    }
    if triple.format != BinaryFormat::Wasm {
        check_bounds(triple, decls, funcs)?;
    }
    Ok(())
}

fn write_wasm(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let (fcanon, dcanon) = if opts.fold_identical {
        let tags = forge_wasm::object::func_type_tags(decls, funcs).map_err(ObjectError)?;
        fold::fold_identical_tagged(decls, funcs, true, opts.keep_functions, &tags)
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
    let mut out = Vec::new();
    write_object_to(triple, decls, funcs, opts, &mut out)?;
    Ok(out)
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
        for c in &cf.constants {
            if triple.arch != forge_codegen::Arch::X86_64 {
                return Err(ObjectError(format!("{name}: out-of-line constants require x86-64")));
            }
            if c.bytes.is_empty() || !c.align.is_power_of_two() {
                return Err(ObjectError(format!("{name}: constant of {} bytes aligned to {}", c.bytes.len(), c.align)));
            }
            if c.refs.iter().any(|&at| !inside(at, 4, cf.code.len())) {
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
pub(crate) mod test_util {
    use super::*;
    use forge_codegen::{Reloc, UnwindInfo};
    use object::{Object, ObjectSection, ObjectSymbol as _};

    pub fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    pub fn u32s(b: &[u8]) -> Vec<u32> {
        b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    pub fn arm_ret() -> Vec<u8> {
        0xD65F_03C0u32.to_le_bytes().to_vec()
    }

    pub fn cf(code: Vec<u8>) -> CompiledFunction {
        CompiledFunction { code, align: 4, ..Default::default() }
    }

    pub fn leaf(unwind: UnwindInfo) -> CompiledFunction {
        CompiledFunction { code: arm_ret(), align: 4, unwind, ..Default::default() }
    }

    pub fn reloc(offset: u32, kind: RelocKind, target: RelocTarget, addend: i64) -> Reloc {
        Reloc { offset, kind, target, addend }
    }

    pub fn write_obj(
        triple: &str,
        decls: &ModuleDecls,
        funcs: &[(FuncId, CompiledFunction)],
        opts: &ObjectOptions,
    ) -> Result<Vec<u8>, ObjectError> {
        write_object(&Triple::parse(triple).unwrap(), decls, funcs, opts)
    }

    pub fn cstr_at(body: &[u8], at: usize) -> &str {
        let end = at + body[at..].iter().position(|&b| b == 0).unwrap();
        std::str::from_utf8(&body[at..end]).unwrap()
    }

    pub fn find_sysroot_tool(name: &str, subdir: &str) -> Option<std::path::PathBuf> {
        let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
        let lib = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib").join("rustlib");
        std::fs::read_dir(&lib)
            .ok()?
            .flatten()
            .map(|e| {
                let b = e.path().join("bin");
                if subdir.is_empty() { b.join(&file) } else { b.join(subdir).join(&file) }
            })
            .find(|p| p.is_file())
    }

    pub fn find_dwarfdump() -> Option<std::path::PathBuf> {
        for bin in [
            "llvm-dwarfdump",
            "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/llvm-dwarfdump",
            "dwarfdump",
        ] {
            if std::process::Command::new(bin).arg("--version").output().is_ok_and(|o| o.status.success()) {
                return Some(std::path::PathBuf::from(bin));
            }
        }
        let out = std::process::Command::new("xcrun").args(["--find", "llvm-dwarfdump"]).output().ok()?;
        out.status.success().then(|| std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())).filter(|p| p.is_file())
    }

    pub struct TempDir(pub std::path::PathBuf);

    impl TempDir {
        pub fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("forge-obj-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    pub fn sec_relocs<'a>(obj: &'a impl Object<'a>, sec: &impl ObjectSection<'a>) -> Vec<(u64, object::RelocationFlags, String, i64)> {
        sec.relocations()
            .map(|(off, r)| {
                let object::RelocationTarget::Symbol(i) = r.target() else { panic!("{r:?}") };
                let s = obj.symbol_by_index(i).unwrap();
                let name = match s.section_index() {
                    Some(si) if s.kind() == object::SymbolKind::Section => obj.section_by_index(si).unwrap().name().unwrap().to_string(),
                    _ => s.name().unwrap().to_string(),
                };
                (off, r.flags(), name, r.addend())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_codegen::{Reloc, UnwindInfo};
    use forge_ir::{DataKind, DebugFunc, DebugInfo, Linkage, Signature, Symbol as IrSymbol};

    fn wasm_count(b: &[u8], id: u8) -> u8 {
        let mut i = 8;
        while i < b.len() {
            let sid = b[i];
            i += 1;
            let (mut n, mut shift) = (0usize, 0);
            loop {
                let byte = b[i];
                i += 1;
                n |= usize::from(byte & 0x7F) << shift;
                if byte & 0x80 == 0 {
                    break;
                }
                shift += 7;
            }
            if sid == id {
                return b[i];
            }
            i += n;
        }
        0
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
        let funcs: Vec<_> = m.defined_funcs().map(|(id, f)| (id, forge_wasm::lower::compile_function(&m.decls, f).unwrap())).collect();
        let write = |fold| test_util::write_obj("wasm32-unknown-unknown", &m.decls, &funcs, &ObjectOptions { fold_identical: fold, ..Default::default() }).unwrap();
        let (plain, folded) = (write(false), write(true));
        assert_eq!((wasm_count(&plain, 10), wasm_count(&plain, 11)), (5, 2));
        assert_eq!((wasm_count(&folded, 10), wasm_count(&folded, 11)), (3, 1));
        assert!(folded.len() < plain.len() && folded.windows(2).any(|w| w == [1, b'c']));
    }

    struct FailAfter(usize);
    impl std::io::Write for FailAfter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.0 == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "simulated write failure"));
            }
            let n = buf.len().min(self.0);
            self.0 -= n;
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }

    struct ChunkedVec(Vec<u8>, usize);
    impl std::io::Write for ChunkedVec {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = buf.len().min(self.1);
            self.0.extend_from_slice(&buf[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }

    fn streaming_sample(triple: &Triple, weak: bool, lsda: bool) -> (ModuleDecls, Vec<(FuncId, CompiledFunction)>) {
        let mut decls = ModuleDecls::default();
        let sig = Signature::new(&[], &[]);
        let f_hot = decls.declare_func("hot_fn", sig.clone(), Linkage::Export);
        let f_ext = decls.declare_func("ext_callee", sig.clone(), Linkage::Import);
        let f_weak = weak.then(|| decls.declare_func("weak_fn", sig, Linkage::Weak));
        let d_ro = decls.declare_data("static_ro", Linkage::Export, DataKind::ReadOnly);
        decls.define_data(d_ro, 8, vec![0; 16], vec![
            forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f_hot), addend: 0 },
            forge_ir::DataReloc { offset: 8, target: IrSymbol::Func(f_ext), addend: 0 },
        ]);
        let (code, r, unwind) = match triple.arch {
            forge_codegen::Arch::X86_64 => (
                vec![0x55, 0x48, 0x89, 0xe5, 0xe8, 0, 0, 0, 0, 0x5d, 0xc3],
                Reloc { offset: 5, kind: RelocKind::X86CallPc32, target: RelocTarget::Func(f_ext), addend: 0 },
                if triple.format == BinaryFormat::Coff {
                    UnwindInfo::None
                } else if triple.format == BinaryFormat::MachO && lsda {
                    UnwindInfo::DwarfCfi(vec![0x41, 0x0e, 0x10, 0x86, 0x02])
                } else {
                    UnwindInfo::CompactUnwind(0x0100_0000)
                },
            ),
            _ => (
                test_util::words(&[0x9400_0000, 0xd65f_03c0]),
                Reloc { offset: 0, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(f_ext), addend: 0 },
                if triple.format == BinaryFormat::Coff { UnwindInfo::None } else { UnwindInfo::CompactUnwind(0x0200_0000) },
            ),
        };
        let lsda_bytes = if lsda && triple.format != BinaryFormat::Coff { vec![0xff, 0xff, 0x01, 0x00] } else { Vec::new() };
        let mut funcs = vec![(f_hot, CompiledFunction { code: code.clone(), relocs: vec![r], align: 16, unwind: unwind.clone(), lsda: lsda_bytes, ..Default::default() })];
        if let Some(fw) = f_weak {
            funcs.push((fw, CompiledFunction { code: vec![0xc3; 4], align: 4, unwind, ..Default::default() }));
        }
        decls.debug = Some(Box::new(DebugInfo {
            producer: "forge".into(),
            name: "unit.rs".into(),
            comp_dir: "/src".into(),
            files: vec!["unit.rs".into()],
            funcs: vec![DebugFunc { func: f_hot, name: "hot_fn".into(), linkage_name: "hot_fn".into(), file: 0, line: 10 }],
            ..Default::default()
        }));
        (decls, funcs)
    }

    #[test]
    fn write_object_to_handles_chunked_writes_and_io_errors() {
        let targets = [
            ("x86_64-unknown-linux-gnu", true, true),
            ("x86_64-apple-darwin", false, true),
            ("aarch64-apple-darwin", false, false),
            ("x86_64-pc-windows-msvc", true, false),
            ("x86_64-pc-windows-msvc", false, false),
        ];
        for (triple_str, weak, lsda) in targets {
            let triple = Triple::parse(triple_str).unwrap();
            let (decls, funcs) = streaming_sample(&triple, weak, lsda);
            let opts = ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() };
            let expected = write_object(&triple, &decls, &funcs, &opts).unwrap();
            let mut chunked = ChunkedVec(Vec::new(), 7);
            write_object_to(&triple, &decls, &funcs, &opts, &mut chunked).unwrap();
            assert_eq!(chunked.0, expected, "{triple_str}: chunked stream differed");
            for limit in [0usize, 16, 64, 256] {
                let err = write_object_to(&triple, &decls, &funcs, &opts, &mut FailAfter(limit)).unwrap_err();
                assert!(err.0.contains("simulated write failure"), "{triple_str} limit={limit}: {err}");
            }
        }
    }
}
