//! CodeView debug information for COFF (`.debug$S` and `.debug$T`), as
//! LLVM writes it for MSVC targets: what the linker turns into the PDB
//! that debuggers, `dbghelp` (and so Rust's backtraces) and profilers read.
//!
//! * `.debug$S` starts with the object's `S_OBJNAME` and `S_COMPILE3`.
//!   Each function is an `S_GPROC32_ID` (`S_LPROC32_ID` when local) with
//!   its name, code range and `LF_FUNC_ID`, ended by `S_PROC_ID_END`, and
//!   has a line table: the line of each code offset, in blocks of one
//!   file each. The file names (in a string table) and their entries in
//!   the file checksum table, which the line tables refer to, end the
//!   object's `.debug$S`.
//! * A function in a COMDAT section has its records and its line table in
//!   a `.debug$S` of its own, which the caller puts in the function's
//!   COMDAT (associative): when the linker drops the function, they go
//!   with it. The other functions' records follow the header.
//! * `.debug$T` holds the type records the procedures name: one empty
//!   `LF_ARGLIST`, one `void ()` procedure type that refers to it, and an
//!   `LF_FUNC_ID` per name.

use forge_codegen::DebugFrameBase;
use forge_ir::{DebugFunc, DebugInfo, DebugTypeKind, DebugVar};
use object::pe;
use object::write::{Object, Relocation, SectionId, SymbolId};
use object::{RelocationFlags, SectionKind};
use rustc_hash::FxHashMap;

use crate::ObjectError;
use crate::dwarf::{VarIndex, lookup_slot};

/// A function with code of its own in the object.
pub(crate) struct CvFunc<'a> {
    pub sym: SymbolId,
    /// Addend for `sym` when it names a section rather than the function.
    pub addend: i64,
    pub size: u32,
    /// Byte length from function start covered by `slots` (equals `size` except
    /// for Win64 C++ EH functions with trailing funclets whose `rbp` holds the
    /// establisher's `rsp` rather than the parent frame pointer).
    pub var_range_len: u32,
    pub func: &'a DebugFunc,
    /// `(code offset, packed location)` rows, by increasing offset (see
    /// [`forge_ir::pack_loc`]); the function's own line covers the code
    /// before the first row.
    pub rows: &'a [(u32, u64)],
    /// External linkage (`S_GPROC32_ID`), else local (`S_LPROC32_ID`).
    pub global: bool,
    /// In a COMDAT: its records go to a `.debug$S` of its own.
    pub comdat: bool,
    /// Base register that `slots` offsets are relative to.
    pub frame_base: DebugFrameBase,
    /// Frame offset of each IR stack slot, sorted by slot index.
    pub slots: &'a [(u32, i64)],
}

const CV_SIGNATURE_C13: u32 = 4;
const DEBUG_S_SYMBOLS: u32 = 0xf1;
const DEBUG_S_LINES: u32 = 0xf2;
const DEBUG_S_STRINGTABLE: u32 = 0xf3;
const DEBUG_S_FILECHKSMS: u32 = 0xf4;

const S_OBJNAME: u16 = 0x1101;
const S_COMPILE3: u16 = 0x113c;
const S_LOCAL: u16 = 0x113e;
const S_DEFRANGE_REGISTER_REL: u16 = 0x1145;
const S_LPROC32_ID: u16 = 0x1146;
const S_GPROC32_ID: u16 = 0x1147;
const S_PROC_ID_END: u16 = 0x114f;

const LF_PROCEDURE: u16 = 0x1008;
const LF_ARGLIST: u16 = 0x1201;
const LF_STRUCTURE: u16 = 0x1505;
const LF_FUNC_ID: u16 = 0x1601;
/// `CV_prop_t::fwdref`: opaque forward declaration with zero fields and no field list.
const CV_PROP_FWDREF: u16 = 0x0080;
const LF_USHORT: u16 = 0x8002;
const LF_ULONG: u16 = 0x8004;
/// The first type index of an object's own records.
const FIRST_TYPE: u32 = 0x1000;
const T_VOID: u32 = 0x0003;
const T_BOOL08: u32 = 0x0030;
const T_REAL32: u32 = 0x0040;
const T_REAL64: u32 = 0x0041;
const T_REAL128: u32 = 0x0045;
const T_REAL16: u32 = 0x0046;
const T_INT1: u32 = 0x0068;
const T_UINT1: u32 = 0x0069;
const T_INT2: u32 = 0x0072;
const T_UINT2: u32 = 0x0073;
const T_INT4: u32 = 0x0074;
const T_UINT4: u32 = 0x0075;
const T_INT8: u32 = 0x0076;
const T_UINT8: u32 = 0x0077;
const T_INT16: u32 = 0x0078;
const T_UINT16: u32 = 0x0079;
const T_CHAR32: u32 = 0x007b;
const T_32PVOID: u32 = 0x0403;
const T_64PVOID: u32 = 0x0603;

const CV_AMD64_RBP: u16 = 0x014e;
const CV_AMD64_RSP: u16 = 0x014f;
const CV_ARM64_FP: u16 = 0x004f;
const CV_ARM64_SP: u16 = 0x0051;

/// Maximum byte span covered by a single `CV_LVAR_ADDR_RANGE` (`u16` cap).
const MAX_DEFRANGE: u32 = 0xf000;

/// `CV_CFL_RUST`.
const LANGUAGE_RUST: u32 = 0x15;
/// `CV_CFL_X64` and `CV_CFL_ARM64`.
const MACHINE_X64: u16 = 0xd0;
const MACHINE_ARM64: u16 = 0xf6;

/// A file checksum entry without a checksum: name offset, size, kind.
const FILE_ENTRY: u32 = 8;

/// Cap on strings written into CodeView symbol/type records, leaving room
/// for fixed fields, the NUL terminator, and 4-byte padding well under
/// LLVM's `0xff00` record limit (`u16::MAX` wire cap).
const MAX_RECORD_NAME: usize = 0xf000;

fn truncate_name(s: &str) -> &str {
    if s.len() <= MAX_RECORD_NAME { s } else { &s[..s.floor_char_boundary(MAX_RECORD_NAME)] }
}

fn u16le(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn u32le(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn cstr(out: &mut Vec<u8>, s: &str) {
    out.extend(s.bytes().filter(|&b| b != 0));
    out.push(0);
}

/// The length field of a record with `body`: what follows the field,
/// with the padding that makes the whole record a multiple of 4 bytes.
fn record_len(body: &[u8]) -> u16 {
    let len = (4 + body.len()).next_multiple_of(4) - 2;
    u16::try_from(len).expect("CodeView record exceeds u16 length limit")
}

/// A symbol record: kind and `body`, padded with zeros as LLVM pads it.
fn symbol(out: &mut Vec<u8>, kind: u16, body: &[u8]) {
    let len = record_len(body);
    u16le(out, len);
    u16le(out, kind);
    out.extend_from_slice(body);
    out.resize(out.len() + usize::from(len) - 2 - body.len(), 0);
}

/// A type record, padded with `LF_PAD` bytes.
fn type_record(out: &mut Vec<u8>, leaf: u16, body: &[u8]) {
    let len = record_len(body);
    u16le(out, len);
    u16le(out, leaf);
    out.extend_from_slice(body);
    let pad = usize::from(len) - 2 - body.len();
    out.extend((0..pad).map(|k| 0xf0 + (pad - k) as u8));
}

/// The contents of a `.debug$S` section, and where in it a function's
/// address goes: `(offset of a SECREL / SECTION pair, symbol)`.
struct DebugS {
    data: Vec<u8>,
    relocs: Vec<(usize, SymbolId, i64)>,
}

impl DebugS {
    fn new() -> DebugS {
        DebugS { data: CV_SIGNATURE_C13.to_le_bytes().to_vec(), relocs: Vec::new() }
    }

    /// Appends a subsection of `kind` with `body`, whose address pairs are
    /// at `relocs` (offsets into `body`).
    fn subsection(&mut self, kind: u32, body: &[u8], relocs: &[(usize, SymbolId, i64)]) {
        u32le(&mut self.data, kind);
        u32le(&mut self.data, body.len() as u32);
        let base = self.data.len();
        self.data.extend_from_slice(body);
        self.data.resize(self.data.len().next_multiple_of(4), 0);
        self.relocs.extend(relocs.iter().map(|&(at, sym, addend)| (base + at, sym, addend)));
    }

    /// Writes it to `sec`, with its relocations.
    fn write(self, obj: &mut Object<'_>, sec: SectionId, amd64: bool) -> Result<(), ObjectError> {
        obj.append_section_data(sec, &self.data, 4);
        let (secrel, section) = if amd64 {
            (pe::IMAGE_REL_AMD64_SECREL, pe::IMAGE_REL_AMD64_SECTION)
        } else {
            (pe::IMAGE_REL_ARM64_SECREL, pe::IMAGE_REL_ARM64_SECTION)
        };
        for (at, symbol, addend) in self.relocs {
            // Only SECREL is an offset: SECTION holds a section index.
            for (offset, typ, addend) in [(at, secrel, addend), (at + 4, section, 0)] {
                let flags = RelocationFlags::Coff { typ };
                obj.add_relocation(sec, Relocation { offset: offset as u64, symbol, addend, flags })
                    .map_err(|e| ObjectError(e.to_string()))?;
            }
        }
        Ok(())
    }
}

fn cv_basic_type(kind: DebugTypeKind, size: u32) -> Option<u32> {
    Some(match (kind, size) {
        (DebugTypeKind::Signed, 1) => T_INT1,
        (DebugTypeKind::Signed, 2) => T_INT2,
        (DebugTypeKind::Signed, 4) => T_INT4,
        (DebugTypeKind::Signed, 8) => T_INT8,
        (DebugTypeKind::Signed, 16) => T_INT16,
        (DebugTypeKind::Unsigned, 1) => T_UINT1,
        (DebugTypeKind::Unsigned, 2) => T_UINT2,
        (DebugTypeKind::Unsigned, 4) => T_UINT4,
        (DebugTypeKind::Unsigned, 8) => T_UINT8,
        (DebugTypeKind::Unsigned, 16) => T_UINT16,
        (DebugTypeKind::Float, 2) => T_REAL16,
        (DebugTypeKind::Float, 4) => T_REAL32,
        (DebugTypeKind::Float, 8) => T_REAL64,
        (DebugTypeKind::Float, 16) => T_REAL128,
        (DebugTypeKind::Bool, 1) => T_BOOL08,
        (DebugTypeKind::Char, 4) => T_CHAR32,
        (DebugTypeKind::Pointer, 4) => T_32PVOID,
        (DebugTypeKind::Pointer, 8) => T_64PVOID,
        (DebugTypeKind::Unit, _) => T_VOID,
        _ => return None,
    })
}

fn cv_base_reg(base: DebugFrameBase, amd64: bool) -> Option<u16> {
    match (base, amd64) {
        (DebugFrameBase::FramePointer, true) => Some(CV_AMD64_RBP),
        (DebugFrameBase::StackPointer, true) => Some(CV_AMD64_RSP),
        (DebugFrameBase::FramePointer, false) => Some(CV_ARM64_FP),
        (DebugFrameBase::StackPointer, false) => Some(CV_ARM64_SP),
        (DebugFrameBase::Cfa, _) => None,
    }
}

fn write_numeric_leaf(out: &mut Vec<u8>, size: u32) {
    if size < 0x8000 {
        u16le(out, size as u16);
    } else if size <= u16::MAX as u32 {
        u16le(out, LF_USHORT);
        u16le(out, size as u16);
    } else {
        u16le(out, LF_ULONG);
        u32le(out, size);
    }
}

/// Appends `f`'s procedure records (plus `S_LOCAL` and `S_DEFRANGE_REGISTER_REL`
/// for its variables) to the symbol records `syms`, and address pairs to `relocs`.
fn proc(
    syms: &mut Vec<u8>,
    relocs: &mut Vec<(usize, SymbolId, i64)>,
    f: &CvFunc<'_>,
    type_index: u32,
    vars: &[&DebugVar],
    struct_types: &FxHashMap<(&str, u32), u32>,
    amd64: bool,
) {
    let name = truncate_name(&f.func.name);
    let mut body = Vec::with_capacity(40 + name.len());
    u32le(&mut body, 0); // parent
    u32le(&mut body, 0); // end (the linker sets it)
    u32le(&mut body, 0); // next
    u32le(&mut body, f.size);
    u32le(&mut body, 0); // debug start
    u32le(&mut body, 0); // debug end
    u32le(&mut body, type_index);
    relocs.push((syms.len() + 4 + body.len(), f.sym, f.addend));
    u32le(&mut body, 0); // offset (SECREL)
    u16le(&mut body, 0); // section (SECTION)
    body.push(0); // flags
    cstr(&mut body, name);
    symbol(syms, if f.global { S_GPROC32_ID } else { S_LPROC32_ID }, &body);
    if !vars.is_empty()
        && let Some(reg) = cv_base_reg(f.frame_base, amd64)
    {
        let mut local_body = Vec::new();
        let mut range_body = [0u8; 16];
        for &v in vars {
            let Some(slot) = v.slot else { continue };
            let Some(base_off) = lookup_slot(f.slots, slot) else { continue };
            let Some(offset) = base_off.checked_add(v.offset).and_then(|o| i32::try_from(o).ok()) else { continue };
            let vtype = cv_basic_type(v.type_kind, v.type_size)
                .or_else(|| struct_types.get(&(truncate_name(&v.type_name), v.type_size)).copied())
                .unwrap_or(T_VOID);
            local_body.clear();
            u32le(&mut local_body, vtype);
            u16le(&mut local_body, u16::from(v.arg)); // CV_LVARFLAGS::fIsParam
            cstr(&mut local_body, truncate_name(&v.name));
            symbol(syms, S_LOCAL, &local_body);
            // Emit one or more S_DEFRANGE_REGISTER_REL chunks covering the parent body.
            let range_end = f.var_range_len.min(f.size);
            let mut start = 0u32;
            while start < range_end {
                let len = (range_end - start).min(MAX_DEFRANGE);
                range_body[0..2].copy_from_slice(&reg.to_le_bytes());
                range_body[2..4].copy_from_slice(&0u16.to_le_bytes());
                range_body[4..8].copy_from_slice(&offset.to_le_bytes());
                range_body[8..12].copy_from_slice(&0u32.to_le_bytes());
                range_body[12..14].copy_from_slice(&0u16.to_le_bytes());
                range_body[14..16].copy_from_slice(&(len as u16).to_le_bytes());
                relocs.push((syms.len() + 4 + 8, f.sym, f.addend + i64::from(start)));
                symbol(syms, S_DEFRANGE_REGISTER_REL, &range_body);
                start += len;
            }
        }
    }
    symbol(syms, S_PROC_ID_END, &[]);
}

/// The line table of a function of `size` bytes with the location
/// `rows` (empty: none): its lines by code offset, in one
/// block per run of a file. Like the DWARF line table, it starts with the
/// function's own line; a row without a line, or in none of `files`,
/// continues the line before it. Of rows at the same offset the last one
/// counts, and a row with the line before it adds nothing.
fn lines(func: &DebugFunc, locs: &[(u32, u64)], size: u32, files: u32) -> Vec<u8> {
    let head = forge_ir::pack_loc(func.file, func.line, 0);
    let mut rows: Vec<(u32, u32, u32)> = Vec::new();
    for (off, loc) in std::iter::once((0, head)).chain(locs.iter().copied()) {
        let (file, line, _) = forge_ir::unpack_loc(loc);
        if line == 0 || file >= files || off >= size {
            continue;
        }
        if rows.last().is_some_and(|r| r.0 == off) {
            rows.pop();
        }
        if rows.last().is_none_or(|r| (r.1, r.2) != (file, line)) {
            rows.push((off, file, line));
        }
    }
    if rows.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(12 + 12 * 2 + rows.len() * 8);
    u32le(&mut out, 0); // offset (SECREL)
    u16le(&mut out, 0); // section (SECTION)
    u16le(&mut out, 0); // flags: no columns
    u32le(&mut out, size);
    for block in rows.chunk_by(|a, b| a.1 == b.1) {
        u32le(&mut out, block[0].1 * FILE_ENTRY);
        u32le(&mut out, block.len() as u32);
        u32le(&mut out, 12 + 8 * block.len() as u32);
        for &(off, _, line) in block {
            u32le(&mut out, off);
            // The line, no end delta, not a statement (as LLVM marks Rust's).
            u32le(&mut out, line.min(0xff_ffff));
        }
    }
    out
}

/// Appends the subsections of `f` (its procedure and line table) to `s`.
fn function(
    s: &mut DebugS,
    f: &CvFunc<'_>,
    type_index: u32,
    files: u32,
    vars: &[&DebugVar],
    struct_types: &FxHashMap<(&str, u32), u32>,
    amd64: bool,
) {
    let (mut syms, mut relocs) = (Vec::new(), Vec::new());
    proc(&mut syms, &mut relocs, f, type_index, vars, struct_types, amd64);
    s.subsection(DEBUG_S_SYMBOLS, &syms, &relocs);
    let lines = lines(f.func, f.rows, f.size, files);
    if !lines.is_empty() {
        s.subsection(DEBUG_S_LINES, &lines, &[(0, f.sym, f.addend)]);
    }
}

/// A file's name as the PDB has it, as LLVM writes it: joined to
/// `dir` when relative; with backslashes, and without `.` and `..`
/// components, when a Windows path.
fn full_path(dir: &str, name: &str) -> String {
    let windows_abs = |p: &str| p.starts_with(['\\', '/']) || p.as_bytes().get(1) == Some(&b':');
    if name.starts_with('/') || (dir.starts_with('/') && !windows_abs(name)) {
        // A Unix path, as it is, with one separator: the directory may
        // already end with '/' (as LLVM's getFullFilepath joins it).
        let sep = if dir.ends_with('/') { "" } else { "/" };
        return if name.starts_with('/') || dir.is_empty() { name.to_string() } else { format!("{dir}{sep}{name}") };
    }
    let path = if windows_abs(name) || dir.is_empty() { name.to_string() } else { format!("{dir}\\{name}") };
    let path = path.replace('/', "\\");
    // Keep a leading `\\` (a network path).
    let (lead, rest) = match path.strip_prefix("\\\\") {
        Some(rest) => ("\\\\", rest),
        None => ("", &path[..]),
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in rest.split('\\') {
        match part {
            "." => {}
            "" if !parts.is_empty() => {}
            ".." if parts.last().is_some_and(|p| !p.is_empty() && *p != "..") => {
                // Nothing is above a drive or UNC share root.
                let drive_root = parts.last().unwrap().ends_with(':');
                let unc_root = !lead.is_empty() && parts.len() <= 2;
                if !drive_root && !unc_root {
                    parts.pop();
                }
            }
            _ => parts.push(part),
        }
    }
    format!("{lead}{}", parts.join("\\"))
}

/// Writes the CodeView sections of `funcs` (in function order). Returns,
/// per function, the `.debug$S` of its own when it is in a COMDAT.
pub(crate) fn emit(obj: &mut Object<'_>, dbg: &DebugInfo, funcs: &[CvFunc<'_>], amd64: bool) -> Result<Vec<Option<SectionId>>, ObjectError> {
    // Types: `void ()`, then one function id per name.
    let mut types = Vec::new();
    u32le(&mut types, CV_SIGNATURE_C13);
    let mut arglist = Vec::new();
    u32le(&mut arglist, 0);
    type_record(&mut types, LF_ARGLIST, &arglist);
    let mut procedure = Vec::new();
    u32le(&mut procedure, T_VOID);
    procedure.push(0); // near C
    procedure.push(0); // attributes
    u16le(&mut procedure, 0); // parameters
    u32le(&mut procedure, FIRST_TYPE);
    type_record(&mut types, LF_PROCEDURE, &procedure);
    let mut ids: FxHashMap<&str, u32> = FxHashMap::default();
    let mut type_of = Vec::with_capacity(funcs.len());
    for f in funcs {
        let name = truncate_name(&f.func.name);
        let next = FIRST_TYPE + 2 + ids.len() as u32;
        type_of.push(*ids.entry(name).or_insert_with(|| {
            let mut body = Vec::with_capacity(9 + name.len());
            u32le(&mut body, 0); // scope
            u32le(&mut body, FIRST_TYPE + 1);
            cstr(&mut body, name);
            type_record(&mut types, LF_FUNC_ID, &body);
            next
        }));
    }
    // Group variables by function once in O(V) into a flat CSR index and emit
    // opaque LF_STRUCTURE records in `.debug$T` for composite variable types.
    let vars_by_func = VarIndex::build(&dbg.vars, funcs.len());
    let mut struct_types: FxHashMap<(&str, u32), u32> = FxHashMap::default();
    if !dbg.vars.is_empty() {
        let mut next_type = FIRST_TYPE + 2 + ids.len() as u32;
        for v in &dbg.vars {
            if cv_basic_type(v.type_kind, v.type_size).is_none() {
                let name = truncate_name(&v.type_name);
                struct_types.entry((name, v.type_size)).or_insert_with(|| {
                    let ti = next_type;
                    next_type += 1;
                    let mut body = Vec::with_capacity(24 + name.len());
                    u16le(&mut body, 0); // count
                    u16le(&mut body, CV_PROP_FWDREF); // properties: forward reference (no field list)
                    u32le(&mut body, 0); // field list
                    u32le(&mut body, 0); // derived
                    u32le(&mut body, 0); // vshape
                    write_numeric_leaf(&mut body, v.type_size);
                    cstr(&mut body, name);
                    type_record(&mut types, LF_STRUCTURE, &body);
                    ti
                });
            }
        }
    }

    let files = dbg.files.len() as u32;
    let main = obj.add_section(Vec::new(), b".debug$S".to_vec(), SectionKind::Debug);
    let mut head = DebugS::new();
    let mut syms = Vec::new();
    let mut objname = Vec::new();
    u32le(&mut objname, 0); // signature
    cstr(&mut objname, "");
    symbol(&mut syms, S_OBJNAME, &objname);
    let mut compile = Vec::new();
    u32le(&mut compile, LANGUAGE_RUST);
    u16le(&mut compile, if amd64 { MACHINE_X64 } else { MACHINE_ARM64 });
    for _ in 0..8 {
        u16le(&mut compile, 0); // front and back end versions
    }
    cstr(&mut compile, truncate_name(&dbg.producer));
    symbol(&mut syms, S_COMPILE3, &compile);
    head.subsection(DEBUG_S_SYMBOLS, &syms, &[]);

    let mut own = Vec::with_capacity(funcs.len());
    let threads = crate::parallel_limit(funcs.len(), crate::PAR_THRESHOLD);
    if threads > 1 {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        const CHUNK: usize = 64;
        struct EncodedCv {
            syms: Vec<u8>,
            relocs: Vec<(usize, SymbolId, i64)>,
            lines: Vec<u8>,
        }
        let num_chunks = funcs.len().div_ceil(CHUNK);
        let slots: Vec<Mutex<Vec<EncodedCv>>> = (0..num_chunks).map(|_| Mutex::new(Vec::new())).collect();
        let next = AtomicUsize::new(0);
        let type_of_ref = &type_of;
        let vars_ref = &vars_by_func;
        let struct_types_ref = &struct_types;
        forge_ir::threads::run(threads.min(num_chunks), || {
            loop {
                let ci = next.fetch_add(1, Ordering::Relaxed);
                if ci >= num_chunks {
                    break;
                }
                let start = ci * CHUNK;
                let end = (start + CHUNK).min(funcs.len());
                let mut out = Vec::with_capacity(end - start);
                for k in start..end {
                    let f = &funcs[k];
                    let vars = vars_ref.get(f.func.func);
                    let mut syms_buf = Vec::new();
                    let mut rels = Vec::new();
                    proc(&mut syms_buf, &mut rels, f, type_of_ref[k], vars, struct_types_ref, amd64);
                    let line_buf = lines(f.func, f.rows, f.size, files);
                    out.push(EncodedCv { syms: syms_buf, relocs: rels, lines: line_buf });
                }
                *slots[ci].lock().unwrap() = out;
            }
        });
        let mut idx = 0usize;
        for slot in slots {
            for enc in slot.into_inner().unwrap() {
                let f = &funcs[idx];
                idx += 1;
                if f.comdat {
                    let sec = obj.add_section(Vec::new(), b".debug$S".to_vec(), SectionKind::Debug);
                    obj.section_symbol(sec);
                    let mut s = DebugS::new();
                    s.subsection(DEBUG_S_SYMBOLS, &enc.syms, &enc.relocs);
                    if !enc.lines.is_empty() {
                        s.subsection(DEBUG_S_LINES, &enc.lines, &[(0, f.sym, f.addend)]);
                    }
                    s.write(obj, sec, amd64)?;
                    own.push(Some(sec));
                } else {
                    head.subsection(DEBUG_S_SYMBOLS, &enc.syms, &enc.relocs);
                    if !enc.lines.is_empty() {
                        head.subsection(DEBUG_S_LINES, &enc.lines, &[(0, f.sym, f.addend)]);
                    }
                    own.push(None);
                }
            }
        }
    } else {
        for (f, &type_index) in funcs.iter().zip(&type_of) {
            let vars = vars_by_func.get(f.func.func);
            if f.comdat {
                let sec = obj.add_section(Vec::new(), b".debug$S".to_vec(), SectionKind::Debug);
                // A COMDAT's sections each need a symbol.
                obj.section_symbol(sec);
                let mut s = DebugS::new();
                function(&mut s, f, type_index, files, vars, &struct_types, amd64);
                s.write(obj, sec, amd64)?;
                own.push(Some(sec));
            } else {
                function(&mut head, f, type_index, files, vars, &struct_types, amd64);
                own.push(None);
            }
        }
    }

    // The files, in order: a line table names file `k` by the offset of
    // its checksum entry, `k * FILE_ENTRY`.
    let mut strings = vec![0];
    let mut checksums = Vec::with_capacity(dbg.files.len() * FILE_ENTRY as usize);
    for name in &dbg.files {
        u32le(&mut checksums, strings.len() as u32);
        checksums.extend_from_slice(&[0, 0]); // no checksum
        u16le(&mut checksums, 0); // padding
        cstr(&mut strings, &full_path(&dbg.comp_dir, name));
    }
    head.subsection(DEBUG_S_STRINGTABLE, &strings, &[]);
    // MSVC's linker drops the whole object's debug info (LNK4209) when
    // the checksum table is empty.
    if !checksums.is_empty() {
        head.subsection(DEBUG_S_FILECHKSMS, &checksums, &[]);
    }
    head.write(obj, main, amd64)?;
    let tsec = obj.add_section(Vec::new(), b".debug$T".to_vec(), SectionKind::Debug);
    obj.append_section_data(tsec, &types, 4);
    Ok(own)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::FuncId;

    #[test]
    fn file_names_are_full_windows_paths() {
        let dir = r"D:\work\app";
        assert_eq!(full_path(dir, r"src\main.rs"), r"D:\work\app\src\main.rs");
        assert_eq!(full_path(dir, "src/lib/../main.rs"), r"D:\work\app\src\main.rs");
        assert_eq!(full_path(dir, r".\src\.\main.rs"), r"D:\work\app\src\main.rs");
        assert_eq!(full_path(dir, r"C:\rust\library\core\src\fmt\mod.rs"), r"C:\rust\library\core\src\fmt\mod.rs");
        assert_eq!(full_path(dir, "C:/rust//core/src/hint.rs"), r"C:\rust\core\src\hint.rs");
        assert_eq!(full_path(dir, r"\\server\share\x.rs"), r"\\server\share\x.rs");
        assert_eq!(full_path(dir, r"\\server\share\..\x.rs"), r"\\server\share\x.rs");
        assert_eq!(full_path(dir, r"\\server\share\dir\..\..\x.rs"), r"\\server\share\x.rs");
        assert_eq!(full_path(dir, r"\\server\..\x.rs"), r"\\server\x.rs");
        assert_eq!(full_path("", r"src\main.rs"), r"src\main.rs");
        assert_eq!(full_path(r"C:\", r"..\x.rs"), r"C:\x.rs");
        // Unix paths (a remapped prefix) are kept.
        assert_eq!(full_path("/rustc/abc", "library/core/src/lib.rs"), "/rustc/abc/library/core/src/lib.rs");
        assert_eq!(full_path(dir, "/rustc/abc/library/core/src/lib.rs"), "/rustc/abc/library/core/src/lib.rs");
        // A Unix directory ending with '/' is not given a second separator
        // ("//x" is a network path on Windows).
        assert_eq!(full_path("/", "src/main.rs"), "/src/main.rs");
        assert_eq!(full_path("/rustc/abc/", "library/core/src/lib.rs"), "/rustc/abc/library/core/src/lib.rs");
    }

    #[test]
    fn line_tables_keep_the_last_row_of_an_offset() {
        use forge_ir::pack_loc;
        let func = DebugFunc { func: forge_ir::FuncId::new(0), name: "f".into(), linkage_name: String::new(), file: 0, line: 10 };
        let rows = [
            (0, pack_loc(0, 11, 5)), // replaces the function's own line
            (4, pack_loc(0, 11, 9)), // the same line
            (6, pack_loc(0, 0, 0)),  // no line
            (8, pack_loc(1, 3, 1)),  // another file
            (8, pack_loc(1, 4, 1)),  // the same offset
            (12, pack_loc(9, 7, 1)), // no such file
            (14, pack_loc(0, 12, 1)),
            (40, pack_loc(0, 13, 1)), // past the end
        ];
        let t = lines(&func, &rows, 20, 2);
        let words: Vec<u32> = t.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        assert_eq!(
            words,
            [
                0, 0, 20, // offset, section and flags, size
                0, 1, 20, 0, 11, // file 0: offset 0, line 11
                8, 1, 20, 8, 4, // file 1: offset 8, line 4
                0, 1, 20, 14, 12, // file 0: offset 14, line 12
            ]
        );
        assert!(lines(&DebugFunc { line: 0, ..func }, &[], 20, 2).is_empty());
    }

    #[test]
    fn truncate_name_respects_utf8_boundaries() {
        assert_eq!(truncate_name("short"), "short");

        let exact = "a".repeat(MAX_RECORD_NAME);
        assert_eq!(truncate_name(&exact), exact);

        let long_ascii = "a".repeat(70_000);
        assert_eq!(truncate_name(&long_ascii).len(), MAX_RECORD_NAME);

        // 2-byte ('é'), 3-byte ('€'), and 4-byte ('🦀') chars straddling MAX_RECORD_NAME.
        for (ch, back) in [('é', 1), ('€', 2), ('🦀', 3)] {
            let prefix = "x".repeat(MAX_RECORD_NAME - back);
            let s = format!("{prefix}{ch}tail");
            assert!(!s.is_char_boundary(MAX_RECORD_NAME));
            let t = truncate_name(&s);
            assert_eq!(t, prefix);
            assert!(t.len() <= MAX_RECORD_NAME);
        }
    }

    #[test]
    #[should_panic(expected = "CodeView record exceeds u16 length limit")]
    fn symbol_rejects_oversized_record() {
        let mut out = Vec::new();
        symbol(&mut out, S_GPROC32_ID, &vec![0u8; 0x10000]);
    }

    #[test]
    #[should_panic(expected = "CodeView record exceeds u16 length limit")]
    fn type_record_rejects_oversized_record() {
        let mut out = Vec::new();
        type_record(&mut out, LF_FUNC_ID, &vec![0u8; 0x10000]);
    }

    #[test]
    fn codeview_emission_scales_linearly_for_40k_functions() {
        use object::{Architecture, BinaryFormat, Endianness};

        const NF: usize = 40_000;
        const NV: usize = 5;
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text = obj.add_section(Vec::new(), b".text".to_vec(), SectionKind::Text);
        let sym = obj.section_symbol(text);
        let mut funcs = Vec::with_capacity(NF);
        let mut vars = Vec::with_capacity(NF * NV);
        for i in 0..NF {
            let fid = FuncId::new(i);
            funcs.push(DebugFunc { func: fid, name: format!("m::f{i}"), linkage_name: format!("f{i}"), file: 0, line: 1 });
            for j in 0..NV {
                vars.push(DebugVar {
                    func: fid,
                    name: format!("v{j}"),
                    type_name: if j == 4 { "m::Pair".into() } else { "i64".into() },
                    type_size: if j == 4 { 16 } else { 8 },
                    type_kind: if j == 4 { DebugTypeKind::Composite } else { DebugTypeKind::Signed },
                    file: 0,
                    line: 2 + j as u32,
                    arg: j == 0,
                    slot: Some(j as u32),
                    offset: 0,
                });
            }
        }
        let dbg = DebugInfo {
            producer: "forge".into(),
            name: "big".into(),
            comp_dir: r"D:\w".into(),
            files: vec!["a.rs".into()],
            funcs,
            vars,
            ..Default::default()
        };
        let slots: Vec<(u32, i64)> = (0..NV as u32).map(|j| (j, -8 - 8 * i64::from(j))).collect();
        let cv: Vec<CvFunc<'_>> = dbg
            .funcs
            .iter()
            .enumerate()
            .map(|(i, func)| CvFunc {
                sym,
                addend: (i * 16) as i64,
                size: 16,
                var_range_len: 16,
                func,
                rows: &[],
                global: true,
                comdat: false,
                frame_base: DebugFrameBase::FramePointer,
                slots: &slots,
            })
            .collect();
        let t0 = std::time::Instant::now();
        emit(&mut obj, &dbg, &cv, true).unwrap();
        let elapsed = t0.elapsed();
        assert!(elapsed.as_secs_f64() < 5.0, "codeview::emit took {elapsed:?} for {NF} funcs x {NV} vars");
    }
}
