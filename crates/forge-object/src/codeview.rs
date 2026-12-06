//! CodeView debug information for COFF (`.debug$S` and `.debug$T`), as
//! LLVM writes it for MSVC targets: what the linker turns into the PDB
//! that debuggers, `dbghelp` (and so Rust's backtraces) and profilers read.
//!
//! * `.debug$S` starts with the object's `S_OBJNAME` and `S_COMPILE3`.
//!   Each function is an `S_GPROC32_ID` (`S_LPROC32_ID` when local) with
//!   its name, code range and `LF_FUNC_ID`, ended by `S_PROC_ID_END`.
//! * A function in a COMDAT section has its records in a `.debug$S` of
//!   its own, which the caller puts in the function's COMDAT (associative):
//!   when the linker drops the function, its records go with it. The other
//!   functions' records follow the header.
//! * `.debug$T` holds the type records the procedures name: one
//!   `void ()` procedure type and an `LF_FUNC_ID` per name.

use forge_ir::{DebugFunc, DebugInfo};
use object::pe;
use object::write::{Object, Relocation, SectionId, SymbolId};
use object::{RelocationFlags, SectionKind};

use crate::ObjectError;

/// A function with code of its own in the object.
pub(crate) struct CvFunc<'a> {
    pub sym: SymbolId,
    pub size: u32,
    pub func: &'a DebugFunc,
    /// External linkage (`S_GPROC32_ID`), else local (`S_LPROC32_ID`).
    pub global: bool,
    /// In a COMDAT: its records go to a `.debug$S` of its own.
    pub comdat: bool,
}

const CV_SIGNATURE_C13: u32 = 4;
const DEBUG_S_SYMBOLS: u32 = 0xf1;

const S_OBJNAME: u16 = 0x1101;
const S_COMPILE3: u16 = 0x113c;
const S_LPROC32_ID: u16 = 0x1146;
const S_GPROC32_ID: u16 = 0x1147;
const S_PROC_ID_END: u16 = 0x114f;

const LF_PROCEDURE: u16 = 0x1008;
const LF_ARGLIST: u16 = 0x1201;
const LF_FUNC_ID: u16 = 0x1601;
/// The first type index of an object's own records.
const FIRST_TYPE: u32 = 0x1000;
const T_VOID: u32 = 0x0003;

/// `CV_CFL_RUST`.
const LANGUAGE_RUST: u32 = 0x15;
/// `CV_CFL_X64` and `CV_CFL_ARM64`.
const MACHINE_X64: u16 = 0xd0;
const MACHINE_ARM64: u16 = 0xf6;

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
fn record_len(body: &[u8]) -> usize {
    (4 + body.len()).next_multiple_of(4) - 2
}

/// A symbol record: kind and `body`, padded with zeros as LLVM pads it.
fn symbol(out: &mut Vec<u8>, kind: u16, body: &[u8]) {
    let len = record_len(body);
    u16le(out, len as u16);
    u16le(out, kind);
    out.extend_from_slice(body);
    out.resize(out.len() + len - 2 - body.len(), 0);
}

/// A type record, padded with `LF_PAD` bytes.
fn type_record(out: &mut Vec<u8>, leaf: u16, body: &[u8]) {
    let len = record_len(body);
    u16le(out, len as u16);
    u16le(out, leaf);
    out.extend_from_slice(body);
    let pad = len - 2 - body.len();
    out.extend((0..pad).map(|k| 0xf0 + (pad - k) as u8));
}

/// The records of a symbol subsection, and where in them each function's
/// address goes: `(offset of its SECREL / SECTION pair, symbol)`.
#[derive(Default)]
struct Symbols {
    data: Vec<u8>,
    relocs: Vec<(usize, SymbolId)>,
}

impl Symbols {
    fn proc(&mut self, f: &CvFunc<'_>, type_index: u32) {
        let mut body = Vec::with_capacity(40 + f.func.name.len());
        u32le(&mut body, 0); // parent
        u32le(&mut body, 0); // end (the linker sets it)
        u32le(&mut body, 0); // next
        u32le(&mut body, f.size);
        u32le(&mut body, 0); // debug start
        u32le(&mut body, 0); // debug end
        u32le(&mut body, type_index);
        let at = 4 + body.len();
        u32le(&mut body, 0); // offset (SECREL)
        u16le(&mut body, 0); // section (SECTION)
        body.push(0); // flags
        cstr(&mut body, &f.func.name);
        self.relocs.push((self.data.len() + at, f.sym));
        symbol(&mut self.data, if f.global { S_GPROC32_ID } else { S_LPROC32_ID }, &body);
        symbol(&mut self.data, S_PROC_ID_END, &[]);
    }
}

/// Appends a symbol subsection with `syms` to the `.debug$S` `sec` (whose
/// data so far is `buf`), and its relocations.
fn subsection(buf: &mut Vec<u8>, syms: Symbols, amd64: bool, sec: SectionId, relocs: &mut Vec<(SectionId, u64, SymbolId, u16)>) {
    if syms.data.is_empty() {
        return;
    }
    u32le(buf, DEBUG_S_SYMBOLS);
    u32le(buf, syms.data.len() as u32);
    let base = buf.len();
    buf.extend_from_slice(&syms.data);
    buf.resize(buf.len().next_multiple_of(4), 0);
    let (secrel, section) = if amd64 {
        (pe::IMAGE_REL_AMD64_SECREL, pe::IMAGE_REL_AMD64_SECTION)
    } else {
        (pe::IMAGE_REL_ARM64_SECREL, pe::IMAGE_REL_ARM64_SECTION)
    };
    for (at, sym) in syms.relocs {
        relocs.push((sec, (base + at) as u64, sym, secrel));
        relocs.push((sec, (base + at + 4) as u64, sym, section));
    }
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
    let mut ids: rustc_hash::FxHashMap<&str, u32> = rustc_hash::FxHashMap::default();
    let mut type_of = Vec::with_capacity(funcs.len());
    for f in funcs {
        let next = FIRST_TYPE + 2 + ids.len() as u32;
        type_of.push(*ids.entry(f.func.name.as_str()).or_insert_with(|| {
            let mut body = Vec::with_capacity(9 + f.func.name.len());
            u32le(&mut body, 0); // scope
            u32le(&mut body, FIRST_TYPE + 1);
            cstr(&mut body, &f.func.name);
            type_record(&mut types, LF_FUNC_ID, &body);
            next
        }));
    }

    let mut relocs = Vec::new();
    let main = obj.add_section(Vec::new(), b".debug$S".to_vec(), SectionKind::Debug);
    let mut buf = Vec::new();
    u32le(&mut buf, CV_SIGNATURE_C13);
    let mut head = Symbols::default();
    let mut objname = Vec::new();
    u32le(&mut objname, 0); // signature
    cstr(&mut objname, "");
    symbol(&mut head.data, S_OBJNAME, &objname);
    let mut compile = Vec::new();
    u32le(&mut compile, LANGUAGE_RUST);
    u16le(&mut compile, if amd64 { MACHINE_X64 } else { MACHINE_ARM64 });
    for _ in 0..8 {
        u16le(&mut compile, 0); // front and back end versions
    }
    cstr(&mut compile, &dbg.producer);
    symbol(&mut head.data, S_COMPILE3, &compile);

    let mut own = Vec::with_capacity(funcs.len());
    for (f, &type_index) in funcs.iter().zip(&type_of) {
        if f.comdat {
            let sec = obj.add_section(Vec::new(), b".debug$S".to_vec(), SectionKind::Debug);
            // A COMDAT's sections each need a symbol.
            obj.section_symbol(sec);
            let mut syms = Symbols::default();
            syms.proc(f, type_index);
            let mut data = Vec::new();
            u32le(&mut data, CV_SIGNATURE_C13);
            subsection(&mut data, syms, amd64, sec, &mut relocs);
            obj.append_section_data(sec, &data, 4);
            own.push(Some(sec));
        } else {
            head.proc(f, type_index);
            own.push(None);
        }
    }
    subsection(&mut buf, head, amd64, main, &mut relocs);
    obj.append_section_data(main, &buf, 4);
    let tsec = obj.add_section(Vec::new(), b".debug$T".to_vec(), SectionKind::Debug);
    obj.append_section_data(tsec, &types, 4);
    for (sec, offset, symbol, typ) in relocs {
        obj.add_relocation(sec, Relocation { offset, symbol, addend: 0, flags: RelocationFlags::Coff { typ } })
            .map_err(|e| ObjectError(e.to_string()))?;
    }
    Ok(own)
}
