//! ELF64 relocatable objects (AArch64 and x86-64 Linux) on top of the
//! `object` crate.
//!
//! * Every function and data object gets its own section (`.text.<name>`,
//!   `.rodata.<name>`, ...), so `--gc-sections` drops what the link does not
//!   reach. `Weak` definitions are weak symbols without a COMDAT group (the
//!   `object` crate leaves relocation sections out of groups, which GNU ld
//!   rejects): the linker binds every reference to one copy and garbage
//!   collection drops the sections of the others.
//! * Symbols carry no prefix. `Import` declarations only become undefined
//!   symbols when a relocation refers to them (`symbols.rs`).
//! * Unwind information is `.eh_frame` (see [`eh_frame`]). Functions with
//!   landing pads (`panic=unwind`) get their LSDA in
//!   `.gcc_except_table.<name>` and a CIE that names the personality routine.
//! * `.note.GNU-stack` marks the stack non-executable.

use forge_codegen::{Arch, CompiledFunction, RelocKind, Triple, UnwindInfo};
use forge_ir::{DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use object::write::{Object, Relocation, SectionId, StandardSection, Symbol, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind, SymbolScope, elf,
};

use crate::symbols::Symbols;
use crate::fold::{ANON_DATA_PREFIX, fold_identical};
use crate::{ObjectError, ObjectOptions};

fn scope_of(l: Linkage) -> (SymbolScope, bool) {
    match l {
        Linkage::Export | Linkage::Import => (SymbolScope::Dynamic, false),
        Linkage::Hidden => (SymbolScope::Linkage, false),
        Linkage::Local => (SymbolScope::Compilation, false),
        Linkage::Weak | Linkage::WeakImport => (SymbolScope::Dynamic, true),
    }
}

/// The section type the linker and loader expect of the `.init_array`
/// family, as LLVM gives it.
fn elf_array_type(name: &str) -> Option<u32> {
    let is = |base: &str| name == base || name.strip_prefix(base).is_some_and(|rest| rest.starts_with('.'));
    if is(".init_array") {
        Some(elf::SHT_INIT_ARRAY)
    } else if is(".fini_array") {
        Some(elf::SHT_FINI_ARRAY)
    } else if is(".preinit_array") {
        Some(elf::SHT_PREINIT_ARRAY)
    } else {
        None
    }
}

pub(crate) fn write(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let x86 = match triple.arch {
        Arch::Aarch64 => false,
        Arch::X86_64 => true,
        #[allow(unreachable_patterns)]
        _ => return Err(ObjectError(format!("ELF for {:?} is not supported yet", triple.arch))),
    };
    let arch = if x86 { Architecture::X86_64 } else { Architecture::Aarch64 };
    let abs64 = if x86 { elf::R_X86_64_64 } else { elf::R_AARCH64_ABS64 };
    let mut obj = Object::new(BinaryFormat::Elf, arch, Endianness::Little);
    let mut syms = Symbols::new(decls, SymbolScope::Unknown);

    let (fcanon, dcanon) = fold_identical(decls, funcs, opts.fold_identical);
    let local_names = crate::local_names::local_names(decls, funcs, &fcanon);

    // Functions: one section each.
    let mut func_sec: Vec<SectionId> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if syms.funcs[id.index()].is_some() {
            return Err(ObjectError(format!("function {} compiled twice", d.name)));
        }
        let rep = fcanon[k] as usize;
        if rep != k && d.linkage == Linkage::Local {
            // Folded: references go to the representative.
            syms.funcs[id.index()] = syms.funcs[funcs[rep].0.index()];
            func_sec.push(func_sec[rep]);
            continue;
        }
        let (scope, weak) = scope_of(d.linkage);
        let raw_name = crate::parse_symbol_name(local_names.get(id).copied().unwrap_or(&d.name)).0;
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        syms.funcs[id.index()] = Some(sym);
        if rep != k {
            // Folded: an alias of the representative.
            obj.set_symbol_data(sym, func_sec[rep], 0, cf.code.len() as u64);
            func_sec.push(func_sec[rep]);
            continue;
        }
        let sec = obj.add_subsection(StandardSection::Text, crate::parse_symbol_name(&d.name).0.as_bytes());
        obj.set_section_data(sec, cf.code.as_slice(), cf.align.max(4) as u64);
        obj.set_symbol_data(sym, sec, 0, cf.code.len() as u64);
        func_sec.push(sec);
    }

    // Data objects: one section each, except those a `#[link_section]` puts
    // in a section of its name.
    let mut data_sec: Vec<Option<SectionId>> = vec![None; decls.datas.len()];
    let mut data_base: Vec<u64> = vec![0; decls.datas.len()];
    let mut section_writable: rustc_hash::FxHashMap<&str, bool> = Default::default();
    for d in decls.datas.iter().filter(|d| d.linkage.is_definition()) {
        if let Some(name) = d.section.as_deref() {
            let writable = matches!(d.kind, DataKind::Writable | DataKind::Zeroed) || !d.relocs.is_empty();
            *section_writable.entry(name).or_insert(false) |= writable;
        }
    }
    let mut named_secs: rustc_hash::FxHashMap<&str, SectionId> = Default::default();
    for (i, d) in decls.datas.iter().enumerate() {
        if !d.linkage.is_definition() {
            continue;
        }
        if dcanon[i] != i as u32 {
            // Folded: references go to the representative.
            syms.datas[i] = syms.datas[dcanon[i] as usize];
            continue;
        }
        let tls = d.kind == DataKind::ThreadLocal;
        let align = d.align.max(1) as u64;
        // An anonymous allocation has no symbol of its own (it would end up
        // in the linked symbol table): it is the start of its section.
        if d.linkage == Linkage::Local
            && d.section.is_none()
            && d.name.starts_with(ANON_DATA_PREFIX)
            && matches!(d.kind, DataKind::ReadOnly | DataKind::Writable)
            && !d.bytes.is_empty()
        {
            let std = match d.kind {
                DataKind::ReadOnly if d.relocs.is_empty() => StandardSection::ReadOnlyData,
                DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
                _ => StandardSection::Data,
            };
            let sec = obj.add_subsection(std, d.name.as_bytes());
            obj.set_section_data(sec, d.bytes.as_slice(), align);
            syms.datas[i] = Some(obj.section_symbol(sec));
            data_sec[i] = Some(sec);
            continue;
        }
        let (scope, weak) = scope_of(d.linkage);
        let raw_name = crate::parse_symbol_name(&d.name).0;
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: if tls { SymbolKind::Tls } else { SymbolKind::Data },
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        syms.datas[i] = Some(sym);
        if let Some(name) = d.section.as_deref() {
            if tls {
                return Err(ObjectError(format!("link_section \"{name}\" on `{}`: not supported on a thread-local static", d.name)));
            }
            if d.kind.is_macho_initializer() {
                return Err(ObjectError(format!("link_section \"{name}\" on `{}`: Mach-O initializers require a Mach-O target", d.name)));
            }
            if name.is_empty() {
                return Err(ObjectError(format!("link_section \"\" on `{}`: empty section name", d.name)));
            }
            let sec = *named_secs.entry(name).or_insert_with(|| {
                let writable = section_writable.get(name).copied().unwrap_or(false);
                let kind = match elf_array_type(name) {
                    Some(sh_type) => SectionKind::Elf(sh_type),
                    None if writable => SectionKind::Data,
                    None => SectionKind::ReadOnlyData,
                };
                let sec = obj.add_section(Vec::new(), name.as_bytes().to_vec(), kind);
                let mut sh_flags = u64::from(elf::SHF_ALLOC);
                if writable {
                    sh_flags |= u64::from(elf::SHF_WRITE);
                }
                obj.section_mut(sec).flags = object::SectionFlags::Elf { sh_flags };
                sec
            });
            data_base[i] = obj.add_symbol_data(sym, sec, d.bytes.as_slice(), align);
            data_sec[i] = Some(sec);
            continue;
        }
        let all_zero = d.relocs.is_empty() && d.bytes.iter().all(|&b| b == 0);
        let std = match d.kind {
            DataKind::ReadOnly if d.relocs.is_empty() => StandardSection::ReadOnlyData,
            DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
            DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => return Err(ObjectError("Mach-O initializers require a Mach-O target".into())),
            DataKind::Writable => StandardSection::Data,
            DataKind::Zeroed => StandardSection::UninitializedData,
            DataKind::ThreadLocal if all_zero => StandardSection::UninitializedTls,
            DataKind::ThreadLocal => StandardSection::Tls,
        };
        let sec = obj.add_subsection(std, raw_name.as_bytes());
        if matches!(std, StandardSection::UninitializedData | StandardSection::UninitializedTls) {
            obj.add_symbol_bss(sym, sec, d.bytes.len() as u64, align);
        } else {
            obj.set_section_data(sec, d.bytes.as_slice(), align);
            obj.set_symbol_data(sym, sec, 0, d.bytes.len() as u64);
        }
        data_sec[i] = Some(sec);
    }

    // Code relocations.
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        for r in &cf.relocs {
            let at = r.offset as usize;
            let word = cf.code.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
            let (r_type, addend) = if x86 {
                // The 32-bit fields end their instruction: the value is
                // relative to the address after the field.
                (x86_64_reloc(r.kind, &cf.code, at), if matches!(r.kind, RelocKind::Abs64 | RelocKind::X86TpOff32) { r.addend } else { r.addend - 4 })
            } else {
                (aarch64_reloc(r.kind, word), r.addend)
            };
            let r_type = r_type
                .ok_or_else(|| ObjectError(format!("{}: relocation {:?} on {word:#010x} has no ELF form", decls.func(*id).name, r.kind)))?;
            let symbol = syms.target(&mut obj, r.target);
            obj.add_relocation(
                func_sec[k],
                Relocation { offset: r.offset as u64, symbol, addend, flags: RelocationFlags::Elf { r_type } },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Data relocations.
    for (i, d) in decls.datas.iter().enumerate() {
        let Some(sec) = data_sec[i] else { continue };
        for r in &d.relocs {
            let symbol = match r.target {
                IrSymbol::Func(f) => syms.func(&mut obj, f),
                IrSymbol::Data(t) => syms.data(&mut obj, t),
            };
            obj.add_relocation(
                sec,
                Relocation {
                    offset: data_base[i] + r.offset as u64,
                    symbol,
                    addend: r.addend,
                    flags: RelocationFlags::Elf { r_type: abs64 },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    if opts.unwind_info && !funcs.is_empty() {
        eh_frame(&mut obj, decls, &mut syms, funcs, &func_sec, &fcanon, x86)?;
    }

    if let Some(dbg) = &decls.debug {
        let mut at: rustc_hash::FxHashMap<forge_ir::FuncId, usize> =
            rustc_hash::FxHashMap::with_capacity_and_hasher(funcs.len(), Default::default());
        for (k, (id, _)) in funcs.iter().enumerate() {
            if fcanon[k] == k as u32 {
                at.insert(*id, k);
            }
        }
        let ranges: Vec<_> = dbg
            .funcs
            .iter()
            .filter_map(|f| {
                let k = *at.get(&f.func)?;
                let sym = syms.funcs[f.func.index()]?;
                Some(crate::dwarf::DebugRange { sym, addend: 0, size: funcs[k].1.code.len() as u64, func: f, rows: &funcs[k].1.lines })
            })
            .collect();
        crate::dwarf::emit(&mut obj, dbg, &ranges, None)?;
    }

    // Non-executable stack.
    obj.add_section(Vec::new(), b".note.GNU-stack".to_vec(), SectionKind::Other);

    obj.write().map_err(|e| ObjectError(e.to_string()))
}

/// The ELF relocation type for `kind` applied to the instruction `word`.
/// The ISA's relocation kinds name the field being patched; ELF further
/// splits them by instruction (`bl` vs `b`, `add` vs the scaled offset of a
/// load/store).
fn aarch64_reloc(kind: RelocKind, word: u32) -> Option<u32> {
    Some(match kind {
        RelocKind::Arm64Call26 => {
            if word >> 31 == 1 {
                elf::R_AARCH64_CALL26
            } else {
                elf::R_AARCH64_JUMP26
            }
        }
        RelocKind::Arm64Page21 => elf::R_AARCH64_ADR_PREL_PG_HI21,
        RelocKind::Arm64PageOff12 => {
            if word & 0x1f00_0000 == 0x1100_0000 {
                elf::R_AARCH64_ADD_ABS_LO12_NC
            } else if word & 0x3b00_0000 == 0x3900_0000 {
                // Load/store with a scaled unsigned offset: the scale is
                // the access size (SIMD&FP 128-bit: size 00, opc 1x).
                let size = word >> 30;
                let vector = word & (1 << 26) != 0;
                match (size, vector && word & (1 << 23) != 0) {
                    (0, true) => elf::R_AARCH64_LDST128_ABS_LO12_NC,
                    (0, false) => elf::R_AARCH64_LDST8_ABS_LO12_NC,
                    (1, _) => elf::R_AARCH64_LDST16_ABS_LO12_NC,
                    (2, _) => elf::R_AARCH64_LDST32_ABS_LO12_NC,
                    _ => elf::R_AARCH64_LDST64_ABS_LO12_NC,
                }
            } else {
                return None;
            }
        }
        RelocKind::Arm64GotPage21 => elf::R_AARCH64_ADR_GOT_PAGE,
        RelocKind::Arm64GotPageOff12 => elf::R_AARCH64_LD64_GOT_LO12_NC,
        RelocKind::Arm64TlsDescPage21 => elf::R_AARCH64_TLSDESC_ADR_PAGE21,
        RelocKind::Arm64TlsDescLd64Lo12 => elf::R_AARCH64_TLSDESC_LD64_LO12,
        RelocKind::Arm64TlsDescAddLo12 => elf::R_AARCH64_TLSDESC_ADD_LO12,
        RelocKind::Arm64TlsDescCall => elf::R_AARCH64_TLSDESC_CALL,
        RelocKind::Abs64 => elf::R_AARCH64_ABS64,
        // Mach-O thread-local variable descriptors.
        RelocKind::Arm64TlvPage21 | RelocKind::Arm64TlvPageOff12 => return None,
        #[allow(unreachable_patterns)]
        _ => return None,
    })
}

/// The ELF relocation type for the x86-64 `kind` whose 32-bit field is at
/// `at` in `code`.
fn x86_64_reloc(kind: RelocKind, code: &[u8], at: usize) -> Option<u32> {
    Some(match kind {
        // Through the PLT when the callee is not in the link unit.
        RelocKind::X86CallPc32 => elf::R_X86_64_PLT32,
        RelocKind::X86PcRel32 => elf::R_X86_64_PC32,
        // `mov r64, [rip + sym@GOTPCREL]` with a REX prefix: the linker may
        // relax it to a `lea` when the symbol binds locally.
        RelocKind::X86GotPcRel32 => {
            if at >= 3 && code[at - 2] == 0x8B && code[at - 3] & 0xF8 == 0x48 && code[at - 1] & 0xC7 == 0x05 {
                elf::R_X86_64_REX_GOTPCRELX
            } else {
                elf::R_X86_64_GOTPCREL
            }
        }
        RelocKind::X86TlsGd => elf::R_X86_64_TLSGD,
        RelocKind::X86TpOff32 => elf::R_X86_64_TPOFF32,
        RelocKind::X86GotTpOff32 => elf::R_X86_64_GOTTPOFF,
        RelocKind::Abs64 => elf::R_X86_64_64,
        // Mach-O thread-local variable descriptors, AArch64 kinds.
        _ => return None,
    })
}

// ------------------------------------------------------------- .eh_frame

const DW_CFA_NOP: u8 = 0x00;
const DW_CFA_ADVANCE_LOC: u8 = 0x40;
const DW_CFA_OFFSET: u8 = 0x80;
const DW_CFA_OFFSET_EXTENDED: u8 = 0x05;
const DW_CFA_DEF_CFA: u8 = 0x0c;
const DW_CFA_DEF_CFA_REGISTER: u8 = 0x0d;
const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0e;
/// DW_EH_PE_pcrel | DW_EH_PE_sdata4
const PTR_ENC: u8 = 0x1b;
/// DW_EH_PE_indirect | DW_EH_PE_pcrel | DW_EH_PE_sdata4
const PERSONALITY_ENC: u8 = 0x9b;
const DW_SP: u8 = 31;
const DW_FP: u8 = 29;
const DW_LR: u8 = 30;
/// Code is 4-byte instructions; saved registers are 8-byte slots below the CFA.
const CODE_ALIGN: u8 = 4;
const DATA_ALIGN: i64 = -8;

fn uleb(out: &mut Vec<u8>, mut v: u64) {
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

/// `reg` is saved at CFA - `below` (a positive multiple of 8).
fn cfa_offset(out: &mut Vec<u8>, reg: u8, below: u32) {
    let factored = (below as i64 / -DATA_ALIGN) as u64;
    if reg < 64 {
        out.push(DW_CFA_OFFSET | reg);
    } else {
        out.push(DW_CFA_OFFSET_EXTENDED);
        uleb(out, reg as u64);
    }
    uleb(out, factored);
}

/// The DWARF register number of the first register of a callee-saved pair
/// (and its partner right after it): x19..x28, then d8..d15 (v8 is 72).
const PAIRS: [(u32, u8); 9] =
    [(0x001, 19), (0x002, 21), (0x004, 23), (0x008, 25), (0x010, 27), (0x100, 72), (0x200, 74), (0x400, 76), (0x800, 78)];

/// The call frame instructions of an AArch64 function, from its compact
/// unwind encoding. The backend's frames have one shape (`emit.rs`, the same
/// one Mach-O compact unwind's FRAME mode describes), so the encoding is the
/// whole frame description:
///
/// ```text
///   stp  b_n, a_n, [sp, #-(16 + cs)]!     // or stp x29, x30, [sp, #-16]!
///   stp  b_k, a_k, [sp, #cs - 16(k+1)]    // remaining pairs, k = 0..n-1
///   stp  x29, x30, [sp, #cs]
///   add  x29, sp, #cs                     // CFA = x29 + 16 from here on
/// ```
///
/// Pair k is saved with `a` at fp - 16k - 8 and `b` at fp - 16k - 16. Each
/// prologue instruction gets its own row, so the tables are exact at every
/// instruction but the epilogue (which compact unwind does not describe
/// either).
fn aarch64_cfi(enc: u32) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    match enc & 0x0f00_0000 {
        // Frameless leaf with no stack: the CIE's `CFA = sp` holds throughout.
        0x0200_0000 if enc & 0x00ff_f000 == 0 => return Some(out),
        0x0400_0000 => {}
        _ => return None,
    }
    let pairs: Vec<u8> = PAIRS.iter().filter(|(bit, _)| enc & bit != 0).map(|&(_, r)| r).collect();
    let n = pairs.len() as u32;
    let cs = 16 * n;
    let save_pair = |out: &mut Vec<u8>, k: u32| {
        let a = pairs[k as usize];
        cfa_offset(out, a, 24 + 16 * k);
        cfa_offset(out, a + 1, 32 + 16 * k);
    };
    let save_fp_lr = |out: &mut Vec<u8>| {
        cfa_offset(out, DW_FP, 16);
        cfa_offset(out, DW_LR, 8);
    };
    // After the first instruction: sp moved by the whole register area.
    out.push(DW_CFA_ADVANCE_LOC | 1);
    out.push(DW_CFA_DEF_CFA_OFFSET);
    uleb(&mut out, (16 + cs) as u64);
    if n == 0 {
        save_fp_lr(&mut out);
    } else {
        save_pair(&mut out, n - 1);
        for k in 0..n - 1 {
            out.push(DW_CFA_ADVANCE_LOC | 1);
            save_pair(&mut out, k);
        }
        out.push(DW_CFA_ADVANCE_LOC | 1);
        save_fp_lr(&mut out);
    }
    // After `add x29, sp, #cs`.
    out.push(DW_CFA_ADVANCE_LOC | 1);
    out.push(DW_CFA_DEF_CFA);
    uleb(&mut out, DW_FP as u64);
    uleb(&mut out, 16);
    Some(out)
}

/// x86-64 DWARF register numbers.
const DW_X86_RBP: u8 = 6;
const DW_X86_RSP: u8 = 7;
const DW_X86_RA: u8 = 16;

/// The call frame instructions of an x86-64 function, from its compact
/// unwind encoding (`forge-x86_64/src/emit.rs`: the frames have one shape,
/// which Mach-O's RBP_FRAME mode describes):
///
/// ```text
///   push rbp                 // 1 byte
///   mov  rbp, rsp            // 3 bytes; CFA = rbp + 16 from here on
///   push r_0 ... push r_n-1  // callee-saved: rbx (1 byte), r12..r15 (2 bytes)
/// ```
///
/// `r_j` is saved at rbp - 8(j + 1). The encoding lists the registers last
/// pushed first. Each prologue instruction gets its own row; the epilogue
/// is not described (as in compact unwind).
fn x86_64_cfi(enc: u32) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    match enc & 0x0f00_0000 {
        // Frameless, nothing but the return address on the stack: the
        // CIE's `CFA = rsp + 8` holds throughout.
        0x0200_0000 if enc & 0x00ff_ffff == 0x0001_0000 => return Some(out),
        0x0100_0000 => {}
        _ => return None,
    }
    // After `push rbp`.
    out.push(DW_CFA_ADVANCE_LOC | 1);
    out.push(DW_CFA_DEF_CFA_OFFSET);
    uleb(&mut out, 16);
    cfa_offset(&mut out, DW_X86_RBP, 16);
    // After `mov rbp, rsp`.
    out.push(DW_CFA_ADVANCE_LOC | 3);
    out.push(DW_CFA_DEF_CFA_REGISTER);
    uleb(&mut out, DW_X86_RBP as u64);
    let n = (enc >> 16) & 0xff;
    if n > 5 {
        return None;
    }
    for j in 0..n {
        let (reg, push_len) = match (enc >> (3 * (n - 1 - j))) & 7 {
            1 => (3, 1),
            2 => (12, 2),
            3 => (13, 2),
            4 => (14, 2),
            5 => (15, 2),
            _ => return None,
        };
        out.push(DW_CFA_ADVANCE_LOC | push_len);
        cfa_offset(&mut out, reg, 16 + 8 * (j + 1));
    }
    Some(out)
}

fn pad8(out: &mut Vec<u8>, start: usize) {
    while (out.len() - start) % 8 != 0 {
        out.push(DW_CFA_NOP);
    }
}

/// Appends a CIE with the common call frame setup (`CFA = sp`; on x86-64
/// `CFA = rsp + 8` with the return address at CFA - 8). With
/// `personality`, the augmentation is "zPLR" and the offset of the
/// personality pointer (to relocate) is returned; otherwise it is "zR".
fn cie(data: &mut Vec<u8>, personality: bool, x86: bool) -> Option<u64> {
    let start = data.len();
    let mut at = None;
    data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
    data.extend_from_slice(&0u32.to_le_bytes()); // CIE id
    data.push(1); // version
    data.extend_from_slice(if personality { &b"zPLR\0"[..] } else { &b"zR\0"[..] });
    uleb(data, if x86 { 1 } else { CODE_ALIGN as u64 });
    data.push((DATA_ALIGN & 0x7f) as u8); // sleb128(-8)
    uleb(data, if x86 { DW_X86_RA } else { DW_LR } as u64); // return address register
    if personality {
        uleb(data, 7); // augmentation data length
        data.push(PERSONALITY_ENC);
        at = Some(data.len() as u64);
        data.extend_from_slice(&0u32.to_le_bytes()); // personality pointer slot (relocated)
        data.push(PTR_ENC); // LSDA pointers
    } else {
        uleb(data, 1); // augmentation data length
    }
    data.push(PTR_ENC); // FDE pointers
    data.push(DW_CFA_DEF_CFA);
    if x86 {
        uleb(data, DW_X86_RSP as u64);
        uleb(data, 8);
        cfa_offset(data, DW_X86_RA, 8);
    } else {
        uleb(data, DW_SP as u64);
        uleb(data, 0);
    }
    pad8(data, start);
    let len = (data.len() - start - 4) as u32;
    data[start..start + 4].copy_from_slice(&len.to_le_bytes());
    at
}

/// Writes `.eh_frame`: a CIE and an FDE per function. FDEs address their
/// function through its section symbol (pc-relative, `R_AARCH64_PREL32` /
/// `R_X86_64_PC32`),
/// so the linker drops the FDE along with a discarded function section.
///
/// Functions with landing pads (`panic=unwind`) use a second CIE with the
/// augmentation "zPLR": it names the personality routine through a pointer
/// slot (`DW.ref.<personality>`, a hidden weak data object like the ones
/// GCC and LLVM emit, so the read-only `.eh_frame` needs no dynamic
/// relocation), and each FDE points to the function's LSDA, which lives in
/// a garbage-collectable section shared by functions with identical tables.
fn eh_frame<'a>(
    obj: &mut Object<'a>,
    decls: &ModuleDecls,
    syms: &mut Symbols<'_>,
    funcs: &'a [(FuncId, CompiledFunction)],
    func_sec: &[SectionId],
    fcanon: &[u32],
    x86: bool,
) -> Result<(), ObjectError> {
    let mut data: Vec<u8> = Vec::with_capacity(32 + 40 * funcs.len());
    cie(&mut data, false, x86);
    let has_lsda = |cf: &CompiledFunction| !cf.lsda.is_empty() && matches!(cf.unwind, UnwindInfo::CompactUnwind(_));
    let lsda_cie = data.len();
    let personality_at = if funcs.iter().any(|(_, cf)| has_lsda(cf)) { cie(&mut data, true, x86) } else { None };

    let mut tables = rustc_hash::FxHashMap::default();
    // (offset in .eh_frame, section the 32-bit pc-relative field points to)
    let mut relocs: Vec<(u64, SectionId)> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            // Folded: the representative's FDE covers it.
            continue;
        }
        let UnwindInfo::CompactUnwind(enc) = cf.unwind else { continue };
        let Some(cfi) = (if x86 { x86_64_cfi(enc) } else { aarch64_cfi(enc) }) else {
            return Err(ObjectError(format!("unwind encoding {enc:#x} has no DWARF form")));
        };
        let lsda = has_lsda(cf);
        let start = data.len();
        let cie_at = if lsda { lsda_cie } else { 0 };
        data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
        data.extend_from_slice(&((start + 4 - cie_at) as u32).to_le_bytes()); // distance back to the CIE
        relocs.push((data.len() as u64, func_sec[k]));
        data.extend_from_slice(&0u32.to_le_bytes()); // pc begin (relocated)
        data.extend_from_slice(&(cf.code.len() as u32).to_le_bytes()); // pc range
        if lsda {
            // Forge encodes call sites relative to their function. Equal tables
            // have no function-specific relocation and can share one section.
            let et = *tables.entry(cf.lsda.as_slice()).or_insert_with(|| {
                let mut name = b".gcc_except_table.".to_vec();
                name.extend_from_slice(decls.func(*id).name.as_bytes());
                let et = obj.add_section(Vec::new(), name, SectionKind::ReadOnlyData);
                obj.set_section_data(et, cf.lsda.as_slice(), crate::lsda_align(&cf.lsda));
                et
            });
            data.push(4); // augmentation data length
            relocs.push((data.len() as u64, et));
            data.extend_from_slice(&0u32.to_le_bytes()); // LSDA (relocated)
        } else {
            data.push(0); // augmentation data length
        }
        data.extend_from_slice(&cfi);
        pad8(&mut data, start);
        let len = (data.len() - start - 4) as u32;
        data[start..start + 4].copy_from_slice(&len.to_le_bytes());
    }
    let sec = obj.add_section(Vec::new(), b".eh_frame".to_vec(), SectionKind::ReadOnlyData);
    obj.set_section_data(sec, data, 8);
    let prel32 = RelocationFlags::Elf { r_type: if x86 { elf::R_X86_64_PC32 } else { elf::R_AARCH64_PREL32 } };
    let abs64 = RelocationFlags::Elf { r_type: if x86 { elf::R_X86_64_64 } else { elf::R_AARCH64_ABS64 } };
    // Relocations in address order: GNU ld reads `.eh_frame` and its
    // relocations in one pass (out of order, it gives up on `.eh_frame_hdr`).
    if let Some(at) = personality_at {
        let personality = match decls.personality.or_else(|| decls.func_by_name("rust_eh_personality")) {
            Some(p) => syms.func(obj, p),
            None => obj.add_symbol(Symbol {
                name: b"rust_eh_personality".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: SymbolScope::Unknown,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            }),
        };
        let mut name = b"DW.ref.".to_vec();
        name.extend_from_slice(&obj.symbol(personality).name);
        // One slot per object; the linker binds every reference to one
        // copy (weak, hidden), which also lets it merge the CIEs.
        let slot = obj.add_symbol(Symbol {
            name: name.clone(),
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: SymbolScope::Linkage,
            weak: true,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        let slot_sec = obj.add_subsection(StandardSection::Data, &name);
        obj.add_symbol_data(slot, slot_sec, &[0; 8], 8);
        obj.add_relocation(
            slot_sec,
            Relocation { offset: 0, symbol: personality, addend: 0, flags: abs64 },
        )
        .map_err(|e| ObjectError(e.to_string()))?;
        obj.add_relocation(sec, Relocation { offset: at, symbol: slot, addend: 0, flags: prel32 })
            .map_err(|e| ObjectError(e.to_string()))?;
    }
    for (at, target) in relocs {
        let symbol = obj.section_symbol(target);
        obj.add_relocation(sec, Relocation { offset: at, symbol, addend: 0, flags: prel32 })
            .map_err(|e| ObjectError(e.to_string()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_codegen::{Reloc, RelocKind as K, RelocTarget};
    use object::read::elf::{ElfFile64, SectionHeader as _};
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags as RF};

    const IR: &str = r#"
decl @ext(i64) -> i64 import
decl @unused(i64) -> i64 import
data @msg local rodata align 1 = "hi\00"
data @tl export tls align 8 = "\07\00\00\00\00\00\00\00"
data @tz hidden tls align 8 zero 16
data @tab hidden rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @g
data @imp import data align 8 zero 8
data @unused_imp import data align 8 zero 8
func @f(i64) -> i64 export {
block0(v0: i64):
  return v0
}
func @g(i64) -> i64 hidden {
block0(v0: i64):
  return v0
}
func @w(i64) -> i64 weak {
block0(v0: i64):
  return v0
}
func @l(i64) -> i64 local {
block0(v0: i64):
  return v0
}
"#;

    fn code(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn build() -> Vec<u8> {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let r = |offset: u32, kind, target, addend| Reloc { offset, kind, target, addend };
        let ext = RelocTarget::Func(func("ext"));
        let f = CompiledFunction {
            lines: Vec::new(),
            code: code(&[
                0x9400_0000, // bl ext
                0x9000_0000, // adrp x0, msg
                0x9100_0000, // add x0, x0, :lo12:msg
                0x9000_0000, // adrp x0, :got:imp
                0xF940_0000, // ldr x0, [x0, :got_lo12:imp]
                0xB940_0001, // ldr w1, [x0, :lo12:msg+4]
                0x3DC0_0000, // ldr q0, [x0, :lo12:msg]
                0x9000_0000, // adrp x0, :tlsdesc:tl
                0xF940_0001, // ldr x1, [x0, :tlsdesc_lo12:tl]
                0x9100_0000, // add x0, x0, :tlsdesc_lo12:tl
                0xD63F_0020, // blr x1
                0x1400_0000, // b ext
            ]),
            relocs: vec![
                r(0, K::Arm64Call26, ext, 0),
                r(4, K::Arm64Page21, data("msg"), 0),
                r(8, K::Arm64PageOff12, data("msg"), 0),
                r(12, K::Arm64GotPage21, data("imp"), 0),
                r(16, K::Arm64GotPageOff12, data("imp"), 0),
                r(20, K::Arm64PageOff12, data("msg"), 4),
                r(24, K::Arm64PageOff12, data("msg"), 0),
                r(28, K::Arm64TlsDescPage21, data("tl"), 0),
                r(32, K::Arm64TlsDescLd64Lo12, data("tl"), 0),
                r(36, K::Arm64TlsDescAddLo12, data("tl"), 0),
                r(40, K::Arm64TlsDescCall, data("tl"), 0),
                r(44, K::Arm64Call26, ext, 0),
            ],
            align: 4,
            // Frame with the x19/x20 and d8/d9 pairs.
            unwind: UnwindInfo::CompactUnwind(0x0400_0101),
            num_insts: 12,
            lsda: Vec::new(),
        };
        let leaf = |unwind| CompiledFunction { code: code(&[0xD65F_03C0]), relocs: vec![], align: 4, unwind, num_insts: 1, lsda: Vec::new(), lines: Vec::new() };
        let funcs = vec![
            (func("f"), f),
            (func("g"), leaf(UnwindInfo::CompactUnwind(0x0200_0000))),
            (func("w"), leaf(UnwindInfo::CompactUnwind(0x0400_0000))),
            (func("l"), leaf(UnwindInfo::None)),
        ];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap()
    }

    /// `a` and `b` load identical anonymous constants; `c` and `d` only
    /// differ by which of them they call.
    #[test]
    fn identical_code_folding() {
        let m = forge_ir::parse::parse_module(
            r#"
data @__forge_alloc.0 local rodata align 1 = "hi\00"
data @__forge_alloc.1 local rodata align 1 = "hi\00"
data @named local rodata align 1 = "hi\00"
func @a(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @b(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @c(i64) -> i64 hidden {
block0(v0: i64):
  return v0
}
func @d(i64) -> i64 export {
block0(v0: i64):
  return v0
}
"#,
        )
        .unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let cf = |words: &[u32], relocs: Vec<Reloc>| CompiledFunction {
            lines: Vec::new(),
            code: code(words),
            relocs,
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: words.len() as u32,
            lsda: Vec::new(),
        };
        let load = |alloc: &str| {
            let target = RelocTarget::Data(d.data_by_name(alloc).unwrap());
            vec![Reloc { offset: 0, kind: K::Arm64Page21, target, addend: 0 }, Reloc { offset: 4, kind: K::Arm64PageOff12, target, addend: 0 }]
        };
        let call = |f: &str| vec![Reloc { offset: 0, kind: K::Arm64Call26, target: RelocTarget::Func(func(f)), addend: 0 }];
        const LOAD: [u32; 3] = [0x9000_0000, 0x9100_0000, 0xD65F_03C0];
        let funcs = vec![
            (func("a"), cf(&LOAD, load("__forge_alloc.0"))),
            (func("b"), cf(&LOAD, load("__forge_alloc.1"))),
            (func("c"), cf(&[0x1400_0000], call("a"))),
            (func("d"), cf(&[0x1400_0000], call("b"))),
        ];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, fold_identical: true }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let names: Vec<_> = obj.sections().map(|s| s.name().unwrap().to_string()).collect();
        for (sec, present) in [
            (".text.a", true),
            (".text.b", false),
            (".text.c", true),
            (".text.d", false),
            (".rodata.__forge_alloc.0", true),
            (".rodata.__forge_alloc.1", false),
            (".rodata.named", true),
        ] {
            assert_eq!(names.iter().any(|n| n == sec), present, "{sec} in {names:?}");
        }
        let sym = |n: &str| obj.symbols().find(|s| s.name() == Ok(n));
        // A folded local function and the anonymous constants have no
        // symbol; a folded exported function is an alias.
        assert!(sym("a").is_some() && sym("b").is_none() && sym("named").is_some());
        assert!(sym("__forge_alloc.0").is_none() && sym("__forge_alloc.1").is_none());
        let (c, dd) = (sym("c").unwrap(), sym("d").unwrap());
        assert_eq!((c.section_index(), c.address(), c.size()), (dd.section_index(), dd.address(), dd.size()));
        // `a` addresses the constant through its section symbol.
        let text_a = obj.section_by_name(".text.a").unwrap();
        let (_, r) = text_a.relocations().next().unwrap();
        let object::RelocationTarget::Symbol(target) = r.target() else { panic!("{r:?}") };
        let target = obj.symbol_by_index(target).unwrap();
        assert_eq!(target.kind(), object::SymbolKind::Section);
        assert_eq!(target.section_index(), Some(obj.section_by_name(".rodata.__forge_alloc.0").unwrap().index()));
        // One FDE per emitted function: a CIE, then two FDEs.
        let eh = obj.section_by_name(".eh_frame").unwrap();
        assert_eq!(eh.relocations().count(), 2);
    }

    #[test]
    fn sections_symbols_relocations() {
        let bytes = build();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let names: Vec<_> = obj.sections().map(|s| s.name().unwrap().to_string()).collect();
        for want in [".text.f", ".text.g", ".text.w", ".text.l", ".rodata.msg", ".tdata.tl", ".tbss.tz", ".data.rel.ro.tab", ".eh_frame", ".note.GNU-stack"] {
            assert!(names.iter().any(|n| n == want), "{want} not in {names:?}");
        }
        let sym = |n: &str| obj.symbols().find(|s| s.name() == Ok(n));
        // Unreferenced imports leave no undefined symbol behind.
        assert!(sym("unused").is_none() && sym("unused_imp").is_none());
        assert!(sym("ext").unwrap().is_undefined() && sym("imp").unwrap().is_undefined());
        let info = |n: &str| match sym(n).unwrap().flags() {
            object::SymbolFlags::Elf { st_info, st_other } => (st_info >> 4, st_info & 15, st_other),
            f => panic!("{f:?}"),
        };
        assert_eq!(info("f"), (elf::STB_GLOBAL, elf::STT_FUNC, elf::STV_DEFAULT));
        assert_eq!(info("g"), (elf::STB_GLOBAL, elf::STT_FUNC, elf::STV_HIDDEN));
        assert_eq!(info("w"), (elf::STB_WEAK, elf::STT_FUNC, elf::STV_DEFAULT));
        assert_eq!(info("l"), (elf::STB_LOCAL, elf::STT_FUNC, elf::STV_DEFAULT));
        assert_eq!(info("tl"), (elf::STB_GLOBAL, elf::STT_TLS, elf::STV_DEFAULT));
        assert_eq!(info("tz"), (elf::STB_GLOBAL, elf::STT_TLS, elf::STV_HIDDEN));
        assert_eq!(sym("f").unwrap().size(), 48);

        let relocs = |sec: &str| -> Vec<(u64, u32, String, i64)> {
            let s = obj.section_by_name(sec).unwrap();
            s.relocations()
                .map(|(off, r)| {
                    let RF::Elf { r_type } = r.flags() else { panic!() };
                    let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                    (off, r_type, obj.symbol_by_index(i).unwrap().name().unwrap().to_string(), r.addend())
                })
                .collect()
        };
        let got: Vec<(u64, u32, &str, i64)> = vec![
            (0, elf::R_AARCH64_CALL26, "ext", 0),
            (4, elf::R_AARCH64_ADR_PREL_PG_HI21, "msg", 0),
            (8, elf::R_AARCH64_ADD_ABS_LO12_NC, "msg", 0),
            (12, elf::R_AARCH64_ADR_GOT_PAGE, "imp", 0),
            (16, elf::R_AARCH64_LD64_GOT_LO12_NC, "imp", 0),
            (20, elf::R_AARCH64_LDST32_ABS_LO12_NC, "msg", 4),
            (24, elf::R_AARCH64_LDST128_ABS_LO12_NC, "msg", 0),
            (28, elf::R_AARCH64_TLSDESC_ADR_PAGE21, "tl", 0),
            (32, elf::R_AARCH64_TLSDESC_LD64_LO12, "tl", 0),
            (36, elf::R_AARCH64_TLSDESC_ADD_LO12, "tl", 0),
            (40, elf::R_AARCH64_TLSDESC_CALL, "tl", 0),
            (44, elf::R_AARCH64_JUMP26, "ext", 0),
        ];
        let have = relocs(".text.f");
        assert_eq!(have.iter().map(|(o, t, n, a)| (*o, *t, n.as_str(), *a)).collect::<Vec<_>>(), got);
        assert_eq!(relocs(".data.rel.ro.tab"), vec![(0, elf::R_AARCH64_ABS64, "g".to_string(), 0)]);
    }

    fn sectioned(section: &str, kind: &str, relocs: bool) -> Vec<u8> {
        let reloc = if relocs { " reloc 0 @g" } else { "" };
        let src = format!(
            "data @reg export {kind} align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"{reloc}\nfunc @g(i64) -> i64 export {{\nblock0(v0: i64):\n  return v0\n}}\n"
        );
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let id = m.decls.data_by_name("reg").unwrap();
        m.decls.datas[id.index()].section = Some(section.to_string());
        let g = CompiledFunction { code: code(&[0xD65F_03C0]), align: 4, ..Default::default() };
        let funcs = [(m.decls.func_by_name("g").unwrap(), g)];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: false, fold_identical: true }).unwrap()
    }

    #[test]
    fn link_section_statics_go_in_the_named_section() {
        let bytes = sectioned("my_registry", "rodata", true);
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let sec = obj.section_by_name("my_registry").unwrap();
        let header = sec.elf_section_header();
        let e = object::Endianness::Little;
        assert_eq!(header.sh_type(e), elf::SHT_PROGBITS);
        // The pointer in it needs a relocation, so it must be writable.
        assert_eq!(header.sh_flags(e), u64::from(elf::SHF_ALLOC | elf::SHF_WRITE));
        let sym = obj.symbols().find(|s| s.name() == Ok("reg")).unwrap();
        assert_eq!(sym.section_index(), Some(sec.index()));
        assert_eq!(sym.size(), 8);
        let relocs: Vec<_> = sec.relocations().collect();
        assert_eq!(relocs.len(), 1);
        assert_eq!(relocs[0].0, 0);
        let object::RelocationTarget::Symbol(target) = relocs[0].1.target() else { panic!("{:?}", relocs[0].1) };
        assert_eq!(obj.symbol_by_index(target).unwrap().name(), Ok("g"));
        // Nothing of its own is left over.
        assert!(obj.section_by_name(".rodata.reg").is_none() && obj.section_by_name(".data.reg").is_none());

        let bytes = sectioned("my_consts", "rodata", false);
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let header = obj.section_by_name("my_consts").unwrap().elf_section_header();
        assert_eq!(header.sh_flags(e), u64::from(elf::SHF_ALLOC));
    }

    #[test]
    fn init_array_sections_get_their_type() {
        let e = object::Endianness::Little;
        for (name, sh_type) in [
            (".init_array", elf::SHT_INIT_ARRAY),
            (".init_array.00099", elf::SHT_INIT_ARRAY),
            (".fini_array", elf::SHT_FINI_ARRAY),
            (".preinit_array", elf::SHT_PREINIT_ARRAY),
            (".init_arrayx", elf::SHT_PROGBITS),
        ] {
            let bytes = sectioned(name, "data", true);
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let header = obj.section_by_name(name).unwrap().elf_section_header();
            assert_eq!(header.sh_type(e), sh_type, "{name}");
            assert_eq!(header.sh_flags(e), u64::from(elf::SHF_ALLOC | elf::SHF_WRITE), "{name}");
        }
    }

    /// Every ELF object says its code needs no executable stack: without an
    /// empty, flag-less `.note.GNU-stack`, GNU linkers assume it does and
    /// mark the whole program's stack executable (`PT_GNU_STACK` RWX).
    #[test]
    fn every_object_marks_the_stack_non_executable() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let empty = forge_ir::parse::parse_module("").unwrap();
        let full = build();
        let mut objects = vec![full];
        for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl", "aarch64-linux-android"] {
            let triple = Triple::parse(target).unwrap();
            for decls in [&m.decls, &empty.decls] {
                for unwind_info in [false, true] {
                    objects.push(crate::write_object(&triple, decls, &[], &ObjectOptions { unwind_info, fold_identical: true }).unwrap());
                }
            }
        }
        for bytes in objects {
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let notes: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".note.GNU-stack")).collect();
            assert_eq!(notes.len(), 1);
            let note = &notes[0];
            assert_eq!(note.size(), 0);
            let header = note.elf_section_header();
            assert_eq!(header.sh_type(object::Endianness::Little), elf::SHT_PROGBITS);
            let flags = header.sh_flags(object::Endianness::Little);
            assert_eq!(flags & u64::from(elf::SHF_EXECINSTR), 0, "executable stack requested");
            assert_eq!(flags & u64::from(elf::SHF_ALLOC | elf::SHF_WRITE), 0);
        }
    }

    /// Malformed input is an error, never a panic or an object whose
    /// relocations patch bytes outside their section.
    #[test]
    fn out_of_bounds_relocations_and_ids_are_rejected() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let f = d.func_by_name("f").unwrap();
        let ret = CompiledFunction { code: code(&[0xD65F_03C0]), relocs: vec![], align: 4, unwind: UnwindInfo::None, num_insts: 1, lsda: Vec::new(), lines: Vec::new() };
        let with = |offset, kind, target| {
            let mut cf = ret.clone();
            cf.relocs.push(Reloc { offset, kind, target, addend: 0 });
            cf
        };
        let ext = RelocTarget::Func(d.func_by_name("ext").unwrap());
        let bad_cases = [
            (f, with(4, RelocKind::Arm64Call26, ext)),
            (f, with(2, RelocKind::Arm64Call26, ext)),
            (f, with(u32::MAX, RelocKind::Arm64Call26, ext)),
            (f, with(0, RelocKind::Abs64, ext)),
            (f, with(0, RelocKind::Arm64Call26, RelocTarget::Func(FuncId::new(9999)))),
            (f, with(0, RelocKind::Arm64Page21, RelocTarget::Data(forge_ir::DataId::new(9999)))),
            (FuncId::new(9999), ret.clone()),
        ];
        for target in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin", "aarch64-pc-windows-msvc", "x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
            let triple = Triple::parse(target).unwrap();
            for (id, cf) in &bad_cases {
                let r = std::panic::catch_unwind(|| crate::write_object(&triple, d, &[(*id, cf.clone())], &ObjectOptions::default()));
                assert!(r.is_ok_and(|r| r.is_err()), "{target}: {cf:?}");
            }
            // Data relocations past the end of their object.
            let mut bad = m.decls.clone();
            let tab = bad.data_by_name("tab").unwrap();
            bad.datas[tab.index()].relocs[0].offset = 4;
            assert!(crate::write_object(&triple, &bad, &[], &ObjectOptions::default()).unwrap_err().0.contains("outside the data"));
        }
        // In bounds, the same relocation is fine.
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        crate::write_object(&triple, d, &[(f, with(0, RelocKind::Arm64Call26, ext))], &ObjectOptions::default()).unwrap();
    }

    #[test]
    fn weak_import_pointer_relocations() {
        let m = forge_ir::parse::parse_module(r#"
decl @optional_fn() weak_import
data @optional_data weak_import data align 1 = ""
data @unused weak_import data align 1 = ""
data @cells local data align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 0 @optional_fn reloc 8 @optional_data
"#).unwrap();
        for (target, abs) in [("aarch64-linux-android", elf::R_AARCH64_ABS64), ("x86_64-unknown-linux-gnu", elf::R_X86_64_64)] {
            let triple = Triple::parse(target).unwrap();
            let bytes = crate::write_object(&triple, &m.decls, &[], &ObjectOptions::default()).unwrap();
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            assert!(obj.symbol_by_name("unused").is_none());
            let cells = obj.section_by_name(".data.cells").unwrap();
            let relocs: Vec<_> = cells.relocations().map(|(off, r)| {
                let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                let sym = obj.symbol_by_index(i).unwrap();
                assert!(sym.is_undefined() && sym.is_weak());
                assert_eq!(r.flags(), RF::Elf { r_type: abs });
                (off, sym.name().unwrap(), r.addend())
            }).collect();
            assert_eq!(relocs, [(0, "optional_fn", 0), (8, "optional_data", 0)]);
        }
        for target in ["aarch64-apple-darwin", "aarch64-pc-windows-msvc"] {
            let err = crate::write_object(&Triple::parse(target).unwrap(), &m.decls, &[], &ObjectOptions::default()).unwrap_err();
            assert!(err.0.contains("weak imports require ELF"));
        }
    }

    /// x86-64: relocation types (the 32-bit fields are relative to the end
    /// of the field), the CIE and the call frame instructions of a frame.
    #[test]
    fn x86_64_relocations_and_eh_frame() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let r = |offset: u32, kind, target, addend| Reloc { offset, kind, target, addend };
        let f = CompiledFunction {
            lines: Vec::new(),
            code: vec![
                0xE8, 0, 0, 0, 0, // call ext
                0x48, 0x8D, 0x05, 0, 0, 0, 0, // lea rax, [rip + msg + 2]
                0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip + imp@GOTPCREL]
                0x66, 0x48, 0x8D, 0x3D, 0, 0, 0, 0, // data16 lea rdi, [rip + tl@TLSGD]
                0x66, 0x66, 0x48, 0xE8, 0, 0, 0, 0, // data16 data16 rex.W call __tls_get_addr
                0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, // mov rax, fs:[0]
                0x48, 0x8D, 0x80, 0, 0, 0, 0, // lea rax, [rax + tz@TPOFF + 8]
                0x48, 0x03, 0x05, 0, 0, 0, 0, // add rax, [rip + tl@GOTTPOFF]
                0xC3,
            ],
            relocs: vec![
                r(1, K::X86CallPc32, RelocTarget::Func(func("ext")), 0),
                r(8, K::X86PcRel32, data("msg"), 2),
                r(15, K::X86GotPcRel32, data("imp"), 0),
                r(23, K::X86TlsGd, data("tl"), 0),
                r(31, K::X86CallPc32, RelocTarget::LibCall(forge_codegen::LibCall::TlsGetAddr), 0),
                r(47, K::X86TpOff32, data("tz"), 8),
                r(54, K::X86GotTpOff32, data("tl"), 0),
            ],
            align: 16,
            // rbp frame, rbx then r12 pushed.
            unwind: UnwindInfo::CompactUnwind(0x0102_000A),
            num_insts: 9,
            lsda: Vec::new(),
        };
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &[(func("f"), f)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        assert_eq!(obj.architecture(), Architecture::X86_64);
        let relocs = |sec: &str| -> Vec<(u64, u32, String, i64)> {
            let s = obj.section_by_name(sec).unwrap();
            s.relocations()
                .map(|(off, r)| {
                    let RF::Elf { r_type } = r.flags() else { panic!() };
                    let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                    (off, r_type, obj.symbol_by_index(i).unwrap().name().unwrap().to_string(), r.addend())
                })
                .collect()
        };
        let want: Vec<(u64, u32, &str, i64)> = vec![
            (1, elf::R_X86_64_PLT32, "ext", -4),
            (8, elf::R_X86_64_PC32, "msg", -2),
            (15, elf::R_X86_64_REX_GOTPCRELX, "imp", -4),
            (23, elf::R_X86_64_TLSGD, "tl", -4),
            (31, elf::R_X86_64_PLT32, "__tls_get_addr", -4),
            // Absolute offset from the thread pointer: no PC bias.
            (47, elf::R_X86_64_TPOFF32, "tz", 8),
            (54, elf::R_X86_64_GOTTPOFF, "tl", -4),
        ];
        let have = relocs(".text.f");
        assert_eq!(have.iter().map(|(o, t, n, a)| (*o, *t, n.as_str(), *a)).collect::<Vec<_>>(), want);
        assert_eq!(relocs(".data.rel.ro.tab"), vec![(0, elf::R_X86_64_64, "g".to_string(), 0)]);

        let sec = obj.section_by_name(".eh_frame").unwrap();
        let eh = sec.data().unwrap();
        // CIE: code align 1, data align -8, return address column 16, pcrel
        // sdata4, CFA = rsp + 8, return address at CFA - 8.
        assert_eq!(&eh[8..12], b"\x01zR\0");
        assert_eq!(&eh[12..22], [1, 0x78, 16, 1, 0x1b, 0x0c, 7, 8, 0x90, 1]);
        let cie_len = u32::from_le_bytes(eh[0..4].try_into().unwrap()) as usize;
        let fde = &eh[4 + cie_len..];
        assert_eq!(u32::from_le_bytes(fde[12..16].try_into().unwrap()), 59, "pc range");
        // push rbp; mov rbp, rsp; push rbx; push r12.
        assert_eq!(&fde[17..31], [0x41, 0x0e, 16, 0x86, 2, 0x43, 0x0d, 6, 0x41, 0x83, 3, 0x42, 0x8c, 4]);
        let (off, r) = sec.relocations().next().unwrap();
        assert_eq!((off as usize, r.flags()), (4 + cie_len + 8, RF::Elf { r_type: elf::R_X86_64_PC32 }));
        // Frameless: no instructions; an unknown encoding is refused.
        assert_eq!(x86_64_cfi(0x0201_0000), Some(vec![]));
        assert_eq!(x86_64_cfi(0x0301_0000), None);
    }

    #[test]
    fn eh_frame_records() {
        let bytes = build();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let sec = obj.section_by_name(".eh_frame").unwrap();
        let data = sec.data().unwrap();
        let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        // Walk the records: one CIE, then an FDE per function with unwind info.
        let mut at = 0;
        let mut fdes = Vec::new();
        while at < data.len() {
            let len = u32_at(at) as usize;
            assert!(len > 0 && (len + 4) % 8 == 0, "record at {at} has length {len}");
            let id = u32_at(at + 4);
            if at == 0 {
                assert_eq!(id, 0);
                assert_eq!(&data[8..12], b"\x01zR\0");
                // code align 4, data align -8, return address x30, pcrel sdata4, CFA = sp + 0.
                assert_eq!(&data[12..20], [4, 0x78, 30, 1, 0x1b, 0x0c, 31, 0]);
            } else {
                assert_eq!(id as usize, at + 4, "CIE pointer");
                fdes.push((at + 8, u32_at(at + 12), data[at + 17..at + 4 + len].to_vec()));
            }
            at += 4 + len;
        }
        assert_eq!(fdes.len(), 3);
        // pc begin is relocated against each function's section.
        let targets: Vec<(u64, String)> = sec
            .relocations()
            .map(|(off, r)| {
                assert_eq!(r.flags(), RF::Elf { r_type: elf::R_AARCH64_PREL32 });
                let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                let s = obj.symbol_by_index(i).unwrap();
                (off, obj.section_by_index(s.section_index().unwrap()).unwrap().name().unwrap().to_string())
            })
            .collect();
        let want: Vec<(u64, String)> =
            fdes.iter().zip([".text.f", ".text.g", ".text.w"]).map(|(f, n)| (f.0 as u64, n.to_string())).collect();
        assert_eq!(targets, want);
        assert_eq!(fdes.iter().map(|f| f.1).collect::<Vec<_>>(), [48, 4, 4]);
        let strip = |v: &[u8]| v[..v.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1)].to_vec();
        // f: stp d9, d8, [sp, #-48]! / stp x20, x19, [sp, #16] / stp x29, x30, [sp, #32] / add x29, sp, #32
        assert_eq!(
            strip(&fdes[0].2),
            [
                0x41, 0x0e, 48, 0x05, 72, 5, 0x05, 73, 6, // d8 at CFA-40, d9 at CFA-48
                0x41, 0x93, 3, 0x94, 4, // x19 at CFA-24, x20 at CFA-32
                0x41, 0x9d, 2, 0x9e, 1, // x29 at CFA-16, x30 at CFA-8
                0x41, 0x0c, 29, 16, // CFA = x29 + 16
            ]
        );
        // g: frameless leaf.
        assert!(strip(&fdes[1].2).is_empty());
        // w: stp x29, x30, [sp, #-16]! / mov x29, sp
        assert_eq!(strip(&fdes[2].2), [0x41, 0x0e, 16, 0x9d, 2, 0x9e, 1, 0x41, 0x0c, 29, 16]);
    }

    /// A function with landing pads: LSDA section, "zPLR" CIE, personality slot.
    #[test]
    fn lsda_and_personality() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let cf = |lsda: &[u8]| CompiledFunction {
            lines: Vec::new(),
            code: code(&[0xD65F_03C0]),
            relocs: vec![],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 1,
            lsda: lsda.to_vec(),
        };
        let table = [0xff, 0xff, 0x01, 0x04, 0x00, 0x04, 0x00, 0x00];
        let funcs = vec![(func("f"), cf(&[])), (func("g"), cf(&table)), (func("l"), cf(&table))];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        assert_eq!(obj.section_by_name(".gcc_except_table.g").unwrap().data().unwrap(), table);
        assert!(obj.section_by_name(".gcc_except_table.l").is_none());
        assert!(obj.section_by_name(".gcc_except_table.f").is_none());

        // The personality slot: hidden, weak, 8 bytes pointing to the routine.
        let slot = obj.symbols().find(|s| s.name() == Ok("DW.ref.rust_eh_personality")).unwrap();
        let object::SymbolFlags::Elf { st_info, st_other } = slot.flags() else { panic!() };
        assert_eq!((st_info >> 4, st_info & 15, st_other, slot.size()), (elf::STB_WEAK, elf::STT_OBJECT, elf::STV_HIDDEN, 8));
        let slot_sec = obj.section_by_name(".data.DW.ref.rust_eh_personality").unwrap();
        let target = |r: &object::Relocation| {
            let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
            let s = obj.symbol_by_index(i).unwrap();
            match s.section_index() {
                Some(sec) if s.kind() == object::SymbolKind::Section => obj.section_by_index(sec).unwrap().name().unwrap().to_string(),
                _ => s.name().unwrap().to_string(),
            }
        };
        let rs: Vec<_> = slot_sec.relocations().map(|(o, r)| (o, r.flags(), target(&r))).collect();
        assert_eq!(rs, vec![(0, RF::Elf { r_type: elf::R_AARCH64_ABS64 }, "rust_eh_personality".to_string())]);

        let sec = obj.section_by_name(".eh_frame").unwrap();
        let data = sec.data().unwrap();
        let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        // CIE 0 is "zR"; CIE 1 is "zPLR".
        let c1 = 4 + u32_at(0) as usize;
        assert_eq!(&data[8..12], b"\x01zR\0");
        assert_eq!(u32_at(c1 + 4), 0);
        assert_eq!(&data[c1 + 8..c1 + 14], b"\x01zPLR\0");
        // code align, data align, return register, 7 bytes: P encoding + pointer, L, R encodings.
        assert_eq!(&data[c1 + 14..c1 + 19], [4, 0x78, 30, 7, 0x9b]);
        assert_eq!(&data[c1 + 23..c1 + 29], [0x1b, 0x1b, 0x0c, 31, 0, 0]);
        // FDEs: f under CIE 0 without augmentation data, g and l under CIE 1 with an LSDA pointer.
        let mut at = c1 + 4 + u32_at(c1) as usize;
        let mut fdes = Vec::new();
        while at < data.len() {
            let len = u32_at(at) as usize;
            assert_eq!((len + 4) % 8, 0);
            fdes.push((at, at + 4 - u32_at(at + 4) as usize, data[at + 16]));
            at += 4 + len;
        }
        assert_eq!(fdes.iter().map(|f| (f.1, f.2)).collect::<Vec<_>>(), [(0, 0), (c1, 4), (c1, 4)]);
        let rs: Vec<_> = sec.relocations().map(|(o, r)| (o as usize, r.flags(), target(&r))).collect();
        let prel = RF::Elf { r_type: elf::R_AARCH64_PREL32 };
        let mut want = vec![
            (fdes[0].0 + 8, prel, ".text.f".to_string()),
            (fdes[1].0 + 8, prel, ".text.g".to_string()),
            (fdes[1].0 + 17, prel, ".gcc_except_table.g".to_string()),
            (fdes[2].0 + 8, prel, ".text.l".to_string()),
            (fdes[2].0 + 17, prel, ".gcc_except_table.g".to_string()),
            (c1 + 19, prel, "DW.ref.rust_eh_personality".to_string()),
        ];
        // In address order (GNU ld needs that to build `.eh_frame_hdr`).
        want.sort_by_key(|w| w.0);
        assert_eq!(rs, want);
    }

    /// The same on x86-64: `R_X86_64_PC32` for the pc-relative fields of
    /// `.eh_frame` (functions, LSDAs, the personality slot) and
    /// `R_X86_64_64` in the slot.
    #[test]
    fn lsda_and_personality_x86_64() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let cf = |lsda: &[u8]| CompiledFunction {
            lines: Vec::new(),
            code: vec![0xC3],
            relocs: vec![],
            align: 16,
            unwind: UnwindInfo::CompactUnwind(0x0102_000A),
            num_insts: 1,
            lsda: lsda.to_vec(),
        };
        let table = [0xff, 0xff, 0x01, 0x04, 0x00, 0x01, 0x00, 0x00];
        let funcs = vec![(func("f"), cf(&[])), (func("g"), cf(&table))];
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        assert_eq!(obj.section_by_name(".gcc_except_table.g").unwrap().data().unwrap(), table);
        assert!(obj.section_by_name(".gcc_except_table.f").is_none());
        let target = |r: &object::Relocation| {
            let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
            let s = obj.symbol_by_index(i).unwrap();
            match s.section_index() {
                Some(sec) if s.kind() == object::SymbolKind::Section => obj.section_by_index(sec).unwrap().name().unwrap().to_string(),
                _ => s.name().unwrap().to_string(),
            }
        };
        let slot_sec = obj.section_by_name(".data.DW.ref.rust_eh_personality").unwrap();
        let rs: Vec<_> = slot_sec.relocations().map(|(o, r)| (o, r.flags(), r.addend(), target(&r))).collect();
        assert_eq!(rs, vec![(0, RF::Elf { r_type: elf::R_X86_64_64 }, 0, "rust_eh_personality".to_string())]);

        let sec = obj.section_by_name(".eh_frame").unwrap();
        let data = sec.data().unwrap();
        let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        let c1 = 4 + u32_at(0) as usize;
        assert_eq!(&data[c1 + 8..c1 + 14], b"\x01zPLR\0");
        // code align 1, data align -8, return address column 16, then P, L, R.
        assert_eq!(&data[c1 + 14..c1 + 19], [1, 0x78, 16, 7, 0x9b]);
        assert_eq!(&data[c1 + 23..c1 + 25], [0x1b, 0x1b]);
        let f = c1 + 4 + u32_at(c1) as usize;
        let g = f + 4 + u32_at(f) as usize;
        assert_eq!((f + 4 - u32_at(f + 4) as usize, data[f + 16]), (0, 0));
        assert_eq!((g + 4 - u32_at(g + 4) as usize, data[g + 16]), (c1, 4));
        // Data fields: the addend is 0 (no -4 as in an instruction operand).
        let rs: Vec<_> = sec.relocations().map(|(o, r)| (o as usize, r.flags(), r.addend(), target(&r))).collect();
        let pc32 = RF::Elf { r_type: elf::R_X86_64_PC32 };
        assert_eq!(
            rs,
            vec![
                (c1 + 19, pc32, 0, "DW.ref.rust_eh_personality".to_string()),
                (f + 8, pc32, 0, ".text.f".to_string()),
                (g + 8, pc32, 0, ".text.g".to_string()),
                (g + 17, pc32, 0, ".gcc_except_table.g".to_string()),
            ]
        );
    }

    #[test]
    fn verbatim_x01_symbols_strip_prefix_on_elf() {
        let mut m = forge_ir::Module::new();
        let imp_cpp = m.declare_func("\x01_ZN7SkPaint8setColorEj", Default::default(), Linkage::Import);
        let imp_weak = m.declare_func("\x01_ZN7SkPaint5resetEv", Default::default(), Linkage::WeakImport);
        let imp_data = m.declare_data("\x01_ZN8SkString9gEmptyRecE", Linkage::Import, DataKind::ReadOnly);
        let exp_fn = m.declare_func("\x01_ZN4Demo3runEv", Default::default(), Linkage::Export);
        let exp_data = m.declare_data("\x01_ZN4Demo5valueE", Linkage::Export, DataKind::ReadOnly);
        m.decls.datas[exp_data.index()].bytes = vec![42, 0, 0, 0];
        m.decls.datas[exp_data.index()].align = 4;

        for triple_str in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let triple = Triple::parse(triple_str).unwrap();
            let (call_kind, data_kind, code) = if triple.arch == Arch::X86_64 {
                (RelocKind::X86CallPc32, RelocKind::X86PcRel32, vec![0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0x48, 0x8B, 0x05, 0, 0, 0, 0, 0xC3])
            } else {
                (
                    RelocKind::Arm64Call26,
                    RelocKind::Arm64Page21,
                    [0x9400_0000u32, 0x9400_0000, 0x9000_0000, 0xD65F_03C0].into_iter().flat_map(u32::to_le_bytes).collect(),
                )
            };
            let relocs = if triple.arch == Arch::X86_64 {
                vec![
                    forge_codegen::Reloc { offset: 1, kind: call_kind, target: RelocTarget::Func(imp_cpp), addend: 0 },
                    forge_codegen::Reloc { offset: 6, kind: call_kind, target: RelocTarget::Func(imp_weak), addend: 0 },
                    forge_codegen::Reloc { offset: 13, kind: data_kind, target: RelocTarget::Data(imp_data), addend: 0 },
                ]
            } else {
                vec![
                    forge_codegen::Reloc { offset: 0, kind: call_kind, target: RelocTarget::Func(imp_cpp), addend: 0 },
                    forge_codegen::Reloc { offset: 4, kind: call_kind, target: RelocTarget::Func(imp_weak), addend: 0 },
                    forge_codegen::Reloc { offset: 8, kind: data_kind, target: RelocTarget::Data(imp_data), addend: 0 },
                ]
            };
            let cf = CompiledFunction { code, relocs, align: 4, ..Default::default() };
            let bytes = write(&triple, &m.decls, &[(exp_fn, cf)], &ObjectOptions::default()).unwrap();
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let names: Vec<String> = obj.symbols().filter_map(|s| s.name().ok().map(str::to_string)).collect();
            assert!(names.iter().any(|n| n == "_ZN7SkPaint8setColorEj"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_ZN7SkPaint5resetEv"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_ZN8SkString9gEmptyRecE"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_ZN4Demo3runEv"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_ZN4Demo5valueE"), "{triple_str}: {names:?}");
            assert!(!names.iter().any(|n| n.contains('\x01')), "{triple_str}: {names:?}");
            assert!(obj.section_by_name(".text._ZN4Demo3runEv").is_some(), "{triple_str}");
            assert!(obj.section_by_name(".rodata._ZN4Demo5valueE").is_some(), "{triple_str}");
            let weak_sym = obj.symbol_by_name("_ZN7SkPaint5resetEv").unwrap();
            assert!(weak_sym.is_weak() && weak_sym.is_undefined(), "{triple_str}");
        }
    }
}
