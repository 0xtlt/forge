//! ELF64 relocatable objects (AArch64 and x86-64 Linux) on top of the
//! `object` crate.
//!
//! * Functions and data objects normally get their own sections
//!   (`.text.<name>`, `.rodata.<name>`, ...), so `--gc-sections` drops what
//!   the link does not reach. With `-Zfunction-sections=no` they share one
//!   section per kind (`.text`, `.rodata`, ...), as with LLVM. Data objects
//!   with the same `#[link_section]` name share that section instead.
//!   `Weak` definitions are weak symbols
//!   without a COMDAT group (the
//!   `object` crate leaves relocation sections out of groups, which GNU ld
//!   rejects): the linker binds every reference to one copy and garbage
//!   collection drops the sections of the others.
//! * The constants x86-64 code reads are in `.rodata.cst4` to
//!   `.rodata.cst64`, mergeable by the linker, or in `.rodata.<name>` (see
//!   `constants.rs`).
//! * Symbols carry no prefix. `Import` declarations only become undefined
//!   symbols when a relocation refers to them (`symbols.rs`).
//! * Unwind information is `.eh_frame` (see [`eh_frame`]). Functions with
//!   landing pads (`panic=unwind`) get their LSDA in
//!   `.gcc_except_table.<name>` and a CIE that names the personality routine.
//! * `.note.GNU-stack` marks the stack non-executable.

use std::borrow::Cow;

use forge_codegen::{Arch, CompiledFunction, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::{DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use object::write::{Object, Relocation, SectionId, StandardSection, Symbol, SymbolId, SymbolSection, WritableBuffer};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind, SymbolScope, elf,
};

use crate::symbols::Symbols;
use crate::fold::{ANON_DATA_PREFIX, fold_identical_tagged, is_anon_const};
use crate::{ObjectError, ObjectOptions, uleb, unix_scope_of};

/// ELF section type for the address-significance table read by `lld --icf=safe`.
const SHT_LLVM_ADDRSIG: u32 = 0x6fff_4c03;

/// The section type the linker and loader expect of a `.note*` section or
/// the `.init_array` family, as LLVM gives it.
fn elf_array_type(name: &str) -> Option<u32> {
    let is = |base: &str| name == base || name.strip_prefix(base).is_some_and(|rest| rest.starts_with('.'));
    if name.starts_with(".note") {
        Some(elf::SHT_NOTE)
    } else if is(".init_array") {
        Some(elf::SHT_INIT_ARRAY)
    } else if is(".fini_array") {
        Some(elf::SHT_FINI_ARRAY)
    } else if is(".preinit_array") {
        Some(elf::SHT_PREINIT_ARRAY)
    } else {
        None
    }
}

struct ElfBuilt<'a> {
    obj: Object<'a>,
    addrsig_syms: rustc_hash::FxHashSet<SymbolId>,
    all_syms: rustc_hash::FxHashSet<SymbolId>,
    dwarf_local_syms: usize,
}

fn build<'a>(
    triple: &Triple,
    decls: &'a ModuleDecls,
    funcs: &'a [(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<ElfBuilt<'a>, ObjectError> {
    let x86 = match triple.arch {
        Arch::Aarch64 => false,
        Arch::X86_64 => true,
        #[allow(unreachable_patterns)]
        _ => return Err(ObjectError(format!("ELF for {:?} is not supported yet", triple.arch))),
    };
    let arch = if x86 { Architecture::X86_64 } else { Architecture::Aarch64 };
    let min_func_align = crate::min_func_align(arch);
    let abs64 = if x86 { elf::R_X86_64_64 } else { elf::R_AARCH64_ABS64 };
    let mut obj = Object::new(BinaryFormat::Elf, arch, Endianness::Little);
    // `SHF_GNU_RETAIN` (set on a `#[used]` static below) is a GNU extension:
    // GNU ld only honors OS-specific section flags of an object that declares
    // the GNU ABI, as GCC's objects do, and otherwise drops the section.
    if decls.datas.iter().any(|d| d.used) {
        obj.flags = object::FileFlags::Elf { os_abi: elf::ELFOSABI_GNU, abi_version: 0, e_flags: 0 };
    }
    let mut syms = Symbols::new(decls, SymbolScope::Unknown);
    let mut all_syms: rustc_hash::FxHashSet<SymbolId> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(funcs.len() + decls.datas.len(), Default::default());

    let fold_tags: Vec<u32> = funcs.iter().map(|(_, cf)| u32::from(cf.cold)).collect();
    let (fcanon, dcanon) = fold_identical_tagged(decls, funcs, opts.fold_identical, opts.keep_functions, &fold_tags);
    let local_names = crate::local_names::local_names(decls, funcs, &fcanon);
    // The linker keeps the local symbols of each object together, after its
    // `STT_FILE` symbol. When several objects have a local `f` (one copy per
    // codegen unit), BOLT needs it to find which one `f.cold.N` is from.
    if local_names.has_split() {
        all_syms.insert(obj.add_file_symbol(b"forge".to_vec()));
    }
    // The suffix of a per-symbol section name (`.text.<name>`); empty names
    // the section after its kind alone (`.text`).
    // Without function sections every symbol of a kind shares one section,
    // so the suffix is never used (see `ObjectOptions::function_sections`).
    let split = opts.function_sections;
    let unique = |name: &[u8]| -> Vec<u8> {
        if !split || opts.no_unique_section_names { Vec::new() } else { name.to_vec() }
    };

    // Functions: one section each (`.text.<name>` for hot, `.text.unlikely.<name>`
    // for cold) so `--gc-sections` and `lld --icf` operate per function.
    let mut func_sec: Vec<SectionId> = Vec::with_capacity(funcs.len());
    // Start of each function in its section (0: a section of its own).
    let mut func_off: Vec<u64> = Vec::with_capacity(funcs.len());
    let (mut text, mut cold_text): (Option<SectionId>, Option<SectionId>) = (None, None);
    for (k, (id, cf)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if syms.funcs[id.index()].is_some() {
            return Err(ObjectError(format!("function {} compiled twice", d.name)));
        }
        let rep = fcanon[k] as usize;
        if rep != k && d.linkage == Linkage::Local {
            // A reference to a private function must not become a reference
            // to a global symbol another shared object can interpose at load
            // time (calls to an exported function go through the PLT). When
            // the representative is exported, keep a local symbol at the same
            // address, as the linker's ICF does; otherwise the
            // representative's symbol is private too and can be reused.
            if decls.func(funcs[rep].0).linkage == Linkage::Export {
                let raw_name = crate::parse_symbol_name(local_names.name(*id, d)).0;
                let sym = obj.add_symbol(Symbol {
                    name: raw_name.as_bytes().to_vec(),
                    value: 0,
                    size: 0,
                    kind: SymbolKind::Text,
                    scope: SymbolScope::Compilation,
                    weak: false,
                    section: SymbolSection::Undefined,
                    flags: SymbolFlags::None,
                });
                all_syms.insert(sym);
                syms.funcs[id.index()] = Some(sym);
                obj.set_symbol_data(sym, func_sec[rep], func_off[rep], cf.code.len() as u64);
                func_sec.push(func_sec[rep]);
                func_off.push(func_off[rep]);
                continue;
            }
            // Folded: references go to the representative.
            syms.funcs[id.index()] = syms.funcs[funcs[rep].0.index()];
            func_sec.push(func_sec[rep]);
            func_off.push(func_off[rep]);
            continue;
        }
        let (scope, weak) = unix_scope_of(d.linkage);
        let raw_name = crate::parse_symbol_name(local_names.name(*id, d)).0;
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
        all_syms.insert(sym);
        syms.funcs[id.index()] = Some(sym);
        if rep != k {
            // Folded: an alias of the representative.
            obj.set_symbol_data(sym, func_sec[rep], func_off[rep], cf.code.len() as u64);
            func_sec.push(func_sec[rep]);
            func_off.push(func_off[rep]);
            continue;
        }
        let align = u64::from(cf.align.max(min_func_align));
        let (sec, off) = if split {
            let sec = if cf.cold {
                let mut name = b".text.unlikely.".to_vec();
                name.extend_from_slice(&unique(crate::parse_symbol_name(&d.name).0.as_bytes()));
                let sec = obj.add_section(Vec::new(), name, SectionKind::Text);
                obj.section_mut(sec).flags = object::SectionFlags::Elf {
                    sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR),
                };
                sec
            } else {
                obj.add_subsection(StandardSection::Text, &unique(crate::parse_symbol_name(&d.name).0.as_bytes()))
            };
            obj.set_section_data(sec, cf.code.as_slice(), align);
            (sec, 0)
        } else {
            // One `.text` (`.text.unlikely.` for cold code), as LLVM lays out
            // a module without function sections: functions follow each
            // other, each aligned, and symbols point into the section.
            let sec = if cf.cold {
                *cold_text.get_or_insert_with(|| {
                    let sec = obj.add_section(Vec::new(), b".text.unlikely.".to_vec(), SectionKind::Text);
                    obj.section_mut(sec).flags = object::SectionFlags::Elf {
                        sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR),
                    };
                    sec
                })
            } else {
                *text.get_or_insert_with(|| obj.section_id(StandardSection::Text))
            };
            if x86 {
                crate::pad_x86_text(&mut obj, sec, align);
            }
            (sec, obj.append_section_data(sec, cf.code.as_slice(), align))
        };
        obj.set_symbol_data(sym, sec, off, cf.code.len() as u64);
        if !cf.jump_tables.is_empty() {
            let ro = if split {
                obj.add_subsection(StandardSection::ReadOnlyData, &unique(crate::parse_symbol_name(&d.name).0.as_bytes()))
            } else {
                obj.section_id(StandardSection::ReadOnlyData)
            };
            // Section symbols keep references local even for interposable
            // functions. The two directions also keep section GC paired.
            let code = obj.section_symbol(sec);
            let tables = obj.section_symbol(ro);
            all_syms.insert(code);
            all_syms.insert(tables);
            let flags = RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 };
            for table in &cf.jump_tables {
                let base = obj.append_section_data(ro, &vec![0; 4 * table.targets.len()], 4);
                // The LEA's RIP is just past its four-byte field.
                obj.add_relocation(sec, Relocation {
                    offset: off + u64::from(table.lea), symbol: tables, addend: base as i64 - 4, flags,
                }).map_err(|e| ObjectError(e.to_string()))?;
                for (i, &target) in table.targets.iter().enumerate() {
                    // PC32 subtracts the entry address, not the table base:
                    // cancel the entry's offset so every word is BB - base.
                    let delta = 4 * i as u64;
                    obj.add_relocation(ro, Relocation {
                        offset: base + delta, symbol: code, addend: (off + u64::from(target) + delta) as i64, flags,
                    }).map_err(|e| ObjectError(e.to_string()))?;
                }
            }
        }
        func_sec.push(sec);
        func_off.push(off);
    }

    // Data objects: one section each, except those a `#[link_section]` puts
    // in a section of its name.
    let mut data_sec: Vec<Option<SectionId>> = vec![None; decls.datas.len()];
    let mut data_base: Vec<u64> = vec![0; decls.datas.len()];
    // Data named by its section symbol (an anonymous allocation in a shared
    // section): references to it add `data_base` to their addend.
    let mut section_symbol_data: Vec<bool> = vec![false; decls.datas.len()];
    let mut section_writable: rustc_hash::FxHashMap<&str, bool> = Default::default();
    let mut section_used: rustc_hash::FxHashMap<&str, bool> = Default::default();
    for d in decls.datas.iter().filter(|d| d.linkage.is_definition()) {
        if let Some(name) = d.section.as_deref() {
            let writable = matches!(d.kind, DataKind::Writable | DataKind::Zeroed) || !d.relocs.is_empty();
            *section_writable.entry(name).or_insert(false) |= writable;
            *section_used.entry(name).or_insert(false) |= d.used;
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
            data_base[i] = data_base[dcanon[i] as usize];
            section_symbol_data[i] = section_symbol_data[dcanon[i] as usize];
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
                DataKind::ReadOnly if d.relocs.is_empty() || opts.static_reloc => StandardSection::ReadOnlyData,
                DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
                _ => StandardSection::Data,
            };
            let sec = if split { obj.add_subsection(std, &unique(d.name.as_bytes())) } else { obj.section_id(std) };
            data_base[i] = if split {
                obj.set_section_data(sec, d.bytes.as_slice(), align);
                0
            } else {
                obj.append_section_data(sec, d.bytes.as_slice(), align)
            };
            let sec_sym = obj.section_symbol(sec);
            all_syms.insert(sec_sym);
            syms.datas[i] = Some(sec_sym);
            section_symbol_data[i] = true;
            data_sec[i] = Some(sec);
            continue;
        }
        let (scope, weak) = unix_scope_of(d.linkage);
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
        all_syms.insert(sym);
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
                if section_used.get(name).copied().unwrap_or(false) {
                    sh_flags |= u64::from(elf::SHF_GNU_RETAIN);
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
            DataKind::ReadOnly if d.relocs.is_empty() || opts.static_reloc => StandardSection::ReadOnlyData,
            DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
            DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => return Err(ObjectError("Mach-O initializers require a Mach-O target".into())),
            DataKind::Writable => StandardSection::Data,
            DataKind::Zeroed => StandardSection::UninitializedData,
            DataKind::ThreadLocal if all_zero => StandardSection::UninitializedTls,
            DataKind::ThreadLocal => StandardSection::Tls,
        };
        let sec = if split { obj.add_subsection(std, &unique(raw_name.as_bytes())) } else { obj.section_id(std) };
        if matches!(std, StandardSection::UninitializedData | StandardSection::UninitializedTls) {
            obj.add_symbol_bss(sym, sec, d.bytes.len() as u64, align);
        } else if split {
            obj.set_section_data(sec, d.bytes.as_slice(), align);
            obj.set_symbol_data(sym, sec, 0, d.bytes.len() as u64);
        } else {
            data_base[i] = obj.add_symbol_data(sym, sec, d.bytes.as_slice(), align);
        }
        if d.used {
            let object::SectionFlags::Elf { sh_flags } = obj.section_flags_mut(sec) else { unreachable!() };
            *sh_flags |= u64::from(elf::SHF_GNU_RETAIN);
        }
        data_sec[i] = Some(sec);
    }

    // Data symbol aliases (e.g. externally implementable statics).
    for alias in &decls.data_aliases {
        let target_idx = dcanon[alias.target.index()] as usize;
        let Some(sec) = data_sec[target_idx] else {
            return Err(ObjectError(format!(
                "data alias `{}` targets undefined data `{}`",
                alias.name, decls.datas[target_idx].name
            )));
        };
        let target = &decls.datas[target_idx];
        let tls = target.kind == DataKind::ThreadLocal;
        let (scope, weak) = unix_scope_of(alias.linkage);
        let raw_name = crate::parse_symbol_name(&alias.name).0;
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: data_base[target_idx],
            size: target.bytes.len() as u64,
            kind: if tls { SymbolKind::Tls } else { SymbolKind::Data },
            scope,
            weak,
            section: SymbolSection::Section(sec),
            flags: SymbolFlags::None,
        });
        all_syms.insert(sym);
        if let Some(import_id) = decls.data_by_name(&alias.name)
            && !decls.datas[import_id.index()].linkage.is_definition()
        {
            syms.datas[import_id.index()] = Some(sym);
        }
    }

    // The constants of the code. A relocation to a mergeable section must
    // name a symbol in it: a linker finds the merged entry from the symbol's
    // value, and from the addend, which here includes the -4 of the
    // displacement, for a section symbol. Linkers leave `.L` symbols of
    // mergeable sections out of the linked symbol table.
    let constants = crate::constants::collect(funcs, &fcanon);
    let mut merge_sec: [Option<SectionId>; 7] = [None; 7];
    let mut constant_at: Vec<(SymbolId, i64)> = Vec::with_capacity(constants.entries.len());
    for (n, c) in constants.entries.iter().enumerate() {
        let at = if let Some(size) = c.literal_size() {
            let sec = *merge_sec[size.trailing_zeros() as usize].get_or_insert_with(|| {
                let sec = obj.add_section(Vec::new(), format!(".rodata.cst{size}").into_bytes(), SectionKind::ReadOnlyData);
                // `set_merge_entsize` adds the entry size.
                obj.section_mut(sec).flags = object::SectionFlags::Elf { sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_MERGE) };
                sec
            });
            let value = obj.append_section_data(sec, c.bytes, size);
            let sym = obj.add_symbol(Symbol {
                name: format!(".LCPI{n}").into_bytes(),
                value,
                size: 0,
                kind: SymbolKind::Label,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Section(sec),
                flags: SymbolFlags::None,
            });
            (sym, 0)
        } else {
            let sec = if split {
                let owner = &decls.func(funcs[c.owner].0).name;
                obj.add_subsection(StandardSection::ReadOnlyData, &unique(crate::parse_symbol_name(owner).0.as_bytes()))
            } else {
                obj.section_id(StandardSection::ReadOnlyData)
            };
            let off = obj.append_section_data(sec, c.bytes, u64::from(c.align));
            (obj.section_symbol(sec), off as i64)
        };
        all_syms.insert(at.0);
        constant_at.push(at);
    }
    for &(k, at, n) in &constants.refs {
        let (symbol, off) = constant_at[n];
        obj.add_relocation(
            func_sec[k],
            Relocation {
                offset: func_off[k] + u64::from(at),
                symbol,
                addend: off - 4,
                flags: RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 },
            },
        )
        .map_err(|e| ObjectError(e.to_string()))?;
    }

    // Symbols whose address is observed by non-call code relocations or
    // data relocations (for `.llvm_addrsig`, consumed by `lld --icf=safe`).
    let mut addrsig_syms: rustc_hash::FxHashSet<SymbolId> = Default::default();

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
            all_syms.insert(symbol);
            // A data object named by its section symbol moves with the offset
            // it has in the shared section.
            let addend = match r.target {
                RelocTarget::Data(d) if section_symbol_data[d.index()] => addend.wrapping_add(data_base[d.index()] as i64),
                _ => addend,
            };
            // Calls and tail calls do not take the callee's address, direct or
            // through its GOT slot. A load of the GOT slot does.
            let call = match r.kind {
                RelocKind::X86CallPc32 | RelocKind::Arm64Call26 => true,
                RelocKind::X86GotPcRel32 => x86 && x86_64_got_call(&cf.code, at),
                _ => false,
            };
            if !call {
                addrsig_syms.insert(symbol);
            }
            obj.add_relocation(
                func_sec[k],
                Relocation { offset: func_off[k] + r.offset as u64, symbol, addend, flags: RelocationFlags::Elf { r_type } },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Data relocations.
    for (i, d) in decls.datas.iter().enumerate() {
        let Some(sec) = data_sec[i] else { continue };
        let anon_const = is_anon_const(d);
        for r in &d.relocs {
            let (symbol, addend) = match r.target {
                IrSymbol::Func(f) => (syms.func(&mut obj, f), r.addend),
                IrSymbol::Data(t) => {
                    let base = if section_symbol_data[t.index()] { data_base[t.index()] } else { 0 };
                    (syms.data(&mut obj, t), r.addend.wrapping_add(base as i64))
                }
            };
            all_syms.insert(symbol);
            // Non-anonymous data (user statics, `.init_array`, etc.) makes
            // every referenced symbol address-significant. Anonymous read-only
            // allocations (`__forge_alloc.*`, which include Rust vtables and
            // promoted constants) keep referenced non-anonymous statics unique,
            // while leaving vtable function targets foldable (matching rustc's
            // `unnamed_addr` on Rust functions).
            if !anon_const || matches!(r.target, IrSymbol::Data(_)) {
                addrsig_syms.insert(symbol);
            }
            obj.add_relocation(
                sec,
                Relocation {
                    offset: data_base[i] + r.offset as u64,
                    symbol,
                    addend,
                    flags: RelocationFlags::Elf { r_type: abs64 },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    if opts.unwind_info && !funcs.is_empty() {
        eh_frame(&mut obj, decls, &mut syms, &mut all_syms, funcs, &func_sec, &func_off, &fcanon, x86, split && !opts.no_unique_section_names)?;
    }

    let mut dwarf_local_syms = 0usize;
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
                Some(crate::dwarf::DebugRange {
                    sym,
                    addend: 0,
                    size: funcs[k].1.code.len() as u64,
                    func: f,
                    linkage_name: local_names.renamed(f.func).unwrap_or(&f.linkage_name),
                    rows: &funcs[k].1.lines,
                    frame_base: funcs[k].1.debug_frame_base,
                    slots: &funcs[k].1.debug_slots,
                })
            })
            .collect();
        dwarf_local_syms = crate::dwarf::emit(&mut obj, dbg, &ranges, &[])?;
    }

    // Non-executable stack.
    obj.add_section(Vec::new(), b".note.GNU-stack".to_vec(), SectionKind::Other);

    // Address-significance table for `lld --icf=safe`: `object::write` sets
    // `sh_link: 0` on custom sections and reorders local/global symbols during
    // `write()`, so we emit the section header here and patch `sh_link` plus
    // exact finalized ULEB128 `.symtab` indices right after `obj.write()`.
    let addrsig_sec = obj.add_section(Vec::new(), b".llvm_addrsig".to_vec(), SectionKind::Elf(SHT_LLVM_ADDRSIG));
    obj.section_mut(addrsig_sec).flags = object::SectionFlags::Elf { sh_flags: u64::from(elf::SHF_EXCLUDE) };

    Ok(ElfBuilt { obj, addrsig_syms, all_syms, dwarf_local_syms })
}

pub(crate) fn write_to<W: std::io::Write>(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
    writer: &mut W,
) -> Result<(), ObjectError> {
    let built = build(triple, decls, funcs, opts)?;
    let (payload, predicted_num_local, predicted_num_total) =
        compute_addrsig_payload(&built.obj, &built.addrsig_syms, built.all_syms, built.dwarf_local_syms)?;
    let mut stream = ElfAddrsigStream::new(writer, payload, predicted_num_local, predicted_num_total);
    built.obj.emit(&mut stream).map_err(|e| ObjectError(e.to_string()))?;
    stream.finish()
}

/// Computes the ULEB128 `.llvm_addrsig` payload and expected `.symtab` counts
/// directly from `obj` in `object::write`'s exact local-then-global symbol
/// order so [`ElfAddrsigStream`] can stream section data without buffering
/// the entire ELF object in memory.
fn compute_addrsig_payload(
    obj: &Object<'_>,
    addrsig_syms: &rustc_hash::FxHashSet<SymbolId>,
    all_syms: rustc_hash::FxHashSet<SymbolId>,
    dwarf_local_syms: usize,
) -> Result<(Vec<u8>, u32, u64), ObjectError> {
    let mut sorted_syms: Vec<SymbolId> = all_syms.into_iter().collect();
    sorted_syms.sort_unstable();

    let mut wanted: rustc_hash::FxHashSet<(&[u8], u8, bool)> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(addrsig_syms.len(), Default::default());
    for &sym_id in addrsig_syms {
        let sym = obj.symbol(sym_id);
        if matches!(sym.kind, SymbolKind::Section | SymbolKind::File) || sym.name.is_empty() {
            continue;
        }
        if let SymbolFlags::Elf { st_info, .. } = obj.symbol_flags(sym) {
            wanted.insert((sym.name.as_slice(), st_info, sym.is_undefined()));
        }
    }

    let mut payload = Vec::new();
    let mut matched: rustc_hash::FxHashSet<(&[u8], u8, bool)> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(wanted.len(), Default::default());
    // Index 0 is the ELF null symbol. All local symbols follow in insertion
    // order (including `dwarf::emit`'s section symbols appended at the end of
    // the local range), then all non-local symbols in insertion order.
    let mut sym_idx: u64 = 0;
    let mut predicted_num_local = 0u32;
    for local_pass in [true, false] {
        for &sym_id in &sorted_syms {
            let sym = obj.symbol(sym_id);
            if sym.is_local() != local_pass {
                continue;
            }
            sym_idx += 1;
            if !wanted.is_empty()
                && !sym.name.is_empty()
                && !matches!(sym.kind, SymbolKind::Section | SymbolKind::File)
                && let SymbolFlags::Elf { st_info, .. } = obj.symbol_flags(sym)
                && !matches!(st_info & 0x0f, elf::STT_SECTION | elf::STT_FILE)
            {
                let key = (sym.name.as_slice(), st_info, sym.is_undefined());
                if wanted.contains(&key) {
                    uleb(&mut payload, sym_idx);
                    matched.insert(key);
                }
            }
        }
        if local_pass {
            sym_idx += dwarf_local_syms as u64;
            predicted_num_local = u32::try_from(sym_idx + 1)
                .map_err(|_| ObjectError("ELF64 local symbol count overflow".into()))?;
        }
    }
    if matched.len() != wanted.len() {
        return Err(ObjectError(format!(
            "ELF64 .llvm_addrsig matched {} of {} address-significant symbols",
            matched.len(),
            wanted.len()
        )));
    }
    let predicted_num_total = sym_idx + 1;
    Ok((payload, predicted_num_local, predicted_num_total))
}

/// Streams an ELF64 object directly to `writer` while inserting the finalized
/// `.llvm_addrsig` payload before the section header table and patching both
/// `e_shoff` and `.llvm_addrsig`'s section header.
struct ElfAddrsigStream<'a, W: std::io::Write> {
    writer: &'a mut W,
    payload: Vec<u8>,
    predicted_num_local: u32,
    predicted_num_total: u64,
    total_size: usize,
    pos: usize,
    ehdr: [u8; 64],
    e_shoff: usize,
    e_shnum_raw: u16,
    shdrs: Vec<u8>,
    io_err: Option<std::io::Error>,
    format_err: Option<ObjectError>,
}

impl<'a, W: std::io::Write> ElfAddrsigStream<'a, W> {
    fn new(
        writer: &'a mut W,
        payload: Vec<u8>,
        predicted_num_local: u32,
        predicted_num_total: u64,
    ) -> Self {
        Self {
            writer,
            payload,
            predicted_num_local,
            predicted_num_total,
            total_size: 0,
            pos: 0,
            ehdr: [0; 64],
            e_shoff: 0,
            e_shnum_raw: 0,
            shdrs: Vec::new(),
            io_err: None,
            format_err: None,
        }
    }

    fn finish(self) -> Result<(), ObjectError> {
        const SHDR_SIZE: usize = 64;
        const SYM_SIZE: u64 = 24;
        if let Some(e) = self.io_err {
            return Err(ObjectError(e.to_string()));
        }
        if let Some(e) = self.format_err {
            return Err(e);
        }
        if self.pos < 64 || self.pos != self.total_size {
            return Err(ObjectError("truncated ELF64 stream".into()));
        }
        let u32_at = |buf: &[u8], off: usize| -> Result<u32, ObjectError> {
            let s: [u8; 4] = buf
                .get(off..off + 4)
                .ok_or_else(|| ObjectError("truncated ELF64 table".into()))?
                .try_into()
                .unwrap();
            Ok(u32::from_le_bytes(s))
        };
        let u64_at = |buf: &[u8], off: usize| -> Result<u64, ObjectError> {
            let s: [u8; 8] = buf
                .get(off..off + 8)
                .ok_or_else(|| ObjectError("truncated ELF64 table".into()))?
                .try_into()
                .unwrap();
            Ok(u64::from_le_bytes(s))
        };
        let shnum = if self.e_shnum_raw == 0 {
            usize::try_from(u64_at(&self.shdrs, 32)?).map_err(|_| ObjectError("ELF64 shnum overflow".into()))?
        } else {
            usize::from(self.e_shnum_raw)
        };
        let shdrs_len = shnum
            .checked_mul(SHDR_SIZE)
            .ok_or_else(|| ObjectError("ELF64 shdr size overflow".into()))?;
        if self.shdrs.len() != shdrs_len {
            return Err(ObjectError("ELF64 section header table did not end at EOF".into()));
        }
        let mut symtab_idx: Option<usize> = None;
        let mut addrsig_idx: Option<usize> = None;
        for idx in 0..shnum {
            let sh_type = u32_at(&self.shdrs, idx * SHDR_SIZE + 4)?;
            if sh_type == elf::SHT_SYMTAB {
                symtab_idx = Some(idx);
            } else if sh_type == SHT_LLVM_ADDRSIG {
                addrsig_idx = Some(idx);
            }
        }
        let symtab_idx = symtab_idx.ok_or_else(|| ObjectError("missing ELF64 .symtab section".into()))?;
        let addrsig_idx = addrsig_idx.ok_or_else(|| ObjectError("missing ELF64 .llvm_addrsig section".into()))?;
        let symtab_hdr = symtab_idx * SHDR_SIZE;
        let actual_num_total = u64_at(&self.shdrs, symtab_hdr + 32)? / SYM_SIZE;
        let actual_num_local = u32_at(&self.shdrs, symtab_hdr + 44)?;
        if actual_num_local != self.predicted_num_local || actual_num_total != self.predicted_num_total {
            return Err(ObjectError(format!(
                "ELF64 streaming .symtab count mismatch: predicted ({}, {}) vs actual ({}, {})",
                self.predicted_num_local, self.predicted_num_total, actual_num_local, actual_num_total
            )));
        }
        let symtab_link = u32::try_from(symtab_idx).map_err(|_| ObjectError("ELF64 symtab section index overflow".into()))?;
        let mut shdrs = self.shdrs;
        set_merge_entsize(&mut shdrs);
        let hdr = addrsig_idx * SHDR_SIZE;
        if self.payload.is_empty() {
            shdrs[hdr + 40..hdr + 44].copy_from_slice(&symtab_link.to_le_bytes());
        } else {
            let data_off = self.e_shoff as u64;
            self.writer.write_all(&self.payload).map_err(|e| ObjectError(e.to_string()))?;
            let pad = (8 - (self.e_shoff + self.payload.len()) % 8) % 8;
            if pad != 0 {
                self.writer.write_all(&[0u8; 8][..pad]).map_err(|e| ObjectError(e.to_string()))?;
            }
            shdrs[hdr + 24..hdr + 32].copy_from_slice(&data_off.to_le_bytes());
            shdrs[hdr + 32..hdr + 40].copy_from_slice(&(self.payload.len() as u64).to_le_bytes());
            shdrs[hdr + 40..hdr + 44].copy_from_slice(&symtab_link.to_le_bytes());
        }
        self.writer.write_all(&shdrs).map_err(|e| ObjectError(e.to_string()))?;
        Ok(())
    }
}

impl<W: std::io::Write> WritableBuffer for ElfAddrsigStream<'_, W> {
    #[inline]
    fn len(&self) -> usize {
        self.pos
    }

    #[inline]
    fn reserve(&mut self, size: usize) -> Result<(), ()> {
        self.total_size = size;
        Ok(())
    }

    #[inline]
    fn resize(&mut self, new_len: usize) {
        crate::pad_writable_zeros(self, new_len);
    }

    fn write_bytes(&mut self, mut val: &[u8]) {
        if self.io_err.is_some() || self.format_err.is_some() {
            self.pos += val.len();
            return;
        }
        while !val.is_empty() {
            if self.pos < 64 {
                let take = val.len().min(64 - self.pos);
                self.ehdr[self.pos..self.pos + take].copy_from_slice(&val[..take]);
                self.pos += take;
                val = &val[take..];
                if self.pos == 64 {
                    let e_shoff_u64 = u64::from_le_bytes(self.ehdr[40..48].try_into().unwrap());
                    let Ok(e_shoff) = usize::try_from(e_shoff_u64) else {
                        self.format_err = Some(ObjectError("ELF64 e_shoff overflow".into()));
                        self.pos += val.len();
                        return;
                    };
                    let e_shentsize = usize::from(u16::from_le_bytes(self.ehdr[58..60].try_into().unwrap()));
                    if e_shentsize != 64 {
                        self.format_err = Some(ObjectError(format!("unexpected ELF64 e_shentsize {e_shentsize}")));
                        self.pos += val.len();
                        return;
                    }
                    if e_shoff < 64 || e_shoff > self.total_size {
                        self.format_err = Some(ObjectError("ELF64 section header table out of bounds".into()));
                        self.pos += val.len();
                        return;
                    }
                    self.e_shoff = e_shoff;
                    self.e_shnum_raw = u16::from_le_bytes(self.ehdr[60..62].try_into().unwrap());
                    self.shdrs.reserve(self.total_size - e_shoff);
                    let new_shoff = if self.payload.is_empty() {
                        e_shoff_u64
                    } else {
                        let after = e_shoff + self.payload.len();
                        ((after + 7) & !7) as u64
                    };
                    self.ehdr[40..48].copy_from_slice(&new_shoff.to_le_bytes());
                    if let Err(e) = self.writer.write_all(&self.ehdr) {
                        self.io_err = Some(e);
                        self.pos += val.len();
                        return;
                    }
                }
            } else if self.pos < self.e_shoff {
                let take = val.len().min(self.e_shoff - self.pos);
                if let Err(e) = self.writer.write_all(&val[..take]) {
                    self.io_err = Some(e);
                    self.pos += val.len();
                    return;
                }
                self.pos += take;
                val = &val[take..];
            } else {
                self.shdrs.extend_from_slice(val);
                self.pos += val.len();
                break;
            }
        }
    }
}

/// Sets the entry size of the `SHF_MERGE` sections in the ELF64 section
/// header table `shdrs`, which `object::write` leaves at 0 (it has no field
/// for it): the writer gives each one its entry size as alignment.
fn set_merge_entsize(shdrs: &mut [u8]) {
    for hdr in shdrs.as_chunks_mut::<64>().0 {
        let sh_flags = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        if sh_flags & u64::from(elf::SHF_MERGE) != 0 && hdr[56..64] == [0; 8] {
            hdr.copy_within(48..56, 56);
        }
    }
}

/// Relocatable partial links (`ld -r` / `rust-lld -flavor gnu -r`) keep
/// `SHT_LLVM_ADDRSIG` sections with `sh_link = 0` and stale symbol indices,
/// causing final `lld --icf=safe` links to emit warnings. Neutralize any
/// unlinked `SHT_LLVM_ADDRSIG` section header in a little-endian ELF64 object
/// to an empty excluded `SHT_PROGBITS` section so final links stay quiet and
/// conservatively preserve the joined object.
pub fn neutralize_unlinked_addrsig(bytes: &mut [u8]) {
    const EHDR_SIZE: usize = 64;
    const SHDR_SIZE: usize = 64;
    if bytes.len() < EHDR_SIZE || &bytes[0..6] != b"\x7fELF\x02\x01" {
        return;
    }
    let e_shoff = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes(bytes[58..60].try_into().unwrap()) as usize;
    let e_shnum_raw = u16::from_le_bytes(bytes[60..62].try_into().unwrap());
    if e_shentsize != SHDR_SIZE || e_shoff == 0 || e_shoff + SHDR_SIZE > bytes.len() {
        return;
    }
    let shnum = if e_shnum_raw == 0 {
        u64::from_le_bytes(bytes[e_shoff + 32..e_shoff + 40].try_into().unwrap()) as usize
    } else {
        usize::from(e_shnum_raw)
    };
    let Some(shdrs_end) = shnum.checked_mul(SHDR_SIZE).and_then(|n| e_shoff.checked_add(n)) else {
        return;
    };
    if shdrs_end > bytes.len() {
        return;
    }
    for idx in 0..shnum {
        let hdr = e_shoff + idx * SHDR_SIZE;
        let sh_type = u32::from_le_bytes(bytes[hdr + 4..hdr + 8].try_into().unwrap());
        let sh_link = u32::from_le_bytes(bytes[hdr + 40..hdr + 44].try_into().unwrap());
        if sh_type == SHT_LLVM_ADDRSIG && sh_link == 0 {
            bytes[hdr + 4..hdr + 8].copy_from_slice(&elf::SHT_PROGBITS.to_le_bytes());
            bytes[hdr + 8..hdr + 16].copy_from_slice(&u64::from(elf::SHF_EXCLUDE).to_le_bytes());
            bytes[hdr + 32..hdr + 40].copy_from_slice(&0u64.to_le_bytes());
        }
    }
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
        // `call`/`jmp [rip + sym@GOTPCREL]`: relaxable to a direct one.
        RelocKind::X86GotPcRel32 => {
            if at >= 3 && code[at - 2] == 0x8B && code[at - 3] & 0xF8 == 0x48 && code[at - 1] & 0xC7 == 0x05 {
                elf::R_X86_64_REX_GOTPCRELX
            } else if x86_64_got_call(code, at) {
                elf::R_X86_64_GOTPCRELX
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

/// Whether the RIP-relative field at `at` in `code` ends a
/// `call [rip + disp32]` (`FF /2`) or `jmp [rip + disp32]` (`FF /4`).
fn x86_64_got_call(code: &[u8], at: usize) -> bool {
    at >= 2 && code[at - 2] == 0xFF && matches!(code[at - 1], 0x15 | 0x25)
}

// ------------------------------------------------------------- .eh_frame

const DW_CFA_NOP: u8 = 0x00;
const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
const DW_CFA_ADVANCE_LOC2: u8 = 0x03;
const DW_CFA_ADVANCE_LOC4: u8 = 0x04;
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

/// Advances the CFI location by `units` code-alignment units (no-op when `units == 0`).
fn cfa_advance_loc(out: &mut Vec<u8>, units: u32) {
    if units == 0 {
        return;
    }
    if units < 64 {
        out.push(DW_CFA_ADVANCE_LOC | units as u8);
    } else if units <= u8::MAX as u32 {
        out.push(DW_CFA_ADVANCE_LOC1);
        out.push(units as u8);
    } else if units <= u16::MAX as u32 {
        out.push(DW_CFA_ADVANCE_LOC2);
        out.extend_from_slice(&(units as u16).to_le_bytes());
    } else {
        out.push(DW_CFA_ADVANCE_LOC4);
        out.extend_from_slice(&units.to_le_bytes());
    }
}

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
fn aarch64_cfi(enc: u32, prologue_offset: u32) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    match enc & 0x0f00_0000 {
        // Frameless leaf with no stack: the CIE's `CFA = sp` holds throughout.
        0x0200_0000 if enc & 0x00ff_f000 == 0 => return Some(out),
        0x0400_0000 => {}
        _ => return None,
    }
    if !prologue_offset.is_multiple_of(CODE_ALIGN as u32) {
        return None;
    }
    cfa_advance_loc(&mut out, prologue_offset / CODE_ALIGN as u32);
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
fn x86_64_cfi(enc: u32, prologue_offset: u32) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    match enc & 0x0f00_0000 {
        // Frameless, nothing but the return address on the stack: the
        // CIE's `CFA = rsp + 8` holds throughout.
        0x0200_0000 if enc & 0x00ff_ffff == 0x0001_0000 => return Some(out),
        0x0100_0000 => {}
        _ => return None,
    }
    cfa_advance_loc(&mut out, prologue_offset);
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

/// Pads `out` with `DW_CFA_NOP` until its `.eh_frame` section offset is a
/// multiple of `align`.
fn pad_eh_frame(out: &mut Vec<u8>, align: usize) {
    while !out.len().is_multiple_of(align) {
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
    // Every `.eh_frame` pointer uses 4-byte `sdata4` encoding (`PTR_ENC` /
    // `PERSONALITY_ENC`) and 4-byte headers, so CIEs only need 4-byte
    // alignment (matching LLVM's `MCDwarf` `EmitCIE`). If this CIE turns out
    // to be the final record in the section, `eh_frame` extends its padding to
    // 8 bytes to match `sh_addralign`.
    pad_eh_frame(data, 4);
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
#[allow(clippy::too_many_arguments)]
fn eh_frame<'a>(
    obj: &mut Object<'a>,
    decls: &ModuleDecls,
    syms: &mut Symbols<'_>,
    all_syms: &mut rustc_hash::FxHashSet<SymbolId>,
    funcs: &'a [(FuncId, CompiledFunction)],
    func_sec: &[SectionId],
    func_off: &[u64],
    fcanon: &[u32],
    x86: bool,
    unique_names: bool,
) -> Result<(), ObjectError> {
    let mut data: Vec<u8> = Vec::with_capacity(32 + 40 * funcs.len());
    let mut last_record = data.len();
    cie(&mut data, false, x86);
    let has_unwind = |cf: &CompiledFunction| cf.unwind.compact_unwind().is_some() || matches!(cf.unwind, UnwindInfo::DwarfCfi(_));
    let has_lsda = |cf: &CompiledFunction| !cf.lsda.is_empty() && has_unwind(cf);
    let lsda_cie = data.len();
    let personality_at = if funcs.iter().any(|(_, cf)| has_lsda(cf)) {
        last_record = lsda_cie;
        cie(&mut data, true, x86)
    } else {
        None
    };

    let mut tables = rustc_hash::FxHashMap::default();
    // (offset in .eh_frame, section the 32-bit pc-relative field points to,
    // the function's offset in it)
    let mut relocs: Vec<(u64, SectionId, i64)> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            // Folded: the representative's FDE covers it.
            continue;
        }
        let cfi: Cow<'_, [u8]> = match &cf.unwind {
            UnwindInfo::DwarfCfi(bytes) => Cow::Borrowed(bytes.as_slice()),
            _ => {
                let Some((enc, prologue_offset)) = cf.unwind.compact_unwind() else { continue };
                let Some(cfi) = (if x86 { x86_64_cfi(enc, prologue_offset) } else { aarch64_cfi(enc, prologue_offset) }) else {
                    return Err(ObjectError(format!("unwind encoding {enc:#x} has no DWARF form")));
                };
                Cow::Owned(cfi)
            }
        };
        let lsda = has_lsda(cf);
        let start = data.len();
        let cie_at = if lsda { lsda_cie } else { 0 };
        data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
        data.extend_from_slice(&((start + 4 - cie_at) as u32).to_le_bytes()); // distance back to the CIE
        relocs.push((data.len() as u64, func_sec[k], func_off[k] as i64));
        data.extend_from_slice(&0u32.to_le_bytes()); // pc begin (relocated)
        data.extend_from_slice(&(cf.code.len() as u32).to_le_bytes()); // pc range
        if lsda {
            // Forge encodes call sites relative to their function. Equal tables
            // have no function-specific relocation and can share one section.
            let et = *tables.entry(cf.lsda.as_slice()).or_insert_with(|| {
                let mut name = b".gcc_except_table".to_vec();
                if unique_names {
                    name.push(b'.');
                    name.extend_from_slice(decls.func(*id).name.as_bytes());
                }
                let et = obj.add_section(Vec::new(), name, SectionKind::ReadOnlyData);
                obj.set_section_data(et, cf.lsda.as_slice(), crate::lsda_align(&cf.lsda));
                et
            });
            data.push(4); // augmentation data length
            relocs.push((data.len() as u64, et, 0));
            data.extend_from_slice(&0u32.to_le_bytes()); // LSDA (relocated)
        } else {
            data.push(0); // augmentation data length
        }
        data.extend_from_slice(&cfi);
        // FDEs use 4-byte `DW_EH_PE_pcrel | DW_EH_PE_sdata4` pointers and a
        // 4-byte length/CIE-pointer header, so 4-byte padding suffices for
        // every non-final FDE (matching LLVM `MCDwarf::EmitFDE`).
        pad_eh_frame(&mut data, 4);
        let len = (data.len() - start - 4) as u32;
        data[start..start + 4].copy_from_slice(&len.to_le_bytes());
        last_record = start;
    }
    // `.eh_frame` has `sh_addralign = 8`. Its total size must be a multiple of
    // 8 so concatenating input `.eh_frame` sections never inserts 4 zero bytes
    // of inter-section padding, which unwinders read as a 0-length terminator
    // CIE. Account for that trailing alignment inside the final record
    // (matching LLVM `MCDwarf`'s `LastInSection` padding).
    pad_eh_frame(&mut data, 8);
    let last_len = (data.len() - last_record - 4) as u32;
    data[last_record..last_record + 4].copy_from_slice(&last_len.to_le_bytes());
    // The x86-64 psABI types `.eh_frame` as `SHT_X86_64_UNWIND` (as LLVM and
    // `object`'s own `StandardSection::EhFrame` do); GNU as still uses
    // `SHT_PROGBITS`, and AArch64 has no such type, so it keeps that.
    let kind = if x86 { SectionKind::Elf(elf::SHT_X86_64_UNWIND) } else { SectionKind::ReadOnlyData };
    let sec = obj.add_section(Vec::new(), b".eh_frame".to_vec(), kind);
    obj.section_mut(sec).flags = object::SectionFlags::Elf { sh_flags: u64::from(elf::SHF_ALLOC) };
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
        all_syms.insert(personality);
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
        all_syms.insert(slot);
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
    for (at, target, addend) in relocs {
        let symbol = obj.section_symbol(target);
        all_syms.insert(symbol);
        obj.add_relocation(sec, Relocation { offset: at, symbol, addend, flags: prel32 })
            .map_err(|e| ObjectError(e.to_string()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{TempDir, arm_ret, cf, find_dwarfdump, find_sysroot_tool, leaf, reloc, sec_relocs, words, write_obj};
    use forge_codegen::{RelocKind as K, RelocTarget, UnwindInfo};
    use object::read::elf::{ElfFile64, SectionHeader as _};
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags as RF};

    const ARM64: &str = "aarch64-unknown-linux-gnu";
    const X86: &str = "x86_64-unknown-linux-gnu";

    const IR: &str = r#"
decl @ext(i64) -> i64 import
decl @unused(i64) -> i64 import
data @msg local rodata align 1 = "hi\00"
data @tl export tls align 8 = "\07\00\00\00\00\00\00\00"
data @tz hidden tls align 8 zero 16
data @tab hidden rodata align 8 zero 8 reloc 0 @g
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

    fn build_arm64() -> Vec<u8> {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let ext = RelocTarget::Func(func("ext"));
        let f = CompiledFunction {
            code: words(&[
                0x9400_0000, 0x9000_0000, 0x9100_0000, 0x9000_0000, 0xF940_0000, 0xB940_0001,
                0x3DC0_0000, 0x9000_0000, 0xF940_0001, 0x9100_0000, 0xD63F_0020, 0x1400_0000,
            ]),
            relocs: vec![
                reloc(0, K::Arm64Call26, ext, 0), reloc(4, K::Arm64Page21, data("msg"), 0),
                reloc(8, K::Arm64PageOff12, data("msg"), 0), reloc(12, K::Arm64GotPage21, data("imp"), 0),
                reloc(16, K::Arm64GotPageOff12, data("imp"), 0), reloc(20, K::Arm64PageOff12, data("msg"), 4),
                reloc(24, K::Arm64PageOff12, data("msg"), 0), reloc(28, K::Arm64TlsDescPage21, data("tl"), 0),
                reloc(32, K::Arm64TlsDescLd64Lo12, data("tl"), 0), reloc(36, K::Arm64TlsDescAddLo12, data("tl"), 0),
                reloc(40, K::Arm64TlsDescCall, data("tl"), 0), reloc(44, K::Arm64Call26, ext, 0),
            ],
            align: 4, unwind: UnwindInfo::CompactUnwind(0x0400_0101), ..Default::default()
        };
        let funcs = [
            (func("f"), f), (func("g"), leaf(UnwindInfo::CompactUnwind(0x0200_0000))),
            (func("w"), leaf(UnwindInfo::CompactUnwind(0x0400_0000))), (func("l"), leaf(UnwindInfo::None)),
        ];
        write_obj(ARM64, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap()
    }

    fn elf_relocs<'a>(obj: &'a ElfFile64<'a, Endianness>, sec: &str) -> Vec<(u64, u32, String, i64)> {
        sec_relocs(obj, &obj.section_by_name(sec).unwrap()).into_iter().map(|(o, fl, n, a)| {
            let RF::Elf { r_type } = fl else { panic!() };
            (o, r_type, n, a)
        }).collect()
    }

    fn decode_uleb_list(mut bytes: &[u8]) -> Vec<u64> {
        let mut out = Vec::new();
        while !bytes.is_empty() {
            let (mut val, mut shift) = (0u64, 0u32);
            loop {
                let b = bytes[0];
                bytes = &bytes[1..];
                val |= u64::from(b & 0x7f) << shift;
                if b & 0x80 == 0 { break; }
                shift += 7;
            }
            out.push(val);
        }
        out
    }

    #[test]
    fn identical_code_folding_and_folded_local_keeps_local_symbol() {
        let m = forge_ir::parse::parse_module(
            "data @__forge_alloc.0 local rodata align 1 = \"hi\\00\"\ndata @__forge_alloc.1 local rodata align 1 = \"hi\\00\"\ndata @named local rodata align 1 = \"hi\\00\"\n\
             func @a() local {\nblock0:\n return\n}\nfunc @b() local {\nblock0:\n return\n}\nfunc @c() hidden {\nblock0:\n return\n}\nfunc @d() export {\nblock0:\n return\n}\n"
        ).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let load = |a: &str| {
            let t = RelocTarget::Data(d.data_by_name(a).unwrap());
            vec![reloc(0, K::Arm64Page21, t, 0), reloc(4, K::Arm64PageOff12, t, 0)]
        };
        let call = |f: &str| vec![reloc(0, K::Arm64Call26, RelocTarget::Func(func(f)), 0)];
        let mk = |w: &[u32], relocs| CompiledFunction { code: words(w), relocs, align: 4, unwind: UnwindInfo::CompactUnwind(0x0200_0000), ..Default::default() };
        let funcs = [
            (func("a"), mk(&[0x9000_0000, 0x9100_0000, 0xD65F_03C0], load("__forge_alloc.0"))),
            (func("b"), mk(&[0x9000_0000, 0x9100_0000, 0xD65F_03C0], load("__forge_alloc.1"))),
            (func("c"), mk(&[0x1400_0000], call("a"))),
            (func("d"), mk(&[0x1400_0000], call("b"))),
        ];
        let bytes = write_obj(ARM64, d, &funcs, &ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
        for (sec, present) in [(".text.a", true), (".text.b", false), (".text.c", true), (".text.d", false), (".rodata.__forge_alloc.0", true), (".rodata.__forge_alloc.1", false), (".rodata.named", true)] {
            assert_eq!(obj.section_by_name(sec).is_some(), present, "{sec}");
        }
        assert!(obj.symbol_by_name("a").is_some() && obj.symbol_by_name("b").is_none() && obj.symbol_by_name("__forge_alloc.0").is_none());
        let (c, dd) = (obj.symbol_by_name("c").unwrap(), obj.symbol_by_name("d").unwrap());
        assert_eq!((c.section_index(), c.address(), c.size()), (dd.section_index(), dd.address(), dd.size()));
        assert_eq!(elf_relocs(&obj, ".text.a")[0].2, ".rodata.__forge_alloc.0");
        assert_eq!(obj.section_by_name(".eh_frame").unwrap().relocations().count(), 2);

        // Local folded into export keeps its own local symbol so calls don't become interposable.
        let m = forge_ir::parse::parse_module("func @exp() export {\nblock0:\n return\n}\nfunc @loc() local {\nblock0:\n return\n}\nfunc @caller() local {\nblock0:\n return\n}\n").unwrap();
        let f = |n: &str| m.decls.func_by_name(n).unwrap();
        let caller = CompiledFunction { code: words(&[0x9400_0000, 0xD65F_03C0]), relocs: vec![reloc(0, K::Arm64Call26, RelocTarget::Func(f("loc")), 0)], ..leaf(UnwindInfo::CompactUnwind(0x0200_0000)) };
        let bytes = write_obj(ARM64, &m.decls, &[(f("exp"), leaf(UnwindInfo::CompactUnwind(0x0200_0000))), (f("loc"), leaf(UnwindInfo::CompactUnwind(0x0200_0000))), (f("caller"), caller)], &ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
        assert_eq!(obj.symbol_by_name("loc").unwrap().scope(), SymbolScope::Compilation);
        assert_eq!(elf_relocs(&obj, ".text.caller")[0].2, "loc");
    }

    #[test]
    fn sections_symbols_relocations_and_eh_frame_arm64() {
        let bytes = build_arm64();
        let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
        for want in [".text.f", ".text.g", ".text.w", ".text.l", ".rodata.msg", ".tdata.tl", ".tbss.tz", ".data.rel.ro.tab", ".eh_frame", ".note.GNU-stack"] {
            assert!(obj.section_by_name(want).is_some(), "missing {want}");
        }
        assert!(obj.symbol_by_name("unused").is_none() && obj.symbol_by_name("unused_imp").is_none());
        assert!(obj.symbol_by_name("ext").unwrap().is_undefined() && obj.symbol_by_name("imp").unwrap().is_undefined());
        let info = |n| match obj.symbol_by_name(n).unwrap().flags() { SymbolFlags::Elf { st_info, st_other } => (st_info >> 4, st_info & 15, st_other), _ => panic!() };
        assert_eq!(info("f"), (elf::STB_GLOBAL, elf::STT_FUNC, elf::STV_DEFAULT));
        assert_eq!(info("g"), (elf::STB_GLOBAL, elf::STT_FUNC, elf::STV_HIDDEN));
        assert_eq!(info("w"), (elf::STB_WEAK, elf::STT_FUNC, elf::STV_DEFAULT));
        assert_eq!(info("l"), (elf::STB_LOCAL, elf::STT_FUNC, elf::STV_DEFAULT));
        assert_eq!(info("tl"), (elf::STB_GLOBAL, elf::STT_TLS, elf::STV_DEFAULT));
        assert_eq!(info("tz"), (elf::STB_GLOBAL, elf::STT_TLS, elf::STV_HIDDEN));
        assert_eq!(obj.symbol_by_name("f").unwrap().size(), 48);
        let have = elf_relocs(&obj, ".text.f");
        let want: Vec<(u64, u32, &str, i64)> = vec![
            (0, elf::R_AARCH64_CALL26, "ext", 0), (4, elf::R_AARCH64_ADR_PREL_PG_HI21, "msg", 0),
            (8, elf::R_AARCH64_ADD_ABS_LO12_NC, "msg", 0), (12, elf::R_AARCH64_ADR_GOT_PAGE, "imp", 0),
            (16, elf::R_AARCH64_LD64_GOT_LO12_NC, "imp", 0), (20, elf::R_AARCH64_LDST32_ABS_LO12_NC, "msg", 4),
            (24, elf::R_AARCH64_LDST128_ABS_LO12_NC, "msg", 0), (28, elf::R_AARCH64_TLSDESC_ADR_PAGE21, "tl", 0),
            (32, elf::R_AARCH64_TLSDESC_LD64_LO12, "tl", 0), (36, elf::R_AARCH64_TLSDESC_ADD_LO12, "tl", 0),
            (40, elf::R_AARCH64_TLSDESC_CALL, "tl", 0), (44, elf::R_AARCH64_JUMP26, "ext", 0),
        ];
        assert_eq!(have.iter().map(|(o, t, n, a)| (*o, *t, n.as_str(), *a)).collect::<Vec<_>>(), want);
        assert_eq!(elf_relocs(&obj, ".data.rel.ro.tab"), [(0, elf::R_AARCH64_ABS64, "g".into(), 0)]);

        // `.eh_frame`: 1 CIE + 3 FDEs (f, g, w; l has UnwindInfo::None).
        let eh = obj.section_by_name(".eh_frame").unwrap().data().unwrap();
        let (cies, fdes) = parse_and_verify_eh_frame(eh, false);
        assert_eq!((cies.len(), fdes.len()), (1, 3));
        assert_eq!(fdes.iter().map(|f| f.pc_range).collect::<Vec<_>>(), [48, 4, 4]);
        let eh_rels: Vec<_> = elf_relocs(&obj, ".eh_frame").into_iter().map(|(o, t, n, _)| (o, t, n)).collect();
        assert_eq!(eh_rels, [(fdes[0].offset as u64 + 8, elf::R_AARCH64_PREL32, ".text.f".into()), (fdes[1].offset as u64 + 8, elf::R_AARCH64_PREL32, ".text.g".into()), (fdes[2].offset as u64 + 8, elf::R_AARCH64_PREL32, ".text.w".into())]);
        assert_eq!(fdes[0].final_cfa, (29, 16));
        assert!(fdes[0].saved_regs.contains(&(72, -40)) && fdes[0].saved_regs.contains(&(19, -24)) && fdes[0].saved_regs.contains(&(30, -8)));
        assert!(fdes[1].saved_regs.is_empty());
        assert_eq!((fdes[2].final_cfa, fdes[2].saved_regs.as_slice()), ((29, 16), &[(29, -16), (30, -8)][..]));
    }

    #[test]
    fn section_layout_modes_and_jump_tables() {
        // 1. -Zno-unique-section-names keeps per-symbol sections with plain names.
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let table = [0xff, 0xff, 0x01, 0x04, 0, 4, 0, 0];
        let mk = |lsda: &[u8], cold| CompiledFunction { lsda: lsda.to_vec(), cold, ..leaf(UnwindInfo::CompactUnwind(0x0200_0000)) };
        let funcs = [(func("f"), mk(&[], false)), (func("g"), mk(&table, false)), (func("w"), mk(&[], false)), (func("l"), mk(&[], true))];
        let sec_of = |bytes: &[u8]| {
            let obj = ElfFile64::<Endianness>::parse(bytes).unwrap();
            let mut v: Vec<_> = ["f", "g", "w", "l", "msg", "tl", "tz", "tab"].iter().map(|n| (n.to_string(), obj.section_by_index(obj.symbol_by_name(n).unwrap().section_index().unwrap()).unwrap().name().unwrap().to_string())).collect();
            v.extend(obj.sections().filter_map(|s| s.name().ok().filter(|n| n.starts_with(".gcc_except_table")).map(|n| ("lsda".into(), n.into()))));
            v
        };
        let unique = write_obj(ARM64, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let plain = write_obj(ARM64, d, &funcs, &ObjectOptions { unwind_info: true, no_unique_section_names: true, ..Default::default() }).unwrap();
        assert_eq!(sec_of(&unique).iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>(), [("f", ".text.f"), ("g", ".text.g"), ("w", ".text.w"), ("l", ".text.unlikely.l"), ("msg", ".rodata.msg"), ("tl", ".tdata.tl"), ("tz", ".tbss.tz"), ("tab", ".data.rel.ro.tab"), ("lsda", ".gcc_except_table.g")]);
        assert_eq!(sec_of(&plain).iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>(), [("f", ".text"), ("g", ".text"), ("w", ".text"), ("l", ".text.unlikely."), ("msg", ".rodata"), ("tl", ".tdata"), ("tz", ".tbss"), ("tab", ".data.rel.ro"), ("lsda", ".gcc_except_table")]);
        assert_eq!(ElfFile64::<Endianness>::parse(&*plain).unwrap().sections().filter(|s| s.name() == Ok(".text")).count(), 3);

        // 2. -Zfunction-sections=no shares sections & shifts offsets/addends/FDEs.
        let m = forge_ir::parse::parse_module(
            "data @named local rodata align 8 = \"12345678\"\ndata @__forge_alloc.0 local rodata align 4 = \"abcd\"\n\
             data @ptr local rodata align 8 zero 8 reloc 0 @__forge_alloc.0\ndata @z0 local bss align 4 zero 4\ndata @z1 local bss align 8 zero 8\n\
             func @a() export {\nblock0:\n return\n}\nfunc @b() hidden {\nblock0:\n return\n}\nfunc @c() local {\nblock0:\n return\n}\nfunc @l() local {\nblock0:\n return\n}\n"
        ).unwrap();
        let d = &m.decls;
        let anon = RelocTarget::Data(d.data_by_name("__forge_alloc.0").unwrap());
        let funcs = [
            (d.func_by_name("a").unwrap(), CompiledFunction { code: words(&[0xD65F_03C0, 0xD503_201F]), ..leaf(UnwindInfo::CompactUnwind(0x0200_0000)) }),
            (d.func_by_name("b").unwrap(), leaf(UnwindInfo::CompactUnwind(0x0200_0000))),
            (d.func_by_name("c").unwrap(), CompiledFunction { code: words(&[0x9000_0000, 0xF940_0000]), relocs: vec![reloc(0, K::Arm64Page21, anon, 0), reloc(4, K::Arm64PageOff12, anon, 0)], ..leaf(UnwindInfo::CompactUnwind(0x0200_0000)) }),
            (d.func_by_name("l").unwrap(), CompiledFunction { cold: true, ..leaf(UnwindInfo::CompactUnwind(0x0200_0000)) }),
        ];
        let bytes = write_obj(ARM64, d, &funcs, &ObjectOptions { unwind_info: true, function_sections: false, ..Default::default() }).unwrap();
        let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
        for shared in [".text", ".text.unlikely.", ".rodata", ".data.rel.ro", ".bss"] {
            assert_eq!(obj.sections().filter(|s| s.name() == Ok(shared)).count(), 1, "{shared}");
        }
        let addr = |n| obj.symbol_by_name(n).unwrap().address();
        assert_eq!((addr("a"), addr("b"), addr("c"), addr("l"), addr("z0"), addr("z1")), (0, 8, 12, 0, 0, 8));
        assert_eq!(obj.section_by_name(".rodata").unwrap().data().unwrap(), b"12345678abcd");
        assert_eq!(obj.section_by_name(".text").unwrap().relocations().map(|(o, r)| (o, r.addend())).collect::<Vec<_>>(), [(12, 8), (16, 8)]);
        assert_eq!(obj.section_by_name(".data.rel.ro").unwrap().relocations().map(|(o, r)| (o, r.addend())).collect::<Vec<_>>(), [(0, 8)]);
        assert_eq!(obj.section_by_name(".eh_frame").unwrap().relocations().map(|(_, r)| r.addend()).collect::<Vec<_>>(), [0, 8, 12, 0]);

        // 3. Jump tables use section-relative PC32 relocations and participate in ICF.
        let m = forge_ir::parse::parse_module("func @f() export {\nblock0:\n return\n}\nfunc @g() export {\nblock0:\n return\n}\n").unwrap();
        let body = |last| CompiledFunction { code: vec![0; 16], jump_tables: vec![forge_codegen::JumpTable { lea: 0, targets: vec![8, 12] }, forge_codegen::JumpTable { lea: 4, targets: vec![12, last] }], ..Default::default() };
        let bytes = write_obj(X86, &m.decls, &[(m.decls.func_by_name("f").unwrap(), body(8)), (m.decls.func_by_name("g").unwrap(), body(10))], &ObjectOptions { function_sections: false, fold_identical: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
        assert_eq!((obj.section_by_name(".text").unwrap().size(), obj.section_by_name(".rodata").unwrap().size()), (32, 32));
        let leas: Vec<_> = elf_relocs(&obj, ".text").into_iter().map(|(o, t, n, a)| { assert_eq!((t, n.as_str()), (elf::R_X86_64_PC32, ".rodata")); (o, a + 4) }).collect();
        assert_eq!(leas, [(0, 0), (4, 8), (16, 16), (20, 24)]);
        let tgts: Vec<_> = elf_relocs(&obj, ".rodata").into_iter().map(|(o, t, n, a)| { assert_eq!((t, n.as_str()), (elf::R_X86_64_PC32, ".text")); a - (o % 8) as i64 }).collect();
        assert_eq!(tgts, [8, 12, 12, 8, 24, 28, 28, 26]);
    }

    #[test]
    fn link_sections_used_aliases_gnu_stack_bounds_and_weak_imports() {
        let e = Endianness::Little;
        let sectioned = |section: &str, kind: &str, relocs: bool| {
            let rel = if relocs { " reloc 0 @g" } else { "" };
            let src = format!("data @reg export {kind} align 8 zero 8{rel}\nfunc @g() export {{\nblock0:\n return\n}}\n");
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let id = m.decls.data_by_name("reg").unwrap();
            m.decls.datas[id.index()].section = Some(section.into());
            write_obj(ARM64, &m.decls, &[(m.decls.func_by_name("g").unwrap(), cf(arm_ret()))], &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap()
        };
        // Custom link_section flags + special section types (.init_array, .note, etc.).
        for (name, kind, rel, sh_type, sh_flags) in [
            ("my_registry", "rodata", true, elf::SHT_PROGBITS, elf::SHF_ALLOC | elf::SHF_WRITE),
            ("my_consts", "rodata", false, elf::SHT_PROGBITS, elf::SHF_ALLOC),
            (".init_array", "data", true, elf::SHT_INIT_ARRAY, elf::SHF_ALLOC | elf::SHF_WRITE),
            (".init_array.00099", "data", true, elf::SHT_INIT_ARRAY, elf::SHF_ALLOC | elf::SHF_WRITE),
            (".fini_array", "data", true, elf::SHT_FINI_ARRAY, elf::SHF_ALLOC | elf::SHF_WRITE),
            (".preinit_array", "data", true, elf::SHT_PREINIT_ARRAY, elf::SHF_ALLOC | elf::SHF_WRITE),
            (".init_arrayx", "data", true, elf::SHT_PROGBITS, elf::SHF_ALLOC | elf::SHF_WRITE),
            (".note.forge", "rodata", false, elf::SHT_NOTE, elf::SHF_ALLOC),
            (".note", "rodata", false, elf::SHT_NOTE, elf::SHF_ALLOC),
            (".nota", "rodata", false, elf::SHT_PROGBITS, elf::SHF_ALLOC),
        ] {
            let bytes = sectioned(name, kind, rel);
            let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
            let hdr = obj.section_by_name(name).unwrap().elf_section_header();
            assert_eq!((hdr.sh_type(e), hdr.sh_flags(e)), (sh_type, u64::from(sh_flags)), "{name}");
        }

        // #[used] sets SHF_GNU_RETAIN + ELFOSABI_GNU; compiler_used and plain do not.
        for (attr, sec_name, expect_osabi, expect_retain) in [
            (" used", ".rodata.reg", elf::ELFOSABI_GNU, u64::from(elf::SHF_GNU_RETAIN)),
            (" used section \"my_reg\"", "my_reg", elf::ELFOSABI_GNU, u64::from(elf::SHF_GNU_RETAIN)),
            (" compiler_used", ".rodata.reg", elf::ELFOSABI_NONE, 0),
            ("", ".rodata.reg", elf::ELFOSABI_NONE, 0),
        ] {
            let m = forge_ir::parse::parse_module(&format!("data @reg local rodata align 1 = \"x\"{attr}\n")).unwrap();
            let bytes = write_obj(X86, &m.decls, &[], &ObjectOptions::default()).unwrap();
            assert_eq!(bytes[7], expect_osabi, "{attr}");
            let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
            assert_eq!(obj.section_by_name(sec_name).unwrap().elf_section_header().sh_flags(e) & u64::from(elf::SHF_GNU_RETAIN), expect_retain, "{attr}");
            let note = obj.section_by_name(".note.GNU-stack").unwrap();
            assert_eq!((note.size(), note.elf_section_header().sh_flags(e)), (0, 0));
        }

        // Data aliases bind same-name imports.
        let m = forge_ir::parse::parse_module("data @impl_s local rodata align 8 zero 8\ndata @eii_s import rodata align 8 = \"\"\ndata @ptr export rodata align 8 zero 8 reloc 0 @eii_s\ndata_alias @eii_s weak @impl_s\n").unwrap();
        let bytes = write_obj(X86, &m.decls, &[], &ObjectOptions::default()).unwrap();
        let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
        let impl_s = obj.symbol_by_name("impl_s").unwrap();
        let eii: Vec<_> = obj.symbols().filter(|s| s.name() == Ok("eii_s")).collect();
        assert!(eii.len() == 1 && eii[0].is_definition() && eii[0].is_weak() && (eii[0].section_index(), eii[0].address(), eii[0].size()) == (impl_s.section_index(), impl_s.address(), 8));

        // Out-of-bounds relocations and undeclared IDs fail across all formats without panicking.
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let (f, ext) = (m.decls.func_by_name("f").unwrap(), RelocTarget::Func(m.decls.func_by_name("ext").unwrap()));
        let with = |off, kind, t| CompiledFunction { relocs: vec![reloc(off, kind, t, 0)], ..cf(arm_ret()) };
        let bad = [
            (f, with(4, K::Arm64Call26, ext)), (f, with(2, K::Arm64Call26, ext)),
            (f, with(u32::MAX, K::Arm64Call26, ext)), (f, with(0, K::Abs64, ext)),
            (f, with(0, K::Arm64Call26, RelocTarget::Func(FuncId::new(9999)))),
            (f, with(0, K::Arm64Page21, RelocTarget::Data(forge_ir::DataId::new(9999)))),
            (FuncId::new(9999), cf(arm_ret())),
        ];
        for target in [ARM64, "aarch64-apple-darwin", "aarch64-pc-windows-msvc", X86, "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
            for (id, c) in &bad {
                assert!(write_obj(target, &m.decls, &[(*id, c.clone())], &ObjectOptions::default()).is_err(), "{target}");
            }
            let mut bad_m = m.decls.clone();
            let tab = bad_m.data_by_name("tab").unwrap();
            bad_m.datas[tab.index()].relocs[0].offset = 4;
            assert!(write_obj(target, &bad_m, &[], &ObjectOptions::default()).unwrap_err().0.contains("outside the data"));
        }

        // Weak imports work on ELF and are rejected on Mach-O/COFF.
        let m = forge_ir::parse::parse_module("decl @opt_fn() weak_import\ndata @opt_d weak_import data align 1 = \"\"\ndata @unused weak_import data align 1 = \"\"\ndata @cells local data align 8 zero 16 reloc 0 @opt_fn reloc 8 @opt_d\n").unwrap();
        for (target, abs) in [("aarch64-linux-android", elf::R_AARCH64_ABS64), (X86, elf::R_X86_64_64)] {
            let bytes = write_obj(target, &m.decls, &[], &ObjectOptions::default()).unwrap();
            let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
            assert!(obj.symbol_by_name("unused").is_none());
            assert_eq!(elf_relocs(&obj, ".data.cells"), [(0, abs, "opt_fn".into(), 0), (8, abs, "opt_d".into(), 0)]);
            assert!(obj.symbol_by_name("opt_fn").unwrap().is_weak() && obj.symbol_by_name("opt_d").unwrap().is_weak());
        }
        for target in ["aarch64-apple-darwin", "aarch64-pc-windows-msvc"] {
            assert!(write_obj(target, &m.decls, &[], &ObjectOptions::default()).unwrap_err().0.contains("weak imports require ELF"));
        }

        // Verbatim \x01 symbols strip prefix; static_reloc places relocated rodata in .rodata.
        let mut m = forge_ir::Module::new();
        let imp = m.declare_func("\x01_ZN7SkPaint8setColorEj", Default::default(), Linkage::WeakImport);
        let exp = m.declare_func("\x01_ZN4Demo3runEv", Default::default(), Linkage::Export);
        let d_rel = m.declare_data("named_tab", Linkage::Export, DataKind::ReadOnly);
        m.decls.define_data(d_rel, 8, vec![0; 8], vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(exp), addend: 0 }]);
        let d_anon = m.declare_data("__forge_alloc.0", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(d_anon, 8, vec![0; 8], vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(exp), addend: 0 }]);
        for (target, kind, code) in [(X86, K::X86CallPc32, vec![0xE8, 0, 0, 0, 0, 0xC3]), (ARM64, K::Arm64Call26, words(&[0x9400_0000, 0xD65F_03C0]))] {
            let off = u32::from(target == X86);
            let f = CompiledFunction { code, relocs: vec![reloc(off, kind, RelocTarget::Func(imp), 0)], align: 4, ..Default::default() };
            let pic = write_obj(target, &m.decls, &[(exp, f.clone())], &ObjectOptions::default()).unwrap();
            let obj = ElfFile64::<Endianness>::parse(&*pic).unwrap();
            assert!(obj.section_by_name(".text._ZN4Demo3runEv").is_some() && obj.symbol_by_name("_ZN7SkPaint8setColorEj").unwrap().is_weak());
            assert!(!obj.symbols().any(|s| s.name().is_ok_and(|n| n.contains('\x01'))));
            assert!(obj.section_by_name(".data.rel.ro.named_tab").is_some() && obj.section_by_name(".data.rel.ro.__forge_alloc.0").is_some());

            let st = write_obj(target, &m.decls, &[(exp, f)], &ObjectOptions { static_reloc: true, ..Default::default() }).unwrap();
            let sobj = ElfFile64::<Endianness>::parse(&*st).unwrap();
            assert!(sobj.section_by_name(".rodata.named_tab").unwrap().elf_section_header().sh_flags(e) == u64::from(elf::SHF_ALLOC));
            assert!(!sobj.sections().any(|s| s.name().is_ok_and(|n| n.starts_with(".data.rel.ro"))));
        }
    }

    #[test]
    fn x86_64_relocs_lsda_dwarf_cfi_and_eh_frame_types() {
        let e = Endianness::Little;
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let f = CompiledFunction {
            code: vec![
                0xE8, 0, 0, 0, 0, 0x48, 0x8D, 0x05, 0, 0, 0, 0, 0x48, 0x8B, 0x05, 0, 0, 0, 0,
                0x66, 0x48, 0x8D, 0x3D, 0, 0, 0, 0, 0x66, 0x66, 0x48, 0xE8, 0, 0, 0, 0,
                0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, 0x48, 0x8D, 0x80, 0, 0, 0, 0,
                0x48, 0x03, 0x05, 0, 0, 0, 0, 0xFF, 0x15, 0, 0, 0, 0, 0xFF, 0x25, 0, 0, 0, 0, 0xC3,
            ],
            relocs: vec![
                reloc(1, K::X86CallPc32, RelocTarget::Func(func("ext")), 0), reloc(8, K::X86PcRel32, data("msg"), 2),
                reloc(15, K::X86GotPcRel32, data("imp"), 0), reloc(23, K::X86TlsGd, data("tl"), 0),
                reloc(31, K::X86CallPc32, RelocTarget::LibCall(forge_codegen::LibCall::TlsGetAddr), 0),
                reloc(47, K::X86TpOff32, data("tz"), 8), reloc(54, K::X86GotTpOff32, data("tl"), 0),
                reloc(60, K::X86GotPcRel32, RelocTarget::Func(func("ext")), 0), reloc(66, K::X86GotPcRel32, RelocTarget::Func(func("ext")), 0),
            ],
            align: 16, unwind: UnwindInfo::CompactUnwind(0x0102_000A), ..Default::default()
        };
        let bytes = write_obj(X86, d, &[(func("f"), f)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
        let want: Vec<(u64, u32, &str, i64)> = vec![
            (1, elf::R_X86_64_PLT32, "ext", -4), (8, elf::R_X86_64_PC32, "msg", -2), (15, elf::R_X86_64_REX_GOTPCRELX, "imp", -4),
            (23, elf::R_X86_64_TLSGD, "tl", -4), (31, elf::R_X86_64_PLT32, "__tls_get_addr", -4), (47, elf::R_X86_64_TPOFF32, "tz", 8),
            (54, elf::R_X86_64_GOTTPOFF, "tl", -4), (60, elf::R_X86_64_GOTPCRELX, "ext", -4), (66, elf::R_X86_64_GOTPCRELX, "ext", -4),
        ];
        assert_eq!(elf_relocs(&obj, ".text.f").iter().map(|(o, t, n, a)| (*o, *t, n.as_str(), *a)).collect::<Vec<_>>(), want);
        assert_eq!(elf_relocs(&obj, ".data.rel.ro.tab"), [(0, elf::R_X86_64_64, "g".into(), 0)]);
        assert_eq!(obj.section_by_name(".eh_frame").unwrap().elf_section_header().sh_type(e), elf::SHT_X86_64_UNWIND);
        assert_eq!(x86_64_cfi(0x0201_0000, 0), Some(vec![]));
        assert_eq!(x86_64_cfi(0x0102_000A, 6), Some(vec![0x46, 0x41, 0x0e, 16, 0x86, 2, 0x43, 0x0d, 6, 0x41, 0x83, 3, 0x42, 0x8c, 4]));
        assert_eq!(aarch64_cfi(0x0400_0001, 8).unwrap()[0], DW_CFA_ADVANCE_LOC | 2);
        assert!(x86_64_cfi(0x0301_0000, 0).is_none() && x86_64_cfi(0x0102_0067, 0).is_none() && x86_64_cfi(0x0106_0000, 0).is_none());

        // LSDA + zPLR personality slot + DwarfCfi on both AArch64 and x86-64.
        let table = [0xff, 0xff, 0x01, 0x04, 0, 1, 0, 0];
        let cfi = vec![0x41, 0x0e, 16, 0x86, 2, 0x43, 0x0d, 6];
        for (target, x86, prel, abs, eh_type) in [
            (ARM64, false, elf::R_AARCH64_PREL32, elf::R_AARCH64_ABS64, elf::SHT_PROGBITS),
            (X86, true, elf::R_X86_64_PC32, elf::R_X86_64_64, elf::SHT_X86_64_UNWIND),
        ] {
            let body = if x86 { vec![0xC3] } else { arm_ret() };
            let cu = UnwindInfo::CompactUnwind(if x86 { 0x0102_000A } else { 0x0200_0000 });
            let funcs = [
                (func("f"), CompiledFunction { code: body.clone(), align: 4, unwind: cu.clone(), ..Default::default() }),
                (func("g"), CompiledFunction { code: body.clone(), align: 4, unwind: cu, lsda: table.to_vec(), ..Default::default() }),
                (func("l"), CompiledFunction { code: body, align: 4, unwind: UnwindInfo::DwarfCfi(cfi.clone()), lsda: table.to_vec(), ..Default::default() }),
            ];
            let bytes = write_obj(target, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
            let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
            assert_eq!(obj.section_by_name(".gcc_except_table.g").unwrap().data().unwrap(), table);
            assert!(obj.section_by_name(".gcc_except_table.l").is_none() && obj.section_by_name(".gcc_except_table.f").is_none());
            assert_eq!(elf_relocs(&obj, ".data.DW.ref.rust_eh_personality"), [(0, abs, "rust_eh_personality".into(), 0)]);
            let eh_sec = obj.section_by_name(".eh_frame").unwrap();
            assert_eq!(eh_sec.elf_section_header().sh_type(e), eh_type);
            let (cies, fdes) = parse_and_verify_eh_frame(eh_sec.data().unwrap(), x86);
            assert_eq!((cies.len(), fdes.len()), (2, 3));
            assert!(eh_sec.data().unwrap().windows(cfi.len()).any(|w| w == cfi.as_slice()));
            let eh_rels = elf_relocs(&obj, ".eh_frame");
            assert!(eh_rels.windows(2).all(|w| w[0].0 < w[1].0) && eh_rels.iter().all(|r| r.1 == prel && r.3 == 0));
            assert_eq!(eh_rels.len(), 6);
        }
    }

    #[test]
    fn llvm_addrsig_soundness_got_calls_multibyte_and_lld_icf() {
        let e = Endianness::Little;
        let m = forge_ir::parse::parse_module(
            "decl @direct_imp() import\ndecl @addr_imp() import\ndecl @vtable_imp() import\ndecl @got_call() import\ndecl @got_tail() import\ndecl @got_push() import\n\
             data @named_static export rodata align 8 zero 8\ndata @static_from_anon export rodata align 8 zero 8\ndata @__forge_alloc.0 local rodata align 1 = \"hi\\00\"\n\
             data @__forge_alloc.1 local rodata align 8 zero 32 reloc 0 @vtable_fn reloc 8 @vtable_imp reloc 16 @static_from_anon reloc 24 @__forge_alloc.0\n\
             data @user_fn_table export rodata align 8 zero 8 reloc 0 @table_fn\n\
             func @caller() export {\nblock0:\n return\n}\nfunc @direct_local() local {\nblock0:\n return\n}\nfunc @addr_local() local {\nblock0:\n return\n}\nfunc @vtable_fn() export {\nblock0:\n return\n}\nfunc @table_fn() export {\nblock0:\n return\n}\n"
        ).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        for target in [X86, ARM64] {
            let x86 = target == X86;
            let caller = if x86 {
                CompiledFunction {
                    code: vec![
                        0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0x48, 0x8D, 0x05, 0, 0, 0, 0, 0x48, 0x8B, 0x05, 0, 0, 0, 0,
                        0x48, 0x8D, 0x05, 0, 0, 0, 0, 0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xFF, 0x15, 0, 0, 0, 0, 0xFF, 0x35, 0, 0, 0, 0, 0xFF, 0x25, 0, 0, 0, 0, 0xC3,
                    ],
                    relocs: vec![
                        reloc(1, K::X86CallPc32, RelocTarget::Func(func("direct_imp")), 0), reloc(6, K::X86CallPc32, RelocTarget::Func(func("direct_local")), 0),
                        reloc(13, K::X86PcRel32, RelocTarget::Func(func("addr_local")), 0), reloc(20, K::X86GotPcRel32, RelocTarget::Func(func("addr_imp")), 0),
                        reloc(27, K::X86PcRel32, data("named_static"), 0), reloc(34, K::X86PcRel32, data("__forge_alloc.1"), 0),
                        reloc(40, K::X86GotPcRel32, RelocTarget::Func(func("got_call")), 0), reloc(46, K::X86GotPcRel32, RelocTarget::Func(func("got_push")), 0),
                        reloc(52, K::X86GotPcRel32, RelocTarget::Func(func("got_tail")), 0),
                    ],
                    align: 16, ..Default::default()
                }
            } else {
                CompiledFunction {
                    code: words(&[0x9400_0000, 0x9400_0000, 0x9000_0000, 0x9000_0000, 0x9000_0000, 0x9000_0000, 0xD65F_03C0]),
                    relocs: vec![
                        reloc(0, K::Arm64Call26, RelocTarget::Func(func("direct_imp")), 0), reloc(4, K::Arm64Call26, RelocTarget::Func(func("direct_local")), 0),
                        reloc(8, K::Arm64Page21, RelocTarget::Func(func("addr_local")), 0), reloc(12, K::Arm64GotPage21, RelocTarget::Func(func("addr_imp")), 0),
                        reloc(16, K::Arm64Page21, data("named_static"), 0), reloc(20, K::Arm64Page21, data("__forge_alloc.1"), 0),
                    ],
                    align: 4, ..Default::default()
                }
            };
            let ret = || cf(if x86 { vec![0xC3] } else { arm_ret() });
            let funcs = [(func("caller"), caller), (func("direct_local"), ret()), (func("addr_local"), ret()), (func("vtable_fn"), ret()), (func("table_fn"), ret())];
            let bytes = write_obj(target, d, &funcs, &ObjectOptions::default()).unwrap();
            let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
            let addrsig = obj.section_by_name(".llvm_addrsig").unwrap();
            let hdr = addrsig.elf_section_header();
            assert_eq!((hdr.sh_type(e), hdr.sh_flags(e), hdr.sh_link(e) as usize), (SHT_LLVM_ADDRSIG, u64::from(elf::SHF_EXCLUDE), obj.section_by_name(".symtab").unwrap().index().0));
            let idxs = decode_uleb_list(addrsig.data().unwrap());
            assert!(idxs.windows(2).all(|w| w[0] < w[1]));
            let mut names: Vec<_> = idxs.iter().map(|&i| obj.symbol_by_index(object::SymbolIndex(i as usize)).unwrap().name().unwrap().to_string()).collect();
            names.sort();
            let mut expected = vec!["addr_imp", "addr_local", "named_static", "static_from_anon", "table_fn"];
            if x86 { expected.push("got_push"); expected.sort(); }
            assert_eq!(names, expected, "{target}");
        }

        // Empty object & multi-byte ULEB128 symbol index >= 128.
        let mut ir = (0..160).map(|i| format!("func @f{i}() export {{\nblock0:\n return\n}}\n")).collect::<String>();
        ir.push_str("data @ptr export rodata align 8 zero 8 reloc 0 @f159\n");
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let funcs: Vec<_> = (0..160).map(|i| (m.decls.func_by_name(&format!("f{i}")).unwrap(), cf(vec![0xC3]))).collect();
        let bytes = write_obj(X86, &m.decls, &funcs, &ObjectOptions::default()).unwrap();
        let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
        let raw = obj.section_by_name(".llvm_addrsig").unwrap().data().unwrap();
        let idxs = decode_uleb_list(raw);
        assert!(raw.len() >= 2 && idxs.len() == 1 && idxs[0] >= 128 && obj.symbol_by_index(object::SymbolIndex(idxs[0] as usize)).unwrap().name() == Ok("f159"));

        // End-to-end `ld.lld --icf=safe` + `neutralize_unlinked_addrsig` after `ld -r`.
        let Some(lld) = find_sysroot_tool("ld.lld", "gcc-ld") else { return };
        let make_obj = |ir: &str, start_rels: &[(&str, K)], extra: &[&str]| {
            let m = forge_ir::parse::parse_module(ir).unwrap();
            let f = |n: &str| m.decls.func_by_name(n).unwrap();
            let mut funcs = Vec::new();
            if !start_rels.is_empty() {
                let (mut code, mut rs) = (Vec::new(), Vec::new());
                for &(name, kind) in start_rels {
                    code.extend_from_slice(if kind == K::X86CallPc32 { &[0xE8][..] } else { &[0x48, 0x8D, 0x05] });
                    rs.push(reloc(code.len() as u32, kind, RelocTarget::Func(f(name)), 0));
                    code.extend_from_slice(&[0; 4]);
                }
                code.push(0xC3);
                funcs.push((f("_start"), CompiledFunction { code, relocs: rs, align: 16, ..Default::default() }));
            }
            for &name in extra {
                let imm: u32 = if name.starts_with("fold_") { 1 } else if name.starts_with("vt_") { 2 } else { 3 };
                let mut code = vec![0xB8]; code.extend_from_slice(&imm.to_le_bytes()); code.push(0xC3);
                funcs.push((f(name), CompiledFunction { code, align: 16, ..Default::default() }));
            }
            write_obj(X86, &m.decls, &funcs, &ObjectOptions { static_reloc: true, ..Default::default() }).unwrap()
        };
        let obj_a = make_obj(
            "decl @fold_b() import\ndecl @uniq_b() import\ndata @__forge_alloc.0 local rodata align 8 zero 8 reloc 0 @vt_a\ndata @ut_a export rodata align 8 zero 8 reloc 0 @uniq_a\n\
             func @_start() export {\nblock0:\n return\n}\nfunc @fold_a() export {\nblock0:\n return\n}\nfunc @vt_a() export {\nblock0:\n return\n}\nfunc @uniq_a() export {\nblock0:\n return\n}\n",
            &[("fold_a", K::X86CallPc32), ("fold_b", K::X86CallPc32), ("uniq_a", K::X86PcRel32), ("uniq_b", K::X86PcRel32)],
            &["fold_a", "vt_a", "uniq_a"],
        );
        let obj_b = make_obj(
            "data @__forge_alloc.0 local rodata align 8 zero 8 reloc 0 @vt_b\ndata @ut_b export rodata align 8 zero 8 reloc 0 @uniq_b\n\
             func @fold_b() export {\nblock0:\n return\n}\nfunc @vt_b() export {\nblock0:\n return\n}\nfunc @uniq_b() export {\nblock0:\n return\n}\n",
            &[], &["fold_b", "vt_b", "uniq_b"],
        );
        let dir = TempDir::new("lld-icf");
        let (a_p, b_p, out_p, r_p) = (dir.0.join("a.o"), dir.0.join("b.o"), dir.0.join("out.elf"), dir.0.join("joined.o"));
        std::fs::write(&a_p, &obj_a).unwrap();
        std::fs::write(&b_p, &obj_b).unwrap();
        let link = std::process::Command::new(&lld).args(["--icf=safe", "-e", "_start", "-o"]).arg(&out_p).arg(&a_p).arg(&b_p).output().unwrap();
        assert!(link.status.success(), "{}", String::from_utf8_lossy(&link.stderr));
        let linked = std::fs::read(&out_p).unwrap();
        let elf = ElfFile64::<Endianness>::parse(&*linked).unwrap();
        let addr = |n| elf.symbol_by_name(n).unwrap().address();
        assert!(addr("fold_a") == addr("fold_b") && addr("vt_a") == addr("vt_b") && addr("uniq_a") != addr("uniq_b"));

        let mut valid_copy = obj_a.clone();
        neutralize_unlinked_addrsig(&mut valid_copy);
        assert_eq!(valid_copy, obj_a);
        assert!(std::process::Command::new(&lld).args(["-r", "-o"]).arg(&r_p).arg(&a_p).arg(&b_p).output().unwrap().status.success());
        let mut joined = std::fs::read(&r_p).unwrap();
        neutralize_unlinked_addrsig(&mut joined);
        assert!(!ElfFile64::<Endianness>::parse(&*joined).unwrap().elf_section_table().iter().any(|h| h.sh_type(e) == SHT_LLVM_ADDRSIG));
    }

    #[test]
    fn cold_text_unlikely_and_align_floor_and_int3_padding() {
        let mut m = forge_ir::Module::new();
        let (hot, c1, c2, cw) = (m.declare_func("hot", Default::default(), Linkage::Export), m.declare_func("c1", Default::default(), Linkage::Export), m.declare_func("c2", Default::default(), Linkage::Export), m.declare_func("cw", Default::default(), Linkage::Weak));
        let mk = |w: &[u32], off, tgt, cold| CompiledFunction { code: words(w), relocs: vec![reloc(off, K::Arm64Call26, RelocTarget::Func(tgt), 0)], align: 4, unwind: UnwindInfo::CompactUnwind(0x0200_0000), cold, ..Default::default() };
        let funcs = [(hot, mk(&[0x9400_0000, 0xD65F_03C0], 0, c1, false)), (c1, mk(&[0x9400_0000, 0xD65F_03C0], 0, hot, true)), (c2, mk(&[0xD503_201F, 0x9400_0000, 0xD65F_03C0], 4, hot, true)), (cw, mk(&[0xD503_201F, 0xD503_201F, 0x9400_0000, 0xD65F_03C0], 8, hot, true))];
        let opts = ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() };
        assert!(!ElfFile64::<Endianness>::parse(&*write_obj(ARM64, &m.decls, &[funcs[0].clone()], &opts).unwrap()).unwrap().sections().any(|s| s.name().is_ok_and(|n| n.starts_with(".text.unlikely"))));
        let bytes = write_obj(ARM64, &m.decls, &funcs, &opts).unwrap();
        let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
        for (sec_n, len, off) in [(".text.unlikely.c1", 8, 0u64), (".text.unlikely.c2", 12, 4), (".text.unlikely.cw", 16, 8)] {
            assert_eq!(obj.section_by_name(sec_n).unwrap().size(), len);
            assert_eq!(elf_relocs(&obj, sec_n).iter().map(|r| (r.0, r.2.as_str())).collect::<Vec<_>>(), [(off, "hot")]);
        }
        assert_eq!(elf_relocs(&obj, ".eh_frame").iter().map(|r| (r.2.as_str(), r.3)).collect::<Vec<_>>(), [(".text.hot", 0), (".text.unlikely.c1", 0), (".text.unlikely.c2", 0), (".text.unlikely.cw", 0)]);

        // x86_64 align floor=1 (and ICF respects align), shared .text/.text.unlikely. int3 padding, arm64 clamps to 4.
        let mut m = forge_ir::Module::default();
        let (f1, f1d, fc1, f16) = (m.declare_func("f1", Default::default(), Linkage::Export), m.declare_func("f1d", Default::default(), Linkage::Export), m.declare_func("fc1", Default::default(), Linkage::Export), m.declare_func("f16", Default::default(), Linkage::Export));
        let funcs = [
            (f1, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 1, ..Default::default() }),
            (f1d, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 1, ..Default::default() }),
            (fc1, CompiledFunction { code: vec![0xC3], align: 1, cold: true, ..Default::default() }),
            (f16, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 16, ..Default::default() }),
        ];
        let bytes = write_obj(X86, &m.decls, &funcs, &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!((obj.section_by_name(".text.f1").unwrap().align(), obj.section_by_name(".text.unlikely.fc1").unwrap().align(), obj.section_by_name(".text.f16").unwrap().align()), (1, 1, 16));
        assert!(obj.section_by_name(".text.f1d").is_none() && obj.symbol_by_name("f1").unwrap().section_index() != obj.symbol_by_name("f16").unwrap().section_index());

        let mut ms = forge_ir::Module::default();
        let (sa, sb, sc, ca, cb) = (ms.declare_func("sa", Default::default(), Linkage::Export), ms.declare_func("sb", Default::default(), Linkage::Export), ms.declare_func("sc", Default::default(), Linkage::Export), ms.declare_func("ca", Default::default(), Linkage::Local), ms.declare_func("cb", Default::default(), Linkage::Local));
        let bytes = write_obj(X86, &ms.decls, &[
            (sa, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 1, ..Default::default() }),
            (sb, CompiledFunction { code: vec![0x50, 0x58, 0x90, 0x90, 0xC3], align: 1, ..Default::default() }),
            (sc, CompiledFunction { code: vec![0xC3], align: 16, ..Default::default() }),
            (ca, CompiledFunction { code: vec![0x90, 0xC3], align: 16, cold: true, ..Default::default() }),
            (cb, CompiledFunction { code: vec![0xC3], align: 16, cold: true, ..Default::default() }),
        ], &ObjectOptions { function_sections: false, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let text = obj.section_by_name(".text").unwrap();
        assert_eq!((text.align(), obj.symbol_by_name("sb").unwrap().address(), obj.symbol_by_name("sc").unwrap().address()), (16, 3, 16));
        assert!(text.data().unwrap()[8..16].iter().all(|&b| b == 0xCC));
        assert!(obj.section_by_name(".text.unlikely.").unwrap().data().unwrap()[2..16].iter().all(|&b| b == 0xCC));

        let mut ma = forge_ir::Module::default();
        let (a0, a1) = (ma.declare_func("a0", Default::default(), Linkage::Export), ma.declare_func("a1", Default::default(), Linkage::Export));
        let bytes = write_obj(ARM64, &ma.decls, &[(a0, CompiledFunction { code: arm_ret(), align: 0, ..Default::default() }), (a1, CompiledFunction { code: arm_ret(), align: 1, cold: true, ..Default::default() })], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!((obj.section_by_name(".text.a0").unwrap().align(), obj.section_by_name(".text.unlikely.a1").unwrap().align()), (4, 4));
    }

    struct ParsedCie { offset: usize, has_lsda: bool, code_align: u64, data_align: i64, init_cfa: (u64, u64), init_saved: Vec<(u64, i64)> }
    struct ParsedFde { offset: usize, total_len: usize, pc_range: u32, final_cfa: (u64, u64), saved_regs: Vec<(u64, i64)> }

    fn read_leb(data: &[u8], pos: &mut usize, signed: bool) -> i64 {
        let (mut out, mut shift) = (0i64, 0u32);
        let b = loop {
            let b = data[*pos];
            *pos += 1;
            out |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 { break b; }
        };
        if signed && shift < 64 && (b & 0x40) != 0 { out |= !0i64 << shift; }
        out
    }

    fn verify_cfi_insns(insns: &[u8], data_align: i64, mut cfa: (u64, u64), mut saved: Vec<(u64, i64)>) -> ((u64, u64), Vec<(u64, i64)>) {
        let mut pos = 0;
        while pos < insns.len() {
            let op = insns[pos];
            pos += 1;
            match op & 0xc0 {
                0x40 => {}
                0x80 => saved.push((u64::from(op & 0x3f), read_leb(insns, &mut pos, false) * data_align)),
                0x00 => match op {
                    DW_CFA_NOP => {}
                    DW_CFA_ADVANCE_LOC1 => pos += 1,
                    DW_CFA_ADVANCE_LOC2 => pos += 2,
                    DW_CFA_ADVANCE_LOC4 => pos += 4,
                    DW_CFA_OFFSET_EXTENDED => {
                        let reg = read_leb(insns, &mut pos, false) as u64;
                        saved.push((reg, read_leb(insns, &mut pos, false) * data_align));
                    }
                    DW_CFA_DEF_CFA => cfa = (read_leb(insns, &mut pos, false) as u64, read_leb(insns, &mut pos, false) as u64),
                    DW_CFA_DEF_CFA_REGISTER => cfa.0 = read_leb(insns, &mut pos, false) as u64,
                    DW_CFA_DEF_CFA_OFFSET => cfa.1 = read_leb(insns, &mut pos, false) as u64,
                    other => panic!("unexpected CFI opcode {other:#x}"),
                },
                other => panic!("unexpected high CFI opcode {other:#x}"),
            }
        }
        (cfa, saved)
    }

    fn parse_and_verify_eh_frame(data: &[u8], x86: bool) -> (Vec<ParsedCie>, Vec<ParsedFde>) {
        assert!(!data.is_empty() && data.len().is_multiple_of(8));
        let (mut cies, mut fdes, mut at) = (Vec::new(), Vec::new(), 0);
        while at < data.len() {
            let len = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
            let total_len = 4 + len;
            assert!(len > 0 && total_len.is_multiple_of(4) && at + total_len <= data.len());
            let end = at + total_len;
            let id = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap());
            let mut pos = at + 8;
            if id == 0 {
                assert_eq!(data[pos], 1);
                pos += 1;
                let nul = data[pos..end].iter().position(|&b| b == 0).unwrap();
                let aug = &data[pos..pos + nul];
                pos += nul + 1;
                let (code_align, data_align, ret_reg) = (read_leb(data, &mut pos, false) as u64, read_leb(data, &mut pos, true), read_leb(data, &mut pos, false) as u64);
                assert_eq!((code_align, data_align, ret_reg), (if x86 { 1 } else { 4 }, -8, if x86 { 16 } else { 30 }));
                let _aug_len = read_leb(data, &mut pos, false) as usize;
                let mut has_lsda = false;
                for &ch in &aug[1..] {
                    match ch {
                        b'P' => { assert_eq!(data[pos], PERSONALITY_ENC); pos += 5; }
                        b'L' => { assert_eq!(data[pos], PTR_ENC); pos += 1; has_lsda = true; }
                        b'R' => { assert_eq!(data[pos], PTR_ENC); pos += 1; }
                        other => panic!("unexpected aug {other:#x}"),
                    }
                }
                let (init_cfa, init_saved) = verify_cfi_insns(&data[pos..end], data_align, (0, 0), Vec::new());
                assert_eq!(init_cfa, if x86 { (7, 8) } else { (31, 0) });
                cies.push(ParsedCie { offset: at, has_lsda, code_align, data_align, init_cfa, init_saved });
            } else {
                let cie_off = (at + 4).checked_sub(id as usize).unwrap();
                let cie = cies.iter().find(|c| c.offset == cie_off).unwrap();
                let _ = cie.code_align;
                let pc_range = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap());
                pos += 8;
                let aug_len = read_leb(data, &mut pos, false);
                assert_eq!(aug_len, if cie.has_lsda { 4 } else { 0 });
                pos += aug_len as usize;
                let (final_cfa, saved_regs) = verify_cfi_insns(&data[pos..end], cie.data_align, cie.init_cfa, cie.init_saved.clone());
                fdes.push(ParsedFde { offset: at, total_len, pc_range, final_cfa, saved_regs });
            }
            at = end;
        }
        (cies, fdes)
    }

    #[test]
    fn eh_frame_pad4_align8_and_lld_dwarfdump_validation() {
        let e = Endianness::Little;
        let lld = find_sysroot_tool("ld.lld", "gcc-ld");
        let dwarfdump = find_dwarfdump();
        let dir = TempDir::new("eh-pad4");
        let lsda = vec![0xff, 0xff, 0x01, 0x04, 0, 1, 0, 0];

        for (target, x86, emul) in [(X86, true, "elf_x86_64"), (ARM64, false, "aarch64linux")] {
            let body = if x86 { vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3] } else { words(&[0xD65F_03C0, 0xD65F_03C0]) };
            let frameless = UnwindInfo::CompactUnwind(if x86 { 0x0201_0000 } else { 0x0200_0000 });
            let framed = UnwindInfo::CompactUnwind(if x86 { 0x0102_000A } else { 0x0400_0101 });

            for count in 0..=3usize {
                let mut m = forge_ir::Module::default();
                let funcs: Vec<_> = if count == 0 {
                    vec![(m.declare_func("n", Default::default(), Linkage::Export), cf(body.clone()))]
                } else {
                    (0..count).map(|i| (m.declare_func(&format!("l{i}"), Default::default(), Linkage::Export), CompiledFunction { code: body.clone(), align: 4, unwind: frameless.clone(), ..Default::default() })).collect()
                };
                let bytes = write_obj(target, &m.decls, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
                let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
                let sec = obj.section_by_name(".eh_frame").unwrap();
                assert_eq!(sec.elf_section_header().sh_addralign(e), 8);
                let (cies, fdes) = parse_and_verify_eh_frame(sec.data().unwrap(), x86);
                assert_eq!((cies.len(), fdes.len()), (1, count));
                assert!(fdes.iter().take(count.saturating_sub(1)).all(|f| f.total_len == 20));
            }

            let mut m = forge_ir::Module::default();
            let (mut funcs, mut unpadded) = (Vec::new(), Vec::new());
            for extra in 0..8usize {
                let mut cfi = vec![DW_CFA_ADVANCE_LOC | 1, DW_CFA_DEF_CFA_OFFSET, 16];
                cfi.resize(3 + extra, DW_CFA_NOP);
                funcs.push((m.declare_func(&format!("p{extra}"), Default::default(), Linkage::Export), CompiledFunction { code: body.clone(), align: 4, unwind: UnwindInfo::DwarfCfi(cfi.clone()), ..Default::default() }));
                unpadded.push(17 + cfi.len());
                funcs.push((m.declare_func(&format!("l{extra}"), Default::default(), Linkage::Export), CompiledFunction { code: body.clone(), align: 4, unwind: UnwindInfo::DwarfCfi(cfi.clone()), lsda: lsda.clone(), ..Default::default() }));
                unpadded.push(21 + cfi.len());
            }
            funcs.push((m.declare_func("last", Default::default(), Linkage::Export), CompiledFunction { code: body.clone(), align: 4, unwind: framed.clone(), ..Default::default() }));
            let bytes = write_obj(target, &m.decls, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
            let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
            let sec = obj.section_by_name(".eh_frame").unwrap();
            let (cies, fdes) = parse_and_verify_eh_frame(sec.data().unwrap(), x86);
            assert_eq!((cies.len(), fdes.len()), (2, unpadded.len() + 1));
            for (fde, &u) in fdes.iter().zip(&unpadded) {
                assert_eq!((fde.total_len, fde.final_cfa.1), (u.next_multiple_of(4), 16));
            }
            assert!(sec.relocations().map(|(o, _)| o).collect::<Vec<_>>().windows(2).all(|w| w[0] < w[1]));

            let mut ma = forge_ir::Module::default();
            let (fs, fp, fa1, fa2, cb) = (ma.declare_func("_start", Default::default(), Linkage::Export), ma.declare_func("rust_eh_personality", Default::default(), Linkage::Export), ma.declare_func("a1", Default::default(), Linkage::Export), ma.declare_func("a2", Default::default(), Linkage::Export), ma.declare_func("b1", Default::default(), Linkage::Import));
            let s_code = if x86 { vec![0xE8, 0, 0, 0, 0, 0xC3, 0x90] } else { words(&[0x9400_0000, 0xD65F_03C0]) };
            let s_rel = reloc(u32::from(x86), if x86 { K::X86CallPc32 } else { K::Arm64Call26 }, RelocTarget::Func(cb), if x86 { -4 } else { 0 });
            let obj_a = write_obj(target, &ma.decls, &[
                (fs, CompiledFunction { code: s_code, relocs: vec![s_rel], align: 4, unwind: framed.clone(), ..Default::default() }),
                (fp, CompiledFunction { code: body.clone(), align: 4, unwind: frameless.clone(), ..Default::default() }),
                (fa1, CompiledFunction { code: body.clone(), align: 4, unwind: frameless.clone(), ..Default::default() }),
                (fa2, CompiledFunction { code: body.clone(), align: 4, unwind: framed.clone(), lsda: lsda.clone(), ..Default::default() }),
            ], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();

            let mut mb = forge_ir::Module::default();
            let (fb1, fb2, fb3) = (mb.declare_func("b1", Default::default(), Linkage::Export), mb.declare_func("b2", Default::default(), Linkage::Export), mb.declare_func("b3", Default::default(), Linkage::Export));
            let obj_b = write_obj(target, &mb.decls, &[
                (fb1, CompiledFunction { code: body.clone(), align: 4, unwind: framed, lsda: lsda.clone(), ..Default::default() }),
                (fb2, CompiledFunction { code: body.clone(), align: 4, unwind: frameless.clone(), ..Default::default() }),
                (fb3, CompiledFunction { code: body, align: 4, unwind: frameless, ..Default::default() }),
            ], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();

            let (pa, pb, prel, pout) = (dir.0.join(format!("a-{emul}.o")), dir.0.join(format!("b-{emul}.o")), dir.0.join(format!("r-{emul}.o")), dir.0.join(format!("o-{emul}")));
            std::fs::write(&pa, &obj_a).unwrap();
            std::fs::write(&pb, &obj_b).unwrap();
            if let Some(ref dd) = dwarfdump {
                for (p, want) in [(&pa, 4), (&pb, 3)] {
                    let out = std::process::Command::new(dd).arg("--eh-frame").arg(p).output().unwrap();
                    assert!(out.status.success() && out.stderr.is_empty() && String::from_utf8_lossy(&out.stdout).matches(" FDE ").count() == want);
                }
            }
            if let Some(ref lld_path) = lld {
                assert!(std::process::Command::new(lld_path).args(["-m", emul, "-r", "-o"]).arg(&prel).arg(&pa).arg(&pb).output().unwrap().status.success());
                let rel_bytes = std::fs::read(&prel).unwrap();
                let rel_obj = ElfFile64::<Endianness>::parse(&*rel_bytes).unwrap();
                let (rc, rf) = parse_and_verify_eh_frame(rel_obj.section_by_name(".eh_frame").unwrap().data().unwrap(), x86);
                assert_eq!((rc.len(), rf.len()), (4, 7));

                assert!(std::process::Command::new(lld_path).args(["-m", emul, "--eh-frame-hdr", "--gc-sections", "-e", "_start", "-o"]).arg(&pout).arg(&pa).arg(&pb).output().unwrap().status.success());
                let linked = std::fs::read(&pout).unwrap();
                let lobj = ElfFile64::<Endianness>::parse(&*linked).unwrap();
                assert!(lobj.section_by_name(".eh_frame").is_some() && lobj.section_by_name(".eh_frame_hdr").is_some());
            }
        }
    }
}
