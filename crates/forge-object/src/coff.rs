//! COFF objects for Windows ARM64 MSVC and x86-64 GNU/MSVC on top of
//! the `object` crate.
//!
//! * Functions and data normally get separate COMDAT sections for linker GC.
//!   Weak definitions use ANY selection, strong definitions NODUPLICATES.
//!   On AMD64 the COMDAT key already names the function, so strong text
//!   sections only need the name `.text`. Anonymous data uses short local
//!   keys. Read-only constants with identical referrers may share a COMDAT.
//!   Near the 16-bit COFF section limit only weak
//!   definitions have their own sections.
//! * On MSVC a weak definition is a weak external so that a strong definition
//!   elsewhere overrides it. Its default `.weak.<name>.default` keys the
//!   ANY COMDAT, so every object names the same default and the linker keeps
//!   one copy. A weak function's unwind, EH and debug records name the body
//!   section because the weak external may bind to the overriding function.
//!   MinGW keeps a strong function symbol in the COMDAT (GNU ld does not
//!   resolve a strong reference against a weak external definition).
//! * COFF relocations have no addend field: the addend of an `adrp` / `add`
//!   pair is written into the instructions (byte offset, 21 bits).
//! * Thread-local variables live in `.tls$`; code reaches them through
//!   section-relative relocations (see the backend's TLS sequence).
//! * Unwind information is `.pdata` / `.xdata` (see [`xdata`]), associated
//!   with the function's COMDAT section. Functions sharing a code section
//!   (`.text`, `.text$z`) share a `.pdata` for it, sorted by address as
//!   link.exe requires. An x64 function can have further ranges with
//!   records of their own (MSVC EH funclets): one `.pdata` entry each.
//!   MSVC C++ EH tables (`FuncInfo`, see [`cxx_tables`]) follow the
//!   records in the function's `.xdata`; the function and its catch funclets
//!   name `__CxxFrameHandler3` and the table as their handler.

use std::borrow::Cow;

use forge_codegen::{Arch, CompiledFunction, CxxFuncInfo, RelocKind, RelocTarget, Triple, UnwindInfo, Win64Range};
use forge_ir::{DataId, DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use object::pe;
use object::write::{Comdat, Object, Relocation, SectionId, StandardSection, StreamingBuffer, Symbol, SymbolId, SymbolSection, WritableBuffer};
use object::{Architecture, BinaryFormat, ComdatKind, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind, SymbolScope};

use crate::fold::{ANON_DATA_PREFIX, fold_identical_tagged};
use crate::symbols::Symbols;
use crate::{ObjectError, ObjectOptions};

/// Section numbers are 16 bits; stay well below the reserved range.
const MAX_SECTIONS: usize = 60_000;

fn scope_of(l: Linkage) -> SymbolScope {
    match l {
        Linkage::Local => SymbolScope::Compilation,
        // COFF has no symbol visibility: what a DLL exports is decided at
        // link time (rustc passes a .def file).
        _ => SymbolScope::Linkage,
    }
}

fn err<T>(m: impl Into<String>) -> Result<T, ObjectError> {
    Err(ObjectError(m.into()))
}

/// The prefix of the COMDAT name MSVC and LLVM give a literal of `size`
/// bytes; its value in hexadecimal follows.
fn literal_name_prefix(size: u64) -> Option<&'static str> {
    Some(match size {
        4 | 8 => "__real",
        16 => "__xmm",
        32 => "__ymm",
        64 => "__zmm",
        _ => return None,
    })
}

/// Compute sets of atoms that the linker must retain or discard together.
/// A private atom with just one referring atom lives exactly as long as
/// that referrer. Collapsing these pairs exposes more pairs further down
/// a chain. Equal sets of several referrers imply the same liveness too.
fn retention_groups(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    fcanon: &[u32],
    dcanon: &[u32],
) -> Vec<usize> {
    let nf = funcs.len();
    let n = nf + dcanon.len();
    let mut function = vec![None; decls.funcs.len()];
    let mut independent = vec![false; n];
    for (k, (id, _)) in funcs.iter().enumerate() {
        let rep = fcanon[k] as usize;
        function[id.index()] = Some(rep);
        independent[rep] |= decls.func(*id).linkage != Linkage::Local;
    }
    // Unwind tables and libcalls can name definitions implicitly.
    if let Some(id) = decls.personality.or_else(|| decls.func_by_name("rust_eh_personality"))
        && let Some(k) = function[id.index()]
    {
        independent[k] = true;
    }
    let mut refs = vec![Vec::new(); n];
    let mut record = |source, target: Option<usize>| {
        if let Some(target) = target && source != target && refs[target].last() != Some(&source) {
            refs[target].push(source);
        }
    };
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] as usize != k { continue; }
        if let UnwindInfo::WindowsX64 { cxx: Some(info), .. } = &cf.unwind {
            for d in info.try_blocks.iter().flat_map(|t| &t.handlers).filter_map(|h| h.type_descriptor) {
                record(k, Some(nf + dcanon[d.index()] as usize));
            }
        }
        for r in &cf.relocs {
            match r.target {
                RelocTarget::Func(f) => record(k, function[f.index()]),
                RelocTarget::Data(d) => record(k, Some(nf + dcanon[d.index()] as usize)),
                RelocTarget::LibCall(call) => {
                    if let Some(i) = decls.func_by_name(call.symbol_name()).and_then(|f| function[f.index()]) {
                        independent[i] = true;
                    }
                    if let Some(d) = decls.data_by_name(call.symbol_name()) {
                        independent[nf + dcanon[d.index()] as usize] = true;
                    }
                }
                RelocTarget::WasmStackPointer | RelocTarget::WasmIndirectTable | RelocTarget::WasmType(_) | RelocTarget::WasmUmulhi64 | RelocTarget::WasmTlsBase | RelocTarget::WasmCppException => {}
            }
        }
    }
    for (i, d) in decls.datas.iter().enumerate() {
        if dcanon[i] as usize != i { continue; }
        independent[nf + i] |= d.linkage != Linkage::Local || !d.name.starts_with(ANON_DATA_PREFIX)
            || !matches!(d.kind, DataKind::ReadOnly | DataKind::Writable);
        for r in &d.relocs {
            let target = match r.target {
                IrSymbol::Func(f) => function[f.index()],
                IrSymbol::Data(d) => Some(nf + dcanon[d.index()] as usize),
            };
            record(nf + i, target);
        }
    }
    fn root(group: &mut [usize], mut i: usize) -> usize {
        while group[i] != i {
            group[i] = group[group[i]];
            i = group[i];
        }
        i
    }
    let mut group: Vec<_> = (0..n).collect();
    // Bound work on adversarial graphs. Every completed union is valid,
    // so early termination just leaves more sections for the linker.
    for _ in 0..8 {
        let mut changed = false;
        for (i, sources) in refs.iter().enumerate() {
            if independent[i] || group[i] != i { continue; }
            let mut incoming = sources.iter().map(|&s| root(&mut group, s)).filter(|&s| s != i);
            if let Some(first) = incoming.next() && incoming.all(|s| s == first) {
                group[i] = first;
                changed = true;
            }
        }
        if !changed { break; }
    }
    // Distinct roots can also have the very same incoming sections.
    let mut sets = rustc_hash::FxHashMap::default();
    for i in 0..n {
        if independent[i] || group[i] != i { continue; }
        let mut incoming: Vec<_> = refs[i].iter().map(|&s| root(&mut group, s)).filter(|&s| s != i).collect();
        incoming.sort_unstable();
        incoming.dedup();
        if !incoming.is_empty() {
            group[i] = *sets.entry(incoming).or_insert(i);
        }
    }
    for i in 0..n { group[i] = root(&mut group, i); }
    group
}

fn build<'a>(
    triple: &Triple,
    decls: &'a ModuleDecls,
    funcs: &'a [(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<(Object<'a>, rustc_hash::FxHashSet<&'a [u8]>), ObjectError> {
    let amd64 = triple.arch == Arch::X86_64;
    let arch = if amd64 { Architecture::X86_64 } else { Architecture::Aarch64 };
    let min_func_align = crate::min_func_align(arch);
    let mut obj = Object::new(BinaryFormat::Coff, arch, Endianness::Little);
    let mut syms = Symbols::new(decls, SymbolScope::Linkage);
    let fold_tags: Vec<u32> = funcs.iter().map(|(_, cf)| u32::from(cf.cold)).collect();
    let (fcanon, dcanon) = fold_identical_tagged(decls, funcs, amd64 && opts.fold_identical, opts.keep_functions, &fold_tags);
    let local_names = crate::local_names::local_names(decls, funcs, &fcanon);
    // Count canonical definitions. A frameless leaf has no unwind sections, and a
    // folded alias adds a symbol to its representative's existing section.
    let defined_datas = decls.datas.iter().enumerate().filter(|(i, d)| d.linkage != Linkage::Import && dcanon[*i] as usize == *i).count();
    let constants = crate::constants::collect(funcs, &fcanon);
    let mut max_sections = defined_datas + constants.entries.len() + 16;
    // MSVC debug info is CodeView; GNU targets have none here yet.
    let msvc = triple.is_msvc();
    let codeview = decls.debug.is_some() && msvc;
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] as usize == k {
            max_sections += 1 + if opts.unwind_info && !matches!(cf.unwind, UnwindInfo::None) { 2 } else { 0 };
            // CodeView: a `.debug$S` of its own.
            max_sections += usize::from(codeview);
        }
    }
    let fine = max_sections < MAX_SECTIONS;
    let comdat = |obj: &mut Object<'_>, l: Linkage, symbol: SymbolId, sections: Vec<SectionId>| {
        let kind = if l == Linkage::Weak { ComdatKind::Any } else { ComdatKind::NoDuplicates };
        obj.add_comdat(Comdat { kind, symbol, sections });
    };
    // Without function sections, definitions share the standard section
    // (`.text`, `.data`, ...), as LLVM without /Gy; weak definitions keep
    // their COMDAT section so the linker still binds one copy.
    let own_section = |l: Linkage| (fine && opts.function_sections) || l == Linkage::Weak;

    let groups = if amd64 && fine && opts.function_sections { retention_groups(decls, funcs, &fcanon, &dcanon) } else { Vec::new() };
    let mut text_by_group = rustc_hash::FxHashMap::default();
    let mut text_leader = Vec::with_capacity(funcs.len());
    let mut shared_cold_text: Option<SectionId> = None;
    let mut weak_defaults = rustc_hash::FxHashSet::default();
    // Functions. A COMDAT section's own symbol must come before the symbol
    // that names the group.
    let mut placements: Vec<(SectionId, u64)> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if syms.funcs[id.index()].is_some() {
            return err(format!("function {} compiled twice", d.name));
        }
        let rep = fcanon[k] as usize;
        if rep != k {
            let (sec, off) = placements[rep];
            syms.funcs[id.index()] = if d.linkage == Linkage::Local {
                syms.funcs[funcs[rep].0.index()]
            } else {
                Some(obj.add_symbol(Symbol {
                    name: crate::parse_symbol_name(local_names.name(*id, d)).0.as_bytes().to_vec(),
                    value: off,
                    size: cf.code.len() as u64,
                    kind: SymbolKind::Text,
                    scope: scope_of(d.linkage),
                    weak: false,
                    section: SymbolSection::Section(sec),
                    flags: SymbolFlags::None,
                }))
            };
            placements.push((sec, off));
            text_leader.push(text_leader[rep]);
            continue;
        }
        // Addends go into the instructions. An Abs64 field is its own
        // addend (the object writer puts it in the 8 bytes), as on AMD64.
        let mut code = std::borrow::Cow::Borrowed(cf.code.as_slice());
        for r in &cf.relocs {
            if !amd64 && r.addend != 0 && r.kind != RelocKind::Abs64 {
                patch_addend(code.to_mut(), r.offset as usize, r.kind, r.addend)
                    .map_err(|m| ObjectError(format!("{}: {m}", d.name)))?;
            }
        }
        let cold = cf.cold || (decls.whole_program && (d.cold || d.noreturn));
        let pack = amd64 && fine && opts.function_sections && decls.whole_program && decls.debug.is_none() && d.linkage == Linkage::Local;
        let key = pack.then(|| (groups[k], cold));
        let leader = key.map_or(k, |key| *text_by_group.entry(key).or_insert(k));
        text_leader.push(leader);
        let sec = if leader != k {
            placements[leader].0
        } else if own_section(d.linkage) {
            let sec = if (cf.cold || (amd64 && cold)) && d.linkage != Linkage::Weak {
                // COFF linkers merge dollar-suffixed sections into `.text` in
                // lexicographical order. `.text$z` sorts after both `.text` and
                // MSVC's `.text$mn`, keeping cold and abort code off hot pages.
                obj.add_section(Vec::new(), b".text$z".to_vec(), SectionKind::Text)
            } else if amd64 && d.linkage != Linkage::Weak {
                obj.add_section(Vec::new(), b".text".to_vec(), SectionKind::Text)
            } else {
                obj.add_subsection(StandardSection::Text, crate::parse_symbol_name(&d.name).0.as_bytes())
            };
            obj.section_symbol(sec);
            sec
        } else if cf.cold {
            *shared_cold_text.get_or_insert_with(|| {
                let s = obj.add_section(Vec::new(), b".text$z".to_vec(), SectionKind::Text);
                obj.section_symbol(s);
                s
            })
        } else {
            obj.section_id(StandardSection::Text)
        };
        let name = crate::parse_symbol_name(local_names.name(*id, d)).0.as_bytes();
        let weak = msvc && d.linkage == Linkage::Weak;
        if weak {
            weak_defaults.insert(crate::parse_symbol_name(&d.name).0.as_bytes());
        }
        let sym = obj.add_symbol(Symbol {
            name: name.to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: scope_of(d.linkage),
            // MSVC linkers need a weak external so that a strong definition
            // elsewhere overrides the body (see `name_weak_defaults`). GNU ld
            // does not resolve a strong undefined reference against a weak
            // external definition (binutils PR9687), so MinGW keeps the
            // ordinary COMDAT symbol.
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        syms.funcs[id.index()] = Some(sym);
        let align = u64::from(cf.align.max(min_func_align));
        if amd64 {
            crate::pad_x86_text(&mut obj, sec, align);
        }
        let off = obj.add_symbol_data(sym, sec, &code, align);
        placements.push((sec, off));
    }

    // Private constants reached from the same set of sections survive GC
    // together. One COMDAT suffices, including its section symbol and aux record.
    let mut by_owner = rustc_hash::FxHashMap::default();
    // A packed allocation can use its section symbol plus its byte offset.
    let mut section_addends = vec![0i64; decls.datas.len()];
    let mut data_place: Vec<Option<(SectionId, u64)>> = vec![None; decls.datas.len()];
    let mut section_writable: rustc_hash::FxHashMap<&str, bool> = Default::default();
    for d in decls.datas.iter().filter(|d| d.linkage != Linkage::Import) {
        if let Some(name) = d.section.as_deref() {
            let writable = matches!(d.kind, DataKind::Writable | DataKind::Zeroed);
            *section_writable.entry(name).or_insert(false) |= writable;
        }
    }
    let mut named_secs: rustc_hash::FxHashMap<&str, SectionId> = Default::default();
    let mut shared_data = rustc_hash::FxHashMap::default();
    for (i, d) in decls.datas.iter().enumerate() {
        if d.linkage == Linkage::Import {
            continue;
        }
        if dcanon[i] != i as u32 {
            syms.datas[i] = syms.datas[dcanon[i] as usize];
            section_addends[i] = section_addends[dcanon[i] as usize];
            continue;
        }
        let tls = d.kind == DataKind::ThreadLocal;
        let align = d.align.max(1) as u64;
        let raw_name = crate::parse_symbol_name(&d.name).0.as_bytes();
        let weak_comdat = msvc && d.linkage == Linkage::Weak;
        if weak_comdat {
            weak_defaults.insert(raw_name);
        }
        if let Some(name) = d.section.as_deref() {
            if tls || d.kind.is_macho_initializer() || name.is_empty() {
                return err(format!("link_section \"{name}\" on `{}` is not supported for this static", d.name));
            }
            // Keep the exact name for linker sorting (e.g. .CRT$XCU).
            // A shared default needs its own ANY COMDAT so discarding it
            // cannot take other entries in the same named section with it.
            let writable = section_writable.get(name).copied().unwrap_or(false);
            let kind = if writable { SectionKind::Data } else { SectionKind::ReadOnlyData };
            let mut add = || obj.add_section(Vec::new(), name.as_bytes().to_vec(), kind);
            let sec = if weak_comdat {
                let sec = add();
                obj.section_symbol(sec);
                sec
            } else {
                *named_secs.entry(name).or_insert_with(add)
            };
            let sym = obj.add_symbol(Symbol {
                name: raw_name.to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Data,
                scope: scope_of(d.linkage),
                weak: d.linkage == Linkage::Weak,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            syms.datas[i] = Some(sym);
            if weak_comdat {
                comdat(&mut obj, d.linkage, sym, vec![sec]);
            }
            let off = obj.add_symbol_data(sym, sec, &d.bytes, align);
            data_place[i] = Some((sec, off));
            continue;
        }
        let std = match d.kind {
            DataKind::ReadOnly => StandardSection::ReadOnlyData,
            DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => return Err(ObjectError("Mach-O initializers require a Mach-O target".into())),
            DataKind::Writable => StandardSection::Data,
            DataKind::Zeroed => StandardSection::UninitializedData,
            // The linker lays out `.tls$` sections between the CRT's
            // `.tls` and `.tls$ZZZ` markers. Zero-initialized variables
            // are stored too (COFF has no TLS bss).
            DataKind::ThreadLocal => StandardSection::Tls,
        };
        let own = if tls { weak_comdat } else { own_section(d.linkage) };
        // Anonymous allocations need a COMDAT for lld's dead stripping, but
        // neither the section nor its private key needs a long IR name.
        let anon = amd64 && d.linkage == Linkage::Local && d.name.starts_with(ANON_DATA_PREFIX)
            && matches!(d.kind, DataKind::ReadOnly | DataKind::Writable);
        let group = groups.get(funcs.len() + i).filter(|_| anon && d.kind == DataKind::ReadOnly && !d.bytes.is_empty())
            .map(|&owner| (owner, align));
        let existing = group.and_then(|key| by_owner.get(&key).copied());
        let sec = if let Some(sec) = existing {
            sec
        } else if own {
            let compact = anon || (amd64 && decls.whole_program && decls.debug.is_none() && d.linkage != Linkage::Weak);
            let sec = if tls {
                obj.add_subsection(std, &[])
            } else if compact {
                // Each strong definition already supplies its own COMDAT key.
                // A second copy of its name in the section table is redundant.
                let (name, kind) = match d.kind {
                    DataKind::ReadOnly => (b".rdata".as_slice(), SectionKind::ReadOnlyData),
                    DataKind::Writable => (b".data".as_slice(), SectionKind::Data),
                    DataKind::Zeroed => (b".bss".as_slice(), SectionKind::UninitializedData),
                    _ => unreachable!(),
                };
                obj.add_section(Vec::new(), name.to_vec(), kind)
            } else {
                obj.add_subsection(std, raw_name)
            };
            obj.section_symbol(sec);
            sec
        } else if msvc {
            // `section_id` can return the first section with this name,
            // including a weak TLS or #[link_section = ".data"] COMDAT.
            *shared_data.entry(std).or_insert_with(|| obj.add_subsection(std, &[]))
        } else {
            obj.section_id(std)
        };
        if anon && (!own || existing.is_some()) {
            let off = obj.append_section_data(sec, &d.bytes, align);
            syms.datas[i] = Some(obj.section_symbol(sec));
            section_addends[i] = off as i64;
            data_place[i] = Some((sec, off));
            continue;
        }
        let sym = obj.add_symbol(Symbol {
            name: if anon { format!(".Ld{i:x}").into_bytes() } else { raw_name.to_vec() },
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: scope_of(d.linkage),
            // Even in a COMDAT the public symbol must remain overridable
            // by a strong definition in another object.
            weak: d.linkage == Linkage::Weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        syms.datas[i] = Some(sym);
        if own && existing.is_none() {
            if let Some(key) = group {
                by_owner.insert(key, sec);
            }
            comdat(&mut obj, d.linkage, sym, vec![sec]);
        }
        let off = if std == StandardSection::UninitializedData {
            obj.add_symbol_bss(sym, sec, d.bytes.len() as u64, align)
        } else {
            obj.add_symbol_data(sym, sec, &d.bytes, align)
        };
        data_place[i] = Some((sec, off));
    }

    // The constants of the code, each in a COMDAT of its own so that an
    // unused one is dropped. On MSVC a literal has the name and selection
    // LLVM and MSVC give it, and the linker keeps one copy of the program's.
    let mut constant_at: Vec<(SymbolId, i64)> = Vec::with_capacity(constants.entries.len());
    for (n, c) in constants.entries.iter().enumerate() {
        let align = c.literal_size().unwrap_or(u64::from(c.align));
        if !own_section(Linkage::Local) {
            let std = StandardSection::ReadOnlyData;
            let sec = if msvc {
                *shared_data.entry(std).or_insert_with(|| obj.add_subsection(std, &[]))
            } else {
                obj.section_id(std)
            };
            let off = obj.append_section_data(sec, c.bytes, align);
            constant_at.push((obj.section_symbol(sec), off as i64));
            continue;
        }
        let shared = if msvc { c.literal_size().and_then(literal_name_prefix) } else { None };
        let (name, scope, linkage) = match shared {
            Some(prefix) => {
                let digits: String = c.bytes.iter().rev().map(|b| format!("{b:02x}")).collect();
                (format!("{prefix}@{digits}"), SymbolScope::Linkage, Linkage::Weak)
            }
            None => (format!(".LC{n:x}"), SymbolScope::Compilation, Linkage::Local),
        };
        let sec = obj.add_section(Vec::new(), b".rdata".to_vec(), SectionKind::ReadOnlyData);
        obj.section_symbol(sec);
        let sym = obj.add_symbol(Symbol {
            name: name.into_bytes(),
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        comdat(&mut obj, linkage, sym, vec![sec]);
        obj.add_symbol_data(sym, sec, c.bytes, align);
        constant_at.push((sym, 0));
    }
    for &(k, at, n) in &constants.refs {
        let (sec, base) = placements[k];
        let (symbol, off) = constant_at[n];
        obj.add_relocation(
            sec,
            Relocation {
                offset: base + u64::from(at),
                symbol,
                addend: off - 4,
                flags: RelocationFlags::Coff { typ: pe::IMAGE_REL_AMD64_REL32 },
            },
        )
        .map_err(|e| ObjectError(e.to_string()))?;
    }

    // Data symbol aliases (e.g. externally implementable statics).
    for alias in &decls.data_aliases {
        let target_idx = dcanon[alias.target.index()] as usize;
        let Some((sec, off)) = data_place[target_idx] else {
            return err(format!(
                "data alias `{}` targets undefined data `{}`",
                alias.name, decls.datas[target_idx].name
            ));
        };
        let raw_name = crate::parse_symbol_name(&alias.name).0;
        // An alias shares its target's storage. Only an ANY COMDAT can
        // discard duplicate definitions of the default along with it.
        if msvc && alias.linkage == Linkage::Weak && decls.datas[target_idx].linkage == Linkage::Weak {
            weak_defaults.insert(raw_name.as_bytes());
        }
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: off,
            size: 0,
            kind: SymbolKind::Data,
            scope: scope_of(alias.linkage),
            weak: alias.linkage == Linkage::Weak,
            section: SymbolSection::Section(sec),
            flags: SymbolFlags::None,
        });
        if let Some(import_id) = decls.data_by_name(&alias.name)
            && !decls.datas[import_id.index()].linkage.is_definition()
        {
            syms.datas[import_id.index()] = Some(sym);
        }
    }

    // Code relocations.
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 { continue; }
        let (sec, base) = placements[k];
        for r in &cf.relocs {
            let (typ, addend) = if amd64 {
                match r.kind {
                    RelocKind::X86SecRel32 => (pe::IMAGE_REL_AMD64_SECREL, r.addend),
                    RelocKind::X86CallPc32 | RelocKind::X86PcRel32 => (pe::IMAGE_REL_AMD64_REL32, r.addend - 4),
                    RelocKind::Abs64 => (pe::IMAGE_REL_AMD64_ADDR64, r.addend),
                    _ => return err(format!("{}: unsupported AMD64 COFF relocation {:?}", decls.func(*id).name, r.kind)),
                }
            } else {
                let at = (base + u64::from(r.offset)) as usize;
                let word = obj.section(sec).data().get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
                let typ = aarch64_reloc(r.kind, word)
                    .ok_or_else(|| ObjectError(format!("{}: relocation {:?} on {word:#010x} has no COFF form", decls.func(*id).name, r.kind)))?;
                // An Abs64 field holds its addend itself, as on AMD64.
                (typ, if r.kind == RelocKind::Abs64 { r.addend } else { 0 })
            };
            let symbol = syms.target(&mut obj, r.target);
            let addend = match r.target {
                RelocTarget::Data(id) => addend.wrapping_add(section_addends[id.index()]),
                _ => addend,
            };
            obj.add_relocation(
                sec,
                Relocation { offset: base + r.offset as u64, symbol, addend, flags: RelocationFlags::Coff { typ } },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Data relocations (the writer stores the addend in the data).
    for (i, d) in decls.datas.iter().enumerate() {
        let Some((sec, off)) = data_place[i] else { continue };
        for r in &d.relocs {
            let (symbol, addend) = match r.target {
                IrSymbol::Func(f) => (syms.func(&mut obj, f), r.addend),
                IrSymbol::Data(t) => (syms.data(&mut obj, t), r.addend.wrapping_add(section_addends[t.index()])),
            };
            obj.add_relocation(
                sec,
                Relocation {
                    offset: off + r.offset as u64,
                    symbol,
                    addend,
                    flags: RelocationFlags::Coff { typ: if amd64 { pe::IMAGE_REL_AMD64_ADDR64 } else { pe::IMAGE_REL_ARM64_ADDR64 } },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Unwind tables, and the COMDAT groups of the functions.
    let mut personality = None;
    let mut cxx_handler = None;
    let nb = |obj: &mut Object<'_>, sec: SectionId, offset: u64, symbol: SymbolId, addend| {
        obj.add_relocation(
            sec,
            Relocation { offset, symbol, addend, flags: RelocationFlags::Coff { typ: if amd64 { pe::IMAGE_REL_AMD64_ADDR32NB } else { pe::IMAGE_REL_ARM64_ADDR32NB } } },
        )
        .map_err(|e| ObjectError(e.to_string()))
    };
    // Functions without a COMDAT of their own share `.xdata`, and the
    // `.pdata` of the code section they share (`.text` or `.text$z`).
    let mut shared_xdata = None;
    let mut shared_pdata: rustc_hash::FxHashMap<SectionId, Option<SectionId>> = Default::default();
    // Both prologue operations and LSDA ranges are function-relative. All
    // handlers in the module use the same personality. One complete record
    // can therefore serve each live function with this pair of byte strings.
    let mut seen = rustc_hash::FxHashSet::default();
    let mut repeated = rustc_hash::FxHashSet::default();
    if amd64 && opts.unwind_info {
        for (k, (_, cf)) in funcs.iter().enumerate() {
            if fcanon[k] == k as u32
                && let UnwindInfo::WindowsX64 { record, ranges, cxx: None, .. } = &cf.unwind
                && ranges.is_empty()
                && !seen.insert((record.as_slice(), cf.lsda.as_slice()))
            {
                repeated.insert((record.as_slice(), cf.lsda.as_slice()));
            }
        }
    }
    let mut recipes = rustc_hash::FxHashMap::default();
    let mut associated = vec![(None, None); funcs.len()];
    // What the unwind, EH and debug records of function `k` name: a weak
    // function's symbol is a weak external, which binds to a strong
    // definition that overrides the weak body, so they name the section
    // holding the body, with the body's offset as the addend.
    let body = |obj: &mut Object<'_>, sym: SymbolId, k: usize| {
        if obj.symbol(sym).weak { (obj.section_symbol(placements[k].0), placements[k].1 as i64) } else { (sym, 0) }
    };
    for (k, (id, cf)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if fcanon[k] != k as u32 { continue; }
        let (fsym, foff) = body(&mut obj, syms.funcs[id.index()].unwrap(), k);
        let leader = text_leader[k];
        let record = match cf.unwind {
            UnwindInfo::WindowsX64 { ref record, .. } if opts.unwind_info => Some(Cow::Borrowed(record.as_slice())),
            UnwindInfo::CompactUnwind(enc) if !amd64 && opts.unwind_info => {
                xdata(enc, cf.code.len(), false, false, &[]).map_err(|m| ObjectError(format!("{}: {m}", d.name)))?.map(Cow::Owned)
            }
            UnwindInfo::WindowsArm64 { frame, varargs_home, reset_sp, ref epilogues } if opts.unwind_info => {
                xdata(frame, cf.code.len(), varargs_home, reset_sp, epilogues).map_err(|m| ObjectError(format!("{}: {m}", d.name)))?.map(Cow::Owned)
            }
            _ => None,
        };
        let (x64_record, cxx, ranges): (Option<&[u8]>, Option<&CxxFuncInfo>, &[Win64Range]) = match &cf.unwind {
            UnwindInfo::WindowsX64 { record, cxx, ranges, .. } => (Some(record.as_slice()), cxx.as_deref(), ranges),
            _ => (None, None, &[]),
        };
        if let Some(info) = cxx {
            if !amd64 || !msvc {
                return err(format!("{}: C++ EH tables need an x86_64 MSVC target", d.name));
            }
            if !x64_record.is_some_and(plain_x64_record) {
                return err(format!("{}: malformed Win64 unwind record", d.name));
            }
            check_cxx(info, cf.code.len(), ranges).map_err(|m| ObjectError(format!("{}: {m}", d.name)))?;
        } else if ranges.iter().any(|r| r.handler) {
            return err(format!("{}: a funclet range has a handler but the function has no C++ EH tables", d.name));
        }
        if !cf.lsda.is_empty() && msvc {
            return err(format!(
                "{}: Itanium LSDA unwinding is not supported on Windows MSVC targets (MSVC requires __CxxFrameHandler3 funclets; use -Cpanic=abort)",
                d.name
            ));
        }
        if let Some(rec) = x64_record && opts.unwind_info && !plain_x64_record(rec) {
            return err(format!("{}: malformed Win64 unwind record", d.name));
        }
        if let Some(mut record) = record {
            if !amd64 && !cf.lsda.is_empty() {
                // The ARM64 .xdata header's X bit says that an exception handler
                // RVA (and the handler data) follows the unwind codes.
                let mut header = u32::from_le_bytes(record[..4].try_into().unwrap());
                header |= 1 << 20;
                record.to_mut()[..4].copy_from_slice(&header.to_le_bytes());
            }
            let own = own_section(d.linkage);
            let section = |obj: &mut Object<'_>, name: &[u8], slot: &mut Option<SectionId>| {
                *slot.get_or_insert_with(|| {
                    let s = obj.add_section(Vec::new(), name.to_vec(), SectionKind::ReadOnlyData);
                    if own { obj.section_symbol(s); }
                    s
                })
            };
            let recipe = match &cf.unwind {
                UnwindInfo::WindowsX64 { record, ranges, cxx: None, .. } if (fine || !own) && ranges.is_empty() => {
                    let key = (record.as_slice(), cf.lsda.as_slice());
                    repeated.contains(&key).then_some(key)
                }
                _ => None,
            };
            // Where the records name the C++ EH table.
            let mut table_refs = Vec::new();
            let (xsec, xoff) = if let Some(placement) = recipe.as_ref().and_then(|r| recipes.get(r).copied()) {
                placement
            } else {
                if amd64 && (!cf.lsda.is_empty() || cxx.is_some()) {
                    record.to_mut()[0] |= 3 << 3; // EHANDLER | UHANDLER
                }
                let mut standalone = None;
                let slot = if !own { &mut shared_xdata } else if recipe.is_some() { &mut standalone } else { &mut associated[leader].0 };
                let sec = section(&mut obj, b".xdata", slot);
                let off = obj.append_section_data(sec, &record, 4);
                if !cf.lsda.is_empty() {
                    let handler = *personality.get_or_insert_with(|| {
                        if let Some(id) = decls.personality.or_else(|| decls.func_by_name("rust_eh_personality")) {
                            return syms.func(&mut obj, id);
                        }
                        obj.add_symbol(Symbol {
                            name: b"rust_eh_personality".to_vec(), value: 0, size: 0, kind: SymbolKind::Text,
                            scope: SymbolScope::Linkage, weak: false, section: SymbolSection::Undefined, flags: SymbolFlags::None,
                        })
                    });
                    let at = obj.append_section_data(sec, &[0; 4], 4);
                    nb(&mut obj, sec, at, handler, 0)?;
                    // MinGW passes the bytes immediately following the handler RVA as LSDA.
                    obj.append_section_data(sec, &cf.lsda, 1);
                }
                if cxx.is_some() {
                    let at = obj.append_section_data(sec, &[0; 8], 4);
                    let handler = cxx_frame_handler(&mut obj, decls, &mut syms, &mut cxx_handler);
                    nb(&mut obj, sec, at, handler, 0)?;
                    table_refs.push(at + 4);
                }
                if let Some(recipe) = recipe {
                    if own {
                        let key = obj.add_symbol(Symbol {
                            name: format!(".Lu{k:x}").into_bytes(), value: 0, size: record.len() as u64,
                            kind: SymbolKind::Data, scope: SymbolScope::Compilation, weak: false,
                            section: SymbolSection::Section(sec), flags: SymbolFlags::None,
                        });
                        comdat(&mut obj, Linkage::Local, key, vec![sec]);
                    }
                    recipes.insert(recipe, (sec, off));
                }
                (sec, off)
            };
            // link.exe rejects a `.pdata` section whose entries are not sorted
            // by start address (LNK1223). Entries for two code sections have
            // no order until the linker places them, `.text$z` after `.text`,
            // so each code section gets its own `.pdata`, as with LLVM. Its
            // entries follow its functions in the order of their code.
            let slot = if own { &mut associated[leader].1 } else { shared_pdata.entry(placements[k].0).or_default() };
            let psec = section(&mut obj, b".pdata", slot);
            // ADDR32NB encodes the offset in place. A shared .xdata needs
            // just its section symbol, even when it holds thousands of records.
            let xsym = obj.section_symbol(xsec);
            if let UnwindInfo::WindowsX64 { code_len, ref ranges, .. } = cf.unwind {
                let at = obj.append_section_data(psec, &[0; 12], 4);
                nb(&mut obj, psec, at, fsym, foff)?;
                nb(&mut obj, psec, at + 4, fsym, foff + i64::from(code_len))?;
                nb(&mut obj, psec, at + 8, xsym, xoff as i64)?;
                // One entry per further range; ranges with the same record
                // share it.
                let mut end = code_len;
                let mut written: Vec<(&[u8], bool, u64)> = Vec::new();
                for r in ranges {
                    if r.start < end || r.end <= r.start || r.end as usize > cf.code.len() {
                        return err(format!("{}: unwind range {}..{} is out of order or outside the code", d.name, r.start, r.end));
                    }
                    if !plain_x64_record(&r.record) {
                        return err(format!("{}: unwind range {}..{} has a malformed Win64 unwind record", d.name, r.start, r.end));
                    }
                    end = r.end;
                    let roff = match written.iter().find(|w| w.0 == r.record.as_slice() && w.1 == r.handler) {
                        Some(&(_, _, off)) => off,
                        None if r.handler => {
                            let mut record = r.record.clone();
                            record[0] |= 3 << 3; // EHANDLER | UHANDLER
                            let off = obj.append_section_data(xsec, &record, 4);
                            let at = obj.append_section_data(xsec, &[0; 8], 4);
                            let handler = cxx_frame_handler(&mut obj, decls, &mut syms, &mut cxx_handler);
                            nb(&mut obj, xsec, at, handler, 0)?;
                            table_refs.push(at + 4);
                            written.push((&r.record, true, off));
                            off
                        }
                        None => {
                            let off = obj.append_section_data(xsec, &r.record, 4);
                            written.push((&r.record, false, off));
                            off
                        }
                    };
                    let at = obj.append_section_data(psec, &[0; 12], 4);
                    nb(&mut obj, psec, at, fsym, foff + i64::from(r.start))?;
                    nb(&mut obj, psec, at + 4, fsym, foff + i64::from(r.end))?;
                    nb(&mut obj, psec, at + 8, xsym, roff as i64)?;
                }
                if let Some(info) = cxx {
                    let (bytes, relocs) = cxx_tables(info);
                    let base = obj.append_section_data(xsec, &bytes, 4);
                    for at in table_refs {
                        nb(&mut obj, xsec, at, xsym, base as i64)?;
                    }
                    for (off, target) in relocs {
                        let (symbol, addend) = match target {
                            Rva::Xdata(to) => (xsym, (base + to) as i64),
                            Rva::Code(to) => (fsym, foff + i64::from(to)),
                            Rva::Data(t) => (syms.data(&mut obj, t), section_addends[t.index()]),
                        };
                        nb(&mut obj, xsec, base + off, symbol, addend)?;
                    }
                }
            } else {
                let at = obj.append_section_data(psec, &[0; 8], 4);
                nb(&mut obj, psec, at, fsym, foff)?;
                nb(&mut obj, psec, at + 4, xsym, xoff as i64)?;
            }
        }
    }
    let mut debug_s = vec![None; funcs.len()];
    if let Some(dbg) = decls.debug.as_deref().filter(|_| codeview) {
        let mut at = rustc_hash::FxHashMap::with_capacity_and_hasher(funcs.len(), Default::default());
        for (k, (id, _)) in funcs.iter().enumerate() {
            if fcanon[k] == k as u32 {
                at.insert(*id, k);
            }
        }
        let mut cv = Vec::with_capacity(dbg.funcs.len());
        let mut index = Vec::with_capacity(dbg.funcs.len());
        for f in &dbg.funcs {
            let (Some(&k), Some(sym)) = (at.get(&f.func), syms.funcs[f.func.index()]) else { continue };
            let linkage = decls.func(f.func).linkage;
            let (sym, addend) = body(&mut obj, sym, k);
            let size = funcs[k].1.code.len() as u32;
            // On Windows x64 with C++ EH funclets, trailing funclets set rbp to
            // the establisher's rsp rather than the parent's rbp, so clamp
            // parent-frame S_DEFRANGE_REGISTER_REL ranges to the parent body.
            let var_range_len = match funcs[k].1.unwind {
                UnwindInfo::WindowsX64 { code_len, .. } if code_len > 0 => code_len.min(size),
                _ => size,
            };
            cv.push(crate::codeview::CvFunc {
                sym,
                addend,
                size,
                var_range_len,
                func: f,
                rows: &funcs[k].1.lines,
                global: linkage != Linkage::Local,
                comdat: text_leader[k] == k && own_section(linkage),
                frame_base: funcs[k].1.debug_frame_base,
                slots: &funcs[k].1.debug_slots,
            });
            index.push(k);
        }
        for (k, sec) in index.into_iter().zip(crate::codeview::emit(&mut obj, dbg, &cv, amd64)?) {
            debug_s[k] = sec;
        }
    }
    for (k, (id, _)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if text_leader[k] == k && own_section(d.linkage) {
            let mut group = vec![placements[k].0];
            group.extend(associated[k].0);
            group.extend(associated[k].1);
            group.extend(debug_s[k]);
            comdat(&mut obj, d.linkage, syms.funcs[id.index()].unwrap(), group);
        }
    }
    // `#[used]`: the linker drops an unreferenced COMDAT of an archive
    // member, so name each used global in `/INCLUDE:` as LLVM does on MSVC.
    if msvc {
        let mut directives = Vec::new();
        let mut seen = rustc_hash::FxHashSet::default();
        for (i, d) in decls.datas.iter().enumerate() {
            // Keep weak entries in linker tables such as .CRT$XCU live
            // just like entries in the shared, non-COMDAT section.
            let weak_entry = d.linkage == Linkage::Weak && d.section.is_some();
            if !(d.used || weak_entry) || d.linkage == Linkage::Import { continue; }
            // A local symbol is invisible to the linker, which would fail
            // on its `/INCLUDE:`; its section is kept with its object anyway.
            let Some(sym) = syms.datas[i].filter(|&s| obj.symbol(s).scope != SymbolScope::Compilation) else { continue };
            if !seen.insert(sym) { continue; }
            let name = &obj.symbol(sym).name;
            let bare = name.iter().all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'@' | b'#'));
            directives.extend_from_slice(b" /INCLUDE:");
            if !bare { directives.push(b'"'); }
            directives.extend_from_slice(name);
            if !bare { directives.push(b'"'); }
        }
        if !directives.is_empty() {
            let sec = obj.add_section(Vec::new(), b".drectve".to_vec(), SectionKind::Linker);
            obj.append_section_data(sec, &directives, 1);
        }
    }

    Ok((obj, weak_defaults))
}

pub(crate) fn write_to<W: std::io::Write>(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
    writer: &mut W,
) -> Result<(), ObjectError> {
    let (obj, weak_defaults) = build(triple, decls, funcs, opts)?;
    if weak_defaults.is_empty() {
        let mut stream = StreamingBuffer::new(writer);
        obj.emit(&mut stream).map_err(|e| ObjectError(e.to_string()))?;
        return stream.result().map_err(|e| ObjectError(e.to_string()));
    }
    let mut stream = CoffWeakDefaultStream::new(writer, &weak_defaults);
    obj.emit(&mut stream).map_err(|e| ObjectError(e.to_string()))?;
    stream.finish()
}

/// `object` names a default `.weak.<name>.<anchor>` after another external
/// in the same object. Two crates can then give the same weak external
/// different defaults (link.exe LNK1227). Give each weak COMDAT a default
/// keyed only by the symbol name, so ANY selection keeps one copy.
fn name_weak_defaults_at(
    bytes: &mut Vec<u8>,
    symtab: usize,
    count: usize,
    weak: &rustc_hash::FxHashSet<&[u8]>,
) -> Result<(), ObjectError> {
    const SYMBOL: usize = pe::IMAGE_SIZEOF_SYMBOL;
    let malformed = || ObjectError("malformed COFF symbol table".into());
    let u32_at = |b: &[u8], at: usize| b.get(at..at + 4).map(|w| u32::from_le_bytes(w.try_into().unwrap()));
    let strtab = symtab + count * SYMBOL;
    // `object` writes the string table last: new names go at its end.
    if u32_at(bytes, strtab).is_none_or(|len| strtab + len as usize != bytes.len()) {
        return Err(malformed());
    }
    let name = |b: &[u8], at: usize| -> Option<Vec<u8>> {
        let field = b.get(at..at + 8)?;
        let raw = if field[..4] == [0; 4] {
            let from = strtab + u32_at(b, at + 4)? as usize;
            let len = b.get(from..)?.iter().position(|&c| c == 0)?;
            &b[from..from + len]
        } else {
            &field[..field.iter().position(|&c| c == 0).unwrap_or(8)]
        };
        Some(raw.to_vec())
    };
    let mut i = 0;
    while i < count {
        let at = symtab + i * SYMBOL;
        let aux = bytes[at + 17] as usize;
        if bytes[at + 16] == pe::IMAGE_SYM_CLASS_WEAK_EXTERNAL && aux > 0 {
            let sym = name(bytes, at).ok_or_else(malformed)?;
            if weak.contains(sym.as_slice()) {
                let tag = u32_at(bytes, at + SYMBOL).ok_or_else(malformed)? as usize;
                if tag >= count {
                    return Err(malformed());
                }
                let default = symtab + tag * SYMBOL;
                let offset = (bytes.len() - strtab) as u32;
                bytes.extend_from_slice(b".weak.");
                bytes.extend_from_slice(&sym);
                bytes.extend_from_slice(b".default\0");
                bytes[default..default + 4].fill(0);
                bytes[default + 4..default + 8].copy_from_slice(&offset.to_le_bytes());
                // `object` sets the COFF type on the weak external only.
                // Copy it to the definition for both functions and data.
                bytes.copy_within(at + 14..at + 16, default + 14);
            }
        }
        i += 1 + aux;
    }
    let len = (bytes.len() - strtab) as u32;
    bytes[strtab..strtab + 4].copy_from_slice(&len.to_le_bytes());
    Ok(())
}

/// Streams a COFF object to `writer`, forwarding the header and all section
/// and relocation bytes directly and buffering only the trailing symbol and
/// string tables so weak COMDAT defaults can be renamed via
/// [`name_weak_defaults_at`].
struct CoffWeakDefaultStream<'a, W: std::io::Write> {
    writer: &'a mut W,
    weak: &'a rustc_hash::FxHashSet<&'a [u8]>,
    total_size: usize,
    pos: usize,
    hdr: [u8; 20],
    symtab: usize,
    count: usize,
    tail: Vec<u8>,
    io_err: Option<std::io::Error>,
    format_err: Option<ObjectError>,
}

impl<'a, W: std::io::Write> CoffWeakDefaultStream<'a, W> {
    fn new(writer: &'a mut W, weak: &'a rustc_hash::FxHashSet<&'a [u8]>) -> Self {
        Self {
            writer,
            weak,
            total_size: 0,
            pos: 0,
            hdr: [0; 20],
            symtab: 0,
            count: 0,
            tail: Vec::new(),
            io_err: None,
            format_err: None,
        }
    }

    fn finish(mut self) -> Result<(), ObjectError> {
        if let Some(e) = self.io_err {
            return Err(ObjectError(e.to_string()));
        }
        if let Some(e) = self.format_err {
            return Err(e);
        }
        if self.pos < 20 {
            return Err(ObjectError("malformed COFF symbol table".into()));
        }
        name_weak_defaults_at(&mut self.tail, 0, self.count, self.weak)?;
        self.writer.write_all(&self.tail).map_err(|e| ObjectError(e.to_string()))?;
        Ok(())
    }
}

impl<W: std::io::Write> WritableBuffer for CoffWeakDefaultStream<'_, W> {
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
            if self.pos < 20 {
                let take = val.len().min(20 - self.pos);
                self.hdr[self.pos..self.pos + take].copy_from_slice(&val[..take]);
                self.pos += take;
                val = &val[take..];
                if self.pos == 20 {
                    self.symtab = u32::from_le_bytes(self.hdr[8..12].try_into().unwrap()) as usize;
                    self.count = u32::from_le_bytes(self.hdr[12..16].try_into().unwrap()) as usize;
                    if self.symtab < 20 || self.symtab > self.total_size {
                        self.format_err = Some(ObjectError("malformed COFF symbol table".into()));
                        self.pos += val.len();
                        return;
                    }
                    self.tail.reserve(self.total_size - self.symtab);
                    if let Err(e) = self.writer.write_all(&self.hdr) {
                        self.io_err = Some(e);
                        self.pos += val.len();
                        return;
                    }
                }
            } else if self.pos < self.symtab {
                let take = val.len().min(self.symtab - self.pos);
                if let Err(e) = self.writer.write_all(&val[..take]) {
                    self.io_err = Some(e);
                    self.pos += val.len();
                    return;
                }
                self.pos += take;
                val = &val[take..];
            } else {
                self.tail.extend_from_slice(val);
                self.pos += val.len();
                break;
            }
        }
    }
}

/// `__CxxFrameHandler3`, the handler of functions with C++ EH tables.
fn cxx_frame_handler(obj: &mut Object<'_>, decls: &ModuleDecls, syms: &mut Symbols<'_>, slot: &mut Option<SymbolId>) -> SymbolId {
    *slot.get_or_insert_with(|| {
        if let Some(id) = decls.func_by_name("__CxxFrameHandler3") {
            return syms.func(obj, id);
        }
        obj.add_symbol(Symbol {
            name: b"__CxxFrameHandler3".to_vec(), value: 0, size: 0, kind: SymbolKind::Text,
            scope: SymbolScope::Linkage, weak: false, section: SymbolSection::Undefined, flags: SymbolFlags::None,
        })
    })
}

/// What a 32-bit image-relative word of the C++ EH tables points to.
#[derive(Debug, PartialEq)]
enum Rva {
    /// An offset in the tables themselves.
    Xdata(u64),
    /// An offset in the function's code.
    Code(u32),
    Data(DataId),
}

/// The `FuncInfo` of `info` and the tables it points to, laid out as by
/// MSVC and LLVM (`FuncInfo`, `UnwindMapEntry`s, `TryBlockMapEntry`s, the
/// `HandlerType`s of each try block, `IPtoStateMapEntry`s), and the
/// image-relative words to relocate: `(offset, target)`.
fn cxx_tables(info: &CxxFuncInfo) -> (Vec<u8>, Vec<(u64, Rva)>) {
    const FUNC_INFO: u64 = 40;
    let unwind_map = FUNC_INFO;
    let try_map = unwind_map + 8 * info.unwind_map.len() as u64;
    let handlers = try_map + 20 * info.try_blocks.len() as u64;
    let ip_to_state = handlers + 20 * info.try_blocks.iter().map(|t| t.handlers.len() as u64).sum::<u64>();
    let mut bytes = Vec::new();
    let mut relocs = Vec::new();
    let word = |bytes: &mut Vec<u8>, w: u32| bytes.extend_from_slice(&w.to_le_bytes());
    let rva = |bytes: &mut Vec<u8>, relocs: &mut Vec<(u64, Rva)>, target: Option<Rva>| {
        if let Some(target) = target {
            relocs.push((bytes.len() as u64, target));
        }
        bytes.extend_from_slice(&[0; 4]);
    };
    let nonempty = |n: usize, at: u64| (n != 0).then_some(Rva::Xdata(at));
    word(&mut bytes, 0x1993_0522); // magic
    word(&mut bytes, info.unwind_map.len() as u32); // maxState
    rva(&mut bytes, &mut relocs, nonempty(info.unwind_map.len(), unwind_map));
    word(&mut bytes, info.try_blocks.len() as u32);
    rva(&mut bytes, &mut relocs, nonempty(info.try_blocks.len(), try_map));
    word(&mut bytes, info.ip_to_state.len() as u32);
    rva(&mut bytes, &mut relocs, nonempty(info.ip_to_state.len(), ip_to_state));
    word(&mut bytes, info.unwind_help as u32);
    word(&mut bytes, 0); // pESTypeList
    word(&mut bytes, 1); // EHFlags: synchronous exceptions only
    for e in &info.unwind_map {
        word(&mut bytes, e.to_state as u32);
        rva(&mut bytes, &mut relocs, e.action.map(Rva::Code));
    }
    let mut at = handlers;
    for t in &info.try_blocks {
        for w in [t.try_low, t.try_high, t.catch_high] {
            word(&mut bytes, w as u32);
        }
        word(&mut bytes, t.handlers.len() as u32);
        rva(&mut bytes, &mut relocs, nonempty(t.handlers.len(), at));
        at += 20 * t.handlers.len() as u64;
    }
    for h in info.try_blocks.iter().flat_map(|t| &t.handlers) {
        word(&mut bytes, h.adjectives);
        rva(&mut bytes, &mut relocs, h.type_descriptor.map(Rva::Data));
        word(&mut bytes, h.catch_obj as u32);
        rva(&mut bytes, &mut relocs, Some(Rva::Code(h.handler)));
        word(&mut bytes, h.frame);
    }
    for &(ip, state) in &info.ip_to_state {
        rva(&mut bytes, &mut relocs, Some(Rva::Code(ip)));
        word(&mut bytes, state as u32);
    }
    debug_assert_eq!(bytes.len() as u64, at + 8 * info.ip_to_state.len() as u64);
    (bytes, relocs)
}

/// Whether `r` is a plain version-1 Win64 `UNWIND_INFO` (no flags set yet)
/// long enough for its declared unwind-code slots.
fn plain_x64_record(r: &[u8]) -> bool {
    r.len() >= 4 && r[0] == 1 && r.len() >= 4 + 2 * usize::from(r[2])
}

/// Rejects C++ EH tables that `__CxxFrameHandler3` would misread: states
/// that do not unwind towards -1, try blocks outside the states or
/// overlapping, handlers and cleanups that are not the start of a funclet
/// range of their kind, and an IP-to-state map that is not ordered or leaves
/// the code.
fn check_cxx(info: &CxxFuncInfo, code_len: usize, ranges: &[Win64Range]) -> Result<(), String> {
    let states = info.unwind_map.len() as i32;
    let funclet = |at: u32, handler: bool| ranges.iter().any(|r| r.start == at && r.handler == handler);
    for (state, e) in (0..).zip(&info.unwind_map) {
        if !(-1..state).contains(&e.to_state) {
            return Err(format!("C++ EH state {state} unwinds to state {}", e.to_state));
        }
        if let Some(action) = e.action && !funclet(action, false) {
            return Err(format!("C++ EH state {state}: cleanup at {action} is not the start of a cleanup funclet"));
        }
    }
    for t in &info.try_blocks {
        if !(0 <= t.try_low && t.try_low <= t.try_high && t.try_high < t.catch_high && t.catch_high < states) || t.handlers.is_empty() {
            return Err(format!("bad C++ EH try block {}..={} (catch {}, {} handlers)", t.try_low, t.try_high, t.catch_high, t.handlers.len()));
        }
        if let Some(h) = t.handlers.iter().find(|h| !funclet(h.handler, true)) {
            return Err(format!("C++ EH handler at {} is not the start of a catch funclet", h.handler));
        }
    }
    // The handler searches try blocks in order and takes the first match.
    for (i, a) in info.try_blocks.iter().enumerate() {
        for (j, b) in info.try_blocks.iter().enumerate().skip(i + 1) {
            let apart = a.catch_high < b.try_low || b.catch_high < a.try_low;
            let b_try = a.try_low <= b.try_low && b.catch_high <= a.try_high;
            let b_catch = a.try_high < b.try_low && b.catch_high <= a.catch_high;
            let a_try = b.try_low <= a.try_low && a.catch_high <= b.try_high;
            let a_catch = b.try_high < a.try_low && a.catch_high <= b.catch_high;
            if !(apart || b_try || b_catch || a_try || a_catch) {
                return Err(format!("C++ EH try blocks {i} and {j} overlap"));
            }
            if b_try {
                return Err(format!("C++ EH try block {j} is nested in try block {i} but comes after it"));
            }
            if a_catch {
                return Err(format!("C++ EH try block {i} is nested in the handlers of try block {j} but comes before it"));
            }
        }
    }
    let mut last = None;
    for &(ip, state) in &info.ip_to_state {
        if last.is_some_and(|l| ip <= l) || ip as usize >= code_len || !(-1..states).contains(&state) {
            return Err(format!("bad C++ EH IP-to-state entry {ip}: {state}"));
        }
        last = Some(ip);
    }
    Ok(())
}

/// The COFF relocation type for `kind` applied to the instruction `word`.
fn aarch64_reloc(kind: RelocKind, word: u32) -> Option<u16> {
    Some(match kind {
        RelocKind::Arm64Call26 => pe::IMAGE_REL_ARM64_BRANCH26,
        RelocKind::Arm64Page21 => pe::IMAGE_REL_ARM64_PAGEBASE_REL21,
        RelocKind::Arm64PageOff12 => {
            if word & 0x1f00_0000 == 0x1100_0000 {
                pe::IMAGE_REL_ARM64_PAGEOFFSET_12A
            } else if word & 0x3b00_0000 == 0x3900_0000 {
                pe::IMAGE_REL_ARM64_PAGEOFFSET_12L
            } else {
                return None;
            }
        }
        RelocKind::Arm64SecRelHigh12A => pe::IMAGE_REL_ARM64_SECREL_HIGH12A,
        RelocKind::Arm64SecRelLow12A => pe::IMAGE_REL_ARM64_SECREL_LOW12A,
        RelocKind::Abs64 => pe::IMAGE_REL_ARM64_ADDR64,
        // No GOT, no descriptors on COFF.
        _ => return None,
    })
}

/// Writes a relocation's addend into the instruction at `at`: the linker
/// reads the `adrp` immediate as a byte offset from the symbol, and adds
/// the 12-bit immediate of the `add` / load / store to the symbol's page
/// offset.
fn patch_addend(code: &mut [u8], at: usize, kind: RelocKind, addend: i64) -> Result<(), String> {
    let Some(bytes) = code.get_mut(at..at + 4) else { return Err("relocation outside the function".into()) };
    let mut word = u32::from_le_bytes((&*bytes).try_into().unwrap());
    match kind {
        RelocKind::Arm64Page21 => {
            if !(-(1 << 20)..(1 << 20)).contains(&addend) {
                return Err(format!("addend {addend} does not fit an adrp"));
            }
            let imm = addend as u32 & 0x1f_ffff;
            word = (word & !0x60ff_ffe0) | ((imm & 3) << 29) | ((imm >> 2) << 5);
        }
        RelocKind::Arm64PageOff12 if word & 0x1f00_0000 == 0x1100_0000 => {
            word = (word & !(0xfff << 10)) | ((addend as u32 & 0xfff) << 10);
        }
        RelocKind::Arm64PageOff12 if word & 0x3b00_0000 == 0x3900_0000 => {
            let mut scale = word >> 30;
            if word & 0x0480_0000 == 0x0480_0000 {
                scale += 4;
            }
            if addend & ((1 << scale) - 1) != 0 {
                return Err(format!("addend {addend} is not a multiple of the access size"));
            }
            word = (word & !(0xfff << 10)) | (((addend as u32 & 0xfff) >> scale) << 10);
        }
        _ => return Err(format!("addend on {kind:?} is not supported in COFF")),
    }
    bytes.copy_from_slice(&word.to_le_bytes());
    Ok(())
}

// ------------------------------------------------------------ .xdata

/// First register of each callee-saved pair, by compact-unwind bit: x19..x27
/// (unwind code register index = register - 19), d8..d14 (index = d - 8).
const PAIRS: [(u32, bool, u8); 9] = [
    (0x001, false, 0),
    (0x002, false, 2),
    (0x004, false, 4),
    (0x008, false, 6),
    (0x010, false, 8),
    (0x100, true, 0),
    (0x200, true, 2),
    (0x400, true, 4),
    (0x800, true, 6),
];

/// The `.xdata` record of an AArch64 function, from the frame description
/// in its compact unwind encoding (`None`: a leaf that keeps `lr` and `sp`,
/// which needs no record). With `ms_frame` the backend's prologue is
///
/// ```text
///   stp  a_n, b_n, [sp, #-(16 + cs + home)]!  // fp/lr if there are no pairs
///   stp  a_k, b_k, [sp, #cs - 16(k+1)]    // remaining pairs, k = 0..n-1
///   stp  x29, x30, [sp, #cs]
///   add  x29, sp, #cs                     // mov x29, sp when cs = 0
/// ```
///
/// The optional 64-byte home area holds the incoming variadic registers.
/// Its size only changes the first pre-indexed save. There is
/// one unwind code per instruction. What follows (`sub sp`, stack probes,
/// realignment) needs no code: unwinding restores `sp` from `x29`.
/// Epilogues use one code per restore instruction, in machine-code order.
fn xdata(enc: u32, code_len: usize, varargs_home: bool, reset_sp: bool, epilogues: &[u32]) -> Result<Option<Vec<u8>>, String> {
    match enc & 0x0f00_0000 {
        0x0200_0000 if enc & 0x00ff_f000 == 0 => return Ok(None),
        0x0400_0000 => {}
        _ => return Err(format!("unwind encoding {enc:#x} has no Windows form")),
    }
    let words = code_len / 4;
    if words >= 1 << 18 {
        return Err("function too large for one unwind record".into());
    }
    let pairs: Vec<(bool, u8)> = PAIRS.iter().filter(|(bit, ..)| enc & bit != 0).map(|&(_, fp, x)| (fp, x)).collect();
    let n = pairs.len() as u32;
    let cs = 16 * n;
    let allocation = 16 + cs + if varargs_home { 64 } else { 0 };
    // Codes in prologue order, reversed at the end.
    let mut prologue: Vec<Vec<u8>> = Vec::new();
    let pair = |(fp, x): (bool, u8), pre: bool, z: u32| -> Vec<u8> {
        // save_regp 110010xx xxzzzzzz / save_regp_x 110011xx xxzzzzzz
        // save_fregp 1101100x xxzzzzzz / save_fregp_x 1101101x xxzzzzzz
        let op = match (fp, pre) {
            (false, false) => 0xC8,
            (false, true) => 0xCC,
            (true, false) => 0xD8,
            (true, true) => 0xDA,
        };
        vec![op | (x >> 2), ((x & 3) << 6) | z as u8]
    };
    if n == 0 {
        prologue.push(vec![0x80 | (allocation / 8 - 1) as u8]); // save_fplr_x
    } else {
        prologue.push(pair(pairs[n as usize - 1], true, allocation / 8 - 1));
        for k in 0..n - 1 {
            prologue.push(pair(pairs[k as usize], false, (cs - 16 * (k + 1)) / 8));
        }
        prologue.push(vec![0x40 | (cs / 8) as u8]); // save_fplr: [sp, #cs]
    }
    prologue.push(if cs == 0 { vec![0xE1] } else { vec![0xE2, (cs / 8) as u8] }); // set_fp / add_fp
    let mut codes: Vec<u8> = prologue.iter().rev().flatten().copied().collect();
    codes.push(0xE4); // end (ret or tail branch)
    let mut ep_index = 0;
    if !epilogues.is_empty() {
        // restore_frame loads fp/lr first, then the regular pairs in
        // their storage order, then the pair that advances sp.
        let mut ep = Vec::new();
        if reset_sp {
            ep.extend_from_slice(prologue.last().unwrap());
        }
        if n > 0 {
            ep.extend_from_slice(&prologue[n as usize]); // fp/lr
            for code in &prologue[1..n as usize] {
                ep.extend_from_slice(code);
            }
        }
        ep.extend_from_slice(&prologue[0]); // post-indexed pair
        ep.push(0xE4);
        ep_index = codes.windows(ep.len()).position(|s| s == ep).unwrap_or_else(|| {
            let at = codes.len();
            codes.extend_from_slice(&ep);
            at
        }) as u32;
    }
    while codes.len() % 4 != 0 {
        codes.push(0xE3); // nop
    }
    let count = u16::try_from(epilogues.len()).map_err(|_| "too many epilogues for one unwind record")? as u32;
    let code_words = codes.len() as u32 / 4;
    let mut out = Vec::new();
    if count <= 31 && code_words <= 31 {
        out.extend_from_slice(&(words as u32 | count << 22 | code_words << 27).to_le_bytes());
    } else {
        out.extend_from_slice(&(words as u32).to_le_bytes());
        out.extend_from_slice(&(count | code_words << 16).to_le_bytes());
    }
    for &start in epilogues {
        out.extend_from_slice(&((start / 4) | (ep_index << 22)).to_le_bytes());
    }
    out.extend_from_slice(&codes);
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{TempDir, arm_ret, cstr_at, find_sysroot_tool, reloc, sec_relocs, u32s, words, write_obj};
    use forge_codegen::{RelocKind as K, RelocTarget};
    use object::{Object as _, ObjectComdat as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags as RF};

    const MSVC: &str = "x86_64-pc-windows-msvc";
    const GNU: &str = "x86_64-pc-windows-gnu";
    const ARM64: &str = "aarch64-pc-windows-msvc";

    fn coff_relocs<'a>(obj: &'a object::File<'a>, sec: &str) -> Vec<(u64, u16, String)> {
        sec_relocs(obj, &obj.section_by_name(sec).unwrap()).into_iter().map(|(o, fl, n, _)| {
            let RF::Coff { typ } = fl else { panic!() };
            (o, typ, n)
        }).collect()
    }

    fn cxx_function(m: &mut forge_ir::Module) -> (FuncId, CompiledFunction) {
        use forge_codegen::{CxxHandler, CxxTryBlock, CxxUnwindEntry};
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let ty = m.declare_data("rust_panic_type", Linkage::Import, DataKind::ReadOnly);
        let funclet = vec![1, 6, 2, 0, 6, 0x32, 1, 0x50];
        let range = |start, end, handler| Win64Range { start, end, record: funclet.clone(), handler };
        let h = |adjectives, type_descriptor, catch_obj| CxxHandler { adjectives, type_descriptor, catch_obj, handler: 44, frame: 56 };
        let cxx = CxxFuncInfo {
            unwind_map: vec![CxxUnwindEntry { to_state: -1, action: None }, CxxUnwindEntry { to_state: -1, action: None }, CxxUnwindEntry { to_state: -1, action: Some(32) }],
            try_blocks: vec![CxxTryBlock { try_low: 0, try_high: 0, catch_high: 1, handlers: vec![h(8, Some(ty), 80), h(64, None, 0)] }],
            ip_to_state: vec![(0, -1), (8, 0), (14, 2), (20, -1), (44, 1)],
            unwind_help: 72,
        };
        let body = CompiledFunction {
            code: vec![0x90; 64],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 4, 1, 0, 4, 0x42, 0, 0], code_len: 32, ranges: vec![range(32, 44, false), range(44, 60, true)], cxx: Some(Box::new(cxx)) },
            ..Default::default()
        };
        (f, body)
    }

    #[test]
    fn amd64_unwind_handlers_ranges_and_cxx_tables() {
        // 1. Section addends + MinGW LSDA handler + shared exception records.
        let mut m = forge_ir::Module::new();
        let (f, ext) = (m.declare_func("f", Default::default(), Linkage::Export), m.declare_func("ext", Default::default(), Linkage::Import));
        let tls = m.declare_data("tls_var", Linkage::Import, DataKind::ThreadLocal);
        let body = CompiledFunction {
            code: vec![0; 16], align: 16,
            relocs: vec![reloc(1, K::X86CallPc32, RelocTarget::Func(ext), 0), reloc(8, K::X86SecRel32, RelocTarget::Data(tls), 24)],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 1, 1, 0, 1, 0x50, 0, 0], code_len: 13, ranges: vec![], cxx: None },
            lsda: vec![0xff, 0xff, 1, 0], ..Default::default()
        };
        let bytes = write_obj(GNU, &m.decls, &[(f, body.clone())], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(coff_relocs(&obj, ".text"), [(1, pe::IMAGE_REL_AMD64_REL32, "ext".into()), (8, pe::IMAGE_REL_AMD64_SECREL, "tls_var".into())]);
        assert_eq!(&obj.section_by_name(".text").unwrap().data().unwrap()[8..12], &24u32.to_le_bytes());
        assert_eq!(coff_relocs(&obj, ".pdata"), [(0, pe::IMAGE_REL_AMD64_ADDR32NB, "f".into()), (4, pe::IMAGE_REL_AMD64_ADDR32NB, "f".into()), (8, pe::IMAGE_REL_AMD64_ADDR32NB, ".xdata".into())]);
        assert_eq!(&obj.section_by_name(".pdata").unwrap().data().unwrap()[4..8], &13u32.to_le_bytes());
        assert_eq!(coff_relocs(&obj, ".xdata"), [(8, pe::IMAGE_REL_AMD64_ADDR32NB, "rust_eh_personality".into())]);
        assert_eq!(obj.section_by_name(".xdata").unwrap().data().unwrap()[0], 1 | (3 << 3));
        // MSVC rejects Itanium LSDA.
        assert!(write_obj(MSVC, &m.decls, &[(f, body)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap_err().0.contains("__CxxFrameHandler3"));

        // Shared MinGW exception records deduplicate equal (record, lsda) pairs.
        let mut m = forge_ir::Module::new();
        let funcs: Vec<_> = [("a", 4), ("b", 4), ("c", 8)].into_iter().map(|(n, pad)| {
            (m.declare_func(n, Default::default(), Linkage::Export), CompiledFunction {
                code: vec![0x90; 12],
                unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 12, ranges: vec![], cxx: None },
                lsda: forge_codegen::build_lsda(&mut [forge_codegen::CallSite { start: 0, len: 4, pad, catch: false }], 12),
                ..Default::default()
            })
        }).collect();
        let bytes = write_obj(GNU, &m.decls, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let recs: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".pdata")).map(|s| {
            let object::RelocationTarget::Symbol(id) = s.relocations().find(|&(o, _)| o == 8).unwrap().1.target() else { panic!() };
            obj.symbol_by_index(id).unwrap().section_index().unwrap()
        }).collect();
        assert!(recs.len() == 3 && recs[0] == recs[1] && recs[0] != recs[2]);

        // 2. Further Win64 unwind ranges + bounds validation.
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let funclet = vec![1, 6, 2, 0, 6, 0x32, 1, 0x50];
        let range = |s, e| Win64Range { start: s, end: e, record: funclet.clone(), handler: false };
        let body = CompiledFunction { code: vec![0x90; 48], unwind: UnwindInfo::WindowsX64 { record: vec![1, 4, 1, 0, 4, 0x42, 0, 0], code_len: 16, ranges: vec![range(16, 30), range(30, 40)], cxx: None }, ..Default::default() };
        let bytes = write_obj(MSVC, &m.decls, &[(f, body.clone())], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(u32s(obj.section_by_name(".pdata").unwrap().data().unwrap()), [0, 16, 0, 16, 30, 8, 30, 40, 8]);
        assert_eq!(obj.section_by_name(".xdata").unwrap().data().unwrap(), [vec![1, 4, 1, 0, 4, 0x42, 0, 0], funclet.clone()].concat());
        for bad_ranges in [vec![range(8, 30)], vec![range(30, 40), range(16, 30)], vec![range(16, 16)], vec![range(40, 49)]] {
            let mut bad = body.clone();
            let UnwindInfo::WindowsX64 { ranges, .. } = &mut bad.unwind else { unreachable!() };
            *ranges = bad_ranges;
            assert!(write_obj(MSVC, &m.decls, &[(f, bad)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap_err().0.contains("unwind range"));
        }

        // 3. C++ EH tables (`FuncInfo`) layout + validation + non-splitting with plain functions + malformed records.
        let mut m = forge_ir::Module::new();
        let (f, cxx_body) = cxx_function(&mut m);
        let bytes = write_obj(MSVC, &m.decls, &[(f, cxx_body.clone())], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let xdata = obj.section_by_name(".xdata").unwrap().data().unwrap();
        let rvas: Vec<_> = coff_relocs(&obj, ".xdata").into_iter().map(|(o, t, n)| { assert_eq!(t, pe::IMAGE_REL_AMD64_ADDR32NB); (o, n, u32::from_le_bytes(xdata[o as usize..o as usize + 4].try_into().unwrap())) }).collect();
        assert_eq!((&xdata[..8], &xdata[16..24], &xdata[24..32]), (&[0x19, 4, 1, 0, 4, 0x42, 0, 0][..], &[1, 6, 2, 0, 6, 0x32, 1, 0x50][..], &[0x19, 6, 2, 0, 6, 0x32, 1, 0x50][..]));
        assert_eq!(rvas.iter().map(|(o, n, w)| (*o, n.as_str(), *w)).collect::<Vec<_>>(), [
            (8, "__CxxFrameHandler3", 0), (32, "__CxxFrameHandler3", 0), (12, ".xdata", 40), (36, ".xdata", 40),
            (48, ".xdata", 80), (56, ".xdata", 104), (64, ".xdata", 164), (100, "f", 32), (120, ".xdata", 124),
            (128, "rust_panic_type", 0), (136, "f", 44), (156, "f", 44), (164, "f", 0), (172, "f", 8), (180, "f", 14), (188, "f", 20), (196, "f", 44),
        ]);
        let words_i32: Vec<i32> = xdata[40..].chunks_exact(4).map(|w| i32::from_le_bytes(w.try_into().unwrap())).collect();
        assert_eq!(words_i32, [0x1993_0522, 3, 80, 1, 104, 5, 164, 72, 0, 1, -1, 0, -1, 0, -1, 32, 0, 0, 1, 2, 124, 8, 0, 80, 44, 56, 64, 0, 0, 44, 56, 0, -1, 8, 0, 14, 2, 20, -1, 44, 1]);
        assert_eq!(u32s(obj.section_by_name(".pdata").unwrap().data().unwrap()), [0, 32, 0, 32, 44, 16, 44, 60, 24]);

        // Plain function sharing the same Win64 record as a C++ EH parent keeps its .xdata in its own COMDAT.
        let plain = m.declare_func("plain", Default::default(), Linkage::Export);
        let plain_body = CompiledFunction { code: vec![0x90; 16], unwind: UnwindInfo::WindowsX64 { record: vec![1, 4, 1, 0, 4, 0x42, 0, 0], code_len: 16, ranges: vec![], cxx: None }, ..Default::default() };
        let bytes = write_obj(MSVC, &m.decls, &[(f, cxx_body.clone()), (plain, plain_body)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(!obj.symbols().any(|s| s.name().is_ok_and(|n| n.starts_with(".Lu"))));

        // C++ EH invariant checks + malformed unwind records.
        use forge_codegen::{CxxHandler, CxxTryBlock, CxxUnwindEntry};
        let check = |t: &str, ch: &dyn Fn(&mut Vec<Win64Range>, &mut CxxFuncInfo)| {
            let mut bad = cxx_body.clone();
            let UnwindInfo::WindowsX64 { ranges, cxx: Some(cxx), .. } = &mut bad.unwind else { unreachable!() };
            ch(ranges, cxx);
            if cxx.unwind_map.is_empty() { let UnwindInfo::WindowsX64 { cxx, .. } = &mut bad.unwind else { unreachable!() }; *cxx = None; }
            write_obj(t, &m.decls, &[(f, bad)], &ObjectOptions { unwind_info: true, ..Default::default() }).map(|_| ()).map_err(|e| e.0)
        };
        let nested = |tl, th, ch| CxxTryBlock { try_low: tl, try_high: th, catch_high: ch, handlers: vec![CxxHandler { adjectives: 64, type_descriptor: None, catch_obj: 0, handler: 44, frame: 56 }] };
        let six = |c: &mut CxxFuncInfo| c.unwind_map = vec![CxxUnwindEntry { to_state: -1, action: None }; 6];
        assert_eq!(check(MSVC, &|_, c| { six(c); c.try_blocks = vec![nested(1, 1, 2), nested(0, 2, 5), nested(4, 4, 5)]; }), Ok(()));
        let cases: [(&str, &dyn Fn(&mut Vec<Win64Range>, &mut CxxFuncInfo), &str); 11] = [
            (GNU, &|_, _| {}, "x86_64 MSVC"),
            (ARM64, &|_, _| {}, "x86_64 MSVC"),
            (MSVC, &|_, c| c.unwind_map[1].to_state = 1, "unwinds to state 1"),
            (MSVC, &|_, c| c.unwind_map[2].action = Some(44), "cleanup at 44"),
            (MSVC, &|r, _| r[1].handler = false, "handler at 44"),
            (MSVC, &|_, c| c.try_blocks[0].catch_high = 3, "bad C++ EH try block"),
            (MSVC, &|_, c| { six(c); c.try_blocks = vec![nested(0, 2, 5), nested(1, 1, 2)]; }, "comes after it"),
            (MSVC, &|_, c| { six(c); c.try_blocks = vec![nested(4, 4, 5), nested(0, 2, 5)]; }, "comes before it"),
            (MSVC, &|_, c| { six(c); c.try_blocks = vec![nested(0, 1, 2), nested(1, 2, 3)]; }, "overlap"),
            (MSVC, &|_, c| c.ip_to_state[2].0 = 8, "IP-to-state entry 8"),
            (MSVC, &|_, c| *c = CxxFuncInfo::default(), "no C++ EH tables"),
        ];
        for (t, ch, msg) in cases {
            assert!(check(t, ch).unwrap_err().contains(msg), "{msg}");
        }
        for rec in [vec![], vec![1, 0, 0], vec![1, 4, 2, 0, 4, 0x42], vec![0x19, 4, 1, 0, 4, 0x42, 0, 0]] {
            let mut bad = cxx_body.clone();
            let UnwindInfo::WindowsX64 { record, .. } = &mut bad.unwind else { unreachable!() };
            *record = rec.clone();
            assert!(write_obj(MSVC, &m.decls, &[(f, bad)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap_err().0.contains("malformed Win64"));
            let mut bad2 = cxx_body.clone();
            let UnwindInfo::WindowsX64 { ranges, .. } = &mut bad2.unwind else { unreachable!() };
            ranges[0].record = rec;
            assert!(write_obj(MSVC, &m.decls, &[(f, bad2)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap_err().0.contains("malformed Win64"));
        }
    }

    #[test]
    fn amd64_folding_packing_retention_groups_and_comdats() {
        // 1. Folded exports share code & unwind; keep_functions keeps them separate.
        let mut m = forge_ir::Module::new();
        let (first, alias, weak) = (m.declare_func("first", Default::default(), Linkage::Local), m.declare_func("alias", Default::default(), Linkage::Export), m.declare_func("weak", Default::default(), Linkage::Weak));
        let body = CompiledFunction { code: vec![0xc3], unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 1, ranges: vec![], cxx: None }, ..Default::default() };
        let funcs = [(first, body.clone()), (alias, body.clone()), (weak, body)];
        let opts = ObjectOptions { fold_identical: true, unwind_info: true, ..Default::default() };
        let obj_b = write_obj(GNU, &m.decls, &funcs, &opts).unwrap();
        let obj = object::File::parse(&*obj_b).unwrap();
        assert_eq!(obj.symbol_by_name("first").unwrap().section_index(), obj.symbol_by_name("alias").unwrap().section_index());
        assert_ne!(obj.symbol_by_name("first").unwrap().section_index(), obj.symbol_by_name("weak").unwrap().section_index());
        assert_eq!((obj.sections().filter(|s| s.name() == Ok(".pdata")).count(), obj.sections().filter(|s| s.name() == Ok(".xdata")).count()), (2, 1));
        let kf_b = write_obj(GNU, &m.decls, &funcs, &ObjectOptions { keep_functions: true, ..opts }).unwrap();
        assert_eq!(object::File::parse(&*kf_b).unwrap().sections().filter(|s| s.name() == Ok(".pdata")).count(), 3);

        // 2. Whole-program packed private functions keep their own .pdata ranges.
        let mut m = forge_ir::Module::new();
        m.decls.whole_program = true;
        let (first, second, alias, distinct) = (m.declare_func("first", Default::default(), Linkage::Local), m.declare_func("second", Default::default(), Linkage::Local), m.declare_func("alias", Default::default(), Linkage::Export), m.declare_func("distinct", Default::default(), Linkage::Export));
        let leaf = CompiledFunction { code: vec![0xc3], align: 4, unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 1, ranges: vec![], cxx: None }, ..Default::default() };
        let caller = CompiledFunction { code: vec![0xe8, 0, 0, 0, 0, 0xc3], relocs: vec![reloc(1, K::X86CallPc32, RelocTarget::Func(second), 0)], unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 6, ranges: vec![], cxx: None }, ..leaf.clone() };
        let bytes = write_obj(GNU, &m.decls, &[(first, caller.clone()), (second, leaf.clone()), (alias, caller), (distinct, CompiledFunction { code: vec![0xcc, 0xc3], ..leaf })], &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!((obj.symbol_by_name("first").unwrap().section_index(), obj.symbol_by_name("second").unwrap().address()), (obj.symbol_by_name("second").unwrap().section_index(), 8));
        assert_ne!(obj.symbol_by_name("first").unwrap().section_index(), obj.symbol_by_name("distinct").unwrap().section_index());
        let pdata = obj.sections().find(|s| s.name() == Ok(".pdata") && s.size() == 24).unwrap();
        let bounds: Vec<_> = pdata.relocations().filter(|(o, _)| o % 12 != 8).map(|(o, r)| {
            let object::RelocationTarget::Symbol(id) = r.target() else { panic!() };
            obj.symbol_by_index(id).unwrap().address() + u64::from(u32::from_le_bytes(pdata.data().unwrap()[o as usize..][..4].try_into().unwrap()))
        }).collect();
        assert_eq!(bounds, [0, 6, 8, 9]);

        // 3. Anonymous data COMDAT + retention groups pack only co-live constants.
        let m = forge_ir::parse::parse_module(
            "data @__forge_alloc.a local rodata align 1 = \"a\"\ndata @__forge_alloc.b local rodata align 1 = \"b\"\n\
             data @__forge_alloc.c local rodata align 1 = \"c\"\ndata @__forge_alloc.d local rodata align 1 = \"d\"\n\
             data @__forge_alloc.e local rodata align 1 = \"a\"\ndata @__forge_alloc.f local rodata align 1 = \"f\"\n\
             data @__forge_alloc.g local rodata align 1 = \"g\"\n\
             data @first export rodata align 8 zero 48 reloc 0 @__forge_alloc.a reloc 8 @__forge_alloc.b reloc 16 @__forge_alloc.c reloc 24 @__forge_alloc.f reloc 32 @__forge_alloc.g reloc 40 @__forge_alloc.g\n\
             data @second export rodata align 8 zero 24 reloc 0 @__forge_alloc.d reloc 8 @__forge_alloc.g reloc 16 @__forge_alloc.c\n\
             data @third export rodata align 8 zero 8 reloc 0 @__forge_alloc.e\n"
        ).unwrap();
        let bytes = write_obj(GNU, &m.decls, &[], &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let secs: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".rdata")).map(|s| s.data().unwrap()).collect();
        assert_eq!(secs, [b"a".as_slice(), b"bf", b"cg", b"d"]);
        assert!(obj.symbol_by_name("__forge_alloc.a").is_none());
        let first_sec = obj.section_by_name(".rdata$first").unwrap();
        assert_eq!(&first_sec.data().unwrap()[24..32], &1u64.to_le_bytes());
    }

    #[test]
    fn arm64_xdata_addends_sections_and_msvc_chkstk_tls_link_sections() {
        // 1. ARM64 .xdata (leaf, frame, saved pairs, variadic home, epilogue scopes, extended count, exception handler).
        assert_eq!(xdata(0x0200_0000, 8, false, false, &[]).unwrap(), None);
        assert_eq!(&xdata(0x0400_0000, 8, false, false, &[]).unwrap().unwrap()[4..], &[0xE1, 0x81, 0xE4, 0xE3]);
        assert_eq!(&xdata(0x0400_0101, 48, false, false, &[]).unwrap().unwrap()[4..], &[0xE2, 4, 0x44, 0xC8, 0x02, 0xDA, 0x05, 0xE4]);
        assert_eq!(&xdata(0x0400_0810, 48, false, false, &[]).unwrap().unwrap()[4..], &[0xE2, 4, 0x44, 0xCA, 0x02, 0xDB, 0x85, 0xE4]);
        assert!(xdata(0x0300_0000, 8, false, false, &[]).is_err());
        assert_eq!(&xdata(0x0400_0000, 64, true, true, &[48]).unwrap().unwrap()[8..], &[0xe1, 0x89, 0xe4, 0xe3]);
        assert_eq!(&xdata(0x0400_0001, 64, true, true, &[48]).unwrap().unwrap()[8..14], &[0xe2, 2, 0x42, 0xcc, 11, 0xe4]);
        let r = xdata(0x0400_0103, 320, false, false, &[80, 192]).unwrap().unwrap();
        let rw = u32s(&r);
        assert_eq!(((rw[0] >> 22) & 31, rw[1] & 0x3ffff, rw[2] & 0x3ffff, rw[1] >> 22 == rw[2] >> 22), (2, 20, 48, true));
        assert_eq!(&r[12 + (rw[1] >> 22) as usize..][..8], &[0x46, 0xc8, 4, 0xc8, 0x82, 0xda, 7, 0xe4]);
        let starts: Vec<_> = (0..40).map(|i| 16 + i * 12).collect();
        let rw = u32s(&xdata(0x0400_0000, 512, false, true, &starts).unwrap().unwrap());
        assert_eq!((rw[0], rw[1], rw[2], rw[41]), (128, 40 | (1 << 16), 4, starts[39] / 4));

        // ARM64 GNU LSDA sets X bit in .xdata header.
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("f", Default::default(), Linkage::Export);
        let cf = CompiledFunction { code: arm_ret(), align: 4, unwind: UnwindInfo::WindowsArm64 { frame: 0x0400_0000, varargs_home: false, reset_sp: false, epilogues: Vec::new().into() }, lsda: vec![0xff, 0xff, 1, 0], ..Default::default() };
        let bytes = write_obj("aarch64-pc-windows-gnu", &m.decls, &[(f, cf)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_ne!(u32s(obj.section_by_name(".xdata").unwrap().data().unwrap())[0] & (1 << 20), 0);

        // ARM64 instruction addend patching.
        let mut c = words(&[0x9000_0008, 0x9100_0108, 0xB940_0108]);
        patch_addend(&mut c, 0, K::Arm64Page21, 0x12345).unwrap();
        patch_addend(&mut c, 4, K::Arm64PageOff12, 0x12345).unwrap();
        patch_addend(&mut c, 8, K::Arm64PageOff12, 0x12348).unwrap();
        assert_eq!(u32s(&c), [0x9000_0008 | (1 << 29) | (0x48D1 << 5), 0x9100_0108 | (0x345 << 10), 0xB940_0108 | ((0x348 >> 2) << 10)]);
        assert!(patch_addend(&mut c, 0, K::Arm64Page21, 1 << 20).is_err() && patch_addend(&mut c, 0, K::Arm64Call26, 4).is_err());

        // ARM64 sections, symbols, relocations, TLS, unwind.
        let m = forge_ir::parse::parse_module("decl @ext() import\ndecl @unused() import\ndata @msg local rodata align 1 = \"hi\\00\"\ndata @tl hidden tls align 8 zero 8\ndata @tab hidden rodata align 8 zero 8 reloc 0 @g\nfunc @f() export {\nblock0:\n return\n}\nfunc @g() weak {\nblock0:\n return\n}\n").unwrap();
        let d = &m.decls;
        let f_cf = CompiledFunction {
            code: words(&[0x9400_0000, 0x9000_0000, 0x9100_0000, 0x9140_0200, 0x9100_0000, 0x1400_0000]),
            relocs: vec![
                reloc(0, K::Arm64Call26, RelocTarget::Func(d.func_by_name("ext").unwrap()), 0),
                reloc(4, K::Arm64Page21, RelocTarget::Data(d.data_by_name("msg").unwrap()), 2),
                reloc(8, K::Arm64PageOff12, RelocTarget::Data(d.data_by_name("msg").unwrap()), 2),
                reloc(12, K::Arm64SecRelHigh12A, RelocTarget::Data(d.data_by_name("tl").unwrap()), 0),
                reloc(16, K::Arm64SecRelLow12A, RelocTarget::Data(d.data_by_name("tl").unwrap()), 0),
                reloc(20, K::Arm64Call26, RelocTarget::Func(d.func_by_name("ext").unwrap()), 0),
            ],
            align: 4, unwind: UnwindInfo::CompactUnwind(0x0400_0001), ..Default::default()
        };
        let g_cf = CompiledFunction { code: arm_ret(), align: 4, unwind: UnwindInfo::CompactUnwind(0x0200_0000), ..Default::default() };
        let bytes = write_obj(ARM64, d, &[(d.func_by_name("f").unwrap(), f_cf), (d.func_by_name("g").unwrap(), g_cf)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        for want in [".text$f", ".text$g", ".rdata$msg", ".rdata$tab", ".tls$", ".xdata", ".pdata"] {
            assert!(obj.section_by_name(want).is_some(), "missing {want}");
        }
        assert!(obj.symbol_by_name("unused").is_none() && obj.symbol_by_name("ext").unwrap().is_undefined());
        assert_eq!(coff_relocs(&obj, ".text$f").iter().map(|(o, t, n)| (*o, *t, n.as_str())).collect::<Vec<_>>(), [
            (0, pe::IMAGE_REL_ARM64_BRANCH26, "ext"), (4, pe::IMAGE_REL_ARM64_PAGEBASE_REL21, "msg"), (8, pe::IMAGE_REL_ARM64_PAGEOFFSET_12A, "msg"),
            (12, pe::IMAGE_REL_ARM64_SECREL_HIGH12A, "tl"), (16, pe::IMAGE_REL_ARM64_SECREL_LOW12A, "tl"), (20, pe::IMAGE_REL_ARM64_BRANCH26, "ext"),
        ]);

        // AMD64 MSVC: __chkstk, _tls_index, .tls$, Abs64, verbatim \x01, #[used] /INCLUDE:, mixed link_section writability, .CRT$XCU.
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("\x01?run@Demo@@SAXXZ", Default::default(), Linkage::Export);
        let tl = m.declare_data("tl_var", Linkage::Local, DataKind::ThreadLocal);
        m.decls.define_data(tl, 8, 7u64.to_le_bytes().to_vec(), vec![]);
        for (name, kind, sec) in [("ro1", DataKind::ReadOnly, ".mysec"), ("rw1", DataKind::Writable, ".mysec"), ("z1", DataKind::Zeroed, ".myz")] {
            let id = m.declare_data(name, Linkage::Export, kind);
            m.decls.define_data(id, 4, vec![0; 4], vec![]);
            m.decls.datas[id.index()].section = Some(sec.into());
        }
        let crt = m.declare_data("crt_init", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(crt, 8, vec![0; 8], vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f), addend: 0 }]);
        m.decls.datas[crt.index()].section = Some(".CRT$XCU".into());
        for (name, linkage, used) in [("kept", Linkage::Export, true), ("a$b", Linkage::Export, true), ("hid", Linkage::Local, true)] {
            let d = m.declare_data(name, linkage, DataKind::ReadOnly);
            m.decls.define_data(d, 4, vec![1; 4], vec![]);
            m.decls.datas[d.index()].used = used;
        }
        let body = CompiledFunction {
            code: vec![0x90; 32], align: 16,
            relocs: vec![
                reloc(2, K::X86CallPc32, RelocTarget::LibCall(forge_codegen::LibCall::WinChkstkMsvc), 0),
                reloc(8, K::X86PcRel32, RelocTarget::LibCall(forge_codegen::LibCall::WinTlsIndex), 0),
                reloc(16, K::X86SecRel32, RelocTarget::Data(tl), 0),
                reloc(24, K::Abs64, RelocTarget::Data(crt), 0x1234),
            ],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 14, 3, 0, 14, 0x01, 0x04, 0x04, 1, 0x50, 0, 0], code_len: 32, ranges: vec![], cxx: None },
            ..Default::default()
        };
        let bytes = write_obj(MSVC, &m.decls, &[(f, body)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(obj.symbol_by_name("?run@Demo@@SAXXZ").is_some() && !obj.symbols().any(|s| s.name().is_ok_and(|n| n.contains('\x01'))));
        assert_eq!(coff_relocs(&obj, ".text").iter().map(|(o, t, n)| (*o, *t, n.as_str())).collect::<Vec<_>>(), [
            (2, pe::IMAGE_REL_AMD64_REL32, "__chkstk"), (8, pe::IMAGE_REL_AMD64_REL32, "_tls_index"),
            (16, pe::IMAGE_REL_AMD64_SECREL, "tl_var"), (24, pe::IMAGE_REL_AMD64_ADDR64, "crt_init"),
        ]);
        assert_eq!(u64::from_le_bytes(obj.section_by_name(".text").unwrap().data().unwrap()[24..32].try_into().unwrap()), 0x1234);
        assert_eq!(obj.section_by_name(".drectve").unwrap().data().unwrap(), b" /INCLUDE:kept /INCLUDE:\"a$b\"");
        let sec_flags = |n| match obj.section_by_name(n).unwrap().flags() { object::SectionFlags::Coff { characteristics } => characteristics, _ => panic!() };
        assert_ne!(sec_flags(".mysec") & pe::IMAGE_SCN_MEM_WRITE, 0);
        assert_ne!(sec_flags(".myz") & pe::IMAGE_SCN_MEM_WRITE, 0);
        assert_eq!(sec_flags(".CRT$XCU") & (pe::IMAGE_SCN_MEM_WRITE | pe::IMAGE_SCN_LNK_COMDAT), 0);
    }

    fn codeview_subsections(data: &[u8]) -> Vec<(u32, usize, &[u8])> {
        assert_eq!(data[..4], 4u32.to_le_bytes());
        let (mut out, mut at) = (Vec::new(), 4);
        while at < data.len() {
            let (kind, len) = (u32::from_le_bytes(data[at..at + 4].try_into().unwrap()), u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap()) as usize);
            out.push((kind, at + 8, &data[at + 8..at + 8 + len]));
            at = (at + 8 + len).next_multiple_of(4);
        }
        assert_eq!(at, data.len());
        out
    }

    fn codeview_symbols(sub: &[u8]) -> Vec<(u16, &[u8])> {
        let (mut out, mut rec) = (Vec::new(), 0);
        while rec < sub.len() {
            let len = u16::from_le_bytes([sub[rec], sub[rec + 1]]) as usize;
            assert_eq!((len + 2) % 4, 0);
            out.push((u16::from_le_bytes([sub[rec + 2], sub[rec + 3]]), &sub[rec + 4..rec + 2 + len]));
            rec += 2 + len;
        }
        out
    }

    fn codeview_types(tdata: &[u8]) -> Vec<(u32, u16, &[u8])> {
        assert_eq!(tdata[..4], 4u32.to_le_bytes());
        let (mut out, mut at, mut ti) = (Vec::new(), 4, 0x1000u32);
        while at < tdata.len() {
            let len = u16::from_le_bytes([tdata[at], tdata[at + 1]]) as usize;
            assert!(len <= 0xFF00 && (len + 2) % 4 == 0);
            out.push((ti, u16::from_le_bytes([tdata[at + 2], tdata[at + 3]]), &tdata[at + 4..at + 2 + len]));
            ti += 1;
            at += 2 + len;
        }
        assert_eq!(at, tdata.len());
        out
    }

    #[test]
    fn msvc_codeview_procs_lines_vars_truncation_and_funclets() {
        use forge_codegen::DebugFrameBase;
        use forge_ir::{DebugFunc, DebugInfo, DebugTypeKind, DebugVar};

        // 1. Procs, lines, weak section-symbol relocs, .debug$T dedup, no CodeView on GNU.
        let mut m = forge_ir::Module::new();
        let (f, g, w, u) = (m.declare_func("f", Default::default(), Linkage::Export), m.declare_func("g", Default::default(), Linkage::Local), m.declare_func("w", Default::default(), Linkage::Weak), m.declare_func("u", Default::default(), Linkage::Export));
        let dbg_f = |func, name: &str| DebugFunc { func, name: name.into(), linkage_name: String::new(), file: 0, line: 1 };
        m.decls.debug = Some(Box::new(DebugInfo {
            producer: "forge test".into(), name: "t".into(), comp_dir: r"D:\w".into(),
            files: vec!["src/t.rs".into(), r"C:\rust\core\src\fmt\mod.rs".into()],
            funcs: vec![dbg_f(f, "t::f"), dbg_f(g, "t::g<u8>"), dbg_f(w, "t::f")], ..Default::default()
        }));
        let mk = |n, lines| CompiledFunction { code: vec![0x90; n], lines, ..Default::default() };
        let funcs = [(f, mk(5, vec![(2, forge_ir::pack_loc(1, 3, 1))])), (g, mk(6, vec![])), (w, mk(7, vec![])), (u, mk(8, vec![]))];
        for (target, secrel, section) in [(MSVC, pe::IMAGE_REL_AMD64_SECREL, pe::IMAGE_REL_AMD64_SECTION), (ARM64, pe::IMAGE_REL_ARM64_SECREL, pe::IMAGE_REL_ARM64_SECTION)] {
            let bytes = write_obj(target, &m.decls, &funcs, &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let debug_s: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".debug$S")).collect();
            assert_eq!(debug_s.len(), 4);
            let subs = codeview_subsections(debug_s[0].data().unwrap());
            assert_eq!(subs.iter().map(|s| s.0).collect::<Vec<_>>(), [0xf1, 0xf3, 0xf4]);
            assert_eq!(subs[1].2, b"\0D:\\w\\src\\t.rs\0C:\\rust\\core\\src\\fmt\\mod.rs\0");
            assert_eq!(u32s(subs[2].2), [1, 0, 15, 0]);
            let mut procs = Vec::new();
            for sec in &debug_s[1..] {
                let subs = codeview_subsections(sec.data().unwrap());
                let recs = codeview_symbols(subs[0].2);
                let (kind, body) = recs[0];
                assert_eq!((recs.len(), recs[1].0), (2, 0x114f));
                let rels: Vec<_> = sec_relocs(&obj, sec).into_iter().map(|(o, fl, n, _)| { let RF::Coff { typ } = fl else { panic!() }; (o, typ, n) }).collect();
                let sym_n = rels[0].2.clone();
                let name = sym_n.strip_prefix(".text$").unwrap_or(&sym_n).to_string();
                assert_eq!(rels, [(44, secrel, sym_n.clone()), (48, section, sym_n.clone()), (subs[1].1 as u64, secrel, sym_n.clone()), (subs[1].1 as u64 + 4, section, sym_n)]);
                let key = if name == "w" { ".weak.w.default".to_string() } else { name.clone() };
                assert!(obj.comdats().any(|c| obj.symbol_by_index(c.symbol()).unwrap().name() == Ok(key.as_str()) && c.sections().any(|s| s == sec.index())));
                procs.push((name, kind, u32::from_le_bytes(body[12..16].try_into().unwrap()), u32::from_le_bytes(body[24..28].try_into().unwrap()), cstr_at(body, 35).to_string()));
            }
            assert_eq!(procs, [("f".into(), 0x1147, 5, 0x1002, "t::f".into()), ("g".into(), 0x1146, 6, 0x1003, "t::g<u8>".into()), ("w".into(), 0x1147, 7, 0x1002, "t::f".into())]);
            let fids: Vec<_> = codeview_types(obj.section_by_name(".debug$T").unwrap().data().unwrap()).into_iter().filter(|t| t.1 == 0x1601).map(|t| (t.0, cstr_at(t.2, 8).to_string())).collect();
            assert_eq!(fids, [(0x1002, "t::f".into()), (0x1003, "t::g<u8>".into())]);
        }
        assert!(object::File::parse(&*write_obj(GNU, &m.decls, &funcs, &ObjectOptions::default()).unwrap()).unwrap().sections().all(|s| !s.name().unwrap().starts_with(".debug")));

        // 2. Empty files omits DEBUG_S_FILECHKSMS (LNK4209); long & UTF-8 names truncate cleanly.
        let mut m = forge_ir::Module::new();
        let (f1, f2, f3) = (m.declare_func("a", Default::default(), Linkage::Export), m.declare_func("b", Default::default(), Linkage::Local), m.declare_func("c", Default::default(), Linkage::Export));
        let lp = "a".repeat(0xF000);
        let up = "z".repeat(0xEFFF);
        m.decls.debug = Some(Box::new(DebugInfo {
            producer: "forge".into(), name: "t".into(), comp_dir: r"D:\w".into(), files: vec![],
            funcs: vec![
                DebugFunc { func: f1, name: format!("{lp}_1_{}", "x".repeat(9000)), linkage_name: String::new(), file: 0, line: 1 },
                DebugFunc { func: f2, name: format!("{lp}_2_{}", "y".repeat(9000)), linkage_name: String::new(), file: 0, line: 1 },
                DebugFunc { func: f3, name: format!("{up}\u{1F980}{}", "w".repeat(9000)), linkage_name: String::new(), file: 0, line: 1 },
            ],
            ..Default::default()
        }));
        let bytes = write_obj(MSVC, &m.decls, &[(f1, mk(8, vec![])), (f2, mk(8, vec![])), (f3, mk(8, vec![]))], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(codeview_subsections(obj.section_by_name(".debug$S").unwrap().data().unwrap()).iter().map(|s| s.0).collect::<Vec<_>>(), [0xf1, 0xf3]);
        let fids: Vec<_> = codeview_types(obj.section_by_name(".debug$T").unwrap().data().unwrap()).into_iter().filter(|t| t.1 == 0x1601).map(|t| cstr_at(t.2, 8).to_string()).collect();
        assert_eq!(fids, [lp, up]);

        // 3. Locals, params, opaque LF_STRUCTURE types, chunked defranges (>0xf000), and funclet clamping.
        let mut m = forge_ir::Module::new();
        let (ffp, fsp, fdrop) = (m.declare_func("fp", Default::default(), Linkage::Export), m.declare_func("sp", Default::default(), Linkage::Local), m.declare_func("dr", Default::default(), Linkage::Export));
        let dv = |func, name: &str, tn: &str, sz, tk, arg, slot, offset| DebugVar { func, name: name.into(), type_name: tn.into(), type_size: sz, type_kind: tk, file: 0, line: 1, arg, slot: Some(slot), offset };
        m.decls.debug = Some(Box::new(DebugInfo {
            producer: "forge".into(), name: "v".into(), comp_dir: r"D:\w".into(), files: vec!["v.rs".into()],
            funcs: vec![dbg_f(ffp, "fp"), dbg_f(fsp, "sp"), dbg_f(fdrop, "dr")],
            vars: vec![
                dv(ffp, "a", "i32", 4, DebugTypeKind::Signed, true, 0, 0),
                dv(ffp, "st", "MyStruct", 24, DebugTypeKind::Composite, false, 1, 0),
                dv(fsp, "big", "BigBuf", 0x9000, DebugTypeKind::Composite, false, 0, 8),
                dv(fdrop, "x", "i64", 8, DebugTypeKind::Signed, true, 0, 0),
            ],
            ..Default::default()
        }));
        let cf_fp = CompiledFunction { code: vec![0x90; 32], debug_frame_base: DebugFrameBase::FramePointer, debug_slots: vec![(0, -16), (1, -64)], ..Default::default() };
        let cf_sp = CompiledFunction { code: vec![0x90; 0x12000], debug_frame_base: DebugFrameBase::StackPointer, debug_slots: vec![(0, 32)], ..Default::default() };
        let cf_dr = CompiledFunction {
            code: vec![0x90; 112], debug_frame_base: DebugFrameBase::FramePointer, debug_slots: vec![(0, -24)],
            unwind: UnwindInfo::WindowsX64 { record: vec![1, 4, 1, 0, 4, 0x42, 0, 0], code_len: 48, ranges: vec![Win64Range { start: 64, end: 112, record: vec![1, 4, 1, 0, 4, 0x42, 0, 0], handler: false }], cxx: Some(Box::new(CxxFuncInfo { unwind_map: vec![], try_blocks: vec![], ip_to_state: vec![(0, -1)], unwind_help: 32 })) },
            ..Default::default()
        };
        for (target, fp_reg, sp_reg) in [(MSVC, 0x014eu16, 0x014fu16), (ARM64, 0x004fu16, 0x0051u16)] {
            let funcs_slice = if target == MSVC { vec![(ffp, cf_fp.clone()), (fsp, cf_sp.clone()), (fdrop, cf_dr.clone())] } else { vec![(ffp, cf_fp.clone()), (fsp, cf_sp.clone())] };
            let bytes = write_obj(target, &m.decls, &funcs_slice, &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let structs: Vec<_> = codeview_types(obj.section_by_name(".debug$T").unwrap().data().unwrap()).into_iter().filter(|t| t.1 == 0x1505).collect();
            assert_eq!(structs.len(), 2);
            let ds: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".debug$S")).collect();
            let recs_fp = codeview_symbols(codeview_subsections(ds[1].data().unwrap())[0].2);
            assert_eq!((recs_fp[1].0, u32::from_le_bytes(recs_fp[1].1[0..4].try_into().unwrap())), (0x113e, 0x0074));
            assert_eq!((recs_fp[2].0, u16::from_le_bytes(recs_fp[2].1[0..2].try_into().unwrap()), i32::from_le_bytes(recs_fp[2].1[4..8].try_into().unwrap())), (0x1145, fp_reg, -16));
            let recs_sp = codeview_symbols(codeview_subsections(ds[2].data().unwrap())[0].2);
            assert_eq!(recs_sp.len(), 5);
            assert_eq!((u16::from_le_bytes(recs_sp[2].1[0..2].try_into().unwrap()), i32::from_le_bytes(recs_sp[2].1[4..8].try_into().unwrap()), u16::from_le_bytes(recs_sp[2].1[14..16].try_into().unwrap()), u16::from_le_bytes(recs_sp[3].1[14..16].try_into().unwrap())), (sp_reg, 40, 0xf000, 0x3000));
            if target == MSVC {
                let recs_dr = codeview_symbols(codeview_subsections(ds[3].data().unwrap())[0].2);
                assert_eq!((u32::from_le_bytes(recs_dr[0].1[12..16].try_into().unwrap()), u16::from_le_bytes(recs_dr[2].1[14..16].try_into().unwrap())), (112, 48));
            }
        }
    }

    fn assert_valid_pdata(bytes: &[u8]) -> usize {
        let obj = object::File::parse(bytes).unwrap();
        let amd64 = obj.architecture() == Architecture::X86_64;
        let (size, nb) = if amd64 { (12, pe::IMAGE_REL_AMD64_ADDR32NB) } else { (8, pe::IMAGE_REL_ARM64_ADDR32NB) };
        let mut entries = 0;
        for pdata in obj.sections().filter(|s| s.name() == Ok(".pdata")) {
            let data = pdata.data().unwrap();
            assert_eq!(data.len() % size, 0);
            let word = |at: u64| u64::from(u32::from_le_bytes(data[at as usize..][..4].try_into().unwrap()));
            let mut targets = std::collections::BTreeMap::new();
            for (at, r) in pdata.relocations() {
                assert_eq!(r.flags(), RF::Coff { typ: nb });
                let object::RelocationTarget::Symbol(s) = r.target() else { panic!() };
                let s = obj.symbol_by_index(s).unwrap();
                assert!(targets.insert(at, (s.section_index().unwrap(), s.address() + word(at))).is_none());
            }
            let (mut code, mut last_end) = (None, None);
            for at in (0..data.len() as u64).step_by(size) {
                let (sec, begin) = targets[&at];
                let text = obj.section_by_index(sec).unwrap();
                assert!(text.name().unwrap().starts_with(".text") && *code.get_or_insert(sec) == sec);
                let end = if amd64 { let (es, e) = targets[&(at + 4)]; assert_eq!(es, sec); e } else { begin + 4 };
                assert!(begin < end && end <= text.size() && last_end.is_none_or(|l| l <= begin));
                last_end = Some(end);
                entries += 1;
            }
        }
        entries
    }

    #[test]
    fn pdata_sorting_budget_overflow_function_sections_align_and_int3() {
        let hot_and_cold = |target: &str, n: usize, opts: &ObjectOptions| {
            let amd64 = target.starts_with("x86_64");
            let (mut m, mut entries) = (forge_ir::Module::new(), 0);
            let funcs: Vec<_> = (0..n).map(|i| {
                entries += 1;
                let (code, unwind) = if amd64 {
                    let rec = vec![1, 1, 1, 0, 1, 0x50, 0, 0];
                    let (mut code, mut ranges) = (vec![0x55, 0x5D, 0xC3], vec![]);
                    if i % 3 == 2 {
                        code.extend_from_slice(&[0xCC, 0x55, 0x5D, 0xC3]);
                        ranges.push(Win64Range { start: 4, end: 7, record: rec.clone(), handler: false });
                        entries += 1;
                    }
                    (code, UnwindInfo::WindowsX64 { record: rec, code_len: 3, ranges, cxx: None })
                } else {
                    ([arm_ret(), arm_ret()].concat(), UnwindInfo::CompactUnwind(0x0400_0000))
                };
                (m.declare_func(&format!("f{i}"), Default::default(), Linkage::Export), CompiledFunction { code, align: 16, unwind, cold: i % 3 == 1, ..Default::default() })
            }).collect();
            (write_obj(target, &m.decls, &funcs, opts).unwrap(), entries)
        };

        // Shared text sections (function_sections=false) & function_sections=true & section budget overflow.
        for target in [MSVC, GNU, ARM64] {
            let (bytes, entries) = hot_and_cold(target, 7, &ObjectOptions { unwind_info: true, function_sections: false, ..Default::default() });
            assert_eq!(assert_valid_pdata(&bytes), entries, "{target}");
            let obj = object::File::parse(&*bytes).unwrap();
            let cnt = |n| obj.sections().filter(|s| s.name() == Ok(n)).count();
            assert_eq!((cnt(".text"), cnt(".text$z"), cnt(".pdata")), (1, 1, 2), "{target}");
            let (bytes_fs, entries_fs) = hot_and_cold(target, 7, &ObjectOptions { unwind_info: true, ..Default::default() });
            assert_eq!(assert_valid_pdata(&bytes_fs), entries_fs, "{target}");
        }
        let n = MAX_SECTIONS / 3 + 1;
        for target in [MSVC, ARM64] {
            let (bytes, entries) = hot_and_cold(target, n, &ObjectOptions { unwind_info: true, ..Default::default() });
            assert!(object::File::parse(&*bytes).unwrap().sections().count() < 32 && assert_valid_pdata(&bytes) == entries);
        }

        // Function sections disabled shifts anon data addends + pads shared text with int3; align floor=1 on x86_64, 4 on arm64.
        let align_flag = |s: &object::Section<'_, '_>| match s.flags() { object::SectionFlags::Coff { characteristics } => characteristics & pe::IMAGE_SCN_ALIGN_MASK, _ => panic!() };
        let mut m = forge_ir::Module::default();
        let (f1, fc1, f16) = (m.declare_func("f1", Default::default(), Linkage::Export), m.declare_func("fc1", Default::default(), Linkage::Export), m.declare_func("f16", Default::default(), Linkage::Export));
        let funcs = [
            (f1, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 1, ..Default::default() }),
            (fc1, CompiledFunction { code: vec![0xC3], align: 1, cold: true, ..Default::default() }),
            (f16, CompiledFunction { code: vec![0xC3], align: 16, ..Default::default() }),
        ];
        for target in [MSVC, GNU] {
            let bytes = write_obj(target, &m.decls, &funcs, &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            for (n, al, fl) in [("f1", 1, pe::IMAGE_SCN_ALIGN_1BYTES), ("fc1", 1, pe::IMAGE_SCN_ALIGN_1BYTES), ("f16", 16, pe::IMAGE_SCN_ALIGN_16BYTES)] {
                let sec = obj.section_by_index(obj.symbol_by_name(n).unwrap().section_index().unwrap()).unwrap();
                assert_eq!((sec.align(), align_flag(&sec)), (al, fl), "{target} {n}");
            }
        }
        // Shared text with align 1 packs odd offsets; align 16 pads with int3.
        let bytes = write_obj(MSVC, &m.decls, &[(f1, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 1, unwind: UnwindInfo::WindowsX64 { record: vec![1, 4, 1, 0, 4, 0x42, 0, 0], code_len: 3, ranges: vec![], cxx: None }, ..Default::default() }), (f16, CompiledFunction { code: vec![0xC3], align: 16, ..Default::default() })], &ObjectOptions { unwind_info: true, function_sections: false, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let text = obj.section_by_name(".text").unwrap();
        assert_eq!((obj.symbol_by_name("f1").unwrap().address(), obj.symbol_by_name("f16").unwrap().address()), (0, 16));
        assert!(text.data().unwrap()[3..16].iter().all(|&b| b == 0xCC));

        let mut ma = forge_ir::Module::default();
        let a0 = ma.declare_func("a0", Default::default(), Linkage::Export);
        let a_obj_b = write_obj(ARM64, &ma.decls, &[(a0, CompiledFunction { code: arm_ret(), align: 1, ..Default::default() })], &ObjectOptions::default()).unwrap();
        let a_obj = object::File::parse(&*a_obj_b).unwrap();
        assert_eq!(a_obj.section_by_name(".text$a0").unwrap().align(), 4);
    }

    #[test]
    fn weak_symbols_comdats_unwind_and_lld_linking() {
        use forge_ir::unwind::MSVC_CATCH_TYPEINFO;
        use object::read::coff::{CoffFile, ImageSymbol as _};

        // 1. Weak functions, weak data, weak TLS, weak link_section, weak unwind section targets.
        for target in [MSVC, ARM64] {
            let mut m = forge_ir::Module::new();
            let s = m.declare_func("anchor", Default::default(), Linkage::Export);
            let w = m.declare_func("weak_fn", Default::default(), Linkage::Weak);
            let wd = m.declare_data("weak_data", Linkage::Weak, DataKind::Writable);
            m.decls.define_data(wd, 4, 1u32.to_le_bytes().to_vec(), vec![]);
            let wb = m.declare_data("weak_bss", Linkage::Weak, DataKind::Zeroed);
            m.decls.define_data(wb, 4, vec![0; 4], vec![]);
            let wt = m.declare_data("weak_tls", Linkage::Weak, DataKind::ThreadLocal);
            m.decls.define_data(wt, 4, 7u32.to_le_bytes().to_vec(), vec![]);
            let ws = m.declare_data("weak_sec", Linkage::Weak, DataKind::Writable);
            m.decls.define_data(ws, 4, 9u32.to_le_bytes().to_vec(), vec![]);
            m.decls.datas[ws.index()].section = Some(".mysec".into());
            let st = m.declare_data("strong_tls", Linkage::Export, DataKind::ThreadLocal);
            m.decls.define_data(st, 4, 5u32.to_le_bytes().to_vec(), vec![]);
            let info = m.declare_data(MSVC_CATCH_TYPEINFO, Linkage::Weak, DataKind::ReadOnly);
            m.decls.define_data(info, 8, vec![0; 16], vec![]);
            let body = if target == MSVC {
                CompiledFunction { code: vec![0x90, 0xc3], unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 2, ranges: vec![], cxx: None }, ..Default::default() }
            } else {
                CompiledFunction { code: words(&[0xD503_201F, 0xD65F_03C0]), unwind: UnwindInfo::CompactUnwind(0x0400_0001), ..Default::default() }
            };
            let bytes = write_obj(target, &m.decls, &[(s, body.clone()), (w, body)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let coff = CoffFile::<&[u8]>::parse(&*bytes).unwrap();
            let table = coff.coff_symbol_table();
            for (name, ty) in [("weak_fn", pe::IMAGE_SYM_DTYPE_FUNCTION), ("weak_data", pe::IMAGE_SYM_DTYPE_NULL), ("weak_bss", pe::IMAGE_SYM_DTYPE_NULL), ("weak_tls", pe::IMAGE_SYM_DTYPE_NULL), ("weak_sec", pe::IMAGE_SYM_DTYPE_NULL), (MSVC_CATCH_TYPEINFO, pe::IMAGE_SYM_DTYPE_NULL)] {
                let sym = obj.symbol_by_name(name).unwrap();
                assert!(sym.is_weak() && sym.section_index().is_none(), "{target} {name}");
                let aux = table.aux_weak_external(sym.index()).unwrap();
                let def = obj.symbol_by_index(aux.default_symbol()).unwrap();
                assert_eq!((def.name(), table.symbol(def.index()).unwrap().derived_type()), (Ok(format!(".weak.{name}.default").as_str()), ty));
                assert!(obj.comdats().any(|c| c.kind() == ComdatKind::Any && c.symbol() == def.index()));
            }
            // Weak unwind .pdata names section `.text$weak_fn`, not weak external `weak_fn`.
            let w_pdata: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".pdata")).flat_map(|s| sec_relocs(&obj, &s).into_iter().map(|r| r.2)).collect();
            assert!(w_pdata.iter().any(|t| t == ".text$weak_fn") && !w_pdata.iter().any(|t| t == "weak_fn"));
        }

        // MinGW keeps strong COMDAT symbol for weak functions.
        let mut m = forge_ir::Module::new();
        let w = m.declare_func("weak_fn", Default::default(), Linkage::Weak);
        let bytes = write_obj(GNU, &m.decls, &[(w, CompiledFunction { code: vec![0xc3], ..Default::default() })], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(!obj.symbol_by_name("weak_fn").unwrap().is_weak());

        // 2. Link-level verification with `rust-lld -flavor link` (and `llc` if installed).
        let Some(lld) = find_sysroot_tool("rust-lld", "") else { return };
        let link = |name: &str, objects: &[&[u8]], extra: &[&str]| -> Vec<u8> {
            let dir = TempDir::new(name);
            let out = dir.0.join("out.exe");
            let mut cmd = std::process::Command::new(&lld);
            cmd.args(["-flavor", "link", "/entry:main", "/subsystem:console", "/nodefaultlib"]).args(extra).arg(format!("/out:{}", out.display()));
            for (i, b) in objects.iter().enumerate() {
                let p = dir.0.join(format!("{i}.obj"));
                std::fs::write(&p, b).unwrap();
                cmd.arg(p);
            }
            let res = cmd.output().unwrap();
            assert!(res.status.success(), "{name}: {}", String::from_utf8_lossy(&res.stderr));
            std::fs::read(out).unwrap()
        };
        let caller = |target: &str, callees: &[&str]| {
            let (mut m, mut code, mut relocs) = (forge_ir::Module::new(), Vec::new(), Vec::new());
            let main = m.declare_func("main", Default::default(), Linkage::Export);
            for c in callees {
                let f = m.declare_func(c, Default::default(), Linkage::Import);
                relocs.push(reloc(code.len() as u32 + 1, K::X86CallPc32, RelocTarget::Func(f), 0));
                code.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
            }
            code.push(0xc3);
            write_obj(target, &m.decls, &[(main, CompiledFunction { code, relocs, ..Default::default() })], &ObjectOptions::default()).unwrap()
        };
        let returning = |target: &str, funcs: &[(&str, Linkage, u8)]| {
            let mut m = forge_ir::Module::new();
            let fs: Vec<_> = funcs.iter().map(|&(n, l, b)| (m.declare_func(n, Default::default(), l), CompiledFunction { code: vec![0xb8, b, 0, 0, 0, 0xc3], unwind: UnwindInfo::WindowsX64 { record: vec![1, 0, 0, 0], code_len: 6, ranges: vec![], cxx: None }, ..Default::default() })).collect();
            write_obj(target, &m.decls, &fs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap()
        };
        let inspect = |image: &[u8], check_pdata: bool| -> (Vec<u8>, Vec<(u32, u32)>) {
            let obj = object::File::parse(image).unwrap();
            let base = obj.relative_address_base();
            let at = |va: u64, len: usize| {
                let s = obj.sections().find(|s| (s.address()..s.address() + s.size()).contains(&va)).unwrap();
                s.data().unwrap()[(va - s.address()) as usize..][..len].to_vec()
            };
            let (mut calls, mut pc) = (Vec::new(), obj.entry());
            let pdata = obj.section_by_name(".pdata").map(|s| u32s(s.data().unwrap())).unwrap_or_default();
            let entries: Vec<_> = pdata.chunks_exact(3).map(|e| (e[0], e[1])).collect();
            while at(pc, 1)[0] == 0xe8 {
                let to = (pc as i64 + 5 + i64::from(i32::from_le_bytes(at(pc + 1, 4).try_into().unwrap()))) as u64;
                let rva = (to - base) as u32;
                if check_pdata {
                    assert_eq!(entries.iter().filter(|e| e.0 == rva).collect::<Vec<_>>(), [&(rva, rva + 6)]);
                }
                calls.push(at(to + 1, 1)[0]);
                pc += 5;
            }
            (calls, entries)
        };

        let main = caller(MSVC, &["wf"]);
        let w1 = returning(MSVC, &[("a", Linkage::Export, 0x90), ("wf", Linkage::Weak, 1)]);
        let w2 = returning(MSVC, &[("b", Linkage::Export, 0x90), ("wf", Linkage::Weak, 3)]);
        let strong = returning(MSVC, &[("b", Linkage::Export, 0x90), ("wf", Linkage::Export, 2)]);
        for objs in [[&main[..], &w1, &strong], [&main[..], &strong, &w1]] {
            for extra in [&[][..], &["/opt:noref"]] {
                assert_eq!(inspect(&link("sw", &objs, extra), true).0, [2]);
            }
        }
        assert!(matches!(inspect(&link("ww", &[&main, &w1, &w2], &["/opt:noref"]), true).0[..], [1 | 3]));
        let m3 = caller(MSVC, &["wf", "wg", "wh"]);
        let d1 = returning(MSVC, &[("a", Linkage::Export, 0x90), ("wf", Linkage::Weak, 1), ("wg", Linkage::Weak, 2)]);
        let d2 = returning(MSVC, &[("b", Linkage::Export, 0x90), ("wf", Linkage::Weak, 3), ("wh", Linkage::Weak, 4)]);
        assert!(matches!(inspect(&link("wd", &[&m3, &d1, &d2], &["/opt:noref"]), true).0[..], [1 | 3, 2, 4]));
        // MinGW weak COMDAT linking.
        let gm = caller(GNU, &["wf"]);
        let gw1 = returning(GNU, &[("a", Linkage::Export, 0x90), ("wf", Linkage::Weak, 1)]);
        let gw2 = returning(GNU, &[("b", Linkage::Export, 0x90), ("wf", Linkage::Weak, 3)]);
        assert!(matches!(inspect(&link("gm", &[&gm, &gw1, &gw2], &["-lldmingw"]), true).0[..], [1 | 3]));
        // Weak data links once and yields to strong; unrelated entries in same section kept.
        let data_mod = |anchor: &str, linkage, val| {
            let mut m = forge_ir::Module::new();
            let f = m.declare_func(anchor, Default::default(), Linkage::Export);
            let d = m.declare_data(MSVC_CATCH_TYPEINFO, linkage, DataKind::ReadOnly);
            m.decls.define_data(d, 1, vec![val], vec![]);
            write_obj(MSVC, &m.decls, &[(f, CompiledFunction { code: vec![0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3], relocs: vec![reloc(3, K::X86PcRel32, RelocTarget::Data(d), 0)], ..Default::default() })], &ObjectOptions { function_sections: false, ..Default::default() }).unwrap()
        };
        let (da, db, ds) = (data_mod("main", Linkage::Weak, 1), data_mod("other", Linkage::Weak, 2), data_mod("strong", Linkage::Export, 3));
        let img = link("wds", &[&da, &db, &ds], &["/opt:ref"]);
        assert_eq!(object::File::parse(&*img).unwrap().section_by_name(".rdata").unwrap().data().unwrap(), [3]);
        if let Some(llc) = find_sysroot_tool("llc", "") {
            let dir = TempDir::new("llvm-weak");
            let (ll, obj) = (dir.0.join("odr.ll"), dir.0.join("odr.obj"));
            std::fs::write(&ll, format!("target triple = \"{MSVC}\"\n$wf = comdat any\ndefine linkonce_odr i32 @wf() comdat {{ ret i32 6 }}\n")).unwrap();
            assert!(std::process::Command::new(&llc).args(["-filetype=obj", "-o"]).arg(&obj).arg(&ll).output().unwrap().status.success());
            let llvm_obj = std::fs::read(&obj).unwrap();
            assert_eq!(inspect(&link("ll", &[&main, &w1, &llvm_obj], &[]), false).0, [6]);
        }
    }
}
