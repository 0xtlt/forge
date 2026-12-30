//! Mach-O (arm64 and x86-64) object writing on top of the `object` crate.

use forge_codegen::{ApplePlatform, Arch, CompiledFunction, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::{DataKind, FuncId, Linkage, ModuleDecls, Personality, Symbol as IrSymbol};
use object::write::{MachOBuildVersion, Object, Relocation, SectionId, StandardSection, StreamingBuffer, Symbol, SymbolId, SymbolSection, WritableBuffer};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationEncoding, RelocationFlags, RelocationKind, SectionKind, SymbolFlags,
    SymbolKind, SymbolScope, macho,
};
use rustc_hash::FxHashMap;

use crate::fold::{ANON_DATA_PREFIX, content_keys, data_rep_align, fold_identical_tagged, func_rep_props};
use crate::{ObjectError, ObjectOptions};

/// Whether the linker keeps one copy of the definition, C++'s way. (A Rust or
/// C `weak` definition is placed like any other one.)
fn coalesced(l: Linkage) -> bool {
    l.is_weak() && l != Linkage::Weak
}

fn scope_of(l: Linkage) -> (SymbolScope, bool) {
    match l {
        Linkage::Export | Linkage::Import => (SymbolScope::Dynamic, false),
        Linkage::Hidden => (SymbolScope::Linkage, false),
        Linkage::Local => (SymbolScope::Compilation, false),
        // (`N_WEAK_REF`: its address is null where the dynamic linker finds
        // no such symbol.)
        Linkage::WeakImport => (SymbolScope::Dynamic, true),
        l if l.is_hidden() => (SymbolScope::Linkage, true),
        _ => (SymbolScope::Dynamic, true),
    }
}

/// Mach-O relocation type of an x86-64 relocation kind.
fn x86_reloc_type(kind: RelocKind) -> Option<u8> {
    Some(match kind {
        RelocKind::X86CallPc32 => macho::X86_64_RELOC_BRANCH,
        RelocKind::X86PcRel32 => macho::X86_64_RELOC_SIGNED,
        RelocKind::X86GotPcRel32 => macho::X86_64_RELOC_GOT_LOAD,
        RelocKind::X86TlvPcRel32 => macho::X86_64_RELOC_TLV,
        _ => return None,
    })
}

/// `prefix` and 22 digits of 6 bits: the object's string table is sorted.
fn keyed_name(prefix: &[u8], key: u128) -> Vec<u8> {
    const DIGITS: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let mut name = Vec::with_capacity(prefix.len() + 22);
    name.extend_from_slice(prefix);
    name.extend((0..22).map(|n| DIGITS[(key >> (6 * n)) as usize & 63]));
    name
}

/// A `#[link_section]` of a data object: `SEG,sect[,type[,attrs[,stub]]]`.
struct SectionSpec {
    segment: Vec<u8>,
    name: Vec<u8>,
    flags: u32,
    zerofill: bool,
}

fn parse_section(spec: &str, data: &str) -> Result<SectionSpec, ObjectError> {
    let err = |msg: String| ObjectError(format!("link_section \"{spec}\" on `{data}`: {msg}"));
    let mut fields = spec.split(',').map(str::trim);
    let segment = fields.next().unwrap_or("");
    let Some(name) = fields.next() else {
        return Err(err("expected `segment,section`".to_string()));
    };
    for (what, s) in [("segment", segment), ("section", name)] {
        if s.is_empty() {
            return Err(err(format!("empty {what} name")));
        }
        if s.len() > 16 {
            return Err(err(format!("{what} name `{s}` is longer than 16 bytes")));
        }
    }
    let ty = fields.next().unwrap_or("");
    let attrs = fields.next().unwrap_or("");
    if fields.next().is_some_and(|s| !s.is_empty()) {
        return Err(err("a stub size is only valid for symbol stub sections, which are not supported".to_string()));
    }
    let ty = match ty {
        "" | "regular" => macho::S_REGULAR,
        "zerofill" => macho::S_ZEROFILL,
        "cstring_literals" => macho::S_CSTRING_LITERALS,
        "literal_pointers" => macho::S_LITERAL_POINTERS,
        "coalesced" => macho::S_COALESCED,
        "mod_init_funcs" => macho::S_MOD_INIT_FUNC_POINTERS,
        "interposing" => macho::S_INTERPOSING,
        t if t.starts_with("thread_local") => {
            return Err(err(format!("section type `{t}` is not supported for statics (use #[thread_local])")));
        }
        t => return Err(err(format!("unknown or unsupported section type `{t}`"))),
    };
    let mut flags = ty;
    for a in attrs.split('+').map(str::trim).filter(|a| !a.is_empty() && *a != "none") {
        flags |= match a {
            "no_dead_strip" => macho::S_ATTR_NO_DEAD_STRIP,
            "live_support" => macho::S_ATTR_LIVE_SUPPORT,
            "pure_instructions" => macho::S_ATTR_PURE_INSTRUCTIONS,
            "some_instructions" => macho::S_ATTR_SOME_INSTRUCTIONS,
            "strip_static_syms" => macho::S_ATTR_STRIP_STATIC_SYMS,
            "no_toc" => macho::S_ATTR_NO_TOC,
            "self_modifying_code" => macho::S_ATTR_SELF_MODIFYING_CODE,
            "debug" => macho::S_ATTR_DEBUG,
            "ext_reloc" => macho::S_ATTR_EXT_RELOC,
            "loc_reloc" => macho::S_ATTR_LOC_RELOC,
            a => return Err(err(format!("unknown section attribute `{a}`"))),
        };
    }
    Ok(SectionSpec {
        segment: segment.as_bytes().to_vec(),
        name: name.as_bytes().to_vec(),
        flags,
        zerofill: ty == macho::S_ZEROFILL,
    })
}

/// The `__TEXT,__const` section for constants of alignment `align`.
fn const_section(obj: &mut Object<'_>, secs: &mut Vec<(u64, SectionId)>, align: u64) -> SectionId {
    if let Some(s) = secs.iter().find(|s| s.0 == align) {
        return s.1;
    }
    let id = obj.add_section(b"__TEXT".to_vec(), b"__const".to_vec(), SectionKind::ReadOnlyData);
    secs.push((align, id));
    id
}

struct MachoBuilt<'a> {
    obj: Object<'a>,
    eh_pc_patches: Vec<(usize, [u8; 32], u64)>,
    eh_lsda_patches: Vec<(usize, u64)>,
}

fn build<'a>(
    triple: &Triple,
    decls: &'a ModuleDecls,
    funcs: &'a [(FuncId, CompiledFunction)],
    opts: &'a ObjectOptions,
) -> Result<MachoBuilt<'a>, ObjectError> {
    let x86 = triple.arch == Arch::X86_64;
    let arch = if x86 { Architecture::X86_64 } else { Architecture::Aarch64 };
    let min_func_align = crate::min_func_align(arch);
    let mut obj = Object::new(BinaryFormat::MachO, arch, Endianness::Little);
    obj.set_subsections_via_symbols();
    let mut bv = MachOBuildVersion::default();
    let platform = triple.apple_platform.ok_or_else(|| ObjectError(format!("missing Mach-O platform for {triple}")))?;
    bv.platform = match platform {
        ApplePlatform::MacOS => macho::PLATFORM_MACOS,
        ApplePlatform::MacCatalyst => macho::PLATFORM_MACCATALYST,
        ApplePlatform::IOS => macho::PLATFORM_IOS,
        ApplePlatform::IOSSimulator => macho::PLATFORM_IOSSIMULATOR,
        ApplePlatform::TvOS => macho::PLATFORM_TVOS,
        ApplePlatform::TvOSSimulator => macho::PLATFORM_TVOSSIMULATOR,
        ApplePlatform::VisionOS => macho::PLATFORM_XROS,
        ApplePlatform::VisionOSSimulator => macho::PLATFORM_XROSSIMULATOR,
        ApplePlatform::WatchOS => macho::PLATFORM_WATCHOS,
        ApplePlatform::WatchOSSimulator => macho::PLATFORM_WATCHOSSIMULATOR,
    };
    let (maj, min, patch) = triple.os_version.unwrap_or_else(|| platform.default_version(triple.arch));
    bv.minos = ((maj as u32) << 16) | ((min as u32) << 8) | patch as u32;
    // Relocatable objects do not use an SDK. ld records its SDK at final link.
    bv.sdk = 0;
    obj.set_macho_build_version(bv);

    let text = obj.section_id(StandardSection::Text);

    // Function symbols.
    let mut defined = vec![false; decls.funcs.len()];
    for (id, _) in funcs {
        if defined[id.index()] {
            return Err(ObjectError(format!("function {} compiled twice", decls.func(*id).name)));
        }
        defined[id.index()] = true;
    }
    let (fcanon, dcanon) = fold_identical_tagged(
        decls,
        funcs,
        opts.fold_identical,
        opts.keep_functions || !opts.function_section_names.is_empty(),
        &[],
        &[],
    );
    let (rep_func_align, rep_cold) = func_rep_props(funcs, &fcanon);
    let rep_data_align = data_rep_align(decls, &dcanon);
    let local_names = crate::local_names::local_names(decls, funcs, &fcanon);
    // A folded local function has no symbol of its own: references go to
    // its representative. Other folded functions are aliases of it.
    let mut folded_local = vec![FuncId::INVALID; decls.funcs.len()];
    for (k, (id, _)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 && decls.func(*id).linkage == Linkage::Local {
            folded_local[id.index()] = funcs[fcanon[k] as usize].0;
        }
    }
    // What a relocation of this object names. A declaration nothing here
    // refers to gets no undefined symbol: the linker would have to look
    // each one up, and a whole program declares every function of every
    // crate (carnet's bench: 340 000 such symbols, 75 MB of names, around
    // 9 500 functions).
    let mut used_f = vec![false; decls.funcs.len()];
    let mut used_d = vec![false; decls.datas.len()];
    // Only implicit runtime references look up their symbol by name.
    let mut runtime_names = FxHashMap::default();
    for p in Personality::ALL {
        runtime_names.insert(p.symbol(), None);
    }
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        // The type information objects of the LSDA's type table.
        for &(_, ty) in &cf.lsda_relocs {
            used_d[ty.index()] = true;
        }
        for r in &cf.relocs {
            match r.target {
                RelocTarget::Func(f) => used_f[f.index()] = true,
                RelocTarget::Data(d) => used_d[d.index()] = true,
                RelocTarget::LibCall(call) => {
                    runtime_names.insert(call.symbol_name(), None);
                }
                RelocTarget::WasmStackPointer | RelocTarget::WasmIndirectTable | RelocTarget::WasmType(_) | RelocTarget::WasmUmulhi64 | RelocTarget::WasmTlsBase | RelocTarget::WasmCppException => {}
            }
        }
    }
    for d in decls.datas.iter().filter(|d| !is_import(d)) {
        for r in &d.relocs {
            match r.target {
                IrSymbol::Func(f) => used_f[f.index()] = true,
                IrSymbol::Data(t) => used_d[t.index()] = true,
            }
        }
    }
    if let Some(p) = decls.personality {
        used_f[p.index()] = true;
    }
    let max_name_len = runtime_names.keys().map(|name| name.len()).max().unwrap();
    let mut record_name = |name: &str, sym: SymbolId| {
        if name.len() <= max_name_len && let Some(entry) = runtime_names.get_mut(name) {
            *entry = Some(sym);
        }
    };
    // Function symbol aliases. A declaration with the name of one is it.
    let mut alias_syms: Vec<SymbolId> = Vec::with_capacity(decls.func_aliases.len());
    let mut by_alias: FxHashMap<&str, SymbolId> = FxHashMap::default();
    for alias in &decls.func_aliases {
        let (scope, weak) = scope_of(alias.linkage);
        let (raw_name, verbatim) = crate::parse_symbol_name(&alias.name);
        let sym = obj.add_symbol(Symbol {
            name: if verbatim { Vec::new() } else { raw_name.as_bytes().to_vec() },
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        if verbatim {
            obj.symbol_mut(sym).name = raw_name.as_bytes().to_vec();
        }
        record_name(&alias.name, sym);
        by_alias.insert(&alias.name, sym);
        alias_syms.push(sym);
    }
    for name in &decls.undefined {
        if let Some(f) = decls.func_by_name(name) {
            used_f[f.index()] = true;
        } else if let Some(d) = decls.data_by_name(name) {
            used_d[d.index()] = true;
        } else {
            let (raw_name, verbatim) = crate::parse_symbol_name(name);
            let sym = obj.add_symbol(Symbol {
                name: if verbatim { Vec::new() } else { raw_name.as_bytes().to_vec() },
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            if verbatim {
                obj.symbol_mut(sym).name = raw_name.as_bytes().to_vec();
            }
            record_name(name, sym);
        }
    }
    let mut func_syms = Vec::with_capacity(decls.funcs.len());
    for (i, d) in decls.funcs.iter().enumerate() {
        if folded_local[i].is_valid() || !(defined[i] || used_f[i]) {
            func_syms.push(None);
            continue;
        }
        if !defined[i] && let Some(&sym) = by_alias.get(d.name.as_str()) {
            func_syms.push(Some(sym));
            continue;
        }
        let (scope, weak) = if defined[i] { scope_of(d.linkage) } else { (SymbolScope::Dynamic, d.linkage == Linkage::WeakImport) };
        // ld suffix-compresses the final string table. Put the slow-path
        // marker before the full Mach-O name so its source function can
        // refer to the same string. Keep debug and public names intact.
        let parent = d.name.strip_suffix(".slow").and_then(|p| {
            if defined[i]
                && decls.whole_program
                && decls.debug.is_none()
                && d.linkage == Linkage::Local
                && d.inline == forge_ir::InlineHint::Never
                // `<name>.cold.<N>` refers to the name as it is.
                && !local_names.is_split(FuncId::new(i))
            {
                decls.func_by_name(p).filter(|id| defined[id.index()]).map(|id| (p, id))
            } else {
                None
            }
        });
        let symbol_name = local_names.name(FuncId::new(i), d);
        let (raw_symbol_name, verbatim) = crate::parse_symbol_name(symbol_name);
        let linker_private = decls.debug.is_none() && crate::local_names::is_forwarder(d);
        let name = if linker_private || (verbatim && parent.is_none()) {
            Vec::new()
        } else {
            parent.map_or_else(|| raw_symbol_name.as_bytes().to_vec(), |(parent, parent_id)| {
                let parent = local_names.renamed(parent_id).unwrap_or(parent);
                let (parent_raw, parent_verbatim) = crate::parse_symbol_name(parent);
                if parent_verbatim {
                    format!("slow.{parent_raw}").into_bytes()
                } else {
                    format!("slow._{parent_raw}").into_bytes()
                }
            })
        };
        let sym = obj.add_symbol(Symbol {
            name,
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope,
            weak,
            section: SymbolSection::Undefined,
            // `.weak_def_can_be_hidden`: every object that uses an inline
            // function has it, so when no one looks at its address, the
            // linked image need not export it.
            // (`N_NO_DEAD_STRIP`: see the data symbols.)
            flags: if defined[i] && d.linkage == Linkage::OnceOdr && !d.addr_significant {
                SymbolFlags::MachO { n_desc: macho::N_WEAK_DEF | macho::N_WEAK_REF | if d.used { macho::N_NO_DEAD_STRIP } else { 0 } }
            } else if defined[i] && d.used {
                SymbolFlags::MachO { n_desc: macho::N_NO_DEAD_STRIP | if weak { macho::N_WEAK_DEF } else { 0 } }
            } else {
                SymbolFlags::None
            },
        });
        // Compiler-generated forwarding functions need atoms for dead
        // stripping but no additional name in the linked symbol table.
        if linker_private {
            let sname = &mut obj.symbol_mut(sym).name;
            sname.reserve_exact(2 + symbol_name.len());
            sname.extend_from_slice(b"l_");
            sname.extend_from_slice(symbol_name.as_bytes());
        } else if verbatim && parent.is_none() {
            // Verbatim `\x01` symbols bypass `object`'s automatic Mach-O `_` prefix.
            obj.symbol_mut(sym).name = raw_symbol_name.as_bytes().to_vec();
        }
        record_name(&d.name, sym);
        func_syms.push(Some(sym));
    }
    for (i, d) in decls.funcs.iter().enumerate() {
        let rep = folded_local[i];
        if rep.is_valid() {
            let sym = func_syms[rep.index()].expect("representative has a symbol");
            func_syms[i] = Some(sym);
            record_name(&d.name, sym);
        }
    }
    let func_sym = |f: FuncId| func_syms[f.index()].expect("a function that is defined or referenced has a symbol");
    // Data symbols. An anonymous constant with a content key is a weak
    // private-extern definition named after the key: the linker keeps one
    // copy of those of all the objects it links, and the `l` prefix
    // (linker-private) keeps the name out of the linked symbol table.
    let keys = if opts.fold_identical && std::env::var_os("FORGE_NO_CONST_KEYS").is_none() {
        content_keys(decls, &dcanon, &rep_data_align)
    } else {
        vec![None; decls.datas.len()]
    };
    let mut by_key: FxHashMap<u128, usize> = FxHashMap::with_capacity_and_hasher(decls.datas.len(), Default::default());
    // Not folded, but has the key of an earlier constant.
    let mut same_key = vec![false; decls.datas.len()];
    let alias_names: rustc_hash::FxHashSet<&str> = if decls.data_aliases.is_empty() {
        Default::default()
    } else {
        decls.data_aliases.iter().map(|a| a.name.as_str()).collect()
    };
    let mut image_info: Option<usize> = None;
    let merged_info = merged_image_info(decls);
    let mut data_sym: Vec<Option<SymbolId>> = Vec::with_capacity(decls.datas.len());
    for (i, d) in decls.datas.iter().enumerate() {
        if is_linker_option(d) || is_import(d) && (!used_d[i] || alias_names.contains(d.name.as_str())) {
            data_sym.push(None);
            continue;
        }
        let folded = dcanon[i] != i as u32;
        let first = if folded {
            Some(dcanon[i] as usize)
        } else if is_image_info(d) {
            image_info.replace(image_info.unwrap_or(i))
        } else {
            keys[i].and_then(|k| by_key.get(&k).copied())
        };
        if let Some(first) = first {
            same_key[i] = !folded;
            let sym = data_sym[first];
            if let Some(sym) = sym {
                record_name(&d.name, sym);
            }
            data_sym.push(sym);
            continue;
        }
        let tls = d.kind == DataKind::ThreadLocal;
        let (scope, weak) = scope_of(d.linkage);
        // Only shorten names local to this object. The weak content-key
        // names must also coalesce with constants from older objects.
        let local_suffix = if keys[i].is_none()
            && d.section.is_none()
            && d.linkage == Linkage::Local
            && d.kind == DataKind::ReadOnly
            && decls.debug.is_none()
        {
            d.name.strip_prefix(ANON_DATA_PREFIX)
        } else {
            None
        };
        let (raw_data_name, verbatim) = crate::parse_symbol_name(&d.name);
        // Nor does the linker merge a literal (a selector's name, say) with
        // another of the same contents when it has a name of its own.
        let literal = d.section.as_deref().is_some_and(|s| s.contains("cstring_literals") || s.contains("literal_pointers"));
        let anon_private = keys[i].is_none()
            && local_suffix.is_none()
            && d.linkage == Linkage::Local
            && if d.section.is_none() { d.name.starts_with(ANON_DATA_PREFIX) } else { literal && !verbatim };
        let sym = obj.add_symbol(Symbol {
            // add_symbol mangles and indexes nonempty names. Skip that work
            // when supplying a linker-private or verbatim `\x01` spelling below.
            name: if keys[i].is_some() || local_suffix.is_some() || anon_private || verbatim {
                Vec::new()
            } else {
                raw_data_name.as_bytes().to_vec()
            },
            value: 0,
            size: 0,
            kind: if tls { SymbolKind::Tls } else { SymbolKind::Data },
            scope,
            weak,
            section: SymbolSection::Undefined,
            // `#[used]`: ld64 keeps an atom that nothing references under
            // `-dead_strip` only when its symbol says so (LLVM sets the same
            // bit). The symbol is a definition, so a weak one is a weak
            // definition.
            flags: if d.used {
                SymbolFlags::MachO { n_desc: macho::N_NO_DEAD_STRIP | if weak { macho::N_WEAK_DEF } else { 0 } }
            } else {
                SymbolFlags::None
            },
        });
        if d.kind == DataKind::Common {
            // Mach-O describes tentative storage by an external N_UNDF
            // symbol with nonzero n_value and log2(alignment) in n_desc.
            let symbol = obj.symbol_mut(sym);
            symbol.value = d.bytes.len() as u64;
            let align = (d.align.trailing_zeros() as u16) << 8;
            symbol.flags = SymbolFlags::MachO {
                n_desc: align | if d.used { macho::N_NO_DEAD_STRIP } else { 0 },
            };
        }
        if let Some(k) = keys[i] {
            by_key.insert(k, i);
            let s = obj.symbol_mut(sym);
            s.name = keyed_name(b"l_forge.c.", k);
            s.scope = SymbolScope::Linkage;
            s.weak = true;
        } else if let Some(suffix) = local_suffix {
            let name = &mut obj.symbol_mut(sym).name;
            name.reserve_exact(3 + suffix.len());
            name.extend_from_slice(b"lA.");
            name.extend_from_slice(suffix.as_bytes());
        } else if anon_private {
            let name = &mut obj.symbol_mut(sym).name;
            name.reserve_exact(2 + d.name.len());
            name.extend_from_slice(b"l_");
            name.extend_from_slice(d.name.as_bytes());
        } else if verbatim {
            obj.symbol_mut(sym).name = raw_data_name.as_bytes().to_vec();
        }
        record_name(&d.name, sym);
        data_sym.push(Some(sym));
    }

    // Code. Build the `__text` (and optional `__text_cold`) buffers once with
    // exact pre-sized capacities instead of growing `object`'s internal buffers.
    // (The unwind entry of a function in `__text_cold` names its symbol, which
    // may be another object's when the linker drops this copy: a coalesced one
    // stays in `__text`.)
    let in_cold = |k: usize| rep_cold[k] && !coalesced(decls.func(funcs[k].0).linkage);
    let mut text_cap = 0usize;
    let mut text_align = u64::from(min_func_align);
    let mut cold_cap = 0usize;
    let mut cold_align = u64::from(min_func_align);
    let mut has_cold = false;
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] == k as u32 {
            let align = rep_func_align[k].max(min_func_align) as usize;
            let (cap, max_align) = if in_cold(k) {
                has_cold = true;
                (&mut cold_cap, &mut cold_align)
            } else {
                (&mut text_cap, &mut text_align)
            };
            let rem = *cap % align;
            if rem != 0 {
                *cap += align - rem;
            }
            *cap += cf.code.len().max(1);
            *max_align = (*max_align).max(align as u64);
        }
    }
    let text_cold = has_cold.then(|| {
        let s = obj.add_section(b"__TEXT".to_vec(), b"__text_cold".to_vec(), SectionKind::Text);
        obj.section_mut(s).flags = object::SectionFlags::MachO {
            flags: macho::S_REGULAR | macho::S_ATTR_PURE_INSTRUCTIONS | macho::S_ATTR_SOME_INSTRUCTIONS,
        };
        s
    });
    let mut text_data = Vec::with_capacity(text_cap);
    let mut cold_data = Vec::with_capacity(cold_cap);
    // (section, offset, code_len) per entry in `funcs`.
    let mut code_sections = FxHashMap::default();
    let mut func_loc: Vec<(SectionId, u64, u64)> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            let (sec, off, len) = func_loc[fcanon[k] as usize];
            if !folded_local[id.index()].is_valid() {
                obj.set_symbol_data(func_sym(*id), sec, off, len);
            }
            func_loc.push((sec, off, len));
            continue;
        }
        if let Some(spec) = opts.function_section_names.get(&decls.func(*id).name) {
            let s = parse_section(spec, &decls.func(*id).name)?;
            if s.flags & macho::SECTION_TYPE != macho::S_REGULAR {
                return Err(ObjectError(format!(
                    "function section {spec} must have regular type"
                )));
            }
            let flags = s.flags | macho::S_ATTR_PURE_INSTRUCTIONS | macho::S_ATTR_SOME_INSTRUCTIONS;
            let (sec, prior) =
                code_sections
                    .entry((s.segment, s.name))
                    .or_insert_with_key(|(seg, name)| {
                        let sec = obj.add_section(seg.clone(), name.clone(), SectionKind::Text);
                        (sec, 0)
                    });
            *prior |= flags;
            obj.section_mut(*sec).flags = object::SectionFlags::MachO { flags: *prior };
            let align = u64::from(rep_func_align[k].max(min_func_align));
            if x86 {
                crate::pad_x86_text(&mut obj, *sec, align);
            }
            let off = obj.append_section_data(*sec, &cf.code, align);
            obj.set_symbol_data(func_sym(*id), *sec, off, cf.code.len() as u64);
            func_loc.push((*sec, off, cf.code.len() as u64));
            continue;
        }
        let (sec, buf) = if in_cold(k) {
            (text_cold.unwrap(), &mut cold_data)
        } else {
            (text, &mut text_data)
        };
        let pad_byte = if x86 { 0xCC } else { 0 };
        let align = rep_func_align[k].max(min_func_align) as usize;
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), pad_byte);
        }
        let off = buf.len() as u64;
        // Each symbol needs a distinct subsection, even with no instructions.
        let len = cf.code.len().max(1);
        buf.extend_from_slice(&cf.code);
        buf.resize(off as usize + len, pad_byte);
        obj.set_symbol_data(func_sym(*id), sec, off, len as u64);
        func_loc.push((sec, off, cf.code.len() as u64));
    }
    if !alias_syms.is_empty() {
        let at: FxHashMap<FuncId, usize> = funcs.iter().enumerate().map(|(k, (id, _))| (*id, k)).collect();
        for (alias, &sym) in decls.func_aliases.iter().zip(&alias_syms) {
            let (sec, off, len) = func_loc[at[&alias.target]];
            obj.set_symbol_data(sym, sec, off, len);
        }
    }
    let text_len = text_data.len() as u64;
    let cold_vmaddr = (text_len + cold_align - 1) & !(cold_align - 1);
    if !text_data.is_empty() {
        obj.set_section_data(text, text_data, text_align);
    }
    if let Some(tc) = text_cold
        && !cold_data.is_empty()
    {
        obj.set_section_data(tc, cold_data, cold_align);
    }

    // Data contents.
    let mut data_off: Vec<Option<(SectionId, u64)>> = vec![None; decls.datas.len()];
    // Constants without relocations (`__TEXT,__const`) go by decreasing
    // alignment: no padding between a string and the table after it.
    let mut order: Vec<usize> = (0..decls.datas.len()).collect();
    order.sort_by_key(|&i| {
        let d = &decls.datas[i];
        std::cmp::Reverse(if d.kind == DataKind::ReadOnly && d.relocs.is_empty() { rep_data_align[i].max(1) } else { u32::MAX })
    });
    // Each alignment has a `__TEXT,__const` section of its own (the
    // linker concatenates the sections of that name, in this order). The
    // linker keeps an atom at its address modulo the alignment of its
    // section: with one section, of alignment 16 as soon as one constant
    // needs it, each run of strings the linker removed (dead, or merged
    // with another object's copy) left up to 15 bytes of padding before
    // the next string.
    let mut const_secs: Vec<(u64, SectionId)> = Vec::new();
    // Named sections (`#[link_section]` and `__mod_init_func` initializers),
    // keyed by `(segment, section)` so both paths share one Mach-O section.
    let mut named_secs: FxHashMap<(Vec<u8>, Vec<u8>), (SectionId, u32)> = FxHashMap::default();
    let mut get_named_section = |obj: &mut Object<'_>, segment: &[u8], name: &[u8], flags: u32, zerofill: bool, err_ctx: &str| -> Result<SectionId, ObjectError> {
        let key = (segment.to_vec(), name.to_vec());
        match named_secs.get_mut(&key) {
            Some((sec, existing_flags)) => {
                if (*existing_flags & macho::SECTION_TYPE) != (flags & macho::SECTION_TYPE) {
                    return Err(ObjectError(format!(
                        "{err_ctx}: section {},{} is also requested with a different type",
                        String::from_utf8_lossy(&key.0),
                        String::from_utf8_lossy(&key.1),
                    )));
                }
                let merged = *existing_flags | flags;
                if merged != *existing_flags {
                    *existing_flags = merged;
                    obj.section_mut(*sec).flags = object::SectionFlags::MachO { flags: merged };
                }
                Ok(*sec)
            }
            None => {
                let kind = if zerofill {
                    SectionKind::UninitializedData
                } else if segment == b"__TEXT" {
                    SectionKind::ReadOnlyData
                } else {
                    SectionKind::Data
                };
                let sec = obj.add_section(key.0.clone(), key.1.clone(), kind);
                obj.section_mut(sec).flags = object::SectionFlags::MachO { flags };
                named_secs.insert(key, (sec, flags));
                Ok(sec)
            }
        }
    };
    for i in order {
        let d = &decls.datas[i];
        if is_import(d) || dcanon[i] != i as u32 || same_key[i] || is_linker_option(d) {
            continue;
        }
        let align = rep_data_align[i].max(1) as u64;
        let all_zero = d.relocs.is_empty() && d.bytes.iter().all(|&b| b == 0);
        if let Some(spec) = &d.section {
            if d.kind == DataKind::ThreadLocal || d.kind.is_macho_initializer() {
                return Err(ObjectError(format!("link_section \"{spec}\" on `{}`: not supported for a {} object", d.name, d.kind.name())));
            }
            let parsed = parse_section(spec, &d.name)?;
            let sec = get_named_section(
                &mut obj,
                &parsed.segment,
                &parsed.name,
                parsed.flags,
                parsed.zerofill,
                &format!("link_section \"{spec}\" on `{}`", d.name),
            )?;
            let off = if parsed.zerofill {
                if !all_zero {
                    return Err(ObjectError(format!("link_section \"{spec}\" on `{}`: a zerofill section cannot hold initialized data or relocations", d.name)));
                }
                obj.add_symbol_bss(data_sym[i].expect("defined data has a symbol"), sec, d.bytes.len() as u64, align)
            } else {
                let bytes = merged_info.as_deref().filter(|_| is_image_info(d)).unwrap_or(&d.bytes);
                obj.add_symbol_data(data_sym[i].expect("defined data has a symbol"), sec, bytes, align)
            };
            data_off[i] = Some((sec, off));
            continue;
        }
        let sec = match d.kind {
            DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => {
                let segment: &[u8] = if d.kind == DataKind::MachOConstInitFuncs {
                    b"__DATA_CONST"
                } else {
                    b"__DATA"
                };
                let sec = get_named_section(
                    &mut obj,
                    segment,
                    b"__mod_init_func",
                    macho::S_MOD_INIT_FUNC_POINTERS,
                    false,
                    &format!("link_section on `{}`", d.name),
                )?;
                let off = obj.add_symbol_data(data_sym[i].expect("defined data has a symbol"), sec, &d.bytes, align);
                data_off[i] = Some((sec, off));
                continue;
            }
            DataKind::ReadOnly if d.relocs.is_empty() => StandardSection::ReadOnlyData,
            DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
            DataKind::Writable => StandardSection::Data,
            // Clang coalesces no zero-fill section.
            DataKind::Zeroed if coalesced(d.linkage) => StandardSection::Data,
            DataKind::Zeroed => StandardSection::UninitializedData,
            DataKind::ThreadLocal if all_zero => StandardSection::UninitializedTls,
            DataKind::ThreadLocal => StandardSection::Tls,
            DataKind::Common => continue,
        };
        let sec_id = if sec == StandardSection::ReadOnlyData {
            const_section(&mut obj, &mut const_secs, align)
        } else {
            obj.section_id(sec)
        };
        let off = if matches!(sec, StandardSection::UninitializedData | StandardSection::UninitializedTls) {
            obj.add_symbol_bss(data_sym[i].expect("defined data has a symbol"), sec_id, d.bytes.len() as u64, align)
        } else {
            obj.add_symbol_data(data_sym[i].expect("defined data has a symbol"), sec_id, &d.bytes, align)
        };
        data_off[i] = Some((sec_id, off));
    }

    // The constants of the code: the linker merges the entries of literal
    // sections by content, the others are atoms of `__TEXT,__const`. Their
    // symbols are linker-private (`l`).
    let constants = crate::constants::collect(funcs, &fcanon);
    let mut literal_secs: [Option<SectionId>; 5] = [None; 5];
    let mut constant_syms: Vec<SymbolId> = Vec::with_capacity(constants.entries.len());
    for (n, c) in constants.entries.iter().enumerate() {
        let align = c.literal_size().unwrap_or(u64::from(c.align));
        let literal = match c.literal_size() {
            Some(4) => Some((b"__literal4".as_slice(), macho::S_4BYTE_LITERALS)),
            Some(8) => Some((b"__literal8".as_slice(), macho::S_8BYTE_LITERALS)),
            Some(16) => Some((b"__literal16".as_slice(), macho::S_16BYTE_LITERALS)),
            _ => None,
        };
        let sec = match literal {
            Some((name, flags)) => *literal_secs[align.trailing_zeros() as usize].get_or_insert_with(|| {
                let sec = obj.add_section(b"__TEXT".to_vec(), name.to_vec(), SectionKind::ReadOnlyData);
                obj.section_mut(sec).flags = object::SectionFlags::MachO { flags };
                sec
            }),
            None => const_section(&mut obj, &mut const_secs, align),
        };
        let sym = obj.add_symbol(Symbol {
            name: Vec::new(),
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        obj.symbol_mut(sym).name = format!("lCPI{n}").into_bytes();
        obj.add_symbol_data(sym, sec, c.bytes, align);
        constant_syms.push(sym);
    }
    for &(k, at, n, trail) in &constants.refs {
        let (sec, base, _) = func_loc[k];
        obj.add_relocation(
            sec,
            Relocation {
                offset: base + u64::from(at),
                symbol: constant_syms[n],
                addend: -4 - i64::from(trail),
                flags: RelocationFlags::MachO { r_type: if trail == 1 { macho::X86_64_RELOC_SIGNED_1 } else { macho::X86_64_RELOC_SIGNED }, r_pcrel: true, r_length: 2 },
            },
        )
        .map_err(|e| ObjectError(e.to_string()))?;
    }

    // Data symbol aliases (e.g. externally implementable statics), and the
    // symbols inside each object, by offset.
    let mut inner: FxHashMap<usize, Vec<(i64, SymbolId)>> = FxHashMap::default();
    for alias in &decls.data_aliases {
        let target_idx = dcanon[alias.target.index()] as usize;
        let Some((sec, off)) = data_off[target_idx] else {
            return Err(ObjectError(format!(
                "data alias `{}` targets undefined data `{}`",
                alias.name, decls.datas[target_idx].name
            )));
        };
        let target = &decls.datas[target_idx];
        let tls = target.kind == DataKind::ThreadLocal;
        // The name of a thread-local object is that of its descriptor in
        // `__thread_vars`. `data_off` has its initial content.
        let (sec, off) = if tls {
            if alias.offset != 0 {
                return Err(ObjectError(format!("data alias `{}` inside thread-local data `{}`: not supported on Mach-O", alias.name, target.name)));
            }
            let descriptor = obj.symbol(data_sym[target_idx].expect("defined data has a symbol"));
            (descriptor.section.id().expect("a descriptor has a section"), descriptor.value)
        } else {
            (sec, off)
        };
        let (scope, weak) = scope_of(alias.linkage);
        let (raw_name, verbatim) = crate::parse_symbol_name(&alias.name);
        let sym = obj.add_symbol(Symbol {
            name: if verbatim { Vec::new() } else { raw_name.as_bytes().to_vec() },
            value: off + u64::from(alias.offset),
            size: (target.bytes.len() as u64).saturating_sub(u64::from(alias.offset)),
            kind: if tls { SymbolKind::Tls } else { SymbolKind::Data },
            scope,
            weak,
            section: SymbolSection::Section(sec),
            // `N_ALT_ENTRY`: the linker cuts sections at the other symbols,
            // and this one is in the middle of what its target has.
            flags: if alias.offset == 0 {
                SymbolFlags::None
            } else {
                SymbolFlags::MachO { n_desc: macho::N_ALT_ENTRY | if weak { macho::N_WEAK_DEF } else { 0 } }
            },
        });
        if verbatim {
            obj.symbol_mut(sym).name = raw_name.as_bytes().to_vec();
        }
        record_name(&alias.name, sym);
        if alias.offset != 0 {
            inner.entry(target_idx).or_default().push((i64::from(alias.offset), sym));
        }
        if let Some(import_id) = decls.data_by_name(&alias.name)
            && !decls.datas[import_id.index()].linkage.is_definition()
        {
            data_sym[import_id.index()] = Some(sym);
        }
    }
    let data_sym = |d: usize| data_sym[d].expect("a data object that is defined or referenced has a symbol");
    // The linker takes what follows a symbol inside an object for an atom of
    // its own, and looks for Objective-C classes at the start of one: a
    // reference names the last symbol that comes before its place.
    let place = |d: usize, addend: i64| -> (SymbolId, i64) {
        let last = inner.get(&(dcanon[d] as usize)).and_then(|l| l.iter().filter(|e| e.0 <= addend).max_by_key(|e| e.0));
        last.map_or_else(|| (data_sym(d), addend), |&(at, sym)| (sym, addend - at))
    };

    // Library-call symbols (memcpy, __udivti3, ...), shared with
    // same-named declarations.
    let mut sym_for = |obj: &mut Object<'_>, t: RelocTarget| -> SymbolId {
        match t {
            RelocTarget::Func(f) => func_sym(f),
            RelocTarget::Data(d) => data_sym(d.index()),
            RelocTarget::LibCall(lc) => {
                let n = lc.symbol_name();
                *runtime_names.get_mut(n).unwrap().get_or_insert_with(|| {
                    obj.add_symbol(Symbol {
                        name: n.as_bytes().to_vec(),
                        value: 0,
                        size: 0,
                        kind: SymbolKind::Text,
                        scope: SymbolScope::Dynamic,
                        weak: false,
                        section: SymbolSection::Undefined,
                        flags: SymbolFlags::None,
                    })
                })
            }
            RelocTarget::WasmStackPointer | RelocTarget::WasmIndirectTable | RelocTarget::WasmType(_) | RelocTarget::WasmUmulhi64 | RelocTarget::WasmTlsBase | RelocTarget::WasmCppException => {
                unreachable!("Wasm relocation target in Mach-O writer")
            }
        }
    };

    // Code relocations.
    #[derive(Clone, Copy)]
    struct PreparedMachoReloc {
        func_idx: u32,
        offset: u64,
        symbol: Option<SymbolId>,
        target: RelocTarget,
        addend: i64,
        r_type: u8,
        r_pcrel: bool,
        r_length: u8,
    }
    let reloc_threads = crate::parallel_limit(funcs.len(), crate::PAR_THRESHOLD);
    if reloc_threads > 1 {
        let chunk_size = (funcs.len() / (reloc_threads * 4)).max(64);
        let chunks: Vec<Result<Vec<PreparedMachoReloc>, ObjectError>> = crate::par_chunks(
            funcs.len(),
            chunk_size,
            reloc_threads,
            |_, range| {
                let cap: usize = range
                    .clone()
                    .filter(|&k| fcanon[k] == k as u32)
                    .map(|k| funcs[k].1.relocs.len())
                    .sum();
                let mut out = Vec::with_capacity(cap);
                for k in range {
                    if fcanon[k] != k as u32 {
                        continue;
                    }
                    let cf = &funcs[k].1;
                    let (_, base, _) = func_loc[k];
                    for r in &cf.relocs {
                        let (symbol, addend) = match r.target {
                            RelocTarget::Func(f) => (Some(func_sym(f)), r.addend),
                            RelocTarget::Data(d) => {
                                let (sym, adj) = place(d.index(), r.addend);
                                (Some(sym), adj)
                            }
                            RelocTarget::LibCall(_) => (None, r.addend),
                            RelocTarget::WasmStackPointer
                            | RelocTarget::WasmIndirectTable
                            | RelocTarget::WasmType(_)
                            | RelocTarget::WasmUmulhi64
                            | RelocTarget::WasmTlsBase
                            | RelocTarget::WasmCppException => {
                                unreachable!("Wasm relocation target in Mach-O writer")
                            }
                        };
                        if x86 {
                            let Some(r_type) = x86_reloc_type(r.kind) else {
                                return Err(ObjectError(format!("relocation {:?} in an x86-64 object", r.kind)));
                            };
                            out.push(PreparedMachoReloc {
                                func_idx: k as u32,
                                offset: base + r.offset as u64,
                                symbol,
                                target: r.target,
                                addend: addend - 4,
                                r_type,
                                r_pcrel: true,
                                r_length: 2,
                            });
                            continue;
                        }
                        let (r_type, r_pcrel) = match r.kind {
                            RelocKind::Arm64Call26 => (macho::ARM64_RELOC_BRANCH26, true),
                            RelocKind::Arm64Page21 => (macho::ARM64_RELOC_PAGE21, true),
                            RelocKind::Arm64PageOff12 => (macho::ARM64_RELOC_PAGEOFF12, false),
                            RelocKind::Arm64GotPage21 => (macho::ARM64_RELOC_GOT_LOAD_PAGE21, true),
                            RelocKind::Arm64GotPageOff12 => (macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12, false),
                            RelocKind::Arm64TlvPage21 => (macho::ARM64_RELOC_TLVP_LOAD_PAGE21, true),
                            RelocKind::Arm64TlvPageOff12 => (macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, false),
                            RelocKind::Abs64 => (macho::ARM64_RELOC_UNSIGNED, false),
                            k => return Err(ObjectError(format!("relocation {k:?} in an arm64 object"))),
                        };
                        let r_length = if r.kind == RelocKind::Abs64 { 3 } else { 2 };
                        if addend != 0
                            && !matches!(r.kind, RelocKind::Arm64Call26 | RelocKind::Arm64Page21 | RelocKind::Arm64PageOff12)
                        {
                            return Err(ObjectError(format!("addend not supported on {:?}", r.kind)));
                        }
                        out.push(PreparedMachoReloc {
                            func_idx: k as u32,
                            offset: base + r.offset as u64,
                            symbol,
                            target: r.target,
                            addend,
                            r_type,
                            r_pcrel,
                            r_length,
                        });
                    }
                }
                Ok(out)
            },
        );
        for chunk in chunks {
            for pr in chunk? {
                let symbol = pr.symbol.unwrap_or_else(|| sym_for(&mut obj, pr.target));
                obj.add_relocation(
                    func_loc[pr.func_idx as usize].0,
                    Relocation {
                        offset: pr.offset,
                        symbol,
                        addend: pr.addend,
                        flags: RelocationFlags::MachO {
                            r_type: pr.r_type,
                            r_pcrel: pr.r_pcrel,
                            r_length: pr.r_length,
                        },
                    },
                )
                .map_err(|e| ObjectError(e.to_string()))?;
            }
        }
    } else {
        for (k, (_, cf)) in funcs.iter().enumerate() {
            if fcanon[k] != k as u32 {
                continue;
            }
            let (sec, base, _) = func_loc[k];
            for r in &cf.relocs {
                let (symbol, addend) = match r.target {
                    RelocTarget::Data(d) => place(d.index(), r.addend),
                    other => (sym_for(&mut obj, other), r.addend),
                };
                if x86 {
                    let Some(r_type) = x86_reloc_type(r.kind) else {
                        return Err(ObjectError(format!("relocation {:?} in an x86-64 object", r.kind)));
                    };
                    // RIP-relative 32-bit field ending the instruction: the
                    // addend is relative to the end of the field.
                    obj.add_relocation(
                        sec,
                        Relocation {
                            offset: base + r.offset as u64,
                            symbol,
                            addend: addend - 4,
                            flags: RelocationFlags::MachO { r_type, r_pcrel: true, r_length: 2 },
                        },
                    )
                    .map_err(|e| ObjectError(e.to_string()))?;
                    continue;
                }
                let (r_type, r_pcrel) = match r.kind {
                    RelocKind::Arm64Call26 => (macho::ARM64_RELOC_BRANCH26, true),
                    RelocKind::Arm64Page21 => (macho::ARM64_RELOC_PAGE21, true),
                    RelocKind::Arm64PageOff12 => (macho::ARM64_RELOC_PAGEOFF12, false),
                    RelocKind::Arm64GotPage21 => (macho::ARM64_RELOC_GOT_LOAD_PAGE21, true),
                    RelocKind::Arm64GotPageOff12 => (macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12, false),
                    RelocKind::Arm64TlvPage21 => (macho::ARM64_RELOC_TLVP_LOAD_PAGE21, true),
                    RelocKind::Arm64TlvPageOff12 => (macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, false),
                    RelocKind::Abs64 => (macho::ARM64_RELOC_UNSIGNED, false),
                    k => return Err(ObjectError(format!("relocation {k:?} in an arm64 object"))),
                };
                let r_length = if r.kind == RelocKind::Abs64 { 3 } else { 2 };
                if addend != 0
                    && !matches!(r.kind, RelocKind::Arm64Call26 | RelocKind::Arm64Page21 | RelocKind::Arm64PageOff12)
                {
                    return Err(ObjectError(format!("addend not supported on {:?}", r.kind)));
                }
                obj.add_relocation(
                    sec,
                    Relocation {
                        offset: base + r.offset as u64,
                        symbol,
                        addend,
                        flags: RelocationFlags::MachO { r_type, r_pcrel, r_length },
                    },
                )
                .map_err(|e| ObjectError(e.to_string()))?;
            }
        }
    }

    // Data relocations. A distance is two of them at one place: the symbol to
    // subtract, and then the one to add. `object` writes the relocations of a
    // section from the last offset to the first, and turns a list around that
    // begins with the lowest: a section with a distance gets its list in the
    // order of the file, where the two stay as they are.
    type Place = (u64, SymbolId, Option<SymbolId>, i64);
    let mut distances: Vec<(SectionId, Vec<Place>)> = Vec::new();
    for (i, d) in decls.datas.iter().enumerate() {
        if let Some((sec, _)) = data_off[i]
            && d.relocs.iter().any(|r| r.rel32)
            && !distances.iter().any(|s| s.0 == sec)
        {
            distances.push((sec, Vec::new()));
        }
    }
    for (i, d) in decls.datas.iter().enumerate() {
        let Some((sec, off)) = data_off[i] else { continue };
        let mut distances = distances.iter_mut().find(|s| s.0 == sec);
        for r in &d.relocs {
            let (symbol, addend) = match r.target {
                IrSymbol::Func(f) => (func_sym(f), r.addend),
                IrSymbol::Data(t) => place(t.index(), r.addend),
            };
            if let Some((_, list)) = &mut distances {
                // (From the symbol the field comes after, and not from the
                // field, which has none.)
                let (from, addend) = if r.rel32 {
                    let (from, after) = place(i, i64::from(r.offset));
                    (Some(from), addend - after)
                } else {
                    (None, addend)
                };
                list.push((off + u64::from(r.offset), symbol, from, addend));
                continue;
            }
            obj.add_relocation(
                sec,
                Relocation {
                    offset: off + r.offset as u64,
                    symbol,
                    addend,
                    flags: RelocationFlags::Generic {
                        kind: RelocationKind::Absolute,
                        encoding: RelocationEncoding::Generic,
                        size: 64,
                    },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    for (sec, mut list) in distances {
        list.sort_by_key(|&(at, ..)| std::cmp::Reverse(at));
        for (offset, symbol, from, addend) in list {
            let (subtractor, unsigned) = if x86 {
                (macho::X86_64_RELOC_SUBTRACTOR, macho::X86_64_RELOC_UNSIGNED)
            } else {
                (macho::ARM64_RELOC_SUBTRACTOR, macho::ARM64_RELOC_UNSIGNED)
            };
            let r_length = if from.is_some() { 2 } else { 3 };
            if from.is_some() && i32::try_from(addend).is_err() {
                return Err(ObjectError("a relative reference too far from its symbol".into()));
            }
            let from = from.map(|symbol| (symbol, subtractor, 0));
            for (symbol, r_type, addend) in from.into_iter().chain([(symbol, unsigned, addend)]) {
                let flags = RelocationFlags::MachO { r_type, r_pcrel: false, r_length };
                obj.add_relocation(sec, Relocation { offset, symbol, addend, flags }).map_err(|e| ObjectError(e.to_string()))?;
            }
        }
    }

    // Compact unwind (plus `__TEXT,__eh_frame` for `UnwindInfo::DwarfCfi`).
    let mut eh_pc_patches: Vec<(usize, [u8; 32], u64)> = Vec::new();
    let mut eh_lsda_patches: Vec<(usize, u64)> = Vec::new();
    if opts.unwind_info && !funcs.is_empty() {
        let cu = obj.add_section(b"__LD".to_vec(), b"__compact_unwind".to_vec(), SectionKind::Debug);
        let text_sym = obj.section_symbol(text);
        // Functions with landing pads: their LSDAs go to
        // `__TEXT,__gcc_except_tab`, and the unwind entry names the
        // personality routine and the LSDA.
        const UNWIND_HAS_LSDA: u32 = 0x4000_0000;
        const UNWIND_X86_64_MODE_DWARF: u32 = 0x0400_0000;
        const UNWIND_ARM64_MODE_DWARF: u32 = 0x0300_0000;
        let mut lsda_relocs: Vec<(u64, usize)> = Vec::new();
        let mut personality_relocs: Vec<(u64, Personality)> = Vec::new();
        let mut dwarf_funcs: Vec<usize> = Vec::new();
        let mut data = Vec::with_capacity(funcs.len() * 32);
        let mut relocs: Vec<(u64, SymbolId, u64)> = Vec::with_capacity(funcs.len());
        for (k, (id, cf)) in funcs.iter().enumerate() {
            if fcanon[k] != k as u32 {
                continue;
            }
            let (mut enc, is_dwarf) = match &cf.unwind {
                UnwindInfo::DwarfCfi(_) => {
                    dwarf_funcs.push(k);
                    (if triple.arch == Arch::X86_64 { UNWIND_X86_64_MODE_DWARF } else { UNWIND_ARM64_MODE_DWARF }, true)
                }
                _ => match cf.unwind.compact_unwind() {
                    Some((enc, _)) => (enc, false),
                    None => continue,
                },
            };
            let (sec, off, len) = func_loc[k];
            // Functions outside __text (non-zero section vmaddr) must use an
            // external relocation against the function symbol (addend 0) because
            // Mach-O local section relocations require `vmaddr + off` in the
            // implicit addend, which `object::write` does not add for section symbols.
            let (target_sym, target_off) = if sec != text {
                (func_sym(*id), 0)
            } else {
                (text_sym, off)
            };
            relocs.push((data.len() as u64, target_sym, target_off));
            if !is_dwarf && !cf.lsda.is_empty() {
                enc |= UNWIND_HAS_LSDA;
                personality_relocs.push((data.len() as u64 + 16, cf.personality));
                lsda_relocs.push((data.len() as u64 + 24, k));
            }
            data.extend_from_slice(&0u64.to_le_bytes());
            data.extend_from_slice(&(len as u32).to_le_bytes());
            data.extend_from_slice(&enc.to_le_bytes());
            data.extend_from_slice(&0u64.to_le_bytes());
            data.extend_from_slice(&0u64.to_le_bytes());
        }
        obj.set_section_data(cu, data, 8);
        let any_dwarf_lsda = dwarf_funcs.iter().any(|&k| !funcs[k].1.lsda.is_empty());
        let mut personality_syms: Vec<(Personality, SymbolId)> = Vec::new();
        let mut dwarf_lsda_offs: FxHashMap<usize, u64> = FxHashMap::default();
        if !lsda_relocs.is_empty() || any_dwarf_lsda {
            let et = obj.add_section(b"__TEXT".to_vec(), b"__gcc_except_tab".to_vec(), SectionKind::ReadOnlyData);
            // Each function's own routine (Rust's: the module's).
            let mut personalities: Vec<(Personality, SymbolId)> = Vec::new();
            let mut personality_of = |obj: &mut Object<'_>, p: Personality| -> SymbolId {
                if let Some(&(_, s)) = personalities.iter().find(|x| x.0 == p) {
                    return s;
                }
                let known = match p {
                    Personality::Rust => decls.personality,
                    _ => None,
                };
                let s = match known {
                    Some(f) => func_sym(f),
                    None => match runtime_names[p.symbol()] {
                        Some(s) => s,
                        None => obj.add_symbol(Symbol {
                            name: p.symbol().as_bytes().to_vec(),
                            value: 0,
                            size: 0,
                            kind: SymbolKind::Text,
                            scope: SymbolScope::Dynamic,
                            weak: false,
                            section: SymbolSection::Undefined,
                            flags: SymbolFlags::None,
                        }),
                    },
                };
                personalities.push((p, s));
                s
            };
            // (Their symbols before the tables'.)
            for &(_, p) in &personality_relocs {
                personality_of(&mut obj, p);
            }
            for &k in &dwarf_funcs {
                if !funcs[k].1.lsda.is_empty() {
                    let p = funcs[k].1.personality;
                    let s = personality_of(&mut obj, p);
                    if !personality_syms.iter().any(|x| x.0 == p) {
                        personality_syms.push((p, s));
                    }
                }
            }
            let abs = RelocationFlags::Generic {
                kind: RelocationKind::Absolute,
                encoding: RelocationEncoding::Generic,
                size: 64,
            };
            // Call-site and landing-pad offsets are relative to each function.
            // Equal tables can use one atom even when their functions differ.
            let keyed = opts.fold_identical && std::env::var_os("FORGE_NO_LSDA_KEYS").is_none();
            let compute_lsda_key = |cf: &CompiledFunction| -> Option<u128> {
                if keyed && cf.lsda_relocs.iter().all(|&(_, ty)| decls.data(ty).linkage != Linkage::Local) {
                    let table = cf.lsda.as_slice();
                    let key = if cf.lsda_relocs.is_empty() && cf.personality == Personality::Rust {
                        crate::fold::bytes_key(table)
                    } else {
                        let mut bytes = Vec::with_capacity(table.len() + 32 + cf.lsda_relocs.len() * 24);
                        bytes.extend_from_slice(table);
                        bytes.extend_from_slice(cf.personality.symbol().as_bytes());
                        for &(at, ty) in &cf.lsda_relocs {
                            bytes.push(0);
                            bytes.extend_from_slice(&at.to_le_bytes());
                            bytes.extend_from_slice(decls.data(ty).name.as_bytes());
                        }
                        crate::fold::bytes_key(&bytes)
                    };
                    Some(key)
                } else {
                    None
                }
            };
            // Precompute content keys for distinct LSDAs in parallel when large.
            let mut precomputed_lsda_keys: FxHashMap<usize, Option<u128>> = FxHashMap::default();
            if keyed && lsda_relocs.len() + dwarf_funcs.len() >= crate::PAR_THRESHOLD {
                let mut unique_seen: rustc_hash::FxHashSet<crate::fold::LsdaKey> =
                    rustc_hash::FxHashSet::with_capacity_and_hasher(lsda_relocs.len() + dwarf_funcs.len(), Default::default());
                let mut unique_ks: Vec<usize> = Vec::new();
                for &(_, k) in &lsda_relocs {
                    let cf = &funcs[k].1;
                    if unique_seen.insert((cf.lsda.as_slice(), cf.lsda_relocs.as_slice(), cf.personality)) {
                        unique_ks.push(k);
                    }
                }
                for &k in &dwarf_funcs {
                    let cf = &funcs[k].1;
                    if !cf.lsda.is_empty()
                        && unique_seen.insert((cf.lsda.as_slice(), cf.lsda_relocs.as_slice(), cf.personality))
                    {
                        unique_ks.push(k);
                    }
                }
                let lsda_threads = crate::parallel_limit(unique_ks.len(), crate::PAR_THRESHOLD);
                if lsda_threads > 1 {
                    let chunk_size = (unique_ks.len() / (lsda_threads * 4)).max(32);
                    let hashed = crate::par_chunks(unique_ks.len(), chunk_size, lsda_threads, |_, range| {
                        range
                            .map(|idx| {
                                let k = unique_ks[idx];
                                (k, compute_lsda_key(&funcs[k].1))
                            })
                            .collect::<Vec<_>>()
                    });
                    precomputed_lsda_keys.reserve(unique_ks.len());
                    for chunk in hashed {
                        for (k, key) in chunk {
                            precomputed_lsda_keys.insert(k, key);
                        }
                    }
                }
            }
            let mut tables: FxHashMap<crate::fold::LsdaKey, (SymbolId, u64)> =
                FxHashMap::with_capacity_and_hasher(lsda_relocs.len() + dwarf_funcs.len(), Default::default());
            let gxx_ref = if triple.arch == Arch::X86_64 {
                // `DW_EH_PE_pcrel` is relative to the start of the field,
                // `X86_64_RELOC_GOT` to its end: addend 0 makes
                // `object::write` write the `+4` bias.
                RelocationFlags::MachO { r_type: macho::X86_64_RELOC_GOT, r_pcrel: true, r_length: 2 }
            } else {
                RelocationFlags::MachO { r_type: macho::ARM64_RELOC_POINTER_TO_GOT, r_pcrel: true, r_length: 2 }
            };
            let mut type_relocs: Vec<(u64, forge_ir::DataId)> = Vec::new();
            let mut intern_lsda = |obj: &mut Object<'_>, k: usize| -> (SymbolId, u64) {
                let cf = &funcs[k].1;
                let table = cf.lsda.as_slice();
                // A table without relocations (Rust's): another object's
                // table with the same bytes is the same table. With
                // some, its key covers what they name (and the routine
                // that reads it).
                *tables.entry((table, cf.lsda_relocs.as_slice(), cf.personality)).or_insert_with(|| {
                    let sym = obj.add_symbol(Symbol {
                        name: Vec::new(),
                        value: 0,
                        size: 0,
                        kind: SymbolKind::Data,
                        scope: SymbolScope::Compilation,
                        weak: false,
                        section: SymbolSection::Undefined,
                        flags: SymbolFlags::None,
                    });
                    // Linker-private: not in the linked symbol table.
                    let s = obj.symbol_mut(sym);
                    // ld64 keeps one atom of a name for all the objects. A
                    // table that names a type information object of this
                    // object's own (`Linkage::Local`: a class of an
                    // anonymous namespace) is this object's alone: another
                    // object's local one of the same name is another type.
                    let key_opt = precomputed_lsda_keys
                        .get(&k)
                        .copied()
                        .unwrap_or_else(|| compute_lsda_key(cf));
                    if let Some(key) = key_opt {
                        s.name = keyed_name(b"l_forge.e.", key);
                        s.scope = SymbolScope::Linkage;
                        s.weak = true;
                    } else {
                        s.name = format!("lGCC_except_table{k}").into_bytes();
                    }
                    let off = obj.add_symbol_data(sym, et, table, crate::lsda_align(table));
                    type_relocs.extend(cf.lsda_relocs.iter().map(|&(at, ty)| (off + u64::from(at), ty)));
                    (sym, off)
                })
            };
            for (at, k) in lsda_relocs {
                let (sym, _) = intern_lsda(&mut obj, k);
                obj.add_relocation(cu, Relocation { offset: at, symbol: sym, addend: 0, flags: abs })
                    .map_err(|e| ObjectError(e.to_string()))?;
            }
            for &k in &dwarf_funcs {
                if !funcs[k].1.lsda.is_empty() {
                    let (_, off) = intern_lsda(&mut obj, k);
                    dwarf_lsda_offs.insert(k, off);
                }
            }
            for (at, p) in personality_relocs {
                let personality = personality_of(&mut obj, p);
                obj.add_relocation(cu, Relocation { offset: at, symbol: personality, addend: 0, flags: abs })
                    .map_err(|e| ObjectError(e.to_string()))?;
            }
            // The type tables: `DW_EH_PE_indirect | DW_EH_PE_pcrel |
            // DW_EH_PE_sdata4` entries, through the GOT (see
            // `forge_codegen::build_lsda_eh`).
            for (at, ty) in type_relocs {
                obj.add_relocation(et, Relocation { offset: at, symbol: data_sym(ty.index()), addend: 0, flags: gxx_ref })
                    .map_err(|e| ObjectError(e.to_string()))?;
            }
        }
        for (at, sec_sym, func_off) in relocs {
            obj.add_relocation(
                cu,
                Relocation {
                    offset: at,
                    symbol: sec_sym,
                    addend: func_off as i64,
                    flags: RelocationFlags::Generic {
                        kind: RelocationKind::Absolute,
                        encoding: RelocationEncoding::Generic,
                        size: 64,
                    },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
        if !dwarf_funcs.is_empty() {
            // `__TEXT,__eh_frame` with Mach-O's standard flags
            // (`S_COALESCED | S_ATTR_NO_TOC | S_ATTR_STRIP_STATIC_SYMS | S_ATTR_LIVE_SUPPORT`).
            let eh = obj.add_section(b"__TEXT".to_vec(), b"__eh_frame".to_vec(), SectionKind::ReadOnlyData);
            obj.section_mut(eh).flags = object::SectionFlags::MachO { flags: 0x6800_000b };
            let mut eh_data = Vec::with_capacity(64 + dwarf_funcs.len() * 48);
            eh_pc_patches.reserve(dwarf_funcs.len());
            let need_plain_cie = dwarf_funcs.iter().any(|&k| funcs[k].1.lsda.is_empty());
            let plain_cie = need_plain_cie.then(|| {
                let at = eh_data.len();
                macho_cie(&mut eh_data, triple.arch, false);
                at
            });
            // (personality, offset of its CIE, of its personality pointer)
            let mut lsda_cies: Vec<(Personality, usize, Option<u64>)> = Vec::new();
            for &(p, _) in &personality_syms {
                let at = eh_data.len();
                let ptr = macho_cie(&mut eh_data, triple.arch, true);
                lsda_cies.push((p, at, ptr));
            }
            for &k in &dwarf_funcs {
                let UnwindInfo::DwarfCfi(ref cfi) = funcs[k].1.unwind else { unreachable!() };
                let (sec, off, len) = func_loc[k];
                let section = obj.section(sec);
                let mut key = [0; 32];
                let name = section.name().unwrap().as_bytes();
                let segment = section.segment().unwrap().as_bytes();
                key[..name.len()].copy_from_slice(name);
                key[16..16 + segment.len()].copy_from_slice(segment);
                let has_lsda = !funcs[k].1.lsda.is_empty();
                let cie_at = if has_lsda {
                    lsda_cies.iter().find(|c| c.0 == funcs[k].1.personality).expect("a CIE per personality").1
                } else {
                    plain_cie.unwrap()
                };
                let start = eh_data.len();
                eh_data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
                eh_data.extend_from_slice(&((start + 4 - cie_at) as u32).to_le_bytes());
                eh_pc_patches.push((eh_data.len(), key, off));
                eh_data.extend_from_slice(&0u64.to_le_bytes()); // pc_begin (patched after write)
                eh_data.extend_from_slice(&len.to_le_bytes()); // pc_range
                if has_lsda {
                    eh_data.push(8); // augmentation data length
                    eh_lsda_patches.push((eh_data.len(), dwarf_lsda_offs[&k]));
                    eh_data.extend_from_slice(&0u64.to_le_bytes()); // lsda (patched after write)
                } else {
                    eh_data.push(0); // augmentation data length
                }
                eh_data.extend_from_slice(cfi);
                while (eh_data.len() - start) % 8 != 0 {
                    eh_data.push(0); // DW_CFA_nop
                }
                let fde_len = (eh_data.len() - start - 4) as u32;
                eh_data[start..start + 4].copy_from_slice(&fde_len.to_le_bytes());
            }
            obj.set_section_data(eh, eh_data, 8);
            for (p, _, at) in lsda_cies {
                let Some(at) = at else { continue };
                let symbol = personality_syms.iter().find(|x| x.0 == p).unwrap().1;
                // DWARF `DW_EH_PE_pcrel` is relative to the start of the 4-byte
                // field, whereas `X86_64_RELOC_GOT` is relative to the end (`+4`),
                // so addend 0 makes `object::write` emit the `+4` bias.
                let r_type = if triple.arch == Arch::X86_64 { macho::X86_64_RELOC_GOT } else { macho::ARM64_RELOC_POINTER_TO_GOT };
                obj.add_relocation(
                    eh,
                    Relocation {
                        offset: at,
                        symbol,
                        addend: 0,
                        flags: RelocationFlags::MachO { r_type, r_pcrel: true, r_length: 2 },
                    },
                )
                .map_err(|e| ObjectError(e.to_string()))?;
            }
        }
    }

    if let Some(dbg) = &decls.debug {
        let dbg_text = obj.section_symbol(text);
        let dbg_cold = text_cold.map(|s| obj.section_symbol(s));
        let mut at: FxHashMap<FuncId, usize> = FxHashMap::with_capacity_and_hasher(funcs.len(), Default::default());
        for (k, (id, _)) in funcs.iter().enumerate() {
            if fcanon[k] == k as u32 {
                at.insert(*id, k);
            }
        }
        let mut hot_bounds: Option<(i64, i64)> = None;
        let mut cold_bounds: Option<(i64, i64)> = None;
        let ranges: Vec<_> = dbg
            .funcs
            .iter()
            .filter_map(|f| {
                let k = *at.get(&f.func)?;
                let (sec, off, _) = func_loc[k];
                let size = funcs[k].1.code.len() as u64;
                let (sym, addend) = if let Some(cold_sym) = dbg_cold.filter(|_| Some(sec) == text_cold) {
                    // Mach-O DWARF readers (`dsymutil`, `dwarfdump`, `lldb`) match
                    // the raw 8-byte addresses written in `__DWARF` against symbol
                    // `n_value`s (`vmaddr + off`). `__text_cold` immediately follows
                    // `__text`, so its section vmaddr is `cold_vmaddr`.
                    let lo = (cold_vmaddr + off) as i64;
                    let hi = lo + size as i64;
                    cold_bounds = Some(match cold_bounds {
                        Some((cur_lo, cur_hi)) => (cur_lo.min(lo), cur_hi.max(hi)),
                        None => (lo, hi),
                    });
                    (cold_sym, lo)
                } else {
                    let lo = off as i64;
                    let hi = lo + size as i64;
                    hot_bounds = Some(match hot_bounds {
                        Some((cur_lo, cur_hi)) => (cur_lo.min(lo), cur_hi.max(hi)),
                        None => (lo, hi),
                    });
                    (dbg_text, lo)
                };
                Some(crate::dwarf::DebugRange {
                    sym,
                    addend,
                    size,
                    func: f,
                    linkage_name: local_names.renamed(f.func).unwrap_or(&f.linkage_name),
                    rows: &funcs[k].1.lines,
                    frame_base: funcs[k].1.debug_frame_base,
                    slots: &funcs[k].1.debug_slots,
                    slot_ranges: funcs[k].1.debug_slot_ranges.as_deref(),
                })
            })
            .collect();
        let mut cu_ranges: Vec<(SymbolId, i64, u64)> = Vec::new();
        if let Some((lo, hi)) = hot_bounds {
            cu_ranges.push((dbg_text, lo, (hi - lo) as u64));
        }
        if let (Some(cold_sym), Some((lo, hi))) = (dbg_cold, cold_bounds) {
            cu_ranges.push((cold_sym, lo, (hi - lo) as u64));
        }
        let _ = crate::dwarf::emit(&mut obj, dbg, &ranges, &cu_ranges)?;
    }

    if let Some(payload) = &opts.ir_payload {
        crate::payload::add(&mut obj, payload);
    }

    Ok(MachoBuilt { obj, eh_pc_patches, eh_lsda_patches })
}

pub(crate) fn write(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let built = build(triple, decls, funcs, opts)?;
    let mut bytes = built.obj.write().map_err(|e| ObjectError(e.to_string()))?;
    if !built.eh_pc_patches.is_empty() {
        patch_macho_eh_frame(&mut bytes, &built.eh_pc_patches, &built.eh_lsda_patches)?;
    }
    let options = linker_options(decls)?;
    if !options.is_empty() {
        insert_load_commands(&mut bytes, &options)?;
    }
    Ok(bytes)
}

/// Is `d` defined in another object, or perhaps nowhere?
fn is_import(d: &forge_ir::DataDecl) -> bool {
    matches!(d.linkage, Linkage::Import | Linkage::WeakImport)
}

fn is_linker_option(d: &forge_ir::DataDecl) -> bool {
    d.section.as_deref() == Some(forge_ir::LINKER_OPTION_SECTION) && d.linkage.is_definition()
}

/// What says for which Objective-C and which Swift an object is. A module that
/// was several has several, and the linker reads one for an object: see
/// [`merged_image_info`].
fn is_image_info(d: &forge_ir::DataDecl) -> bool {
    d.linkage == Linkage::Local && d.section.as_deref().is_some_and(|s| s.starts_with("__DATA,__objc_imageinfo"))
}

/// The image information of all the modules that the object is of, as the
/// linker makes one of those of several objects: class properties in
/// categories only if every module has them, and the oldest Swift. `None` if
/// the first one says it all.
fn merged_image_info(decls: &ModuleDecls) -> Option<Vec<u8>> {
    const CATEGORY_CLASS_PROPERTIES: u32 = 1 << 6;
    let flags = |bytes: &[u8]| Some(u32::from_le_bytes(bytes.get(4..8)?.try_into().unwrap()));
    let mut infos = decls.datas.iter().filter(|d| is_image_info(d)).map(|d| &d.bytes[..]);
    let first = infos.next()?;
    let mut merged = flags(first)?;
    for info in infos {
        let other = flags(info)?;
        // (Zero: no Swift.)
        let oldest = |mask: u32| match (merged & mask, other & mask) {
            (0, version) | (version, 0) => version,
            (a, b) => a.min(b),
        };
        let simple = !CATEGORY_CLASS_PROPERTIES & 0xff;
        merged = merged & other & CATEGORY_CLASS_PROPERTIES | (merged | other) & simple | oldest(0xff00) | oldest(0xffff_0000);
    }
    (flags(first) != Some(merged)).then(|| [&first[..4], &merged.to_le_bytes(), &first[8..]].concat())
}

/// The `LC_LINKER_OPTION` commands of the module, each once: what the linker
/// links without being told (`-lswiftCore`).
fn linker_options(decls: &ModuleDecls) -> Result<Vec<Vec<u8>>, ObjectError> {
    let mut commands: Vec<Vec<u8>> = Vec::new();
    for d in decls.datas.iter().filter(|d| is_linker_option(d)) {
        if d.bytes.last() != Some(&0) || !d.relocs.is_empty() {
            return Err(ObjectError(format!("`{}`: malformed linker options", d.name)));
        }
        let count = d.bytes.iter().filter(|&&b| b == 0).count() as u32;
        let size = (12 + d.bytes.len()).next_multiple_of(8);
        let mut command = Vec::with_capacity(size);
        for word in [macho::LC_LINKER_OPTION, size as u32, count] {
            command.extend_from_slice(&word.to_le_bytes());
        }
        command.extend_from_slice(&d.bytes);
        command.resize(size, 0);
        if !commands.contains(&command) {
            commands.push(command);
        }
    }
    Ok(commands)
}

/// Adds load commands to a finished object (`object` has no way to say them):
/// what follows the commands moves, and with it every file offset the commands
/// hold. The size of a command is a multiple of 8, so alignments stay.
fn insert_load_commands(bytes: &mut Vec<u8>, commands: &[Vec<u8>]) -> Result<(), ObjectError> {
    let bad = || ObjectError("malformed Mach-O object".into());
    let read = |bytes: &[u8], at: usize| -> Result<u32, ObjectError> {
        Ok(u32::from_le_bytes(bytes.get(at..at + 4).ok_or_else(bad)?.try_into().unwrap()))
    };
    let added: usize = commands.iter().map(Vec::len).sum();
    let (count, size) = (read(bytes, 16)?, read(bytes, 20)? as usize);
    let end = 32 + size;
    let mut moved = Vec::new();
    let mut at = 32;
    for _ in 0..count {
        match read(bytes, at)? {
            macho::LC_SEGMENT_64 => {
                // (The file offset of the segment is 64 bits wide; objects are
                // not that large.)
                moved.push(at + 40);
                for section in 0..read(bytes, at + 64)? as usize {
                    let header = at + 72 + 80 * section;
                    moved.extend([header + 48, header + 56]);
                }
            }
            macho::LC_SYMTAB => moved.extend([at + 8, at + 16]),
            macho::LC_DYSYMTAB | macho::LC_BUILD_VERSION => {}
            other => return Err(ObjectError(format!("unexpected load command {other:#x}"))),
        }
        at += read(bytes, at + 4)? as usize;
    }
    if at != end {
        return Err(bad());
    }
    for field in moved {
        // (0: a section without contents or without relocations.)
        let old = read(bytes, field)?;
        if old != 0 {
            let new = u32::try_from(old as usize + added).map_err(|_| bad())?;
            bytes[field..field + 4].copy_from_slice(&new.to_le_bytes());
        }
    }
    bytes[16..20].copy_from_slice(&(count + commands.len() as u32).to_le_bytes());
    bytes[20..24].copy_from_slice(&((size + added) as u32).to_le_bytes());
    bytes.splice(end..end, commands.iter().flatten().copied());
    Ok(())
}

pub(crate) fn write_to<W: std::io::Write>(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
    writer: &mut W,
) -> Result<(), ObjectError> {
    if decls.datas.iter().any(is_linker_option) {
        return writer.write_all(&write(triple, decls, funcs, opts)?).map_err(|e| ObjectError(e.to_string()));
    }
    let built = build(triple, decls, funcs, opts)?;
    if built.eh_pc_patches.is_empty() {
        let mut stream = StreamingBuffer::new(writer);
        built.obj.emit(&mut stream).map_err(|e| ObjectError(e.to_string()))?;
        return stream.result().map_err(|e| ObjectError(e.to_string()));
    }
    let mut stream = MachoEhFrameStream::new(writer, &built.eh_pc_patches, &built.eh_lsda_patches);
    built.obj.emit(&mut stream).map_err(|e| ObjectError(e.to_string()))?;
    stream.finish()
}

/// Appends a Mach-O `__TEXT,__eh_frame` CIE. With `personality`, uses
/// augmentation `"zPLR"` and returns the byte offset of the 4-byte GOT-relative
/// personality slot; otherwise `"zR"`.
fn macho_cie(data: &mut Vec<u8>, arch: Arch, personality: bool) -> Option<u64> {
    let start = data.len();
    let mut at = None;
    data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
    data.extend_from_slice(&0u32.to_le_bytes()); // CIE id
    data.push(1); // version
    data.extend_from_slice(if personality { &b"zPLR\0"[..] } else { &b"zR\0"[..] });
    data.push(1); // code alignment factor = 1
    data.push(0x78); // data alignment factor = sleb128(-8)
    let x86 = arch == Arch::X86_64;
    data.push(if x86 { 16 } else { 30 }); // return address column = rip or lr
    if personality {
        data.push(7); // augmentation data length
        data.push(0x9b); // DW_EH_PE_indirect | DW_EH_PE_pcrel | DW_EH_PE_sdata4
        at = Some(data.len() as u64);
        data.extend_from_slice(&0u32.to_le_bytes());
        data.push(0x10); // LSDA: DW_EH_PE_pcrel | DW_EH_PE_absptr
        data.push(0x10); // FDE: DW_EH_PE_pcrel | DW_EH_PE_absptr
    } else {
        data.push(1); // augmentation data length
        data.push(0x10); // FDE: DW_EH_PE_pcrel | DW_EH_PE_absptr
    }
    if x86 {
        data.extend_from_slice(&[0x0c, 7, 8, 0x90, 1]); // CFA = rsp + 8; rip at CFA - 8
    } else {
        data.extend_from_slice(&[0x0c, 31, 0]); // CFA = sp
    }
    while (data.len() - start) % 8 != 0 {
        data.push(0); // DW_CFA_nop
    }
    let len = (data.len() - start - 4) as u32;
    data[start..start + 4].copy_from_slice(&len.to_le_bytes());
    at
}

/// Computes `(file_offset, 8-byte little-endian value)` patches for Mach-O
/// `__TEXT,__eh_frame` from the serialized Mach-O64 header and load commands.
fn compute_macho_eh_frame_patches(
    bytes: &[u8],
    pc_patches: &[(usize, [u8; 32], u64)],
    lsda_patches: &[(usize, u64)],
) -> Result<Vec<(usize, [u8; 8])>, ObjectError> {
    if bytes.len() < 32 || u32::from_le_bytes(bytes[0..4].try_into().unwrap()) != macho::MH_MAGIC_64 {
        return Err(ObjectError("invalid Mach-O64 header while patching __eh_frame".into()));
    }
    let ncmds = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let mut code_vmaddrs: FxHashMap<[u8; 32], u64> = FxHashMap::default();
    let mut et_vmaddr = None;
    let mut eh_loc = None;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        if pos + 8 > bytes.len() {
            return Err(ObjectError("truncated Mach-O64 load command".into()));
        }
        let cmd = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        let cmdsize = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if cmd == macho::LC_SEGMENT_64 && cmdsize >= 72 && pos + cmdsize <= bytes.len() {
            let nsects = u32::from_le_bytes(bytes[pos + 64..pos + 68].try_into().unwrap()) as usize;
            let mut spos = pos + 72;
            for _ in 0..nsects {
                if spos + 80 > pos + cmdsize {
                    return Err(ObjectError("truncated Mach-O64 section header".into()));
                }
                let sect = &bytes[spos..spos + 16];
                let seg = &bytes[spos + 16..spos + 32];
                let sect_name = &sect[..sect.iter().position(|&b| b == 0).unwrap_or(sect.len())];
                let seg_name = &seg[..seg.iter().position(|&b| b == 0).unwrap_or(seg.len())];
                let vmaddr = u64::from_le_bytes(bytes[spos + 32..spos + 40].try_into().unwrap());
                let fileoff = u32::from_le_bytes(bytes[spos + 48..spos + 52].try_into().unwrap()) as usize;
                let key: [u8; 32] = bytes[spos..spos + 32].try_into().unwrap();
                code_vmaddrs.entry(key).or_insert(vmaddr);
                if seg_name == b"__TEXT" {
                    // A #[link_section] can name one of these sections too:
                    // the writer creates __text before every named section
                    // and the tables after all of them, so take the first
                    // __text and the last table.
                    match sect_name {
                        b"__gcc_except_tab" => et_vmaddr = Some(vmaddr),
                        b"__eh_frame" => eh_loc = Some((vmaddr, fileoff)),
                        _ => {}
                    }
                }
                spos += 80;
            }
        }
        pos += cmdsize;
    }
    let (eh_vmaddr, eh_fileoff) = eh_loc.ok_or_else(|| ObjectError("missing __TEXT,__eh_frame section".into()))?;
    let mut patches = Vec::with_capacity(pc_patches.len() + lsda_patches.len());
    for &(eh_off, section, func_off) in pc_patches {
        let base = code_vmaddrs.get(&section).copied().ok_or_else(|| {
            ObjectError("missing __TEXT code section for __eh_frame patch".into())
        })?;
        let target = base + func_off;
        let field = eh_vmaddr + eh_off as u64;
        let rel = target.wrapping_sub(field) as i64;
        patches.push((eh_fileoff + eh_off, rel.to_le_bytes()));
    }
    for &(eh_off, lsda_off) in lsda_patches {
        let base = et_vmaddr.ok_or_else(|| ObjectError("missing __TEXT,__gcc_except_tab for __eh_frame patch".into()))?;
        let target = base + lsda_off;
        let field = eh_vmaddr + eh_off as u64;
        let rel = target.wrapping_sub(field) as i64;
        patches.push((eh_fileoff + eh_off, rel.to_le_bytes()));
    }
    Ok(patches)
}

/// Fills in the 8-byte PC-relative `pc_begin` and `lsda` fields in Mach-O
/// `__TEXT,__eh_frame` using the final section vmaddrs assigned by `object`.
fn patch_macho_eh_frame(
    bytes: &mut [u8],
    pc_patches: &[(usize, [u8; 32], u64)],
    lsda_patches: &[(usize, u64)],
) -> Result<(), ObjectError> {
    for (off, val) in compute_macho_eh_frame_patches(bytes, pc_patches, lsda_patches)? {
        bytes[off..off + 8].copy_from_slice(&val);
    }
    Ok(())
}

/// Streams a Mach-O64 object to `writer`, buffering only the header and load
/// commands so `__TEXT,__eh_frame` PC-relative fields can be spliced in-flight
/// without materializing the full object in memory.
struct MachoEhFrameStream<'a, W: std::io::Write> {
    writer: &'a mut W,
    pc_patches: &'a [(usize, [u8; 32], u64)],
    lsda_patches: &'a [(usize, u64)],
    pos: usize,
    cmds_end: Option<usize>,
    header: Vec<u8>,
    patches: Vec<(usize, [u8; 8])>,
    patch_idx: usize,
    io_err: Option<std::io::Error>,
    format_err: Option<ObjectError>,
}

impl<'a, W: std::io::Write> MachoEhFrameStream<'a, W> {
    fn new(
        writer: &'a mut W,
        pc_patches: &'a [(usize, [u8; 32], u64)],
        lsda_patches: &'a [(usize, u64)],
    ) -> Self {
        Self {
            writer,
            pc_patches,
            lsda_patches,
            pos: 0,
            cmds_end: None,
            header: Vec::with_capacity(4096),
            patches: Vec::new(),
            patch_idx: 0,
            io_err: None,
            format_err: None,
        }
    }

    fn finish(self) -> Result<(), ObjectError> {
        if let Some(e) = self.io_err {
            return Err(ObjectError(e.to_string()));
        }
        if let Some(e) = self.format_err {
            return Err(e);
        }
        if self.cmds_end.is_none() || !self.header.is_empty() {
            return Err(ObjectError("truncated Mach-O64 header while patching __eh_frame".into()));
        }
        if self.patch_idx != self.patches.len() {
            return Err(ObjectError("Mach-O64 __eh_frame patch extended past EOF".into()));
        }
        Ok(())
    }
}

impl<W: std::io::Write> WritableBuffer for MachoEhFrameStream<'_, W> {
    #[inline]
    fn len(&self) -> usize {
        self.pos
    }

    #[inline]
    fn reserve(&mut self, _size: usize) -> Result<(), ()> {
        Ok(())
    }

    #[inline]
    fn resize(&mut self, new_len: usize) {
        debug_assert!(self.pos <= new_len);
        while self.pos < new_len {
            let write_amt = (new_len - self.pos - 1) % 1024 + 1;
            self.write_bytes(&[0; 1024][..write_amt]);
        }
    }

    fn write_bytes(&mut self, mut val: &[u8]) {
        if self.io_err.is_some() || self.format_err.is_some() {
            self.pos += val.len();
            return;
        }
        while !val.is_empty() {
            if self.cmds_end.is_none() {
                let take = val.len().min(32 - self.pos);
                self.header.extend_from_slice(&val[..take]);
                self.pos += take;
                val = &val[take..];
                if self.pos == 32 {
                    if u32::from_le_bytes(self.header[0..4].try_into().unwrap()) != macho::MH_MAGIC_64 {
                        self.format_err = Some(ObjectError("invalid Mach-O64 header while patching __eh_frame".into()));
                        self.pos += val.len();
                        return;
                    }
                    let sizeofcmds = u32::from_le_bytes(self.header[20..24].try_into().unwrap()) as usize;
                    let end = 32usize.saturating_add(sizeofcmds);
                    self.header.reserve(sizeofcmds);
                    self.cmds_end = Some(end);
                }
                continue;
            }
            let cmds_end = self.cmds_end.unwrap();
            if !self.header.is_empty() {
                let take = val.len().min(cmds_end - self.pos);
                self.header.extend_from_slice(&val[..take]);
                self.pos += take;
                val = &val[take..];
                if self.pos == cmds_end {
                    match compute_macho_eh_frame_patches(&self.header, self.pc_patches, self.lsda_patches) {
                        Ok(mut patches) => {
                            patches.sort_unstable_by_key(|&(off, _)| off);
                            if patches.first().is_some_and(|&(off, _)| off < cmds_end) {
                                self.format_err = Some(ObjectError("Mach-O64 __eh_frame patch overlaps load commands".into()));
                                self.pos += val.len();
                                return;
                            }
                            self.patches = patches;
                        }
                        Err(e) => {
                            self.format_err = Some(e);
                            self.pos += val.len();
                            return;
                        }
                    }
                    if let Err(e) = self.writer.write_all(&self.header) {
                        self.io_err = Some(e);
                        self.pos += val.len();
                        return;
                    }
                    self.header = Vec::new();
                }
                continue;
            }
            if self.patch_idx >= self.patches.len() {
                if let Err(e) = self.writer.write_all(val) {
                    self.io_err = Some(e);
                }
                self.pos += val.len();
                break;
            }
            let (p_off, p_bytes) = self.patches[self.patch_idx];
            if self.pos < p_off {
                let take = val.len().min(p_off - self.pos);
                if let Err(e) = self.writer.write_all(&val[..take]) {
                    self.io_err = Some(e);
                    self.pos += val.len();
                    return;
                }
                self.pos += take;
                val = &val[take..];
            } else {
                let in_patch = self.pos - p_off;
                let take = val.len().min(8 - in_patch);
                if let Err(e) = self.writer.write_all(&p_bytes[in_patch..in_patch + take]) {
                    self.io_err = Some(e);
                    self.pos += val.len();
                    return;
                }
                self.pos += take;
                val = &val[take..];
                if self.pos == p_off + 8 {
                    self.patch_idx += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_codegen::UnwindInfo;
    use forge_codegen::{Reloc, RelocKind as K};
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

    // `a` and `b` load identical anonymous constants and are identical
    // themselves; `c` and `d` only differ by which of them they call, `w`
    // is weak, `e` loads another constant.
    const IR: &str = r#"
data @__forge_alloc.0 local rodata align 1 = "hi\00"
data @__forge_alloc.1 local rodata align 1 = "hi\00"
data @__forge_alloc.2 local rodata align 1 = "ho\00"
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
func @w(i64) -> i64 weak {
block0(v0: i64):
  return v0
}
func @e(i64) -> i64 local {
block0(v0: i64):
  return v0
}
"#;

    fn build(fold: bool) -> Vec<u8> {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let cf = |words: &[u32], relocs: Vec<Reloc>| CompiledFunction {
            lines: Vec::new(),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            relocs,
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: words.len() as u32,
            lsda: Vec::new(),
            cold: false,
            ..Default::default()
        };
        let load = |alloc: &str| {
            vec![
                Reloc { offset: 0, kind: K::Arm64Page21, target: data(alloc), addend: 0 },
                Reloc { offset: 4, kind: K::Arm64PageOff12, target: data(alloc), addend: 0 },
            ]
        };
        let call = |f: &str| vec![Reloc { offset: 0, kind: K::Arm64Call26, target: RelocTarget::Func(func(f)), addend: 0 }];
        const LOAD: [u32; 3] = [0x9000_0000, 0x9100_0000, 0xD65F_03C0];
        const CALL: [u32; 1] = [0x1400_0000];
        let funcs = vec![
            (func("a"), cf(&LOAD, load("__forge_alloc.0"))),
            (func("b"), cf(&LOAD, load("__forge_alloc.1"))),
            (func("c"), cf(&CALL, call("a"))),
            (func("d"), cf(&CALL, call("b"))),
            (func("w"), cf(&CALL, call("a"))),
            (func("e"), cf(&LOAD, load("__forge_alloc.2"))),
        ];
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, fold_identical: fold, ..Default::default() }).unwrap()
    }

    #[test]
    fn empty_functions_have_distinct_subsections() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let funcs = ["c", "d"].map(|name| (m.decls.func_by_name(name).unwrap(), CompiledFunction::default()));
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let opts = ObjectOptions { unwind_info: false, fold_identical: false, ..Default::default() };
        let bytes = write(&triple, &m.decls, &funcs, &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(matches!(obj.flags(), object::FileFlags::MachO { flags } if flags & macho::MH_SUBSECTIONS_VIA_SYMBOLS != 0));
        let text = obj.section_by_name("__text").unwrap();
        assert_eq!(text.data().unwrap(), &[0; 5]);
        for (name, offset) in [("_c", 0), ("_d", 4)] {
            let symbol = obj.symbols().find(|symbol| symbol.name().ok() == Some(name)).unwrap();
            assert_eq!(symbol.section_index(), Some(text.index()));
            assert_eq!(symbol.address(), text.address() + offset);
        }
    }

    fn sectioned(section: &str, relocs: bool) -> Result<Vec<u8>, ObjectError> {
        let reloc = if relocs { " reloc 0 @f" } else { "" };
        let src = format!(
            "data @reg export data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"{reloc}\nfunc @f(i64) -> i64 export {{\nblock0(v0: i64):\n  return v0\n}}\n"
        );
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let id = m.decls.data_by_name("reg").unwrap();
        m.decls.datas[id.index()].section = Some(section.to_string());
        let f = CompiledFunction { code: 0xd65f_03c0u32.to_le_bytes().to_vec(), align: 4, ..Default::default() };
        let funcs = [(m.decls.func_by_name("f").unwrap(), f)];
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: false, fold_identical: true, ..Default::default() })
    }

    #[test]
    fn link_section_statics_get_their_own_section() {
        let bytes = sectioned("__DATA,__mycol,regular,no_dead_strip", true).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let sec = obj.section_by_name("__mycol").unwrap();
        assert_eq!(sec.segment_name().unwrap(), Some("__DATA"));
        let object::SectionFlags::MachO { flags } = sec.flags() else { panic!("{:?}", sec.flags()) };
        assert_eq!(flags & macho::SECTION_TYPE, macho::S_REGULAR);
        assert_ne!(flags & macho::S_ATTR_NO_DEAD_STRIP, 0);
        let sym = obj.symbols().find(|s| s.name() == Ok("_reg")).unwrap();
        assert_eq!(sym.section_index(), Some(sec.index()));
        assert_eq!(sec.data().unwrap(), &[0; 8]);
        let relocs: Vec<_> = sec.relocations().collect();
        assert_eq!(relocs.len(), 1);
        assert_eq!(relocs[0].0, 0);
        let object::RelocationTarget::Symbol(target) = relocs[0].1.target() else { panic!("{:?}", relocs[0].1) };
        assert_eq!(obj.symbol_by_index(target).unwrap().name(), Ok("_f"));
    }

    /// The DYLD interposing tuples (`__DATA,__interpose,interposing`):
    /// pairs of function pointers dyld swaps when the image is loaded.
    #[test]
    fn link_section_interposing_sections_get_their_type() {
        let bytes = sectioned("__DATA,__interpose,interposing", true).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let sec = obj.section_by_name("__interpose").unwrap();
        assert_eq!(sec.segment_name().unwrap(), Some("__DATA"));
        let object::SectionFlags::MachO { flags } = sec.flags() else { panic!("{:?}", sec.flags()) };
        assert_eq!(flags, macho::S_INTERPOSING);
        assert_eq!(sec.relocations().count(), 1);
    }

    #[test]
    fn link_section_errors_name_the_attribute() {
        for bad in [
            "__DATA",
            "__DATA,__a_section_name_too_long",
            "__DATA,__x,bogus",
            "__DATA,__x,regular,bogus_attr",
            "__DATA,__x,thread_local_regular",
        ] {
            let e = sectioned(bad, false).unwrap_err();
            assert!(e.0.contains("link_section"), "{bad}: {e}");
        }
    }

    #[test]
    fn macho_init_funcs_and_link_section_share_one_section() {
        for init_first in [true, false] {
            let mut m = forge_ir::Module::new();
            let f1 = m.declare_func("ctor1", Default::default(), Linkage::Export);
            let f2 = m.declare_func("ctor2", Default::default(), Linkage::Export);
            let add_init = |m: &mut forge_ir::Module| {
                let id = m.declare_data("init_a", Linkage::Local, DataKind::MachOInitFuncs);
                m.decls.define_data(id, 8, vec![0; 8], vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f1), addend: 0, rel32: false }]);
            };
            let add_attr = |m: &mut forge_ir::Module| {
                let id = m.declare_data("init_b", Linkage::Local, DataKind::ReadOnly);
                m.decls.define_data(id, 8, vec![0; 8], vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f2), addend: 0, rel32: false }]);
                m.decls.datas[id.index()].section = Some("__DATA,__mod_init_func,mod_init_funcs,no_dead_strip".into());
            };
            if init_first {
                add_init(&mut m);
                add_attr(&mut m);
            } else {
                add_attr(&mut m);
                add_init(&mut m);
            }
            let ret = CompiledFunction { code: 0xd65f_03c0u32.to_le_bytes().to_vec(), align: 4, ..Default::default() };
            let funcs = [(f1, ret.clone()), (f2, ret)];
            let triple = Triple::parse("aarch64-apple-darwin").unwrap();
            let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: false, fold_identical: true, ..Default::default() }).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let secs: Vec<_> = obj.sections().filter(|s| s.name() == Ok("__mod_init_func")).collect();
            assert_eq!(secs.len(), 1, "init_first={init_first}: duplicate __mod_init_func sections");
            let sec = &secs[0];
            assert_eq!(sec.segment_name().unwrap(), Some("__DATA"));
            let object::SectionFlags::MachO { flags } = sec.flags() else { panic!("{:?}", sec.flags()) };
            assert_eq!(flags, macho::S_MOD_INIT_FUNC_POINTERS | macho::S_ATTR_NO_DEAD_STRIP);
            assert_eq!(sec.data().unwrap().len(), 16);
            assert_eq!(sec.relocations().count(), 2);
        }

        // A conflicting section type for `__DATA,__mod_init_func` must fail instead of duplicating.
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("ctor1", Default::default(), Linkage::Export);
        let a = m.declare_data("init_a", Linkage::Local, DataKind::MachOInitFuncs);
        m.decls.define_data(a, 8, vec![0; 8], vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f), addend: 0, rel32: false }]);
        let b = m.declare_data("init_b", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(b, 8, vec![0; 8], Vec::new());
        m.decls.datas[b.index()].section = Some("__DATA,__mod_init_func,regular,no_dead_strip".into());
        let ret = CompiledFunction { code: 0xd65f_03c0u32.to_le_bytes().to_vec(), align: 4, ..Default::default() };
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let err = write(&triple, &m.decls, &[(f, ret)], &ObjectOptions { unwind_info: false, fold_identical: true, ..Default::default() }).unwrap_err();
        assert!(err.0.contains("__mod_init_func"), "{err}");
    }

    /// Rust and C++ functions with landing pads in one object: each
    /// compact unwind entry names its own personality routine, and the
    /// C++ type table refers to `_ZTIi` through the GOT.
    #[test]
    fn rust_and_cxx_personalities_in_one_object() {
        let src = "data @_ZTIi import data align 8 zero 8\nfunc @r() export {\nblock0:\n  return\n}\nfunc @c() export {\nblock0:\n  return\n}\n";
        let m = forge_ir::parse::parse_module(src).unwrap();
        let d = &m.decls;
        let eh = forge_ir::EhTable {
            personality: Personality::Cxx,
            types: vec![d.data_by_name("_ZTIi").unwrap()],
            actions: vec![forge_ir::EhAction { cleanup: false, clauses: vec![forge_ir::EhClause::Catch(0)] }],
        };
        let site = |action| forge_codegen::CallSite { start: 0, len: 4, pad: 4, action };
        let (cxx_lsda, cxx_relocs) = forge_codegen::build_lsda_eh(&mut [site(2)], 8, Some(&eh));
        let rust_lsda = forge_codegen::build_lsda(&mut [site(1)], 8);
        for x86 in [false, true] {
            let cf = |lsda: &[u8], lsda_relocs: &[(u32, forge_ir::DataId)], personality| CompiledFunction {
                code: if x86 { vec![0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xc3] } else { [0xd503201fu32, 0xd65f03c0].into_iter().flat_map(u32::to_le_bytes).collect() },
                align: 4,
                unwind: UnwindInfo::CompactUnwind(if x86 { 0x0100_0000 } else { 0x0200_0000 }),
                lsda: lsda.to_vec(),
                lsda_relocs: lsda_relocs.to_vec(),
                personality,
                ..Default::default()
            };
            let funcs = [
                (d.func_by_name("r").unwrap(), cf(&rust_lsda, &[], Personality::Rust)),
                (d.func_by_name("c").unwrap(), cf(&cxx_lsda, &cxx_relocs, Personality::Cxx)),
            ];
            let triple = Triple::parse(if x86 { "x86_64-apple-darwin" } else { "aarch64-apple-darwin" }).unwrap();
            let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() }).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let name = |r: &object::Relocation| {
                let object::RelocationTarget::Symbol(i) = r.target() else { panic!("{r:?}") };
                obj.symbol_by_index(i).unwrap().name().unwrap().to_string()
            };
            let unwind = obj.section_by_name("__compact_unwind").unwrap();
            let mut personalities: Vec<_> = unwind.relocations().filter(|(at, _)| at % 32 == 16).map(|(at, r)| (at, name(&r))).collect();
            personalities.sort();
            assert_eq!(personalities, [(16, "_rust_eh_personality".to_string()), (48, "___gxx_personality_v0".to_string())]);
            let et = obj.section_by_name("__gcc_except_tab").unwrap();
            let data = et.data().unwrap();
            let rs: Vec<_> = et.relocations().map(|(at, r)| (at, r.flags(), name(&r))).collect();
            assert_eq!(rs.len(), 1, "{rs:?}");
            let (at, flags, target) = &rs[0];
            assert_eq!(target, "__ZTIi");
            let r_type = if x86 { macho::X86_64_RELOC_GOT } else { macho::ARM64_RELOC_POINTER_TO_GOT };
            assert_eq!(*flags, object::RelocationFlags::MachO { r_type, r_pcrel: true, r_length: 2 });
            // At the type entry of the C++ table.
            let start = *at as usize - cxx_relocs[0].0 as usize;
            assert_eq!(data[start..start + 2], [0xff, 0x9b]);
            // `pcrel` from the field's start: the `+4` bias of x86-64's GOT
            // references is in the field.
            let field = u32::from_le_bytes(data[*at as usize..*at as usize + 4].try_into().unwrap());
            assert_eq!(field, if x86 { 4 } else { 0 });
        }
    }

    /// ld64 keeps one weak atom of a name for all the objects of a link. An
    /// exception table that names a type information object of its own
    /// object (`local`: a class of an anonymous namespace) is no other
    /// object's table, whatever its bytes and the names of its types: it
    /// gets an unkeyed private name and stays out of the coalescing. One
    /// that names an exported type is keyed as before.
    #[test]
    fn exception_tables_naming_local_typeinfo_are_not_coalesced() {
        let src = "data @_ZTIN12_GLOBAL__N_11EE local rodata align 8 zero 16\ndata @_ZTIi import data align 8 zero 8\nfunc @l() export {\nblock0:\n  return\n}\nfunc @e() export {\nblock0:\n  return\n}\n";
        let m = forge_ir::parse::parse_module(src).unwrap();
        let d = &m.decls;
        let table = |ty: &str| forge_ir::EhTable {
            personality: Personality::Cxx,
            types: vec![d.data_by_name(ty).unwrap()],
            actions: vec![forge_ir::EhAction { cleanup: false, clauses: vec![forge_ir::EhClause::Catch(0)] }],
        };
        let site = || forge_codegen::CallSite { start: 0, len: 4, pad: 4, action: 2 };
        let (local_lsda, local_relocs) = forge_codegen::build_lsda_eh(&mut [site()], 8, Some(&table("_ZTIN12_GLOBAL__N_11EE")));
        let (export_lsda, export_relocs) = forge_codegen::build_lsda_eh(&mut [site()], 8, Some(&table("_ZTIi")));
        // (The same bytes: only the type differs.)
        assert_eq!(local_lsda, export_lsda);
        for x86 in [false, true] {
            let cf = |lsda: &[u8], lsda_relocs: &[(u32, forge_ir::DataId)]| CompiledFunction {
                code: if x86 { vec![0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xc3] } else { [0xd503201fu32, 0xd65f03c0].into_iter().flat_map(u32::to_le_bytes).collect() },
                align: 4,
                unwind: UnwindInfo::CompactUnwind(if x86 { 0x0100_0000 } else { 0x0200_0000 }),
                lsda: lsda.to_vec(),
                lsda_relocs: lsda_relocs.to_vec(),
                personality: Personality::Cxx,
                ..Default::default()
            };
            let funcs = [(d.func_by_name("l").unwrap(), cf(&local_lsda, &local_relocs)), (d.func_by_name("e").unwrap(), cf(&export_lsda, &export_relocs))];
            let triple = Triple::parse(if x86 { "x86_64-apple-darwin" } else { "aarch64-apple-darwin" }).unwrap();
            let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() }).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            // The LSDA field of each compact unwind entry, in function order.
            let unwind = obj.section_by_name("__compact_unwind").unwrap();
            let mut lsdas: Vec<_> = unwind
                .relocations()
                .filter(|(at, _)| at % 32 == 24)
                .map(|(at, r)| {
                    let object::RelocationTarget::Symbol(i) = r.target() else { panic!("{r:?}") };
                    (at, obj.symbol_by_index(i).unwrap())
                })
                .collect();
            lsdas.sort_by_key(|x| x.0);
            assert_eq!(lsdas.len(), 2, "x86: {x86}");
            let (local, export) = (&lsdas[0].1, &lsdas[1].1);
            let local_name = local.name().unwrap();
            assert!(local_name.starts_with("lGCC_except_table"), "x86: {x86}: {local_name}");
            assert!(!local.is_weak() && !local.is_global(), "x86: {x86}: {local:?}");
            let export_name = export.name().unwrap();
            assert!(export_name.starts_with("l_forge.e."), "x86: {x86}: {export_name}");
            assert!(export.is_weak() && export.scope() == SymbolScope::Linkage, "x86: {x86}: {export:?}");
            // Two tables, each referring to its own type.
            let et = obj.section_by_name("__gcc_except_tab").unwrap();
            assert!(et.data().unwrap().len() >= 2 * local_lsda.len(), "x86: {x86}");
            let targets: Vec<_> = et.relocations().map(|(_, r)| r.target()).collect();
            assert_eq!(targets.len(), 2, "x86: {x86}: {targets:?}");
            assert_ne!(targets[0], targets[1], "x86: {x86}");
            let named = |t: &object::RelocationTarget| match *t {
                object::RelocationTarget::Symbol(i) => obj.symbol_by_index(i).unwrap().name().unwrap() == "__ZTIi",
                _ => false,
            };
            assert_eq!(targets.iter().filter(|t| named(t)).count(), 1, "x86: {x86}: {targets:?}");
        }
    }

    #[test]
    fn distinct_functions_share_identical_exception_tables() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let table = forge_codegen::build_lsda(&mut [forge_codegen::CallSite { start: 0, len: 4, pad: 4, action: 0 }], 8);
        let function = |name, word: u32| {
            let cf = CompiledFunction {
                code: [word, 0xd65f03c0].into_iter().flat_map(u32::to_le_bytes).collect(),
                align: 4,
                unwind: UnwindInfo::CompactUnwind(0x0400_0000),
                lsda: table.clone(),
                ..Default::default()
            };
            (m.decls.func_by_name(name).unwrap(), cf)
        };
        let funcs = [function("a", 0xd63f0000), function("b", 0xd63f0020)];
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(obj.section_by_name("__gcc_except_tab").unwrap().data().unwrap(), table);
        let unwind = obj.section_by_name("__compact_unwind").unwrap();
        let refs: Vec<_> = unwind.relocations().filter(|(at, _)| at % 32 == 24).map(|(_, r)| (r.target(), r.addend())).collect();
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0], refs[1]);
    }

    /// The linker keeps one table of all the objects that have it: a weak
    /// private definition named after its contents.
    #[test]
    fn exception_tables_are_named_after_their_contents() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let tables = |name: &str, word: u32, pad: u32, fold_identical: bool| {
            let cf = CompiledFunction {
                code: [word, 0xd65f03c0].into_iter().flat_map(u32::to_le_bytes).collect(),
                align: 4,
                unwind: UnwindInfo::CompactUnwind(0x0400_0000),
                lsda: forge_codegen::build_lsda(&mut [forge_codegen::CallSite { start: 0, len: 4, pad, action: 0 }], 8),
                ..Default::default()
            };
            let funcs = [(m.decls.func_by_name(name).unwrap(), cf)];
            let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical, ..Default::default() }).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let sec = obj.section_by_name("__gcc_except_tab").unwrap().index();
            let syms: Vec<_> = obj.symbols().filter(|s| s.section_index() == Some(sec)).collect();
            assert_eq!(syms.len(), 1);
            assert_eq!((syms[0].is_weak(), syms[0].is_global()), (fold_identical, fold_identical));
            if fold_identical {
                assert_eq!(syms[0].scope(), SymbolScope::Linkage); // not exported by the linked image
            }
            syms[0].name().unwrap().to_string()
        };
        let key = tables("a", 0xd63f0000, 4, true);
        assert!(key.starts_with("l_forge.e.") && key.len() == 32, "{key}");
        assert_eq!(tables("b", 0xd63f0020, 4, true), key);
        assert_ne!(tables("b", 0xd63f0020, 8, true), key);
        assert_eq!(tables("a", 0xd63f0000, 4, false), "lGCC_except_table0");
    }

    /// The same on x86-64, where each CGU is its own object: two objects
    /// whose functions differ but whose call-site tables are equal define
    /// one weak private atom of the same name, which ld64 coalesces; the
    /// compact-unwind entry of each still points at it.
    #[test]
    fn x86_64_exception_tables_coalesce_across_objects() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let triple = Triple::parse("x86_64-apple-darwin").unwrap();
        let object = |name: &str, code: &[u8], pad: u32| {
            let cf = CompiledFunction {
                code: code.to_vec(),
                align: 16,
                unwind: UnwindInfo::CompactUnwind(0x0100_0000),
                lsda: forge_codegen::build_lsda(&mut [forge_codegen::CallSite { start: 0, len: 1, pad, action: 0 }], 8),
                ..Default::default()
            };
            let funcs = [(m.decls.func_by_name(name).unwrap(), cf)];
            write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() }).unwrap()
        };
        let table = |bytes: &[u8]| {
            let obj = object::File::parse(bytes).unwrap();
            let sec = obj.section_by_name("__gcc_except_tab").unwrap();
            let syms: Vec<_> = obj.symbols().filter(|s| s.section_index() == Some(sec.index())).collect();
            assert_eq!(syms.len(), 1);
            assert!(syms[0].is_weak() && syms[0].scope() == SymbolScope::Linkage);
            // The unwind entry's LSDA field is relocated against that atom.
            let cu = obj.section_by_name("__compact_unwind").unwrap();
            let lsda: Vec<_> = cu.relocations().filter(|(at, _)| at % 32 == 24).map(|(_, r)| r.target()).collect();
            assert_eq!(lsda, [object::RelocationTarget::Symbol(syms[0].index())]);
            (syms[0].name().unwrap().to_string(), sec.data().unwrap().to_vec())
        };
        let (a, ta) = table(&object("a", &[0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3], 4));
        let (b, tb) = table(&object("d", &[0x55, 0x48, 0x89, 0xe5, 0x90, 0x5d, 0xc3], 4));
        assert!(a.starts_with("l_forge.e."), "{a}");
        assert_eq!((a.as_str(), ta.as_slice()), (b.as_str(), tb.as_slice()));
        let (c, _) = table(&object("d", &[0x55, 0x48, 0x89, 0xe5, 0x90, 0x5d, 0xc3], 5));
        assert_ne!(a, c);
    }

    #[test]
    fn identical_code_folding() {
        let section_size = |obj: &object::File<'_>, name: &str| obj.section_by_name(name).unwrap().size();
        let plain = build(false);
        let plain = object::File::parse(&*plain).unwrap();
        assert_eq!(section_size(&plain, "__text"), 3 * 12 + 3 * 4);
        assert_eq!(section_size(&plain, "__const"), 4 * 3);
        assert_eq!(section_size(&plain, "__compact_unwind"), 6 * 32);

        let bytes = build(true);
        let obj = object::File::parse(&*bytes).unwrap();
        // a = b; c = d (once a = b); w and e stay.
        assert_eq!(section_size(&obj, "__text"), 2 * 12 + 2 * 4);
        // The two identical anonymous "hi" are one; the named one stays.
        assert_eq!(section_size(&obj, "__const"), 3 * 3);
        assert_eq!(section_size(&obj, "__compact_unwind"), 4 * 32);
        let addr = |n: &str| obj.symbols().find(|s| s.name() == Ok(n)).map(|s| s.address());
        // A folded local function has no symbol; an exported one is an alias.
        assert!(addr("_a").is_some() && addr("_b").is_none());
        assert_eq!(addr("_c"), addr("_d"));
        assert!(addr("_d").is_some());
        assert_ne!(addr("_w"), addr("_c"));
        // Anonymous constants are linker-private, weak, and named after
        // their contents: "hi" and "ho".
        let keyed: Vec<_> = obj.symbols().filter(|s| s.name().is_ok_and(|n| n.starts_with("l_forge.c."))).collect();
        assert_eq!(keyed.len(), 2);
        assert!(keyed.iter().all(|s| s.is_weak() && s.is_global()));
        assert_ne!(keyed[0].name(), keyed[1].name());
        assert!(addr("_named").is_some());
        // Without folding both allocations retain distinct local symbols.
        let addr = |n: &str| plain.symbols().find(|s| s.name() == Ok(n)).map(|s| s.address());
        assert!(addr("lA.0").is_some() && addr("lA.1").is_some());
    }

    #[test]
    fn libcalls_use_folded_symbols_and_share_undefined_imports() {
        use forge_codegen::LibCall;
        let mut m = forge_ir::Module::new();
        // The representative comes later in declaration order.
        let copy = m.declare_func("memcpy", Default::default(), Linkage::Local);
        let rep = m.declare_func("copy", Default::default(), Linkage::Export);
        let caller = m.declare_func("caller", Default::default(), Linkage::Export);
        let leaf = CompiledFunction { code: 0xd65f03c0u32.to_le_bytes().to_vec(), ..Default::default() };
        let calls = CompiledFunction {
            code: [0x94000000u32; 3].into_iter().flat_map(u32::to_le_bytes).collect(),
            relocs: [LibCall::Memcpy, LibCall::Memset, LibCall::Memset].into_iter().enumerate().map(|(i, call)| {
                Reloc { offset: 4 * i as u32, kind: K::Arm64Call26, target: RelocTarget::LibCall(call), addend: 0 }
            }).collect(),
            ..Default::default()
        };
        let funcs = [(rep, leaf.clone()), (copy, leaf), (caller, calls)];
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(obj.symbols().filter(|s| s.name() == Ok("_memset") && s.is_undefined()).count(), 1);
        assert!(!obj.symbols().any(|s| s.name() == Ok("_memcpy")));
        for (off, reloc) in obj.section_by_name("__text").unwrap().relocations() {
            let object::RelocationTarget::Symbol(sym) = reloc.target() else { panic!("expected symbol relocation") };
            assert_eq!(obj.symbol_by_index(sym).unwrap().name().unwrap(), if off == 4 { "_copy" } else { "_memset" });
        }
    }

    #[test]
    fn only_local_forwarders_get_linker_private_names() {
        let mut m = forge_ir::Module::default();
        let local = m.declare_func("forge_cold_args_1", Default::default(), Linkage::Local);
        let export = m.declare_func("forge.shared.2", Default::default(), Linkage::Export);
        let code = CompiledFunction { code: 0xD65F_03C0u32.to_le_bytes().to_vec(), align: 4, ..Default::default() };
        let funcs = [(local, code.clone()), (export, code)];
        let t = Triple::parse("aarch64-apple-darwin").unwrap();
        let file = write(&t, &m.decls, &funcs, &ObjectOptions { fold_identical: false, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*file).unwrap();
        assert!(obj.symbols().any(|s| s.name() == Ok("l_forge_cold_args_1")));
        assert!(obj.symbols().any(|s| s.name() == Ok("_forge.shared.2")));
    }

    #[test]
    fn slow_path_name_shares_the_full_source_name_as_its_suffix() {
        let mut m = forge_ir::Module::default();
        m.decls.whole_program = true;
        let parent = m.declare_func("parse", Default::default(), Linkage::Export);
        let slow = m.declare_func("parse.slow", Default::default(), Linkage::Local);
        m.decls.funcs[slow.index()].inline = forge_ir::InlineHint::Never;
        let code = CompiledFunction { code: 0xD65F_03C0u32.to_le_bytes().to_vec(), align: 4, ..Default::default() };
        let funcs = [(parent, code.clone()), (slow, code)];
        let t = Triple::parse("aarch64-apple-darwin").unwrap();
        for (debug, spelling) in [(false, "_slow._parse"), (true, "_parse.slow")] {
            m.decls.debug = debug.then(Default::default);
            let file = write(&t, &m.decls, &funcs, &ObjectOptions { fold_identical: false, ..Default::default() }).unwrap();
            let obj = object::File::parse(&*file).unwrap();
            assert!(obj.symbols().any(|s| s.name() == Ok("_parse")));
            assert!(obj.symbols().any(|s| s.name() == Ok(spelling)));
        }
    }

    #[test]
    fn debug_keeps_local_allocation_name() {
        let mut m = forge_ir::parse::parse_module(r#"data @__forge_alloc.7 local rodata align 1 = "a""#).unwrap();
        m.decls.debug = Some(Default::default());
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &[], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(obj.symbols().any(|s| s.name() == Ok("l___forge_alloc.7")));
    }

    #[test]
    fn used_statics_are_not_dead_stripped() {
        let m = forge_ir::parse::parse_module(
            r#"
data @kept local rodata align 1 = "x" used
data @weak_kept weak rodata align 1 = "w" used
data @plain local rodata align 1 = "y"
"#,
        )
        .unwrap();
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &[], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let n_desc = |name: &str| match obj.symbols().find(|s| s.name() == Ok(name)).unwrap().flags() {
            object::SymbolFlags::MachO { n_desc } => n_desc,
            f => panic!("{f:?}"),
        };
        // `ld -dead_strip` keeps an atom only when its symbol says so, and a
        // weak `#[used]` static keeps its weak definition bits too.
        assert_ne!(n_desc("_kept") & macho::N_NO_DEAD_STRIP, 0);
        assert_eq!(
            n_desc("_weak_kept") & (macho::N_NO_DEAD_STRIP | macho::N_WEAK_DEF),
            macho::N_NO_DEAD_STRIP | macho::N_WEAK_DEF
        );
        assert_eq!(n_desc("_plain") & macho::N_NO_DEAD_STRIP, 0);
    }

    // The names of the constants of a module with a path string, a
    // `Location`-like record that points to it, and two tables of one
    // function pointer: a local function, then a hidden one.
    fn constant_names(path: &str) -> Vec<String> {
        let ir = format!(
            r#"
data @__forge_alloc.0 local rodata align 1 = "{path}"
data @__forge_alloc.1 local rodata align 8 = "\00\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.0
data @__forge_alloc.2 local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @private
data @__forge_alloc.3 local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @shared
func @private(i64) -> i64 local {{
block0(v0: i64):
  return v0
}}
func @shared(i64) -> i64 hidden {{
block0(v0: i64):
  return v0
}}
"#
        );
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let d = &m.decls;
        // Different code: identical functions are folded, and their tables.
        let ret = |n: &str, nops: usize| {
            let words = std::iter::repeat_n(0xD503_201Fu32, nops).chain([0xD65F_03C0]);
            let cf = CompiledFunction {
            lines: Vec::new(),
                code: words.flat_map(|w| w.to_le_bytes()).collect(),
                relocs: Vec::new(),
                align: 4,
                unwind: UnwindInfo::CompactUnwind(0x0200_0000),
                num_insts: nops as u32 + 1,
                lsda: Vec::new(),
                cold: false,
                ..Default::default()
            };
            (d.func_by_name(n).unwrap(), cf)
        };
        let funcs = vec![ret("private", 0), ret("shared", 1)];
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        // The string (`__TEXT,__const`), then the others (`__DATA,__const`).
        let in_data = |s: &object::Symbol<'_, '_>| {
            let section = obj.section_by_index(s.section_index().unwrap()).unwrap();
            section.segment_name().unwrap() == Some("__DATA")
        };
        let mut syms: Vec<(bool, u64, String)> = obj
            .symbols()
            .filter(|s| s.name().is_ok_and(|n| n.starts_with("l_forge.c.") || n.starts_with("lA.")))
            .map(|s| (in_data(&s), s.address(), s.name().unwrap().to_string()))
            .collect();
        syms.sort();
        syms.into_iter().map(|(_, _, n)| n).collect()
    }

    #[test]
    fn one_const_section_per_alignment() {
        let ir = r#"
data @s local rodata align 1 = "abc"
data @t local rodata align 8 = "\01\00\00\00\00\00\00\00"
data @u local rodata align 1 = "de"
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &[], &ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let consts: Vec<(u64, u64)> =
            obj.sections().filter(|s| s.name() == Ok("__const")).map(|s| (s.align(), s.size())).collect();
        assert_eq!(consts, [(8, 8), (1, 5)]);
    }

    #[test]
    fn constants_named_after_contents() {
        let a = constant_names("a.rs");
        assert_eq!(a, constant_names("a.rs"));
        let b = constant_names("b.rs");
        assert_eq!(a.len(), 4);
        // The string, and the record that points to it.
        assert!(a[0].starts_with("l_forge.c.") && a[1].starts_with("l_forge.c."));
        assert!(a[0] != b[0] && a[1] != b[1] && a[0] != a[1]);
        // A local function is another one in another object.
        assert_eq!(a[2], "lA.2");
        // A hidden one is the same everywhere.
        assert!(a[3].starts_with("l_forge.c."));
        assert_eq!(a[3], b[3]);
    }

    #[test]
    fn verbatim_x01_symbols_omit_macho_underscore_prefix() {
        let mut m = forge_ir::Module::new();
        let imp_cpp = m.declare_func("\x01__ZN7SkPaint8setColorEj", Default::default(), Linkage::Import);
        let imp_raw = m.declare_func("\x01raw_import", Default::default(), Linkage::Import);
        let imp_plain = m.declare_func("plain_import", Default::default(), Linkage::Import);
        let imp_data = m.declare_data("\x01__ZN8SkString9gEmptyRecE", Linkage::Import, DataKind::ReadOnly);
        let exp_raw_fn = m.declare_func("\x01raw_export_fn", Default::default(), Linkage::Export);
        let exp_raw_data = m.declare_data("\x01raw_export_data", Linkage::Export, DataKind::ReadOnly);
        m.decls.datas[exp_raw_data.index()].bytes = vec![1, 2, 3, 4];
        m.decls.datas[exp_raw_data.index()].align = 4;

        let caller = m.declare_func("caller", Default::default(), Linkage::Export);
        let caller_cf = CompiledFunction {
            code: vec![0; 16],
            relocs: vec![
                forge_codegen::Reloc { offset: 0, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(imp_cpp), addend: 0 },
                forge_codegen::Reloc { offset: 4, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(imp_raw), addend: 0 },
                forge_codegen::Reloc { offset: 8, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(imp_plain), addend: 0 },
                forge_codegen::Reloc { offset: 12, kind: RelocKind::Arm64Page21, target: RelocTarget::Data(imp_data), addend: 0 },
            ],
            align: 4,
            ..Default::default()
        };
        let raw_fn_cf = CompiledFunction { code: 0xD65F_03C0u32.to_le_bytes().to_vec(), align: 4, ..Default::default() };

        for triple_str in ["aarch64-apple-darwin", "x86_64-apple-darwin"] {
            let triple = Triple::parse(triple_str).unwrap();
            let mut caller_cf = caller_cf.clone();
            if triple.arch == Arch::X86_64 {
                caller_cf.relocs = vec![
                    forge_codegen::Reloc { offset: 0, kind: RelocKind::X86CallPc32, target: RelocTarget::Func(imp_cpp), addend: 0 },
                    forge_codegen::Reloc { offset: 4, kind: RelocKind::X86CallPc32, target: RelocTarget::Func(imp_raw), addend: 0 },
                    forge_codegen::Reloc { offset: 8, kind: RelocKind::X86CallPc32, target: RelocTarget::Func(imp_plain), addend: 0 },
                    forge_codegen::Reloc { offset: 12, kind: RelocKind::X86PcRel32, target: RelocTarget::Data(imp_data), addend: 0 },
                ];
            }
            let bytes = write(&triple, &m.decls, &[(caller, caller_cf), (exp_raw_fn, raw_fn_cf.clone())], &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let names: Vec<String> = obj.symbols().filter_map(|s| s.name().ok().map(str::to_string)).collect();
            assert!(names.iter().any(|n| n == "__ZN7SkPaint8setColorEj"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "__ZN8SkString9gEmptyRecE"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "raw_import"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "raw_export_fn"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "raw_export_data"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_plain_import"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_caller"), "{triple_str}: {names:?}");
            assert!(!names.iter().any(|n| n.contains('\x01')), "{triple_str}: {names:?}");
            assert!(!names.iter().any(|n| n == "___ZN7SkPaint8setColorEj"), "{triple_str}: {names:?}");
            assert!(!names.iter().any(|n| n == "_raw_import" || n == "_raw_export_fn" || n == "_raw_export_data"), "{triple_str}: {names:?}");
        }
    }

    #[test]
    fn relocations_of_the_other_architecture_are_rejected() {
        // A Mach-O object is for one architecture, whose relocation types are
        // its own: a kind of the other architecture would write a type the
        // linker reads as something else.
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let f = d.func_by_name("a").unwrap();
        let x86 = [K::X86CallPc32, K::X86PcRel32, K::X86GotPcRel32, K::X86TlvPcRel32];
        let arm = [
            K::Arm64Call26,
            K::Arm64Page21,
            K::Arm64PageOff12,
            K::Arm64GotPage21,
            K::Arm64GotPageOff12,
            K::Arm64TlvPage21,
            K::Arm64TlvPageOff12,
        ];
        for (triple, kinds) in [("aarch64-apple-darwin", &x86[..]), ("x86_64-apple-darwin", &arm[..])] {
            let triple = Triple::parse(triple).unwrap();
            for &kind in kinds {
                let cf = CompiledFunction {
                    code: vec![0; 8],
                    relocs: vec![Reloc { offset: 0, kind, target: RelocTarget::Func(f), addend: 0 }],
                    align: 4,
                    ..Default::default()
                };
                let err = write(&triple, d, &[(f, cf)], &ObjectOptions::default()).unwrap_err();
                assert!(err.0.contains("relocation"), "{triple} {kind:?}: {err}");
            }
        }
    }

    #[test]
    fn cold_text_section_relocs_and_compact_unwind() {
        let mut m = forge_ir::Module::new();
        let hot = m.declare_func("hot_fn", Default::default(), Linkage::Export);
        let cold1 = m.declare_func("cold_fn_1", Default::default(), Linkage::Export);
        let cold2 = m.declare_func("cold_fn_2", Default::default(), Linkage::Export);
        let hot_cf = CompiledFunction {
            code: [0x9400_0000u32, 0xD65F_03C0].into_iter().flat_map(u32::to_le_bytes).collect(),
            relocs: vec![Reloc { offset: 0, kind: K::Arm64Call26, target: RelocTarget::Func(cold1), addend: 0 }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 2,
            ..Default::default()
        };
        let cold1_cf = CompiledFunction {
            code: [0x9400_0000u32, 0xD65F_03C0].into_iter().flat_map(u32::to_le_bytes).collect(),
            relocs: vec![Reloc { offset: 0, kind: K::Arm64Call26, target: RelocTarget::Func(hot), addend: 0 }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0400_0001),
            num_insts: 2,
            lsda: vec![0xff, 0xff, 0x01, 0x04, 0x00, 0x04, 0x00, 0x00],
            cold: true,
            ..Default::default()
        };
        let cold2_cf = CompiledFunction {
            code: [0xD503_201Fu32, 0xD65F_03C0].into_iter().flat_map(u32::to_le_bytes).collect(),
            relocs: vec![],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 2,
            cold: true,
            ..Default::default()
        };
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let opts = ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() };

        // Without any cold functions, `__text_cold` is omitted.
        let hot_only = write(&triple, &m.decls, &[(hot, hot_cf.clone())], &opts).unwrap();
        let hot_obj = object::File::parse(&*hot_only).unwrap();
        assert!(hot_obj.section_by_name("__text_cold").is_none());

        // With cold functions, `__TEXT,__text_cold` holds cold symbols, relocs, and compact unwind targets.
        let bytes = write(&triple, &m.decls, &[(hot, hot_cf), (cold1, cold1_cf), (cold2, cold2_cf)], &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let text_sec = obj.section_by_name("__text").unwrap();
        let cold_sec = obj.section_by_name("__text_cold").unwrap();
        assert_eq!(cold_sec.segment_name().unwrap(), Some("__TEXT"));
        let object::SectionFlags::MachO { flags } = cold_sec.flags() else { panic!() };
        assert_ne!(flags & macho::S_ATTR_PURE_INSTRUCTIONS, 0);
        assert_ne!(flags & macho::S_ATTR_SOME_INSTRUCTIONS, 0);

        let hot_sym = obj.symbol_by_name("_hot_fn").unwrap();
        let cold1_sym = obj.symbol_by_name("_cold_fn_1").unwrap();
        let cold2_sym = obj.symbol_by_name("_cold_fn_2").unwrap();
        assert_eq!(hot_sym.section_index(), Some(text_sec.index()));
        assert_eq!(cold1_sym.section_index(), Some(cold_sec.index()));
        assert_eq!(cold2_sym.section_index(), Some(cold_sec.index()));
        assert_eq!(cold1_sym.address(), cold_sec.address());
        assert_eq!(cold2_sym.address(), cold_sec.address() + 8);

        // Cross-section branch relocations in both `__text` and `__text_cold`.
        let text_relocs: Vec<_> = text_sec.relocations().collect();
        assert_eq!(text_relocs.len(), 1);
        let cold_relocs: Vec<_> = cold_sec.relocations().collect();
        assert_eq!(cold_relocs.len(), 1);
        let object::RelocationTarget::Symbol(tgt) = cold_relocs[0].1.target() else { panic!() };
        assert_eq!(obj.symbol_by_index(tgt).unwrap().name(), Ok("_hot_fn"));

        // Compact unwind entries target `__text` for hot and `__text_cold` for cold functions.
        let cu = obj.section_by_name("__compact_unwind").unwrap();
        assert_eq!(cu.data().unwrap().len(), 3 * 32);
        let mut cu_targets: Vec<(u64, object::SectionIndex)> = cu
            .relocations()
            .filter(|(off, _)| off % 32 == 0)
            .map(|(off, r)| match r.target() {
                object::RelocationTarget::Section(si) => (off, si),
                object::RelocationTarget::Symbol(si) => (off, obj.symbol_by_index(si).unwrap().section_index().unwrap()),
                other => panic!("unexpected cu target {other:?}"),
            })
            .collect();
        cu_targets.sort_by_key(|&(off, _)| off);
        assert_eq!(cu_targets, vec![(0, text_sec.index()), (32, cold_sec.index()), (64, cold_sec.index())]);
    }

    #[test]
    fn cold_text_section_emits_dwarf_ranges() {
        let mut m = forge_ir::Module::new();
        let hot = m.declare_func("hot_fn", Default::default(), Linkage::Export);
        let cold = m.declare_func("cold_fn", Default::default(), Linkage::Export);
        m.decls.debug = Some(Box::new(forge_ir::DebugInfo {
            producer: "forge".into(),
            name: "unit.rs".into(),
            comp_dir: "/src".into(),
            files: vec!["unit.rs".into()],
            funcs: vec![
                forge_ir::DebugFunc { func: hot, name: "hot_fn".into(), linkage_name: "hot_fn".into(), file: 0, line: 10 },
                forge_ir::DebugFunc { func: cold, name: "cold_fn".into(), linkage_name: "cold_fn".into(), file: 0, line: 20 },
            ],
            vars: Vec::new(),
            ..Default::default()
        }));
        let hot_cf = CompiledFunction {
            code: [0xD503_201Fu32, 0xD65F_03C0].into_iter().flat_map(u32::to_le_bytes).collect(),
            lines: vec![(0, forge_ir::pack_loc(0, 11, 1))],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 2,
            ..Default::default()
        };
        let cold_cf = CompiledFunction {
            code: [0xD503_201Fu32, 0xD503_201F, 0xD65F_03C0].into_iter().flat_map(u32::to_le_bytes).collect(),
            lines: vec![(0, forge_ir::pack_loc(0, 21, 1))],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 3,
            cold: true,
            ..Default::default()
        };
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let opts = ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() };

        // Without cold functions, `__debug_ranges` is omitted (single DW_AT_low_pc/high_pc).
        let hot_only = write(&triple, &m.decls, &[(hot, hot_cf.clone())], &opts).unwrap();
        let hot_obj = object::File::parse(&*hot_only).unwrap();
        assert!(hot_obj.section_by_name("__debug_ranges").is_none());

        // With hot + cold functions, `__DWARF,__debug_ranges` covers both ranges + terminator.
        let bytes = write(&triple, &m.decls, &[(hot, hot_cf), (cold, cold_cf)], &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let text_sec = obj.section_by_name("__text").unwrap();
        let cold_sec = obj.section_by_name("__text_cold").unwrap();
        let ranges_sec = obj.section_by_name("__debug_ranges").expect("expected __debug_ranges");
        assert_eq!(ranges_sec.segment_name().unwrap(), Some("__DWARF"));
        // 2 range pairs (hot, cold) + (0, 0) terminator = 3 * 16 = 48 bytes.
        let rdata = ranges_sec.data().unwrap();
        assert_eq!(rdata.len(), 48);
        let words: Vec<u64> = rdata.as_chunks::<8>().0.iter().copied().map(u64::from_le_bytes).collect();
        assert_eq!(
            words,
            vec![
                text_sec.address(),
                text_sec.address() + 8,
                cold_sec.address(),
                cold_sec.address() + 12,
                0,
                0,
            ]
        );
        // 4 relocations (begin/end for hot and cold).
        assert_eq!(ranges_sec.relocations().count(), 4);
        // Abbrev table must contain DW_AT_ranges (0x55) with DW_FORM_sec_offset (0x17).
        let abbrev = obj.section_by_name("__debug_abbrev").unwrap().data().unwrap();
        assert!(abbrev.windows(2).any(|w| w == [0x55, 0x17]), "expected DW_AT_ranges in __debug_abbrev");
    }

    #[test]
    fn x86_64_dwarf_cfi_emits_mode_dwarf_and_eh_frame() {
        let m = forge_ir::parse::parse_module(
            r#"
func @win_hot() win64cc export {
block0:
  return
}
func @win_lsda() win64cc export {
block0:
  return
}
func @win_cold() win64cc local {
block0:
  return
}
"#,
        )
        .unwrap();
        let cfi = vec![0x41, 0x0e, 16, 0x86, 2, 0x43, 0x0d, 6, 0x41, 0x84, 3, 0x41, 0x85, 4];
        let funcs = vec![
            (
                m.decls.func_by_name("win_hot").unwrap(),
                CompiledFunction {
                    code: vec![0x55, 0x48, 0x89, 0xe5, 0x56, 0x57, 0x5f, 0x5e, 0x5d, 0xc3],
                    relocs: vec![],
                    align: 16,
                    unwind: UnwindInfo::DwarfCfi(cfi.clone()),
                    num_insts: 10,
                    lsda: Vec::new(),
                    lines: Vec::new(),
                    cold: false,
                    ..Default::default()
                },
            ),
            (
                m.decls.func_by_name("win_lsda").unwrap(),
                CompiledFunction {
                    code: vec![0x55, 0x48, 0x89, 0xe5, 0x56, 0x57, 0x5f, 0x5e, 0x5d, 0xc3],
                    relocs: vec![],
                    align: 16,
                    unwind: UnwindInfo::DwarfCfi(cfi.clone()),
                    num_insts: 10,
                    lsda: vec![0xff, 0xff, 0x01, 0x00],
                    lines: Vec::new(),
                    cold: false,
                    ..Default::default()
                },
            ),
            (
                m.decls.func_by_name("win_cold").unwrap(),
                CompiledFunction {
                    code: vec![0x55, 0x48, 0x89, 0xe5, 0x56, 0x57, 0x5f, 0x5e, 0x5d, 0xc3],
                    relocs: vec![],
                    align: 16,
                    unwind: UnwindInfo::DwarfCfi(cfi.clone()),
                    num_insts: 10,
                    lsda: Vec::new(),
                    lines: Vec::new(),
                    cold: true,
                    ..Default::default()
                },
            ),
        ];
        let triple = Triple::parse("x86_64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let cu = obj.section_by_name("__compact_unwind").unwrap().data().unwrap();
        assert_eq!(cu.len(), 3 * 32);
        // Every DwarfCfi entry uses UNWIND_X86_64_MODE_DWARF (0x0400_0000) without UNWIND_HAS_LSDA.
        for i in 0..3 {
            let enc = u32::from_le_bytes(cu[i * 32 + 12..i * 32 + 16].try_into().unwrap());
            assert_eq!(enc, 0x0400_0000, "entry {i}");
        }
        let eh = obj.section_by_name("__eh_frame").expect("expected __eh_frame");
        assert_eq!(eh.segment_name().unwrap(), Some("__TEXT"));
        let eh_data = eh.data().unwrap();
        assert_eq!(eh_data.windows(cfi.len()).filter(|w| *w == cfi.as_slice()).count(), 3);
        // One GOT-relative relocation for the zPLR CIE's personality routine.
        assert_eq!(eh.relocations().count(), 1);
        // Verify patched pc_begin fields resolve to each function's exact symbol address.
        let text_addr = obj.section_by_name("__text").unwrap().address();
        let cold_addr = obj.section_by_name("__text_cold").unwrap().address();
        let et_addr = obj.section_by_name("__gcc_except_tab").unwrap().address();
        let eh_addr = eh.address();
        let mut at = 0usize;
        let mut fde_pcs = Vec::new();
        let mut fde_lsdas = Vec::new();
        while at < eh_data.len() {
            let len = u32::from_le_bytes(eh_data[at..at + 4].try_into().unwrap()) as usize;
            let id = u32::from_le_bytes(eh_data[at + 4..at + 8].try_into().unwrap());
            if id != 0 {
                let pc_off = at + 8;
                let rel = i64::from_le_bytes(eh_data[pc_off..pc_off + 8].try_into().unwrap());
                fde_pcs.push((eh_addr + pc_off as u64).wrapping_add(rel as u64));
                let aug_len = eh_data[at + 24];
                if aug_len == 8 {
                    let lsda_off = at + 25;
                    let lrel = i64::from_le_bytes(eh_data[lsda_off..lsda_off + 8].try_into().unwrap());
                    fde_lsdas.push((eh_addr + lsda_off as u64).wrapping_add(lrel as u64));
                }
            }
            at += 4 + len;
        }
        assert_eq!(fde_pcs, vec![text_addr, text_addr + 16, cold_addr]);
        assert_eq!(fde_lsdas, vec![et_addr]);
    }

    /// What compact unwind has no words for on arm64: an asynchronous frame of
    /// Swift's.
    #[test]
    fn arm64_dwarf_cfi() {
        let m = forge_ir::parse::parse_module("func @plain() export {\nblock0:\n  return\n}\nfunc @lands() export {\nblock0:\n  return\n}\n").unwrap();
        let cfi = vec![0x02, 12, 0x0c, 29, 16, 0x9e, 1, 0x9d, 2, 0x93, 4];
        let func = |name: &str, lsda: Vec<u8>| {
            let code = [0x52800000u32, 0xd65f03c0].iter().flat_map(|w| w.to_le_bytes()).collect();
            let unwind = UnwindInfo::DwarfCfi(cfi.clone());
            (m.decls.func_by_name(name).unwrap(), CompiledFunction { code, align: 4, unwind, num_insts: 2, lsda, ..Default::default() })
        };
        let funcs = [func("plain", Vec::new()), func("lands", vec![0xff, 0xff, 0x01, 0x00])];
        let triple = Triple::parse("arm64-apple-macosx14.0.0").unwrap();
        let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let word = |data: &[u8], at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        let cu = obj.section_by_name("__compact_unwind").unwrap().data().unwrap();
        // UNWIND_ARM64_MODE_DWARF: the linker finds the FDE.
        assert_eq!([word(cu, 12), word(cu, 32 + 12)], [0x0300_0000; 2]);
        let eh = obj.section_by_name("__eh_frame").unwrap();
        let data = eh.data().unwrap();
        assert_eq!(data.windows(cfi.len()).filter(|w| *w == cfi.as_slice()).count(), 2);
        // Both CIEs: code by 1, data by -8, the return address in x30, and the
        // frame's address in sp at the entry.
        for head in [&b"zR\0\x01\x78\x1e\x01\x10\x0c\x1f\x00"[..], b"zPLR\0\x01\x78\x1e\x07\x9b"] {
            assert_eq!(data.windows(head.len()).filter(|w| *w == head).count(), 1, "{head:x?}");
        }
        let relocs: Vec<_> = eh.relocations().map(|(_, r)| r.flags()).collect();
        let personality = RelocationFlags::MachO { r_type: macho::ARM64_RELOC_POINTER_TO_GOT, r_pcrel: true, r_length: 2 };
        assert_eq!(relocs, [personality]);
        let text = obj.section_by_name("__text").unwrap().address();
        let (mut at, mut pcs) = (0, Vec::new());
        while at < data.len() {
            if word(data, at + 4) != 0 {
                let rel = i64::from_le_bytes(data[at + 8..at + 16].try_into().unwrap());
                pcs.push((eh.address() + at as u64 + 8).wrapping_add_signed(rel));
            }
            at += 4 + word(data, at) as usize;
        }
        assert_eq!(pcs, [text, text + 8]);
    }

    /// A `#[link_section]` may name a section the writer also emits. The
    /// __eh_frame fixups must use the writer's __text, not the namesake.
    #[test]
    fn eh_frame_uses_the_writers_text_section() {
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("cfi_fn", Default::default(), Linkage::Export);
        let d = m.declare_data("dup", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(d, 8, vec![1; 8], vec![]);
        m.decls.datas[d.index()].section = Some("__TEXT,__text,regular,pure_instructions+some_instructions".into());
        let cf = CompiledFunction {
            code: vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3],
            align: 4,
            unwind: UnwindInfo::DwarfCfi(vec![0x0e, 0x10]),
            ..Default::default()
        };
        let triple = Triple::parse("x86_64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &[(f, cf)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let texts: Vec<_> = obj
            .sections()
            .filter(|s| s.name() == Ok("__text") && s.segment_name().unwrap() == Some("__TEXT"))
            .collect();
        assert_eq!(texts.len(), 2, "the static asks for a second __text section");
        let eh = obj.section_by_name("__eh_frame").unwrap();
        let eh_addr = eh.address();
        let eh_data = eh.data().unwrap();
        let mut at = 0;
        while at + 16 <= eh_data.len() {
            let len = u32::from_le_bytes(eh_data[at..at + 4].try_into().unwrap()) as usize;
            let id = u32::from_le_bytes(eh_data[at + 4..at + 8].try_into().unwrap());
            if id != 0 {
                // The FDE pc_begin is DW_EH_PE_pcrel: field address + value.
                let field = at + 8;
                let rel = i64::from_le_bytes(eh_data[field..field + 8].try_into().unwrap());
                assert_eq!(
                    (eh_addr + field as u64).wrapping_add(rel as u64),
                    texts[0].address(),
                    "the FDE must name the function in the writer`s __text"
                );
                return;
            }
            at += 4 + len;
        }
        panic!("no FDE in __eh_frame");
    }

    #[test]
    fn macho_data_aliases_share_address_and_bind_same_name_imports() {
        use object::{Object as _, ObjectSymbol as _};
        let src = concat!(
            "data @impl_s local rodata align 8 = \"\\05\\00\\00\\00\\00\\00\\00\\00\"\n",
            "data @eii_s import rodata align 8 = \"\"\n",
            "data @ptr_table export rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @eii_s\n",
            "data_alias @eii_s export @impl_s\n",
        );
        let m = forge_ir::parse::parse_module(src).unwrap();
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &[], &ObjectOptions { unwind_info: false, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let impl_sym = obj.symbols().find(|s| s.name() == Ok("_impl_s")).unwrap();
        let eii_syms: Vec<_> = obj.symbols().filter(|s| s.name() == Ok("_eii_s")).collect();
        assert_eq!(eii_syms.len(), 1);
        assert!(eii_syms[0].is_definition());
        assert_eq!(eii_syms[0].section_index(), impl_sym.section_index());
        assert_eq!(eii_syms[0].address(), impl_sym.address());
    }

    /// An alias of a thread-local object is another name of its descriptor in
    /// `__thread_vars`, which the code calls, not of its initial content.
    #[test]
    fn aliases_of_thread_local_data_name_the_descriptor() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
        let src = concat!(
            "data @pad export tls align 4 = \"\\09\\00\\00\\00\"\n",
            "data @t export tls align 4 = \"\\01\\00\\00\\00\"\n",
            "data @weak weak tls align 4 = \"\\02\\00\\00\\00\"\n",
            "data @wide export tls align 4 zero 16\n",
            "data @zero local tls align 4 zero 4\n",
            "data @plain export data align 4 = \"\\03\\00\\00\\00\"\n",
            "data_alias @t_strong export @t\n",
            "data_alias @t_weak weak @t\n",
            "data_alias @t_local local @t\n",
            "data_alias @weak_strong export @weak\n",
            "data_alias @zero_strong export @zero\n",
            "data_alias @plain_weak weak @plain\n",
        );
        let m = forge_ir::parse::parse_module(src).unwrap();
        // A descriptor has no name for a place inside its object.
        let inside = forge_ir::parse::parse_module(&format!("{src}data_alias @inside export @wide + 8\n")).unwrap();
        for target in ["aarch64-apple-darwin", "x86_64-apple-darwin"] {
            let triple = Triple::parse(target).unwrap();
            let opts = ObjectOptions { unwind_info: false, ..Default::default() };
            let bytes = write(&triple, &m.decls, &[], &opts).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            // Section, address, and whether the symbol is weak.
            let at = |name: &str| {
                let s = obj.symbols().find(|s| s.name() == Ok(name)).unwrap_or_else(|| panic!("{name}"));
                let section = obj.section_by_index(s.section_index().unwrap()).unwrap();
                (section.name().unwrap().to_string(), s.address(), s.is_weak())
            };
            for (name, alias, content, weak) in [
                ("_t", "_t_strong", "__thread_data", false),
                ("_t", "_t_weak", "__thread_data", true),
                ("_t", "_t_local", "__thread_data", false),
                ("_weak", "_weak_strong", "__thread_data", false),
                ("_zero", "_zero_strong", "__thread_bss", false),
            ] {
                let (section, address, _) = at(name);
                assert_eq!(section, "__thread_vars", "{target} {name}");
                assert_eq!(at(alias), (section, address, weak), "{target} {alias}");
                assert_eq!(at(&format!("{name}$tlv$init")).0, content, "{target} {name}");
            }
            // Other objects have no descriptor.
            let (section, address, _) = at("_plain");
            assert_eq!(at("_plain_weak"), (section, address, true), "{target}");
            let e = write(&triple, &inside.decls, &[], &opts).unwrap_err();
            assert!(e.to_string().contains("inside thread-local data `wide`"), "{target} {e}");
        }
    }

    /// The load commands of an object: their kinds and their bytes.
    fn load_commands(bytes: &[u8]) -> Vec<(u32, &[u8])> {
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let mut at = 32;
        let commands = (0..word(16)).map(|_| {
            let (kind, size) = (word(at), word(at + 4) as usize);
            at += size;
            (kind, &bytes[at - size..at])
        });
        let commands: Vec<_> = commands.collect();
        assert_eq!(at, 32 + word(20) as usize);
        commands
    }

    /// What Swift's metadata needs of an object: distances between symbols
    /// (a pair of relocations each), symbols inside others, libraries to link
    /// with, and one Objective-C image information however many modules the
    /// object is of.
    #[test]
    fn swift_metadata() {
        let info = "\"\\00\\00\\00\\00\\00\\07\\04\\06\" used section \"__DATA,__objc_imageinfo,regular,no_dead_strip\"\n";
        let option = |name: &str, text: &str| format!("data @{name} local rodata align 1 = \"{text}\" used section \"{}\"\n", forge_ir::LINKER_OPTION_SECTION);
        let src = [
            "data @descriptor export rodata align 4 = \"\\51\\00\\00\\00\\00\\00\\00\\00\" rel32 4 @body section \"__TEXT,__const\"\n",
            "data @record local rodata align 4 = \"\\00\\00\\00\\00\" rel32 0 @descriptor+4 used section \"__TEXT,__swift5_types\"\n",
            "data @full local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\\00\\02\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 16 @descriptor section \"__DATA,__data\"\n",
            "data @user export rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @full+12 section \"__DATA,__data\"\n",
            &format!("data @info_a local rodata align 4 = {info}data @info_b local rodata align 4 = {info}"),
            &option("core", "-lswiftCore\\00"),
            &option("again", "-lswiftCore\\00"),
            &option("foundation", "-framework\\00Foundation\\00"),
            "decl @maybe() weak_import\n",
            "data @perhaps weak_import data align 8 = \"\"\n",
            "data @unused weak_import data align 8 = \"\"\n",
            "data @table export rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @maybe reloc 8 @perhaps\n",
            "data_alias @metadata hidden @full+8\n",
            "func @body() hidden used {\nblock0:\n  return\n}\n",
        ]
        .concat();
        let m = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let body = CompiledFunction { code: 0xD65F_03C0u32.to_le_bytes().to_vec(), align: 4, num_insts: 1, ..Default::default() };
        for (name, subtractor, unsigned) in [
            ("aarch64-apple-darwin", macho::ARM64_RELOC_SUBTRACTOR, macho::ARM64_RELOC_UNSIGNED),
            ("x86_64-apple-darwin", macho::X86_64_RELOC_SUBTRACTOR, macho::X86_64_RELOC_UNSIGNED),
        ] {
            let triple = Triple::parse(name).unwrap();
            let funcs = [(m.decls.func_by_name("body").unwrap(), body.clone())];
            let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let symbol = |name: &str| obj.symbols().find(|s| s.name() == Ok(name)).unwrap_or_else(|| panic!("{name}"));
            let desc = |name: &str| match symbol(name).flags() {
                object::SymbolFlags::MachO { n_desc } => n_desc,
                flags => panic!("{flags:?}"),
            };
            // (Offset, type, symbol) of the relocations of a section, as the
            // file has them.
            let relocs = |section: &str| {
                let section = obj.section_by_name(section).unwrap();
                let list = section.relocations().map(|(at, r)| {
                    let object::RelocationFlags::MachO { r_type, r_pcrel: false, r_length } = r.flags() else { panic!("{r:?}") };
                    let object::RelocationTarget::Symbol(target) = r.target() else { panic!("{r:?}") };
                    (at, r_type, r_length, obj.symbol_by_index(target).unwrap().name().unwrap().to_string())
                });
                list.collect::<Vec<_>>()
            };
            let pair = |at: u64, from: &str, to: &str| [(at, subtractor, 2, from.to_string()), (at, unsigned, 2, to.to_string())];
            assert_eq!(relocs("__swift5_types"), pair(0, "_record", "_descriptor"));
            let distance = relocs("__const").into_iter().filter(|r| r.2 == 2).collect::<Vec<_>>();
            assert_eq!(distance, pair(distance[0].0, "_descriptor", "_body"));
            // The field is 4 bytes after the symbol it counts from, and the
            // record names 4 bytes after its target.
            let data = |section: &str, at: u64| {
                let data = obj.section_by_name(section).unwrap().data().unwrap();
                i32::from_le_bytes(data[at as usize..at as usize + 4].try_into().unwrap())
            };
            assert_eq!((data("__swift5_types", 0), data("__const", distance[0].0)), (4, -4));
            // A place after a symbol inside an object is that symbol's.
            let metadata = symbol("_metadata");
            assert_eq!(metadata.address(), symbol("_full").address() + 8);
            assert_ne!(desc("_metadata") & macho::N_ALT_ENTRY, 0);
            assert!(relocs("__data").iter().any(|r| r.3 == "_metadata") && !relocs("__data").iter().any(|r| r.3 == "_full"));
            assert_ne!(desc("_record") & macho::N_NO_DEAD_STRIP, 0);
            assert_ne!(desc("_body") & macho::N_NO_DEAD_STRIP, 0);
            for name in ["_maybe", "_perhaps"] {
                assert!(symbol(name).is_undefined() && desc(name) & macho::N_WEAK_REF != 0, "{name}");
            }
            assert!(!obj.symbols().any(|s| s.name() == Ok("_unused")));
            assert_eq!(obj.section_by_name("__objc_imageinfo").unwrap().data().unwrap(), [0, 0, 0, 0, 0, 7, 4, 6]);
            let options: Vec<_> = load_commands(&bytes).into_iter().filter(|c| c.0 == macho::LC_LINKER_OPTION).map(|c| &c.1[8..]).collect();
            assert_eq!(options.len(), 2);
            assert!(options[0].starts_with(b"\x01\0\0\0-lswiftCore\0") && options[1].starts_with(b"\x02\0\0\0-framework\0Foundation\0"));
            assert!(!obj.symbols().any(|s| matches!(s.name(), Ok("_core" | "_again" | "_foundation"))));
        }
    }

    /// One image information for the Objective-C, the Objective-C without class
    /// properties in categories, and the Swift of a module that was several.
    #[test]
    fn image_information_of_several_modules() {
        let merged = |flags: &[u32]| {
            let mut m = forge_ir::Module::default();
            for (i, f) in flags.iter().enumerate() {
                let id = m.decls.declare_data(&format!("info{i}"), Linkage::Local, forge_ir::DataKind::ReadOnly);
                let d = &mut m.decls.datas[id.index()];
                d.section = Some("__DATA,__objc_imageinfo,regular,no_dead_strip".into());
                d.bytes = [0u32.to_le_bytes(), f.to_le_bytes()].concat();
            }
            let bytes = write(&Triple::parse("aarch64-apple-darwin").unwrap(), &m.decls, &[], &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let data = obj.section_by_name("__objc_imageinfo").unwrap().data().unwrap().to_vec();
            assert_eq!((data.len(), &data[..4]), (8, &[0; 4][..]));
            u32::from_le_bytes(data[4..].try_into().unwrap())
        };
        assert_eq!(merged(&[0x40]), 0x40);
        assert_eq!(merged(&[0x40, 0x40]), 0x40);
        assert_eq!(merged(&[0x40, 0]), 0);
        assert_eq!(merged(&[0x40, 0x0605_0740, 0x0604_0740]), 0x0604_0740);
        assert_eq!(merged(&[0x0604_0740, 0x0605_0740, 0x40]), 0x0604_0740);
        assert_eq!(merged(&[0x60, 0x40]), 0x60);
    }

    /// The linker joins equal selectors only if they have no symbol of their
    /// own; other named constants keep theirs.
    #[test]
    fn literals_have_no_names_in_the_linker() {
        let mut m = forge_ir::Module::default();
        let literals = [("sel", "__TEXT,__objc_methname,cstring_literals"), ("ref", "__DATA,__objc_selrefs,literal_pointers,no_dead_strip")];
        for (name, section) in [literals[0], literals[1], ("other", "__TEXT,__mine")] {
            let id = m.decls.declare_data(name, Linkage::Local, forge_ir::DataKind::ReadOnly);
            let d = &mut m.decls.datas[id.index()];
            d.section = Some(section.into());
            d.align = 8;
            d.bytes = b"length\0\0".to_vec();
        }
        let bytes = write(&Triple::parse("aarch64-apple-darwin").unwrap(), &m.decls, &[], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let names: Vec<&str> = obj.symbols().filter_map(|s| s.name().ok()).filter(|n| !n.is_empty()).collect();
        assert!(names.contains(&"_other"), "{names:?}");
        for (name, _) in literals {
            assert!(names.iter().any(|n| n.starts_with(&format!("l_{name}"))) && !names.contains(&&*format!("_{name}")), "{names:?}");
        }
    }

    #[test]
    fn x86_macho_text_pads_between_functions_with_int3() {
        use object::{Object as _, ObjectSection as _};
        let mut m = forge_ir::Module::default();
        let a = m.declare_func("a", Default::default(), Linkage::Export);
        let b = m.declare_func("b", Default::default(), Linkage::Export);
        let funcs = [
            (a, CompiledFunction { code: vec![0x90, 0xC3], align: 16, ..Default::default() }),
            (b, CompiledFunction { code: vec![0xC3], align: 16, ..Default::default() }),
        ];
        let triple = Triple::parse("x86_64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let text = obj.section_by_name("__text").unwrap().data().unwrap();
        assert_eq!(&text[0..2], &[0x90, 0xC3]);
        assert!(text[2..16].iter().all(|&byte| byte == 0xCC), "expected int3 padding in __text, got {:02x?}", &text[2..16]);
        assert_eq!(text[16], 0xC3);
    }

    /// `N_WEAK_DEF` and its relatives, which make ld64 keep one copy of what
    /// C++ shares between objects.
    #[test]
    fn cxx_definitions_are_weak_and_hidden_as_clang_s() {
        let m = forge_ir::parse::parse_module(concat!(
            "undefined @_ZSt21ios_base_library_initv\n",
            "decl @_ZN1SC1Ev() import\n",
            "data @_ZTV1S once_odr rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @_Z4coldv\n",
            "data @_ZZ3onevE1n once_odr_hidden bss align 4 zero 4\n",
            "data @zeros export bss align 4 zero 4\n",
            "func @_Z4coldv() once_odr {\nblock0:\n  return\n}\n",
            "func @_Z5takenv() once_odr addr_significant {\nblock0:\n  return\n}\n",
            "func @_ZN1SC2Ev() weak_odr comdat @_ZN1SC5Ev {\nblock0:\n  return\n}\n",
            "func @rust_s() weak {\nblock0:\n  return\n}\n",
            "func @user() export {\nblock0:\n  return\n}\n",
            "func_alias @_ZN1SC1Ev weak_odr @_ZN1SC2Ev\n",
        ))
        .unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let func = |n: &str| m.decls.func_by_name(n).unwrap();
        let leaf = |cold: bool| CompiledFunction { code: 0xD65F_03C0u32.to_le_bytes().to_vec(), align: 4, num_insts: 1, cold, ..Default::default() };
        let call = Reloc { offset: 0, kind: K::Arm64Call26, target: RelocTarget::Func(func("_ZN1SC1Ev")), addend: 0 };
        let mut user = leaf(false);
        (user.code, user.relocs) = (0x9400_0000u32.to_le_bytes().to_vec(), vec![call]);
        let funcs = vec![
            (func("_Z4coldv"), leaf(true)),
            (func("_Z5takenv"), leaf(false)),
            (func("_ZN1SC2Ev"), leaf(false)),
            (func("rust_s"), leaf(false)),
            (func("user"), user),
        ];
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let symbol = |name: &str| obj.symbols().find(|s| s.name() == Ok(name)).unwrap_or_else(|| panic!("{name}"));
        let (weak, reference, private) = (macho::N_WEAK_DEF, macho::N_WEAK_REF, object::SymbolScope::Linkage);
        for (name, desc, hidden) in [
            // What no one compares the address of need not be exported.
            ("__Z4coldv", weak | reference, false),
            ("__Z5takenv", weak, false),
            ("__ZN1SC2Ev", weak, false),
            ("__ZN1SC1Ev", weak, false),
            ("__ZTV1S", weak, false),
            ("__ZZ3onevE1n", weak, true),
            ("_rust_s", weak, false),
            ("_user", 0, false),
        ] {
            let object::SymbolFlags::MachO { n_desc } = symbol(name).flags() else { panic!() };
            assert_eq!(n_desc & (weak | reference), desc, "{name}");
            assert_eq!(symbol(name).scope() == private, hidden, "{name}");
        }
        let section = |name: &str| obj.section_by_index(symbol(name).section_index().unwrap()).unwrap().name().unwrap().to_string();
        // ld64 coalesces no zero-fill, and no unwind entry for `__text_cold`.
        assert_eq!((section("__ZZ3onevE1n"), section("_zeros")), ("__data".into(), "__bss".into()));
        assert_eq!(section("__Z4coldv"), "__text");
        let [c1, c2] = ["__ZN1SC1Ev", "__ZN1SC2Ev"].map(symbol);
        assert_eq!((c1.address(), c1.section_index()), (c2.address(), c2.section_index()));
        assert_eq!(obj.symbols().filter(|s| s.name() == Ok("__ZN1SC1Ev")).count(), 1);
        assert!(symbol("__ZSt21ios_base_library_initv").is_undefined());
    }

    #[test]
    fn icf_unifies_hot_cold_and_alignment_preserving_content_key_align() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
        let ir = r#"
data @__forge_alloc.0 local rodata align 1 = "\01\02\03\04\05\06\07\08"
data @__forge_alloc.1 local rodata align 16 = "\01\02\03\04\05\06\07\08"
func @cold_fn() export {
block0:
  return
}
func @hot_fn() export {
block0:
  return
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let body = vec![0x90, 0xC3];
        let funcs = [
            (m.decls.func_by_name("cold_fn").unwrap(), CompiledFunction { code: body.clone(), align: 4, cold: true, ..Default::default() }),
            (m.decls.func_by_name("hot_fn").unwrap(), CompiledFunction { code: body, align: 16, cold: false, ..Default::default() }),
        ];
        let triple = Triple::parse("x86_64-apple-darwin").unwrap();
        let opts = ObjectOptions { unwind_info: false, fold_identical: true, ..Default::default() };
        let bytes = write(&triple, &m.decls, &funcs, &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        // Cold function folded into identical hot function -> placed in `__text` (no `__text_cold`), aligned to max(4, 16) = 16.
        assert!(obj.section_by_name("__text_cold").is_none());
        let text = obj.section_by_name("__text").unwrap();
        assert_eq!(text.align(), 16);
        let cold_sym = obj.symbol_by_name("_cold_fn").unwrap();
        let hot_sym = obj.symbol_by_name("_hot_fn").unwrap();
        assert_eq!(cold_sym.section_index(), Some(text.index()));
        assert_eq!(hot_sym.section_index(), Some(text.index()));
        assert_eq!(cold_sym.address(), hot_sym.address());
        // Folded anonymous constants get align 16 in `__const`, and their weak key matches an align-16 constant.
        let consts: Vec<_> = obj.sections().filter(|s| s.name() == Ok("__const")).collect();
        assert_eq!(consts.len(), 1);
        assert_eq!(consts[0].align(), 16);
        assert_eq!(consts[0].size(), 8);
        let key_sym = obj.symbols().find(|s| s.name().is_ok_and(|n| n.starts_with("l_forge.c."))).unwrap();
        let standalone16 = forge_ir::parse::parse_module(r#"data @__forge_alloc.0 local rodata align 16 = "\01\02\03\04\05\06\07\08""#).unwrap();
        let bytes16 = write(&triple, &standalone16.decls, &[], &opts).unwrap();
        let obj16 = object::File::parse(&*bytes16).unwrap();
        let key16 = obj16.symbols().find(|s| s.name().is_ok_and(|n| n.starts_with("l_forge.c."))).unwrap();
        assert_eq!(key_sym.name().unwrap(), key16.name().unwrap());
    }

    #[test]
    fn x86_64_macho_align1_packs_odd_offsets_and_aarch64_stays_4() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

        // x86-64 with align 1: consecutive odd-length hot and cold functions pack with zero padding,
        // and compact unwind, __eh_frame, and DWARF ranges resolve exact odd offsets.
        let mut m = forge_ir::Module::default();
        let h1 = m.declare_func("hot_1", Default::default(), Linkage::Export);
        let h2 = m.declare_func("hot_2", Default::default(), Linkage::Export);
        let c1 = m.declare_func("cold_1", Default::default(), Linkage::Export);
        let c2 = m.declare_func("cold_2", Default::default(), Linkage::Export);
        m.decls.debug = Some(Box::new(forge_ir::DebugInfo {
            producer: "forge".into(),
            name: "align1.rs".into(),
            comp_dir: "/src".into(),
            files: vec!["align1.rs".into()],
            funcs: vec![
                forge_ir::DebugFunc { func: h1, name: "hot_1".into(), linkage_name: "hot_1".into(), file: 0, line: 10 },
                forge_ir::DebugFunc { func: h2, name: "hot_2".into(), linkage_name: "hot_2".into(), file: 0, line: 20 },
                forge_ir::DebugFunc { func: c1, name: "cold_1".into(), linkage_name: "cold_1".into(), file: 0, line: 30 },
                forge_ir::DebugFunc { func: c2, name: "cold_2".into(), linkage_name: "cold_2".into(), file: 0, line: 40 },
            ],
            vars: Vec::new(),
            ..Default::default()
        }));
        let cfi = vec![0x41, 0x0e, 16, 0x86, 2];
        let funcs = vec![
            (
                h1,
                CompiledFunction {
                    code: vec![0xC3], // 1 byte at offset 0
                    align: 1,
                    unwind: UnwindInfo::CompactUnwind(0x0201_0000),
                    lines: vec![(0, forge_ir::pack_loc(0, 10, 1))],
                    ..Default::default()
                },
            ),
            (
                h2,
                CompiledFunction {
                    code: vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3], // 6 bytes at odd offset 1 (total __text = 7, odd)
                    align: 1,
                    unwind: UnwindInfo::DwarfCfi(cfi.clone()),
                    lsda: vec![0xff, 0xff, 0x01, 0x00],
                    lines: vec![(0, forge_ir::pack_loc(0, 20, 1))],
                    ..Default::default()
                },
            ),
            (
                c1,
                CompiledFunction {
                    code: vec![0x90, 0x90, 0xC3], // 3 bytes at cold offset 0
                    align: 1,
                    cold: true,
                    unwind: UnwindInfo::CompactUnwind(0x0201_0000),
                    lines: vec![(0, forge_ir::pack_loc(0, 30, 1))],
                    ..Default::default()
                },
            ),
            (
                c2,
                CompiledFunction {
                    code: vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3], // 6 bytes at odd cold offset 3
                    align: 1,
                    cold: true,
                    unwind: UnwindInfo::DwarfCfi(cfi),
                    lines: vec![(0, forge_ir::pack_loc(0, 40, 1))],
                    ..Default::default()
                },
            ),
        ];

        let x86_triple = Triple::parse("x86_64-apple-darwin").unwrap();
        let bytes = write(&x86_triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let text_sec = obj.section_by_name("__text").unwrap();
        let cold_sec = obj.section_by_name("__text_cold").unwrap();
        assert_eq!(text_sec.align(), 1);
        assert_eq!(cold_sec.align(), 1);
        assert_eq!(text_sec.data().unwrap().len(), 7);
        assert_eq!(cold_sec.data().unwrap().len(), 9);
        assert_eq!(cold_sec.address(), text_sec.address() + 7);

        let sh1 = obj.symbol_by_name("_hot_1").unwrap();
        let sh2 = obj.symbol_by_name("_hot_2").unwrap();
        let sc1 = obj.symbol_by_name("_cold_1").unwrap();
        let sc2 = obj.symbol_by_name("_cold_2").unwrap();
        assert_eq!(sh1.address(), text_sec.address());
        assert_eq!(sh2.address(), text_sec.address() + 1);
        assert_eq!(sc1.address(), cold_sec.address());
        assert_eq!(sc2.address(), cold_sec.address() + 3);

        // Verify __eh_frame FDEs resolve exact odd pc_begin values for _hot_2 and _cold_2.
        let eh = obj.section_by_name("__eh_frame").unwrap();
        let eh_addr = eh.address();
        let eh_data = eh.data().unwrap();
        let mut at = 0usize;
        let mut fde_pcs = Vec::new();
        while at < eh_data.len() {
            let len = u32::from_le_bytes(eh_data[at..at + 4].try_into().unwrap()) as usize;
            let id = u32::from_le_bytes(eh_data[at + 4..at + 8].try_into().unwrap());
            if id != 0 {
                let pc_off = at + 8;
                let rel = i64::from_le_bytes(eh_data[pc_off..pc_off + 8].try_into().unwrap());
                fde_pcs.push((eh_addr + pc_off as u64).wrapping_add(rel as u64));
            }
            at += 4 + len;
        }
        assert_eq!(fde_pcs, vec![sh2.address(), sc2.address()]);

        // Verify __debug_ranges matches odd cold_vmaddr and sizes.
        let rdata = obj.section_by_name("__debug_ranges").unwrap().data().unwrap();
        let words: Vec<u64> = rdata.as_chunks::<8>().0.iter().copied().map(u64::from_le_bytes).collect();
        assert_eq!(
            words,
            vec![
                text_sec.address(),
                text_sec.address() + 7,
                cold_sec.address(),
                cold_sec.address() + 9,
                0,
                0,
            ]
        );

        // Mixed x86-64 alignments: align 1 functions pack together, align 16 pads and raises section align.
        let mut mm = forge_ir::Module::default();
        let ma = mm.declare_func("ma", Default::default(), Linkage::Export);
        let mb = mm.declare_func("mb", Default::default(), Linkage::Export);
        let mc = mm.declare_func("mc", Default::default(), Linkage::Export);
        let mixed_funcs = vec![
            (ma, CompiledFunction { code: vec![0xC3], align: 1, ..Default::default() }),
            (mb, CompiledFunction { code: vec![0x90, 0xC3], align: 1, ..Default::default() }),
            (mc, CompiledFunction { code: vec![0xC3], align: 16, ..Default::default() }),
        ];
        let mixed_bytes = write(&x86_triple, &mm.decls, &mixed_funcs, &ObjectOptions::default()).unwrap();
        let mixed_obj = object::File::parse(&*mixed_bytes).unwrap();
        let mixed_text = mixed_obj.section_by_name("__text").unwrap();
        assert_eq!(mixed_text.align(), 16);
        assert_eq!(mixed_obj.symbol_by_name("_ma").unwrap().address(), 0);
        assert_eq!(mixed_obj.symbol_by_name("_mb").unwrap().address(), 1);
        assert_eq!(mixed_obj.symbol_by_name("_mc").unwrap().address(), 16);
        assert!(mixed_text.data().unwrap()[3..16].iter().all(|&b| b == 0xCC));

        // AArch64: align 1 and 0 still clamp to 4 bytes on both __text and __text_cold.
        let mut marm = forge_ir::Module::default();
        let ah = marm.declare_func("arm_hot", Default::default(), Linkage::Export);
        let ac = marm.declare_func("arm_cold", Default::default(), Linkage::Export);
        let ret_arm = 0xD65F_03C0u32.to_le_bytes().to_vec();
        let arm_funcs = vec![
            (ah, CompiledFunction { code: ret_arm.clone(), align: 1, ..Default::default() }),
            (ac, CompiledFunction { code: ret_arm, align: 0, cold: true, ..Default::default() }),
        ];
        let arm_triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let arm_bytes = write(&arm_triple, &marm.decls, &arm_funcs, &ObjectOptions::default()).unwrap();
        let arm_obj = object::File::parse(&*arm_bytes).unwrap();
        assert_eq!(arm_obj.section_by_name("__text").unwrap().align(), 4);
        assert_eq!(arm_obj.section_by_name("__text_cold").unwrap().align(), 4);
    }
}
