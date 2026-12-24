//! Mach-O (arm64 and x86-64) object writing on top of the `object` crate.

use forge_codegen::{ApplePlatform, Arch, CompiledFunction, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::{DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use object::write::{MachOBuildVersion, Object, Relocation, SectionId, StandardSection, StreamingBuffer, Symbol, SymbolId, SymbolSection, WritableBuffer};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationEncoding, RelocationFlags, RelocationKind, SectionKind, SymbolFlags,
    SymbolKind, SymbolScope, macho,
};
use rustc_hash::FxHashMap;

use crate::fold::{ANON_DATA_PREFIX, content_keys, fold_identical_tagged};
use crate::{ObjectError, ObjectOptions, unix_scope_of};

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
    eh_pc_patches: Vec<(usize, bool, u64)>,
    eh_lsda_patches: Vec<(usize, u64)>,
}

fn build<'a>(
    triple: &Triple,
    decls: &'a ModuleDecls,
    funcs: &'a [(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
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
    let fold_tags: Vec<u32> = funcs.iter().map(|(_, cf)| u32::from(cf.cold)).collect();
    let (fcanon, dcanon) = fold_identical_tagged(decls, funcs, opts.fold_identical, opts.keep_functions, &fold_tags);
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
    runtime_names.insert("rust_eh_personality", None);
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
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
    for d in decls.datas.iter().filter(|d| d.linkage != Linkage::Import) {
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
    let mut func_syms = Vec::with_capacity(decls.funcs.len());
    for (i, d) in decls.funcs.iter().enumerate() {
        if folded_local[i].is_valid() || !(defined[i] || used_f[i]) {
            func_syms.push(None);
            continue;
        }
        let (scope, weak) = if defined[i] { unix_scope_of(d.linkage) } else { (SymbolScope::Dynamic, false) };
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
            flags: SymbolFlags::None,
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
    let keys = if opts.fold_identical {
        content_keys(decls, &dcanon)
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
    let mut data_sym: Vec<Option<SymbolId>> = Vec::with_capacity(decls.datas.len());
    for (i, d) in decls.datas.iter().enumerate() {
        if d.linkage == Linkage::Import && (!used_d[i] || alias_names.contains(d.name.as_str())) {
            data_sym.push(None);
            continue;
        }
        let folded = dcanon[i] != i as u32;
        let first = if folded { Some(dcanon[i] as usize) } else { keys[i].and_then(|k| by_key.get(&k).copied()) };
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
        let (scope, weak) = if d.linkage == Linkage::Import { (SymbolScope::Dynamic, false) } else { unix_scope_of(d.linkage) };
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
        let anon_private = keys[i].is_none()
            && d.section.is_none()
            && local_suffix.is_none()
            && d.linkage == Linkage::Local
            && d.name.starts_with(ANON_DATA_PREFIX);
        let (raw_data_name, verbatim) = crate::parse_symbol_name(&d.name);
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
    let mut text_cap = 0usize;
    let mut text_align = u64::from(min_func_align);
    let mut cold_cap = 0usize;
    let mut cold_align = u64::from(min_func_align);
    let mut has_cold = false;
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] == k as u32 {
            let align = cf.align.max(min_func_align) as usize;
            let (cap, max_align) = if cf.cold {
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
        let (sec, buf) = if cf.cold {
            (text_cold.unwrap(), &mut cold_data)
        } else {
            (text, &mut text_data)
        };
        let pad_byte = if x86 { 0xCC } else { 0 };
        let align = cf.align.max(min_func_align) as usize;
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
        std::cmp::Reverse(if d.kind == DataKind::ReadOnly && d.relocs.is_empty() { d.align.max(1) } else { u32::MAX })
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
        if d.linkage == Linkage::Import || dcanon[i] != i as u32 || same_key[i] {
            continue;
        }
        let align = d.align.max(1) as u64;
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
                obj.add_symbol_data(data_sym[i].expect("defined data has a symbol"), sec, &d.bytes, align)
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
            DataKind::Zeroed => StandardSection::UninitializedData,
            DataKind::ThreadLocal if all_zero => StandardSection::UninitializedTls,
            DataKind::ThreadLocal => StandardSection::Tls,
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
    for &(k, at, n) in &constants.refs {
        let (sec, base, _) = func_loc[k];
        obj.add_relocation(
            sec,
            Relocation {
                offset: base + u64::from(at),
                symbol: constant_syms[n],
                addend: -4,
                flags: RelocationFlags::MachO { r_type: macho::X86_64_RELOC_SIGNED, r_pcrel: true, r_length: 2 },
            },
        )
        .map_err(|e| ObjectError(e.to_string()))?;
    }

    // Data symbol aliases (e.g. externally implementable statics).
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
        let (scope, weak) = unix_scope_of(alias.linkage);
        let (raw_name, verbatim) = crate::parse_symbol_name(&alias.name);
        let sym = obj.add_symbol(Symbol {
            name: if verbatim { Vec::new() } else { raw_name.as_bytes().to_vec() },
            value: off,
            size: target.bytes.len() as u64,
            kind: if tls { SymbolKind::Tls } else { SymbolKind::Data },
            scope,
            weak,
            section: SymbolSection::Section(sec),
            flags: SymbolFlags::None,
        });
        if verbatim {
            obj.symbol_mut(sym).name = raw_name.as_bytes().to_vec();
        }
        record_name(&alias.name, sym);
        if let Some(import_id) = decls.data_by_name(&alias.name)
            && !decls.datas[import_id.index()].linkage.is_definition()
        {
            data_sym[import_id.index()] = Some(sym);
        }
    }
    let data_sym = |d: usize| data_sym[d].expect("a data object that is defined or referenced has a symbol");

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
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        let (sec, base, _) = func_loc[k];
        for r in &cf.relocs {
            let symbol = sym_for(&mut obj, r.target);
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
                        addend: r.addend - 4,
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
            if r.addend != 0
                && !matches!(r.kind, RelocKind::Arm64Call26 | RelocKind::Arm64Page21 | RelocKind::Arm64PageOff12)
            {
                return Err(ObjectError(format!("addend not supported on {:?}", r.kind)));
            }
            obj.add_relocation(
                sec,
                Relocation {
                    offset: base + r.offset as u64,
                    symbol,
                    addend: r.addend,
                    flags: RelocationFlags::MachO { r_type, r_pcrel, r_length },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Data relocations.
    for (i, d) in decls.datas.iter().enumerate() {
        let Some((sec, off)) = data_off[i] else { continue };
        for r in &d.relocs {
            let symbol = match r.target {
                IrSymbol::Func(f) => func_sym(f),
                IrSymbol::Data(t) => data_sym(t.index()),
            };
            obj.add_relocation(
                sec,
                Relocation {
                    offset: off + r.offset as u64,
                    symbol,
                    addend: r.addend,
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

    // Compact unwind (plus `__TEXT,__eh_frame` for x86-64 `UnwindInfo::DwarfCfi`).
    let mut eh_pc_patches: Vec<(usize, bool, u64)> = Vec::new();
    let mut eh_lsda_patches: Vec<(usize, u64)> = Vec::new();
    if opts.unwind_info && !funcs.is_empty() {
        let cu = obj.add_section(b"__LD".to_vec(), b"__compact_unwind".to_vec(), SectionKind::Debug);
        let text_sym = obj.section_symbol(text);
        // Functions with landing pads: their LSDAs go to
        // `__TEXT,__gcc_except_tab`, and the unwind entry names the
        // personality routine and the LSDA.
        const UNWIND_HAS_LSDA: u32 = 0x4000_0000;
        const UNWIND_X86_64_MODE_DWARF: u32 = 0x0400_0000;
        let mut lsda_relocs: Vec<(u64, usize)> = Vec::new();
        let mut personality_relocs: Vec<u64> = Vec::new();
        let mut dwarf_funcs: Vec<usize> = Vec::new();
        let mut data = Vec::with_capacity(funcs.len() * 32);
        let mut relocs: Vec<(u64, SymbolId, u64)> = Vec::with_capacity(funcs.len());
        for (k, (id, cf)) in funcs.iter().enumerate() {
            if fcanon[k] != k as u32 {
                continue;
            }
            let (mut enc, is_dwarf) = match &cf.unwind {
                UnwindInfo::DwarfCfi(_) => {
                    if triple.arch != Arch::X86_64 {
                        return Err(ObjectError("DwarfCfi unwind in Mach-O requires x86-64".into()));
                    }
                    dwarf_funcs.push(k);
                    (UNWIND_X86_64_MODE_DWARF, true)
                }
                _ => match cf.unwind.compact_unwind() {
                    Some((enc, _)) => (enc, false),
                    None => continue,
                },
            };
            let (sec, off, len) = func_loc[k];
            // Functions in `__text_cold` (non-zero section vmaddr) must use an
            // external relocation against the function symbol (addend 0) because
            // Mach-O local section relocations require `vmaddr + off` in the
            // implicit addend, which `object::write` does not add for section symbols.
            let (target_sym, target_off) = if Some(sec) == text_cold {
                (func_sym(*id), 0)
            } else {
                (text_sym, off)
            };
            relocs.push((data.len() as u64, target_sym, target_off));
            if !is_dwarf && !cf.lsda.is_empty() {
                enc |= UNWIND_HAS_LSDA;
                personality_relocs.push(data.len() as u64 + 16);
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
        let mut personality_sym: Option<SymbolId> = None;
        let mut dwarf_lsda_offs: FxHashMap<usize, u64> = FxHashMap::default();
        if !lsda_relocs.is_empty() || any_dwarf_lsda {
            let et = obj.add_section(b"__TEXT".to_vec(), b"__gcc_except_tab".to_vec(), SectionKind::ReadOnlyData);
            let personality = match decls.personality {
                Some(p) => func_sym(p),
                None => match runtime_names["rust_eh_personality"] {
                    Some(s) => s,
                    None => obj.add_symbol(Symbol {
                        name: b"rust_eh_personality".to_vec(),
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
            personality_sym = Some(personality);
            let abs = RelocationFlags::Generic {
                kind: RelocationKind::Absolute,
                encoding: RelocationEncoding::Generic,
                size: 64,
            };
            // Call-site and landing-pad offsets are relative to each function.
            // Equal tables can use one atom even when their functions differ.
            let keyed = opts.fold_identical;
            let mut tables: FxHashMap<&[u8], (SymbolId, u64)> =
                FxHashMap::with_capacity_and_hasher(lsda_relocs.len() + dwarf_funcs.len(), Default::default());
            let mut intern_lsda = |obj: &mut Object<'_>, k: usize| -> (SymbolId, u64) {
                let table = funcs[k].1.lsda.as_slice();
                // The tables have no relocations: another object's table
                // with the same bytes is the same table.
                *tables.entry(table).or_insert_with(|| {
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
                    if keyed {
                        s.name = keyed_name(b"l_forge.e.", crate::fold::bytes_key(table));
                        s.scope = SymbolScope::Linkage;
                        s.weak = true;
                    } else {
                        s.name = format!("lGCC_except_table{k}").into_bytes();
                    }
                    let off = obj.add_symbol_data(sym, et, table, crate::lsda_align(table));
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
            for at in personality_relocs {
                obj.add_relocation(cu, Relocation { offset: at, symbol: personality, addend: 0, flags: abs })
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
            let mut eh_data = Vec::new();
            let need_plain_cie = dwarf_funcs.iter().any(|&k| funcs[k].1.lsda.is_empty());
            let plain_cie = need_plain_cie.then(|| {
                let at = eh_data.len();
                macho_x86_64_cie(&mut eh_data, false);
                at
            });
            let mut personality_cie_reloc = None;
            let lsda_cie = any_dwarf_lsda.then(|| {
                let at = eh_data.len();
                personality_cie_reloc = macho_x86_64_cie(&mut eh_data, true);
                at
            });
            for &k in &dwarf_funcs {
                let UnwindInfo::DwarfCfi(ref cfi) = funcs[k].1.unwind else { unreachable!() };
                let (sec, off, len) = func_loc[k];
                let is_cold = Some(sec) == text_cold;
                let has_lsda = !funcs[k].1.lsda.is_empty();
                let cie_at = if has_lsda { lsda_cie.unwrap() } else { plain_cie.unwrap() };
                let start = eh_data.len();
                eh_data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
                eh_data.extend_from_slice(&((start + 4 - cie_at) as u32).to_le_bytes());
                eh_pc_patches.push((eh_data.len(), is_cold, off));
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
            if let Some(at) = personality_cie_reloc {
                // DWARF `DW_EH_PE_pcrel` is relative to the start of the 4-byte
                // field, whereas `X86_64_RELOC_GOT` is relative to the end (`+4`),
                // so addend 0 makes `object::write` emit the `+4` bias.
                obj.add_relocation(
                    eh,
                    Relocation {
                        offset: at,
                        symbol: personality_sym.unwrap(),
                        addend: 0,
                        flags: RelocationFlags::MachO {
                            r_type: macho::X86_64_RELOC_GOT,
                            r_pcrel: true,
                            r_length: 2,
                        },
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

    Ok(MachoBuilt { obj, eh_pc_patches, eh_lsda_patches })
}

pub(crate) fn write_to<W: std::io::Write>(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
    writer: &mut W,
) -> Result<(), ObjectError> {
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

/// Appends an x86-64 Mach-O `__TEXT,__eh_frame` CIE. With `personality`, uses
/// augmentation `"zPLR"` and returns the byte offset of the 4-byte GOT-relative
/// personality slot; otherwise `"zR"`.
fn macho_x86_64_cie(data: &mut Vec<u8>, personality: bool) -> Option<u64> {
    let start = data.len();
    let mut at = None;
    data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
    data.extend_from_slice(&0u32.to_le_bytes()); // CIE id
    data.push(1); // version
    data.extend_from_slice(if personality { &b"zPLR\0"[..] } else { &b"zR\0"[..] });
    data.push(1); // code alignment factor = 1
    data.push(0x78); // data alignment factor = sleb128(-8)
    data.push(16); // return address column = rip (16)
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
    data.extend_from_slice(&[0x0c, 7, 8, 0x90, 1]); // CFA = rsp + 8; rip at CFA - 8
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
    pc_patches: &[(usize, bool, u64)],
    lsda_patches: &[(usize, u64)],
) -> Result<Vec<(usize, [u8; 8])>, ObjectError> {
    if bytes.len() < 32 || u32::from_le_bytes(bytes[0..4].try_into().unwrap()) != macho::MH_MAGIC_64 {
        return Err(ObjectError("invalid Mach-O64 header while patching __eh_frame".into()));
    }
    let ncmds = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let mut text_vmaddr = None;
    let mut cold_vmaddr = None;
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
                if seg_name == b"__TEXT" {
                    // A #[link_section] can name one of these sections too:
                    // the writer creates __text before every named section
                    // and the tables after all of them, so take the first
                    // __text and the last table.
                    match sect_name {
                        b"__text" if text_vmaddr.is_none() => text_vmaddr = Some(vmaddr),
                        b"__text_cold" if cold_vmaddr.is_none() => cold_vmaddr = Some(vmaddr),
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
    for &(eh_off, is_cold, func_off) in pc_patches {
        let base = if is_cold { cold_vmaddr } else { text_vmaddr }
            .ok_or_else(|| ObjectError("missing __TEXT code section for __eh_frame patch".into()))?;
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

/// Streams a Mach-O64 object to `writer`, buffering only the header and load
/// commands so `__TEXT,__eh_frame` PC-relative fields can be spliced in-flight
/// without materializing the full object in memory.
struct MachoEhFrameStream<'a, W: std::io::Write> {
    writer: &'a mut W,
    pc_patches: &'a [(usize, bool, u64)],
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
        pc_patches: &'a [(usize, bool, u64)],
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
        crate::pad_writable_zeros(self, new_len);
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
    use crate::test_util::{arm_ret, cf, reloc, words, write_obj};
    use forge_codegen::{Reloc, RelocKind as K, UnwindInfo};
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

    const ARM64: &str = "aarch64-apple-darwin";
    const X86: &str = "x86_64-apple-darwin";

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

    fn eh_fdes(obj: &object::File<'_>) -> (Vec<u64>, Vec<u64>) {
        let eh = obj.section_by_name("__eh_frame").unwrap();
        let (eh_addr, data) = (eh.address(), eh.data().unwrap());
        let (mut at, mut pcs, mut lsdas) = (0, Vec::new(), Vec::new());
        while at < data.len() {
            let len = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
            if u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap()) != 0 {
                let rel = i64::from_le_bytes(data[at + 8..at + 16].try_into().unwrap());
                pcs.push((eh_addr + (at + 8) as u64).wrapping_add(rel as u64));
                if data[at + 24] == 8 {
                    let lrel = i64::from_le_bytes(data[at + 25..at + 33].try_into().unwrap());
                    lsdas.push((eh_addr + (at + 25) as u64).wrapping_add(lrel as u64));
                }
            }
            at += 4 + len;
        }
        (pcs, lsdas)
    }

    #[test]
    fn empty_functions_and_identical_code_folding() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());

        // Empty functions get distinct 1-byte padded subsections.
        let bytes = write_obj(ARM64, d, &[(func("c"), CompiledFunction::default()), (func("d"), CompiledFunction::default())], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(matches!(obj.flags(), object::FileFlags::MachO { flags } if flags & macho::MH_SUBSECTIONS_VIA_SYMBOLS != 0));
        let text = obj.section_by_name("__text").unwrap();
        assert_eq!(text.data().unwrap(), &[0; 5]);
        for (name, off) in [("_c", 0), ("_d", 4)] {
            let sym = obj.symbol_by_name(name).unwrap();
            assert_eq!((sym.section_index(), sym.address()), (Some(text.index()), text.address() + off));
        }

        // Identical code + anonymous constant folding.
        let mk = |w: &[u32], relocs: Vec<Reloc>| CompiledFunction { code: words(w), relocs, align: 4, unwind: UnwindInfo::CompactUnwind(0x0200_0000), ..Default::default() };
        let load = |a: &str| vec![reloc(0, K::Arm64Page21, data(a), 0), reloc(4, K::Arm64PageOff12, data(a), 0)];
        let call = |f: &str| vec![reloc(0, K::Arm64Call26, RelocTarget::Func(func(f)), 0)];
        const LOAD: [u32; 3] = [0x9000_0000, 0x9100_0000, 0xD65F_03C0];
        let funcs = vec![
            (func("a"), mk(&LOAD, load("__forge_alloc.0"))),
            (func("b"), mk(&LOAD, load("__forge_alloc.1"))),
            (func("c"), mk(&[0x1400_0000], call("a"))),
            (func("d"), mk(&[0x1400_0000], call("b"))),
            (func("w"), mk(&[0x1400_0000], call("a"))),
            (func("e"), mk(&LOAD, load("__forge_alloc.2"))),
        ];
        let emit = |fold| write_obj(ARM64, d, &funcs, &ObjectOptions { unwind_info: true, fold_identical: fold, ..Default::default() }).unwrap();
        let (plain_b, folded_b) = (emit(false), emit(true));
        let (plain, obj) = (object::File::parse(&*plain_b).unwrap(), object::File::parse(&*folded_b).unwrap());
        let sz = |o: &object::File<'_>, n| o.section_by_name(n).unwrap().size();
        assert_eq!((sz(&plain, "__text"), sz(&plain, "__const"), sz(&plain, "__compact_unwind")), (48, 12, 6 * 32));
        assert_eq!((sz(&obj, "__text"), sz(&obj, "__const"), sz(&obj, "__compact_unwind")), (32, 9, 4 * 32));
        assert!(obj.symbol_by_name("_a").is_some() && obj.symbol_by_name("_b").is_none());
        assert_eq!(obj.symbol_by_name("_c").unwrap().address(), obj.symbol_by_name("_d").unwrap().address());
        assert_ne!(obj.symbol_by_name("_w").unwrap().address(), obj.symbol_by_name("_c").unwrap().address());
        let keyed: Vec<_> = obj.symbols().filter(|s| s.name().is_ok_and(|n| n.starts_with("l_forge.c."))).collect();
        assert!(keyed.len() == 2 && keyed.iter().all(|s| s.is_weak() && s.is_global()) && keyed[0].name() != keyed[1].name());
        assert!(obj.symbol_by_name("_named").is_some() && plain.symbol_by_name("lA.0").is_some() && plain.symbol_by_name("lA.1").is_some());
    }

    #[test]
    fn link_sections_init_funcs_and_errors() {
        let sectioned = |section: &str, relocs: bool| {
            let rel = if relocs { " reloc 0 @f" } else { "" };
            let src = format!("data @reg export data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"{rel}\nfunc @f() export {{\nblock0:\n return\n}}\n");
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let id = m.decls.data_by_name("reg").unwrap();
            m.decls.datas[id.index()].section = Some(section.into());
            write_obj(ARM64, &m.decls, &[(m.decls.func_by_name("f").unwrap(), cf(arm_ret()))], &ObjectOptions { fold_identical: true, ..Default::default() })
        };
        let bytes = sectioned("__DATA,__mycol,regular,no_dead_strip", true).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let sec = obj.section_by_name("__mycol").unwrap();
        assert_eq!(sec.segment_name().unwrap(), Some("__DATA"));
        assert_eq!(sec.flags(), object::SectionFlags::MachO { flags: macho::S_REGULAR | macho::S_ATTR_NO_DEAD_STRIP });
        assert_eq!(obj.symbol_by_name("_reg").unwrap().section_index(), Some(sec.index()));
        assert_eq!(sec.relocations().count(), 1);

        let bytes = sectioned("__DATA,__interpose,interposing", true).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let sec = obj.section_by_name("__interpose").unwrap();
        assert_eq!(sec.flags(), object::SectionFlags::MachO { flags: macho::S_INTERPOSING });

        for bad in ["__DATA", "__DATA,__a_section_name_too_long", "__DATA,__x,bogus", "__DATA,__x,regular,bogus_attr", "__DATA,__x,thread_local_regular"] {
            assert!(sectioned(bad, false).unwrap_err().0.contains("link_section"), "{bad}");
        }

        // MachOInitFuncs and explicit link_section share one __mod_init_func section regardless of order.
        for init_first in [true, false] {
            let mut m = forge_ir::Module::new();
            let (f1, f2) = (m.declare_func("ctor1", Default::default(), Linkage::Export), m.declare_func("ctor2", Default::default(), Linkage::Export));
            let add_init = |m: &mut forge_ir::Module| {
                let id = m.declare_data("init_a", Linkage::Local, DataKind::MachOInitFuncs);
                m.decls.define_data(id, 8, vec![0; 8], vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f1), addend: 0 }]);
            };
            let add_attr = |m: &mut forge_ir::Module| {
                let id = m.declare_data("init_b", Linkage::Local, DataKind::ReadOnly);
                m.decls.define_data(id, 8, vec![0; 8], vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f2), addend: 0 }]);
                m.decls.datas[id.index()].section = Some("__DATA,__mod_init_func,mod_init_funcs,no_dead_strip".into());
            };
            if init_first { add_init(&mut m); add_attr(&mut m); } else { add_attr(&mut m); add_init(&mut m); }
            let bytes = write_obj(ARM64, &m.decls, &[(f1, cf(arm_ret())), (f2, cf(arm_ret()))], &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let secs: Vec<_> = obj.sections().filter(|s| s.name() == Ok("__mod_init_func")).collect();
            assert_eq!(secs.len(), 1);
            assert_eq!(secs[0].flags(), object::SectionFlags::MachO { flags: macho::S_MOD_INIT_FUNC_POINTERS | macho::S_ATTR_NO_DEAD_STRIP });
            assert_eq!((secs[0].data().unwrap().len(), secs[0].relocations().count()), (16, 2));
        }
        // Conflicting section type fails.
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("ctor1", Default::default(), Linkage::Export);
        let a = m.declare_data("init_a", Linkage::Local, DataKind::MachOInitFuncs);
        m.decls.define_data(a, 8, vec![0; 8], vec![forge_ir::DataReloc { offset: 0, target: IrSymbol::Func(f), addend: 0 }]);
        let b = m.declare_data("init_b", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(b, 8, vec![0; 8], Vec::new());
        m.decls.datas[b.index()].section = Some("__DATA,__mod_init_func,regular,no_dead_strip".into());
        assert!(write_obj(ARM64, &m.decls, &[(f, cf(arm_ret()))], &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap_err().0.contains("__mod_init_func"));
    }

    #[test]
    fn exception_tables_dedup_and_content_keyed_across_arches() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let lsda = |pad| forge_codegen::build_lsda(&mut [forge_codegen::CallSite { start: 0, len: 4, pad, catch: false }], 8);
        // Distinct functions share one LSDA even without fold_identical.
        let table = lsda(4);
        let funcs = [
            (m.decls.func_by_name("a").unwrap(), CompiledFunction { code: words(&[0xd63f0000, 0xd65f03c0]), align: 4, unwind: UnwindInfo::CompactUnwind(0x0400_0000), lsda: table.clone(), ..Default::default() }),
            (m.decls.func_by_name("b").unwrap(), CompiledFunction { code: words(&[0xd63f0020, 0xd65f03c0]), align: 4, unwind: UnwindInfo::CompactUnwind(0x0400_0000), lsda: table.clone(), ..Default::default() }),
        ];
        let bytes = write_obj(ARM64, &m.decls, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(obj.section_by_name("__gcc_except_tab").unwrap().data().unwrap(), table);
        let refs: Vec<_> = obj.section_by_name("__compact_unwind").unwrap().relocations().filter(|(at, _)| at % 32 == 24).map(|(_, r)| (r.target(), r.addend())).collect();
        assert_eq!((refs.len(), refs[0] == refs[1]), (2, true));

        // Content-keyed LSDA coalescing on both arm64 and x86-64.
        for (triple, code_a, code_b, cu) in [
            (ARM64, words(&[0xd63f0000, 0xd65f03c0]), words(&[0xd63f0020, 0xd65f03c0]), 0x0400_0000u32),
            (X86, vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3], vec![0x55, 0x48, 0x89, 0xe5, 0x90, 0x5d, 0xc3], 0x0100_0000),
        ] {
            let inspect = |name: &str, code: Vec<u8>, pad: u32, fold: bool| {
                let func = CompiledFunction { code, align: 4, unwind: UnwindInfo::CompactUnwind(cu), lsda: lsda(pad), ..Default::default() };
                let bytes = write_obj(triple, &m.decls, &[(m.decls.func_by_name(name).unwrap(), func)], &ObjectOptions { unwind_info: true, fold_identical: fold, ..Default::default() }).unwrap();
                let obj = object::File::parse(&*bytes).unwrap();
                let sec = obj.section_by_name("__gcc_except_tab").unwrap();
                let syms: Vec<_> = obj.symbols().filter(|s| s.section_index() == Some(sec.index())).collect();
                assert_eq!((syms.len(), syms[0].is_weak(), syms[0].is_global()), (1, fold, fold));
                if fold { assert_eq!(syms[0].scope(), SymbolScope::Linkage); }
                let cu_rel: Vec<_> = obj.section_by_name("__compact_unwind").unwrap().relocations().filter(|(at, _)| at % 32 == 24).map(|(_, r)| r.target()).collect();
                assert_eq!(cu_rel, [object::RelocationTarget::Symbol(syms[0].index())]);
                syms[0].name().unwrap().to_string()
            };
            let key = inspect("a", code_a.clone(), 4, true);
            assert!(key.starts_with("l_forge.e.") && key.len() == 32);
            assert_eq!(inspect("d", code_b.clone(), 4, true), key);
            assert_ne!(inspect("d", code_b, 8, true), key);
            assert_eq!(inspect("a", code_a, 4, false), "lGCC_except_table0");
        }
    }

    #[test]
    fn symbol_naming_libcalls_used_constants_and_verbatim() {
        use forge_codegen::LibCall;
        // Libcalls use folded symbols and deduplicate undefined imports.
        let mut m = forge_ir::Module::new();
        let (copy, rep, caller) = (m.declare_func("memcpy", Default::default(), Linkage::Local), m.declare_func("copy", Default::default(), Linkage::Export), m.declare_func("caller", Default::default(), Linkage::Export));
        let calls = CompiledFunction {
            code: words(&[0x94000000; 3]),
            relocs: [LibCall::Memcpy, LibCall::Memset, LibCall::Memset].into_iter().enumerate().map(|(i, c)| reloc(4 * i as u32, K::Arm64Call26, RelocTarget::LibCall(c), 0)).collect(),
            ..Default::default()
        };
        let bytes = write_obj(ARM64, &m.decls, &[(rep, cf(arm_ret())), (copy, cf(arm_ret())), (caller, calls)], &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(obj.symbols().filter(|s| s.name() == Ok("_memset") && s.is_undefined()).count(), 1);
        assert!(obj.symbol_by_name("_memcpy").is_none());
        for (off, r) in obj.section_by_name("__text").unwrap().relocations() {
            let object::RelocationTarget::Symbol(s) = r.target() else { panic!() };
            assert_eq!(obj.symbol_by_index(s).unwrap().name().unwrap(), if off == 4 { "_copy" } else { "_memset" });
        }

        // Local forwarders -> linker-private, slow-path suffix sharing, debug keeps local alloc name.
        let mut m = forge_ir::Module::default();
        m.decls.whole_program = true;
        let loc_f = m.declare_func("forge_cold_args_1", Default::default(), Linkage::Local);
        let exp_f = m.declare_func("forge.shared.2", Default::default(), Linkage::Export);
        let parent = m.declare_func("parse", Default::default(), Linkage::Export);
        let slow = m.declare_func("parse.slow", Default::default(), Linkage::Local);
        m.decls.funcs[slow.index()].inline = forge_ir::InlineHint::Never;
        let alloc = m.declare_data("__forge_alloc.7", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(alloc, 1, b"a".to_vec(), vec![]);
        let funcs = [(loc_f, cf(arm_ret())), (exp_f, cf(arm_ret())), (parent, cf(arm_ret())), (slow, cf(arm_ret()))];
        for (debug, slow_name, alloc_name) in [(false, "_slow._parse", "lA.7"), (true, "_parse.slow", "l___forge_alloc.7")] {
            m.decls.debug = debug.then(Default::default);
            let bytes = write_obj(ARM64, &m.decls, &funcs, &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            assert!(obj.symbol_by_name(if debug { "_forge_cold_args_1" } else { "l_forge_cold_args_1" }).is_some());
            assert!(obj.symbol_by_name("_forge.shared.2").is_some());
            assert!(obj.symbol_by_name(slow_name).is_some() && obj.symbol_by_name(alloc_name).is_some());
        }

        // #[used] statics set N_NO_DEAD_STRIP (and preserve N_WEAK_DEF); one __const per alignment; content keys.
        let m = forge_ir::parse::parse_module(
            "data @kept local rodata align 1 = \"x\" used\ndata @weak_kept weak rodata align 1 = \"w\" used\ndata @plain local rodata align 8 = \"12345678\"\ndata @u local rodata align 1 = \"de\"\n"
        ).unwrap();
        let bytes = write_obj(ARM64, &m.decls, &[], &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let n_desc = |name| match obj.symbol_by_name(name).unwrap().flags() { object::SymbolFlags::MachO { n_desc } => n_desc, _ => panic!() };
        assert_ne!(n_desc("_kept") & macho::N_NO_DEAD_STRIP, 0);
        assert_eq!(n_desc("_weak_kept") & (macho::N_NO_DEAD_STRIP | macho::N_WEAK_DEF), macho::N_NO_DEAD_STRIP | macho::N_WEAK_DEF);
        assert_eq!(n_desc("_plain") & macho::N_NO_DEAD_STRIP, 0);
        let consts: Vec<_> = obj.sections().filter(|s| s.name() == Ok("__const")).map(|s| (s.align(), s.size())).collect();
        assert_eq!(consts, [(8, 8), (1, 4)]);

        let constant_names = |path: &str| {
            let ir = format!(
                "data @__forge_alloc.0 local rodata align 1 = \"{path}\"\n\
                 data @__forge_alloc.1 local rodata align 8 zero 16 reloc 0 @__forge_alloc.0\n\
                 data @__forge_alloc.2 local rodata align 8 zero 8 reloc 0 @private\n\
                 data @__forge_alloc.3 local rodata align 8 zero 8 reloc 0 @shared\n\
                 func @private() local {{\nblock0:\n return\n}}\nfunc @shared() hidden {{\nblock0:\n return\n}}\n"
            );
            let m = forge_ir::parse::parse_module(&ir).unwrap();
            let funcs = [(m.decls.func_by_name("private").unwrap(), cf(arm_ret())), (m.decls.func_by_name("shared").unwrap(), cf(words(&[0xD503_201F, 0xD65F_03C0])))];
            let bytes = write_obj(ARM64, &m.decls, &funcs, &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let mut syms: Vec<_> = obj.symbols()
                .filter(|s| s.name().is_ok_and(|n| n.starts_with("l_forge.c.") || n.starts_with("lA.")))
                .map(|s| (obj.section_by_index(s.section_index().unwrap()).unwrap().segment_name().unwrap() == Some("__DATA"), s.address(), s.name().unwrap().to_string()))
                .collect();
            syms.sort();
            syms.into_iter().map(|(_, _, n)| n).collect::<Vec<_>>()
        };
        let (a, b) = (constant_names("a.rs"), constant_names("b.rs"));
        assert_eq!(a, constant_names("a.rs"));
        assert!(a.len() == 4 && a[0].starts_with("l_forge.c.") && a[1].starts_with("l_forge.c.") && a[0] != b[0] && a[1] != b[1] && a[2] == "lA.2" && a[3] == b[3]);

        // Verbatim \x01 symbols omit `_`, data aliases share address and bind imports.
        let mut m = forge_ir::Module::new();
        let imp_cpp = m.declare_func("\x01__ZN7SkPaint8setColorEj", Default::default(), Linkage::Import);
        let imp_plain = m.declare_func("plain_import", Default::default(), Linkage::Import);
        let imp_data = m.declare_data("\x01__ZN8SkString9gEmptyRecE", Linkage::Import, DataKind::ReadOnly);
        let exp_raw_fn = m.declare_func("\x01raw_export_fn", Default::default(), Linkage::Export);
        let exp_raw_data = m.declare_data("\x01raw_export_data", Linkage::Export, DataKind::ReadOnly);
        m.decls.define_data(exp_raw_data, 4, vec![1, 2, 3, 4], vec![]);
        let caller = m.declare_func("caller", Default::default(), Linkage::Export);
        for (triple, c_kind, d_kind) in [(ARM64, K::Arm64Call26, K::Arm64Page21), (X86, K::X86CallPc32, K::X86PcRel32)] {
            let caller_cf = CompiledFunction {
                code: vec![0; 16], align: 4,
                relocs: vec![reloc(0, c_kind, RelocTarget::Func(imp_cpp), 0), reloc(4, c_kind, RelocTarget::Func(imp_plain), 0), reloc(8, d_kind, RelocTarget::Data(imp_data), 0)],
                ..Default::default()
            };
            let bytes = write_obj(triple, &m.decls, &[(caller, caller_cf), (exp_raw_fn, cf(arm_ret()))], &ObjectOptions::default()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            for want in ["__ZN7SkPaint8setColorEj", "__ZN8SkString9gEmptyRecE", "raw_export_fn", "raw_export_data", "_plain_import", "_caller"] {
                assert!(obj.symbol_by_name(want).is_some(), "{triple}: missing {want}");
            }
            assert!(!obj.symbols().any(|s| s.name().is_ok_and(|n| n.contains('\x01') || n == "_raw_export_fn" || n == "___ZN7SkPaint8setColorEj")));
        }

        // Data alias binds same-name import.
        let m = forge_ir::parse::parse_module(
            "data @impl_s local rodata align 8 = \"\\05\\00\\00\\00\\00\\00\\00\\00\"\ndata @eii_s import rodata align 8 = \"\"\ndata @ptr_table export rodata align 8 zero 8 reloc 0 @eii_s\ndata_alias @eii_s export @impl_s\n"
        ).unwrap();
        let bytes = write_obj(ARM64, &m.decls, &[], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let impl_sym = obj.symbol_by_name("_impl_s").unwrap();
        let eii: Vec<_> = obj.symbols().filter(|s| s.name() == Ok("_eii_s")).collect();
        assert!(eii.len() == 1 && eii[0].is_definition() && (eii[0].section_index(), eii[0].address()) == (impl_sym.section_index(), impl_sym.address()));

        // Cross-architecture relocations are rejected.
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let f = m.decls.func_by_name("a").unwrap();
        for (triple, kinds) in [
            (ARM64, &[K::X86CallPc32, K::X86PcRel32, K::X86GotPcRel32, K::X86TlvPcRel32][..]),
            (X86, &[K::Arm64Call26, K::Arm64Page21, K::Arm64PageOff12, K::Arm64GotPage21, K::Arm64GotPageOff12, K::Arm64TlvPage21, K::Arm64TlvPageOff12]),
        ] {
            for &kind in kinds {
                let c = CompiledFunction { code: vec![0; 8], relocs: vec![reloc(0, kind, RelocTarget::Func(f), 0)], align: 4, ..Default::default() };
                assert!(write_obj(triple, &m.decls, &[(f, c)], &ObjectOptions::default()).unwrap_err().0.contains("relocation"));
            }
        }
    }

    #[test]
    fn cold_text_compact_unwind_and_dwarf_ranges() {
        let mut m = forge_ir::Module::new();
        let (hot, cold1, cold2) = (m.declare_func("hot_fn", Default::default(), Linkage::Export), m.declare_func("cold_fn_1", Default::default(), Linkage::Export), m.declare_func("cold_fn_2", Default::default(), Linkage::Export));
        m.decls.debug = Some(Box::new(forge_ir::DebugInfo {
            producer: "forge".into(), name: "unit.rs".into(), comp_dir: "/src".into(), files: vec!["unit.rs".into()],
            funcs: vec![
                forge_ir::DebugFunc { func: hot, name: "hot_fn".into(), linkage_name: "hot_fn".into(), file: 0, line: 10 },
                forge_ir::DebugFunc { func: cold1, name: "cold_fn_1".into(), linkage_name: "cold_fn_1".into(), file: 0, line: 20 },
            ],
            ..Default::default()
        }));
        let hot_cf = CompiledFunction { code: words(&[0x9400_0000, 0xD65F_03C0]), relocs: vec![reloc(0, K::Arm64Call26, RelocTarget::Func(cold1), 0)], align: 4, unwind: UnwindInfo::CompactUnwind(0x0200_0000), lines: vec![(0, forge_ir::pack_loc(0, 11, 1))], ..Default::default() };
        let cold1_cf = CompiledFunction { code: words(&[0x9400_0000, 0xD65F_03C0]), relocs: vec![reloc(0, K::Arm64Call26, RelocTarget::Func(hot), 0)], align: 4, unwind: UnwindInfo::CompactUnwind(0x0400_0001), lsda: vec![0xff, 0xff, 0x01, 0x04, 0, 4, 0, 0], lines: vec![(0, forge_ir::pack_loc(0, 21, 1))], cold: true, ..Default::default() };
        let cold2_cf = CompiledFunction { code: words(&[0xD503_201F, 0xD65F_03C0]), align: 4, unwind: UnwindInfo::CompactUnwind(0x0200_0000), cold: true, ..Default::default() };
        let opts = ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() };

        let hot_only = write_obj(ARM64, &m.decls, &[(hot, hot_cf.clone())], &opts).unwrap();
        let hot_obj = object::File::parse(&*hot_only).unwrap();
        assert!(hot_obj.section_by_name("__text_cold").is_none() && hot_obj.section_by_name("__debug_ranges").is_none());

        let bytes = write_obj(ARM64, &m.decls, &[(hot, hot_cf), (cold1, cold1_cf), (cold2, cold2_cf)], &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let (text_sec, cold_sec) = (obj.section_by_name("__text").unwrap(), obj.section_by_name("__text_cold").unwrap());
        assert_eq!(cold_sec.segment_name().unwrap(), Some("__TEXT"));
        assert_eq!(obj.symbol_by_name("_cold_fn_1").unwrap().address(), cold_sec.address());
        assert_eq!(obj.symbol_by_name("_cold_fn_2").unwrap().address(), cold_sec.address() + 8);
        assert_eq!((text_sec.relocations().count(), cold_sec.relocations().count()), (1, 1));
        let mut cu_targets: Vec<_> = obj.section_by_name("__compact_unwind").unwrap().relocations().filter(|(o, _)| o % 32 == 0).map(|(o, r)| match r.target() {
            object::RelocationTarget::Section(si) => (o, si),
            object::RelocationTarget::Symbol(si) => (o, obj.symbol_by_index(si).unwrap().section_index().unwrap()),
            _ => panic!(),
        }).collect();
        cu_targets.sort_by_key(|&(o, _)| o);
        assert_eq!(cu_targets, [(0, text_sec.index()), (32, cold_sec.index()), (64, cold_sec.index())]);
        let rdata = obj.section_by_name("__debug_ranges").unwrap().data().unwrap();
        let rwords: Vec<u64> = rdata.as_chunks::<8>().0.iter().copied().map(u64::from_le_bytes).collect();
        assert_eq!(rwords, [text_sec.address(), text_sec.address() + 8, cold_sec.address(), cold_sec.address() + 8, 0, 0]);
        assert!(obj.section_by_name("__debug_abbrev").unwrap().data().unwrap().windows(2).any(|w| w == [0x55, 0x17]));
    }

    #[test]
    fn x86_64_dwarf_cfi_eh_frame_and_align_padding() {
        // 1. DwarfCfi emits MODE_DWARF + patched __TEXT,__eh_frame for hot, LSDA, and cold functions.
        let m = forge_ir::parse::parse_module("func @win_hot() win64cc export {\nblock0:\n return\n}\nfunc @win_lsda() win64cc export {\nblock0:\n return\n}\nfunc @win_cold() win64cc local {\nblock0:\n return\n}\n").unwrap();
        let cfi = vec![0x41, 0x0e, 16, 0x86, 2, 0x43, 0x0d, 6, 0x41, 0x84, 3, 0x41, 0x85, 4];
        let body = vec![0x55, 0x48, 0x89, 0xe5, 0x56, 0x57, 0x5f, 0x5e, 0x5d, 0xc3];
        let mk = |lsda: &[u8], cold| CompiledFunction { code: body.clone(), align: 16, unwind: UnwindInfo::DwarfCfi(cfi.clone()), lsda: lsda.to_vec(), cold, ..Default::default() };
        let funcs = [(m.decls.func_by_name("win_hot").unwrap(), mk(&[], false)), (m.decls.func_by_name("win_lsda").unwrap(), mk(&[0xff, 0xff, 0x01, 0x00], false)), (m.decls.func_by_name("win_cold").unwrap(), mk(&[], true))];
        let bytes = write_obj(X86, &m.decls, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let cu = obj.section_by_name("__compact_unwind").unwrap().data().unwrap();
        assert!((0..3).all(|i| u32::from_le_bytes(cu[i * 32 + 12..i * 32 + 16].try_into().unwrap()) == 0x0400_0000));
        let eh = obj.section_by_name("__eh_frame").unwrap();
        assert_eq!((eh.data().unwrap().windows(cfi.len()).filter(|w| *w == cfi.as_slice()).count(), eh.relocations().count()), (3, 1));
        let (pcs, lsdas) = eh_fdes(&obj);
        assert_eq!(pcs, [obj.section_by_name("__text").unwrap().address(), obj.section_by_name("__text").unwrap().address() + 16, obj.section_by_name("__text_cold").unwrap().address()]);
        assert_eq!(lsdas, [obj.section_by_name("__gcc_except_tab").unwrap().address()]);

        // 2. __eh_frame uses writer's __text even if a #[link_section = "__TEXT,__text,..."] exists.
        let mut m = forge_ir::Module::new();
        let f = m.declare_func("cfi_fn", Default::default(), Linkage::Export);
        let d = m.declare_data("dup", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(d, 8, vec![1; 8], vec![]);
        m.decls.datas[d.index()].section = Some("__TEXT,__text,regular,pure_instructions+some_instructions".into());
        let bytes = write_obj(X86, &m.decls, &[(f, CompiledFunction { code: vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3], align: 4, unwind: UnwindInfo::DwarfCfi(vec![0x0e, 0x10]), ..Default::default() })], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let texts: Vec<_> = obj.sections().filter(|s| s.name() == Ok("__text")).collect();
        assert_eq!((texts.len(), eh_fdes(&obj).0), (2, vec![texts[0].address()]));

        // 3. align=1 packs odd offsets with exact __eh_frame/__debug_ranges; mixed align pads with int3; arm64 clamps to 4.
        let mut m = forge_ir::Module::default();
        let (h1, h2, c1, c2) = (m.declare_func("hot_1", Default::default(), Linkage::Export), m.declare_func("hot_2", Default::default(), Linkage::Export), m.declare_func("cold_1", Default::default(), Linkage::Export), m.declare_func("cold_2", Default::default(), Linkage::Export));
        m.decls.debug = Some(Box::new(forge_ir::DebugInfo {
            producer: "forge".into(), name: "a.rs".into(), comp_dir: "/src".into(), files: vec!["a.rs".into()],
            funcs: [(h1, "hot_1"), (h2, "hot_2"), (c1, "cold_1"), (c2, "cold_2")].into_iter().map(|(func, n)| forge_ir::DebugFunc { func, name: n.into(), linkage_name: n.into(), file: 0, line: 10 }).collect(),
            ..Default::default()
        }));
        let funcs = [
            (h1, CompiledFunction { code: vec![0xC3], align: 1, unwind: UnwindInfo::CompactUnwind(0x0201_0000), ..Default::default() }),
            (h2, CompiledFunction { code: vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3], align: 1, unwind: UnwindInfo::DwarfCfi(cfi.clone()), lsda: vec![0xff, 0xff, 0x01, 0], ..Default::default() }),
            (c1, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 1, cold: true, unwind: UnwindInfo::CompactUnwind(0x0201_0000), ..Default::default() }),
            (c2, CompiledFunction { code: vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3], align: 1, cold: true, unwind: UnwindInfo::DwarfCfi(cfi), ..Default::default() }),
        ];
        let bytes = write_obj(X86, &m.decls, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let (ts, cs) = (obj.section_by_name("__text").unwrap(), obj.section_by_name("__text_cold").unwrap());
        assert_eq!((ts.align(), cs.align(), ts.size(), cs.size(), cs.address()), (1, 1, 7, 9, ts.address() + 7));
        let (sh2, sc2) = (obj.symbol_by_name("_hot_2").unwrap(), obj.symbol_by_name("_cold_2").unwrap());
        assert_eq!((sh2.address(), sc2.address(), eh_fdes(&obj).0), (ts.address() + 1, cs.address() + 3, vec![sh2.address(), sc2.address()]));
        let rwords: Vec<u64> = obj.section_by_name("__debug_ranges").unwrap().data().unwrap().as_chunks::<8>().0.iter().copied().map(u64::from_le_bytes).collect();
        assert_eq!(rwords, [ts.address(), ts.address() + 7, cs.address(), cs.address() + 9, 0, 0]);

        // Mixed align: align=1 packs, align=16 pads with int3 (0xCC).
        let mut mm = forge_ir::Module::default();
        let (ma, mb, mc) = (mm.declare_func("ma", Default::default(), Linkage::Export), mm.declare_func("mb", Default::default(), Linkage::Export), mm.declare_func("mc", Default::default(), Linkage::Export));
        let bytes = write_obj(X86, &mm.decls, &[(ma, CompiledFunction { code: vec![0xC3], align: 1, ..Default::default() }), (mb, CompiledFunction { code: vec![0x90, 0xC3], align: 1, ..Default::default() }), (mc, CompiledFunction { code: vec![0xC3], align: 16, ..Default::default() })], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let mt = obj.section_by_name("__text").unwrap();
        assert_eq!((mt.align(), obj.symbol_by_name("_mb").unwrap().address(), obj.symbol_by_name("_mc").unwrap().address()), (16, 1, 16));
        assert!(mt.data().unwrap()[3..16].iter().all(|&b| b == 0xCC));

        // AArch64 clamps align 0/1 to 4.
        let mut marm = forge_ir::Module::default();
        let (ah, ac) = (marm.declare_func("ah", Default::default(), Linkage::Export), marm.declare_func("ac", Default::default(), Linkage::Export));
        let bytes = write_obj(ARM64, &marm.decls, &[(ah, CompiledFunction { code: arm_ret(), align: 1, ..Default::default() }), (ac, CompiledFunction { code: arm_ret(), align: 0, cold: true, ..Default::default() })], &ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!((obj.section_by_name("__text").unwrap().align(), obj.section_by_name("__text_cold").unwrap().align()), (4, 4));
    }
}
